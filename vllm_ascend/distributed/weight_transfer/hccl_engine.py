# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCCL adapters for upstream vLLM's dense NCCL weight-transfer engines.

Reload lifecycle, ``send_weights`` orchestration and worker payload encoding
stay upstream. NPU operations, HCCL rendezvous and failure cleanup, mirrored
ownership init checks and legacy packed wire parameters are local.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
    NCCLWeightTransferUpdateInfo,
    _manifest,
)

from vllm_ascend.distributed.weight_transfer import hccl_common
from vllm_ascend.distributed.weight_transfer.hccl_common import (
    HCCLWeightTransferInitInfo,
    _validate_packed_params,
)
from vllm_ascend.distributed.weight_transfer.packed_tensor import (
    DEFAULT_PACKED_BUFFER_SIZE_BYTES,
    DEFAULT_PACKED_NUM_BUFFERS,
    packed_broadcast_consumer,
    packed_broadcast_producer,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator


@dataclass
class HCCLTrainerInitInfo(NCCLTrainerInitInfo):
    """Upstream trainer contract, including packed transfers by default."""

    backend: ClassVar[str] = "hccl"

    def __post_init__(self) -> None:
        _validate_packed_params(self)


@dataclass
class HCCLWeightTransferUpdateInfo(NCCLWeightTransferUpdateInfo):
    """Upstream metadata plus the legacy per-update packed wire params."""

    packed: bool | None = None
    packed_buffer_size_bytes: int | None = None
    packed_num_buffers: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_packed_params(self)
        if type(self.src) is not int or self.src < 0:
            raise ValueError(
                f"HCCL update src must be a sender rank expressed as a non-negative integer, got {self.src!r}"
            )
        for name in self.dtype_names:
            if not isinstance(getattr(torch, name, None), torch.dtype):
                raise ValueError(f"unknown torch dtype name {name!r}")


class HCCLWeightTransferEngine(NCCLWeightTransferEngine):
    """Inherit the reload lifecycle; adapt the rendezvous and the NPU data plane."""

    if TYPE_CHECKING:
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    init_info_cls = HCCLWeightTransferInitInfo
    update_info_cls = HCCLWeightTransferUpdateInfo
    # Tests and alternate HCCL transports can swap the group constructor.
    _stateless_init_process_group = staticmethod(hccl_common.stateless_init_process_group)

    def init_transfer_engine(self, init_info: HCCLWeightTransferInitInfo) -> None:  # type: ignore[override]
        """Open the trainer<->worker HCCL group and remember the wire params.

        The init info stays around so `_wire_params` can tell "fixed at init"
        from "left to the update", which is what legacy trainers rely on.
        """
        self.shutdown()
        # Re-initialization must invalidate every model/source metadata cache.
        self._last_hccl_update_info: dict[tuple[torch.nn.Module, int], HCCLWeightTransferUpdateInfo] = {}
        if (
            type(init_info.world_size) is not int
            or type(init_info.rank_offset) is not int
            or not 0 < init_info.rank_offset < init_info.world_size
        ):
            raise ValueError("HCCL requires integer ranks with 0 < rank_offset < world_size")
        self._init_info = init_info
        self.rank_offset = init_info.rank_offset
        # Preserve the parent's handshake attributes, resetting omitted values
        # on re-init. _wire_params still supports legacy per-update overrides.
        self.packed = init_info.packed if init_info.packed is not None else False
        self.packed_buffer_size_bytes = (
            init_info.packed_buffer_size_bytes
            if init_info.packed_buffer_size_bytes is not None
            else DEFAULT_PACKED_BUFFER_SIZE_BYTES
        )
        self.packed_num_buffers = (
            init_info.packed_num_buffers if init_info.packed_num_buffers is not None else DEFAULT_PACKED_NUM_BUFFERS
        )
        # Unique rank across data-parallel groups; the trainer occupies the
        # ranks before `rank_offset`.
        parallel = self.parallel_config
        rank = parallel.data_parallel_index * parallel.world_size + parallel.rank + init_info.rank_offset
        if not 0 <= rank < init_info.world_size:
            raise ValueError(f"HCCL worker group rank {rank} is outside world_size {init_info.world_size}")
        with torch.npu.device(self.device):
            group = self._stateless_init_process_group(
                init_info.master_address,
                init_info.master_port,
                rank,
                init_info.world_size,
                device=torch.accelerator.current_device_index(),
            )
            self.model_update_group = group

    def _wire_params(self, update: HCCLWeightTransferUpdateInfo) -> dict[str, Any]:
        """Resolve the packed wire params for one update.

        A value fixed at init wins and rejects a conflicting update; otherwise
        the update's value (legacy trainer) or the backend default applies.
        """
        params: dict[str, Any] = dict(
            packed=False,
            packed_buffer_size_bytes=DEFAULT_PACKED_BUFFER_SIZE_BYTES,
            packed_num_buffers=DEFAULT_PACKED_NUM_BUFFERS,
        )
        for name in params:
            fixed, requested = getattr(self._init_info, name), getattr(update, name)
            if fixed is not None and requested is not None and fixed != requested:
                raise ValueError(
                    f"HCCL update `{name}` conflicts with the value fixed at init: init={fixed!r}, update={requested!r}"
                )
            if fixed is not None or requested is not None:
                params[name] = fixed if fixed is not None else requested
        return params

    def receive_weights(self, update_info: HCCLWeightTransferUpdateInfo) -> None:  # type: ignore[override]
        """Receive one round over the NPU data plane and load it layerwise."""
        if self.model_update_group is None:
            raise RuntimeError("HCCL weight transfer not initialized. Call init_transfer_engine() first.")
        src = update_info.src
        if not 0 <= src < self._init_info.rank_offset:
            raise ValueError(
                f"HCCL update src must be a sender rank in [0, {self._init_info.rank_offset}), got {src!r}."
            )
        params = self._wire_params(update_info)
        # Upstream main omits unchanged metadata after the first update. Keep
        # the cache model/source-specific, while resolving this round's wire params
        # above independently of the cached parameter metadata.
        key = (self.model, src)
        if update_info.names:
            self._last_hccl_update_info[key] = update_info
        else:
            update_info = self._last_hccl_update_info.get(key, update_info)

        # The worker is handed an explicit NPU device, so bind it before touching
        # any stream: the packed helpers resolve the ambient device.
        with torch.npu.device(self.device):
            metadata = zip(update_info.names, update_info.shapes, update_info.dtype_names)
            if params["packed"]:
                packed_broadcast_consumer(
                    iterator=((name, (shape, getattr(torch, dtype))) for name, shape, dtype in metadata),
                    group=self.model_update_group,
                    src=src,
                    post_unpack_func=self.model.load_weights,
                    buffer_size_bytes=params["packed_buffer_size_bytes"],
                    num_buffers=params["packed_num_buffers"],
                )
            else:
                for name, shape, dtype in metadata:
                    weight = torch.empty(shape, dtype=getattr(torch, dtype), device=self.device)
                    self.model_update_group.broadcast(weight, src=src, stream=torch.npu.current_stream())
                    self.model.load_weights([(name, weight)])

    def update_weights(self, update_info: dict[str, Any]) -> None:
        """Run the inherited wrapper on the worker's assigned NPU."""
        # The inherited wrapper synchronizes the ambient device at the end.
        with torch.npu.device(self.device):
            super().update_weights(update_info)

    def shutdown(self) -> None:
        # PyHcclCommunicator releases its comm through `close()`, not `destroy()`.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is not None:
            group.close()


class HCCLTrainerWeightTransferEngine(NCCLTrainerWeightTransferEngine):
    """Reuse upstream's send orchestration and metadata checks, not its CUDA calls."""

    init_info_cls = HCCLTrainerInitInfo

    if TYPE_CHECKING:
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource,
        is_sender: bool = True,
        rank: int = 0,
        device: torch.device | None = None,
        packed: bool = True,
        packed_buffer_size_bytes: int = DEFAULT_PACKED_BUFFER_SIZE_BYTES,
        packed_num_buffers: int = DEFAULT_PACKED_NUM_BUFFERS,
    ) -> None:
        super().__init__(
            client=client,
            source=source,
            is_sender=is_sender,
            rank=rank,
            packed=packed,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
            packed_num_buffers=packed_num_buffers,
        )
        if device is None:
            index = torch.accelerator.current_device_index()
            if index is None:
                raise ValueError("HCCL trainer requires a current NPU device")
            device = torch.device("npu", index)
        self.device = device
        self.model_update_group = None
        self._state = "ready"

    @classmethod
    def trainer_init(  # type: ignore[override]
        cls,
        init_info: HCCLTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        """Keep failed HCCL rendezvous from joining a blocked worker RPC.

        Mirror the paired upstream init checks until it exposes a rendezvous
        hook; ownership planning, payloads and send orchestration stay upstream.
        """
        if source is None:
            raise ValueError("HCCL trainer weight transfer requires a WeightSource.")
        if not source.implements_iter_full():
            raise TypeError(f"HCCL broadcast requires {type(source).__name__} to implement iter_full().")
        metadata = source.metadata
        group_ranks, slices = cls._broadcast_plan(metadata)
        for param in metadata:
            if param.owners is not None and 0 in param.owners[1:]:
                raise ValueError(
                    f"parameter {param.name!r}: rank 0 must be the first owner of every parameter it owns."
                )
        if len(slices) > 1:
            broadcaster_of: dict[int, int] = {}
            for broadcaster, params in slices:
                for param in params:
                    if param.owners is None:
                        raise ValueError("Every parameter must declare its owners when there are several broadcasters.")
                    for owner in param.owners:
                        if broadcaster_of.setdefault(owner, broadcaster) != broadcaster:
                            raise ValueError(f"Every parameter owned by rank {owner} must share its first owner.")
        if init_info.world_size <= len(group_ranks):
            raise ValueError(
                f"world_size {init_info.world_size} leaves no inference workers after {len(group_ranks)} trainer ranks."
            )
        engine = cls(
            client=client,
            source=source,
            is_sender=init_info.is_sender,
            rank=init_info.rank,
            packed=init_info.packed,
            packed_buffer_size_bytes=init_info.packed_buffer_size_bytes,
            packed_num_buffers=init_info.packed_num_buffers,
        )
        plan_meta = metadata if init_info.use_load_plan else None
        if plan_meta is not None:
            engine._plan_manifest = _manifest(plan_meta)
        if engine.rank not in group_ranks:
            return engine
        engine._group_rank = group_ranks.index(engine.rank)
        executor = None
        try:
            future = None
            if engine.is_sender:
                if plan_meta is None:
                    payload = cls._build_worker_init_payload(init_info)
                else:
                    payload = cls._build_worker_init_payload(init_info, metadata=plan_meta)
                payload["rank_offset"] = len(group_ranks)
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(client.init_weight_transfer_engine, payload)
            engine._open_trainer_endpoint(init_info)
            if future is not None:
                future.result()
        except BaseException:
            with suppress(Exception):
                engine.shutdown()
            raise
        finally:
            if executor is not None:
                # This releases the caller; a stuck RPC can still require a
                # process restart, which belongs to the recovery protocol.
                executor.shutdown(wait=False)
        return engine

    def _open_trainer_endpoint(self, init_info: NCCLTrainerInitInfo) -> None:
        with torch.npu.device(self.device):
            self.model_update_group = hccl_common.trainer_init(init_info, rank=self._group_rank)

    def send_weights(self) -> None:
        """Drive one round trip through upstream, refusing a dead group.

        A failed round trip leaves the HCCL group unusable, so the engine
        refuses further sends instead of hanging on a peer that never arrives.
        """
        if self._state != "ready":
            raise RuntimeError(f"HCCL trainer is {self._state}; create a new engine before sending again")
        try:
            super().send_weights()
        except BaseException:
            self._state = "failed"
            with suppress(Exception):
                self._release_group()
            raise

    def _broadcast(self, meta: list[ParamMeta], src: int) -> None:  # type: ignore[misc]
        """Send this owner's slice, or consume another owner's broadcast."""
        with torch.npu.device(self.device):
            if self.model_update_group is None:
                raise RuntimeError("HCCL trainer communicator is not initialized")
            if src != self.model_update_group.rank:
                self._discard(meta, src)
                return
            assert self.source is not None
            pairs = self._checked_iter(self.source, meta)
            if self.packed:
                packed_broadcast_producer(
                    iterator=pairs,
                    group=self.model_update_group,
                    src=src,
                    post_iter_func=lambda item: item[1].detach().to(self.device).contiguous(),
                    buffer_size_bytes=self.packed_buffer_size_bytes,
                    num_buffers=self.packed_num_buffers,
                )
            else:
                stream = torch.npu.current_stream()
                for _name, tensor in pairs:
                    send = tensor.detach().to(self.device).contiguous()
                    self.model_update_group.broadcast(send, src=src, stream=stream)
                    # Keep the staging storage alive until HCCL has read it.
                    stream.synchronize()

    def _discard(self, meta: list[ParamMeta], src: int) -> None:
        """Keep every transfer-group member in the same HCCL collectives."""
        assert self.model_update_group is not None
        if self.packed:
            packed_broadcast_consumer(
                iterator=((m.name, (list(m.shape), m.dtype)) for m in meta),
                group=self.model_update_group,
                src=src,
                post_unpack_func=lambda weights: None,
                buffer_size_bytes=self.packed_buffer_size_bytes,
                num_buffers=self.packed_num_buffers,
            )
        else:
            stream = torch.npu.current_stream()
            for m in meta:
                weight = torch.empty(m.shape, dtype=m.dtype, device=self.device)
                self.model_update_group.broadcast(weight, src=src, stream=stream)
                stream.synchronize()

    def _post_send_sync(self) -> None:
        """Wait for this rank's transfer work to land before returning."""
        if torch.npu.is_available():
            with torch.npu.device(self.device):
                torch.npu.current_stream().synchronize()

    def _release_group(self) -> None:
        # HCCL counterpart of NCCLTrainerWeightTransferEngine.shutdown: close
        # the communicator explicitly before dropping the reference.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is not None:
            group.close()

    def shutdown(self) -> None:
        self._state = "closed"
        self._release_group()
