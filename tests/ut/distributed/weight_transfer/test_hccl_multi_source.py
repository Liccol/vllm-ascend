# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concurrent CPU value transfers adapted from Ascend PR #20419."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import cached_property
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from vllm_ascend.distributed.weight_transfer.hccl_common import HCCLWeightTransferInitInfo
from vllm_ascend.distributed.weight_transfer.hccl_engine import (
    HCCLTrainerWeightTransferEngine,
    HCCLWeightTransferEngine,
)


class _Source(WeightSource):
    def __init__(self, pairs, metadata):
        self.pairs = pairs
        self._metadata = metadata

    @cached_property
    def metadata(self):
        return self._metadata

    def iter_full(self):
        yield from self.pairs


@pytest.mark.parametrize("packed", [False, True])
def test_two_sources_two_workers_transfer_changed_values(packed, monkeypatch):
    """Exercise real send/receive/discard and packers, with native NPU calls mocked."""
    from vllm.distributed.weight_transfer import packed_tensor as upstream

    from vllm_ascend.worker.v2 import utils as v2_utils

    active = local()

    class CpuStream:
        def synchronize(self):
            pass

        def wait_stream(self, _stream):
            pass

        def wait_event(self, _event):
            pass

    def current_stream(*_args, **_kwargs):
        if not hasattr(active, "stream"):
            active.stream = CpuStream()
        return active.stream

    @contextmanager
    def stream_context(stream):
        previous = current_stream()
        active.stream = stream
        try:
            yield
        finally:
            active.stream = previous

    original_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        device = kwargs.get("device")
        if getattr(device, "type", None) == "npu" or (isinstance(device, str) and device.split(":", 1)[0] == "npu"):
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(torch, "Event", MagicMock())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: CpuStream())
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.accelerator, "current_stream", current_stream)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: active.rank)
    monkeypatch.setattr(v2_utils, "torch_cuda_wrapper", nullcontext)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            device=lambda _: nullcontext(),
            current_device=lambda: active.rank,
            current_stream=current_stream,
            Event=MagicMock(),
        ),
        raising=False,
    )
    barrier = Barrier(4, timeout=10)
    pending = {}
    roots = [[] for _ in range(4)]

    def communicator(rank):
        def broadcast(tensor, src, stream=None):
            pending[rank] = (tensor, src)
            barrier.wait()
            if rank == 0:
                assert {root for _, root in pending.values()} == {src}
                payload = pending[src][0].clone()
                for buffer, _ in pending.values():
                    assert buffer.shape == payload.shape and buffer.dtype == payload.dtype
                    buffer.copy_(payload)
            barrier.wait()
            roots[rank].append(src)

        return SimpleNamespace(rank=rank, broadcast=broadcast, close=MagicMock())

    pairs = [
        ("a", torch.ones(1)),
        ("b", torch.full((4,), 2.0)),
        ("c", torch.full((2,), 3.0)),
        ("d", torch.full((2,), 4.0, dtype=torch.bfloat16)),
        ("e", torch.full((6,), 5.0)),
        ("f", torch.tensor(6.0)),
    ]
    metadata = [ParamMeta(n, t.dtype, tuple(t.shape), owners=(0 if i < 3 else 4,)) for i, (n, t) in enumerate(pairs)]
    workers, received = [], [{}, {}]
    for index in range(2):
        worker = object.__new__(HCCLWeightTransferEngine)
        worker.model = MagicMock()
        worker.device = torch.device("cpu")
        worker._last_hccl_update_info = {}
        worker._init_info = HCCLWeightTransferInitInfo(
            master_address="host",
            master_port=1234,
            rank_offset=2,
            world_size=4,
            packed=packed,
            packed_buffer_size_bytes=32,
            packed_num_buffers=2,
        )
        worker.model_update_group = communicator(index + 2)

        def load(weights, target=received[index]):
            target.update((name, value.clone()) for name, value in weights)

        worker.model.load_weights.side_effect = load
        workers.append(worker)
    client = MagicMock()

    def receive(rank, worker, payload):
        active.rank = rank
        worker.receive_weights(worker.update_info_cls(**payload))

    def update(payload):
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(receive, rank, worker, payload) for rank, worker in enumerate(workers, 2)]
            for future in futures:
                future.result(timeout=15)

    client.update_weights.side_effect = update
    trainers = [
        HCCLTrainerWeightTransferEngine(
            client=client,
            source=_Source(pairs[index * 3 : (index + 1) * 3], metadata),
            is_sender=index == 0,
            rank=0 if index == 0 else 4,
            device=torch.device("cpu"),
            packed=packed,
            packed_buffer_size_bytes=32,
            packed_num_buffers=2,
        )
        for index in range(2)
    ]
    for index, trainer in enumerate(trainers):
        trainer.model_update_group = communicator(index)
        monkeypatch.setattr(trainer, "_post_send_sync", lambda: None)

    def send(rank, trainer):
        active.rank = rank
        trainer.send_weights()

    upstream._get_streams.cache_clear()
    try:
        for update_round in range(2):
            if update_round:
                for _, tensor in pairs:
                    tensor.add_(10)
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(send, rank, trainer) for rank, trainer in enumerate(trainers)]
                for future in futures:
                    future.result(timeout=20)
            for values in received:
                assert set(values) == {name for name, _ in pairs}
                for name, tensor in pairs:
                    torch.testing.assert_close(values[name], tensor)
        assert all(sequence == roots[0] for sequence in roots)
        assert [src for i, src in enumerate(roots[0]) if i == 0 or src != roots[0][i - 1]] == [0, 1, 0, 1]
        assert client.start_weight_update.call_count == client.finish_weight_update.call_count == 2
        assert client.update_weights.call_args_list[2].args[0] == {"names": [], "dtype_names": [], "shapes": []}
        assert client.update_weights.call_args_list[3].args[0] == {
            "names": [],
            "dtype_names": [],
            "shapes": [],
            "src": 1,
        }
    finally:
        upstream._get_streams.cache_clear()
