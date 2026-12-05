# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two HCCL training sources -> TP2, adapted from Ascend PR #20419."""

import multiprocessing
import os
import time
import traceback
from functools import cached_property
from queue import Empty

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
from vllm.utils.network_utils import get_ip, get_open_port

from tests.e2e.common.rlhf.common import (
    post_control,
    rlhf_server,
    server_visible_devices,
    wait_for_free_device_memory,
)
from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
    generation_signature,
    live_update_serve_args,
    reference_signature,
)
from tests.e2e.common.rlhf.weight_transfer.weight_source import FIXED_WEIGHT_SEED, FixedRandomWeightSource

UPDATE_TIMEOUT = 300
MEMORY_UTILIZATION = 0.7
UPDATE_SEEDS = (FIXED_WEIGHT_SEED, FIXED_WEIGHT_SEED + 1, FIXED_WEIGHT_SEED)
CASE = WeightUpdateModelCase(
    "qwen3-multi-source", os.environ.get("VLLM_TEST_MODEL", "Qwen/Qwen3-0.6B"), {"num_hidden_layers": 2}
)


class _StageSource(WeightSource):
    """Both ranks declare global ownership and materialize only their stage."""

    def __init__(self, device, rank):
        self.full = FixedRandomWeightSource(CASE, device)
        self.rank = rank

    @cached_property
    def metadata(self):
        return [
            ParamMeta(
                m.name,
                m.dtype,
                m.shape,
                owners=(0 if m.name == "model.embed_tokens.weight" or m.name.startswith("model.layers.0.") else 4,),
            )
            for m in self.full.metadata
        ]

    def iter_full(self):
        for param in self.metadata:
            if self.rank in param.owners:
                yield param.name, self.full._make_tensor(param.name, param.shape, param.dtype)


def _trainer_process(rank, device_index, address, port, base_url, packed, commands, results):
    from vllm_ascend.distributed.weight_transfer.hccl_engine import (
        HCCLTrainerInitInfo,
        HCCLTrainerWeightTransferEngine,
    )

    engine = None
    try:
        torch.npu.set_device(device_index)
        source = _StageSource(torch.device("npu", device_index), rank)
        engine = HCCLTrainerWeightTransferEngine.trainer_init(
            HCCLTrainerInitInfo(
                rank=rank,
                master_address=address,
                master_port=port,
                world_size=4,
                packed=packed,
                packed_buffer_size_bytes=1024 * 1024,
            ),
            client=HTTPVLLMWeightSyncClient(base_url, timeout=UPDATE_TIMEOUT),
            source=source,
        )
        results.put((rank, "ready", None))
        for update_round, seed in enumerate(UPDATE_SEEDS):
            assert commands.get(timeout=UPDATE_TIMEOUT) == update_round
            source.full.seed = seed
            engine.send_weights()
            results.put((rank, "done", update_round))
    except BaseException:
        results.put((rank, "error", traceback.format_exc()))
        raise
    finally:
        if engine is not None:
            engine.shutdown()


def _wait_sources(results, phase, update_round=None):
    pending = {0, 4}
    deadline = time.monotonic() + UPDATE_TIMEOUT
    while pending:
        try:
            rank, actual_phase, detail = results.get(timeout=max(0.01, deadline - time.monotonic()))
        except Empty:
            pytest.fail(f"timed out waiting for sources {pending} in {phase}")
        assert actual_phase != "error", detail
        assert rank in pending and actual_phase == phase and detail == update_round
        pending.remove(rank)


@pytest.mark.e2e_model(CASE.model)
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
def test_multiple_sources_match_independent_startup_load(packed):
    """Update TP2 weights A→B→A from owners 0/4 against independent cold loads."""
    base_device = int(os.environ.get("VLLM_RL_TEST_DEVICE_INDEX", "0"))
    if base_device < 0 or torch.npu.device_count() < base_device + 4:
        pytest.skip("requires four consecutive visible NPUs")
    torch.npu.set_device(base_device + 2)
    env = {
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_RELOAD_MODE": "direct",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(base_device, 2),
    }
    references = {}
    for seed in dict.fromkeys(UPDATE_SEEDS):
        source = FixedRandomWeightSource(CASE, torch.device("npu", base_device + 2), seed=seed)
        references[seed] = reference_signature(
            source,
            CASE,
            payload_seed=seed,
            port=get_open_port(),
            gpu_memory_utilization=MEMORY_UTILIZATION,
            tensor_parallel_size=2,
            device_index=base_device,
            env_dict=env,
        )
        del source
    assert references[UPDATE_SEEDS[0]] != references[UPDATE_SEEDS[1]], "the payloads must observably differ"
    torch.npu.empty_cache()
    for device_index in range(base_device, base_device + 2):
        wait_for_free_device_memory(device_index, MEMORY_UTILIZATION)
    port = get_open_port()
    with rlhf_server(
        CASE.model,
        vllm_serve_args=live_update_serve_args(
            CASE,
            backend="hccl",
            port=port,
            gpu_memory_utilization=MEMORY_UTILIZATION,
            tensor_parallel_size=2,
        ),
        server_port=port,
        env_dict=env,
    ) as server:
        client = server.get_client()
        assert generation_signature(client, CASE.model) != references[UPDATE_SEEDS[0]]
        context = multiprocessing.get_context("spawn")
        results = context.Queue()
        commands = [context.Queue(), context.Queue()]
        transfer_address, transfer_port = get_ip(), get_open_port()
        processes = [
            context.Process(
                target=_trainer_process,
                args=(
                    rank,
                    base_device + 2 + index,
                    transfer_address,
                    transfer_port,
                    server.url_root,
                    packed,
                    commands[index],
                    results,
                ),
            )
            for index, rank in enumerate((0, 4))
        ]
        try:
            for process in processes:
                process.start()
            _wait_sources(results, "ready")
            for update_round, seed in enumerate(UPDATE_SEEDS):
                post_control(server, "pause", timeout=UPDATE_TIMEOUT)
                for queue in commands:
                    queue.put(update_round)
                _wait_sources(results, "done", update_round)
                post_control(server, "resume", timeout=UPDATE_TIMEOUT)
                assert generation_signature(client, CASE.model) == references[seed]
            for process in processes:
                process.join(timeout=30)
                assert process.exitcode == 0
        finally:
            for process in processes:
                if process.pid is None:
                    continue
                if process.is_alive():
                    process.terminate()
                process.join(timeout=10)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=10)
            for queue in [results, *commands]:
                queue.close()
                queue.cancel_join_thread()
