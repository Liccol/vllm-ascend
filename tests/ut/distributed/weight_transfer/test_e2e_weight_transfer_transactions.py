# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

from tests.e2e.common.rlhf.weight_transfer import hccl, npu_ipc, reference_check
from tests.e2e.common.rlhf.weight_transfer.case import QWEN_CASES


@pytest.mark.parametrize("runner", [hccl, npu_ipc], ids=["hccl", "ipc"])
@pytest.mark.parametrize(
    ("reload_mode", "drop_second", "expected_seeds"),
    [("layerwise", False, [11, 11]), ("direct", False, [11, 12, 11]), ("direct", True, [11, 12, 11])],
    ids=["repeated-payload", "switch-and-restore", "stale-second-payload"],
)
def test_transactions_share_payload_plan_and_reject_stale_updates(
    monkeypatch, runner, reload_mode, drop_second, expected_seeds
):
    sent = {0: [], 1: []}
    engines = []
    loaded = {"seed": -1}
    server = SimpleNamespace(url_root="http://localhost", get_client=lambda: object())

    def make_engine(source, rank=0):
        def send():
            sent[rank].append(source.seed)
            if rank == 0 and not (drop_second and len(sent[rank]) == 2):
                loaded["seed"] = source.seed

        engine = SimpleNamespace(send_weights=send, shutdown=Mock())
        engines.append(engine)
        return engine

    monkeypatch.setattr(runner.torch.npu, "device_count", lambda: 2)
    monkeypatch.setattr(runner.torch.npu, "set_device", lambda *a: None)
    monkeypatch.setattr(runner.torch.npu, "empty_cache", lambda: None)
    monkeypatch.setattr(runner, "INFERENCE_DEVICE_INDEX", 0)
    monkeypatch.setattr(runner, "make_weight_source", lambda *a: SimpleNamespace(seed=11))
    monkeypatch.setattr(runner, "server_visible_devices", lambda *a: "0,1")
    monkeypatch.setattr(runner, "post_control", Mock())
    signature = lambda *a, **kw: loaded["seed"]
    monkeypatch.setattr(runner, "generation_signature", signature)
    monkeypatch.setattr(reference_check, "generation_signature", signature)
    cold_load = Mock(side_effect=lambda source, *a, **kw: source.seed)
    monkeypatch.setattr(reference_check, "reference_signature", cold_load)
    monkeypatch.setattr(reference_check, "rlhf_server", lambda *a, **kw: nullcontext(server))
    monkeypatch.setattr(reference_check, "wait_for_free_device_memory", Mock())
    if runner is hccl:
        monkeypatch.setattr(hccl, "TRAINER_DEVICE_INDEX", 1)
        monkeypatch.setattr(hccl, "create_hccl_trainer", lambda client, source, packed: make_engine(source))
        transaction = hccl.run_hccl_weight_transfer_transaction
    else:
        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")
        monkeypatch.setattr(npu_ipc, "register_engines_once", Mock())
        monkeypatch.setattr(npu_ipc, "packed_buffer_size_for", lambda source: 1024)
        for method in ("init_process_group", "destroy_process_group", "barrier"):
            monkeypatch.setattr(npu_ipc.dist, method, Mock())
        monkeypatch.setattr(npu_ipc.dist, "is_initialized", lambda: False)
        monkeypatch.setattr(
            WeightTransferTrainerFactory,
            "trainer_init",
            lambda info, *, client, source: make_engine(source, info.rank),
        )

        def spawn(function, *, args, **kwargs):
            function(0, *args)
            return SimpleNamespace(processes=[], join=lambda **kw: True)

        monkeypatch.setattr(npu_ipc.mp, "spawn", spawn)
        transaction = npu_ipc.run_npu_ipc_weight_transfer_transaction

    with pytest.raises(AssertionError, match="update round 2") if drop_second else nullcontext():
        transaction(QWEN_CASES[0], False, reload_mode=reload_mode)
    assert sent[0] == expected_seeds
    if runner is npu_ipc:
        assert sent[1] == expected_seeds
    assert [call.kwargs["payload_seed"] for call in cold_load.call_args_list] == list(dict.fromkeys(expected_seeds))
    for engine in engines:
        engine.shutdown.assert_called_once()
