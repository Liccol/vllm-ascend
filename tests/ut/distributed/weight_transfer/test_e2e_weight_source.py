# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import torch
from safetensors.torch import load_file, save_file
from transformers import Glm5NextTextConfig
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from tests.e2e.common.rlhf.weight_transfer import weight_source
from tests.e2e.common.rlhf.weight_transfer.case import GLM53_FLASH_CASE, DraftWeightUpdateCase


def test_glm53_source_uses_common_parameter_and_buffer_adapters(monkeypatch):
    config = Glm5NextTextConfig(
        vocab_size=32,
        pad_token_id=0,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        head_dim=8,
        index_n_heads=2,
        index_head_dim=8,
        linear_num_heads=2,
        linear_head_dim=8,
        max_position_embeddings=32,
        layer_types=["linear_attention", "indexed_attention"],
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "full"],
    )
    monkeypatch.setattr(
        weight_source.AutoConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace(text_config=config)
    )
    auto_model = Mock(side_effect=AssertionError("GLM metadata must use its case factory"))
    monkeypatch.setattr(weight_source.AutoModelForCausalLM, "from_config", auto_model)
    source = weight_source.make_weight_source(replace(GLM53_FLASH_CASE, hf_overrides={}), torch.device("cpu"))
    metadata = {meta.name: meta for meta in source.metadata}
    assert len(metadata) == len(source.metadata)
    for projection in ("q", "k", "v"):
        assert metadata[f"model.layers.0.self_attn.{projection}_conv1d.weight"].shape == (16, 1, 4)
    assert "model.layers.0.self_attn.conv1d.weight" not in metadata
    bias = "model.layers.1.mlp.gate.e_score_correction_bias"
    assert metadata[bias].shape == (4,)
    assert metadata[bias].dtype == torch.bfloat16
    assert metadata["model.layers.1.mlp.experts.0.gate_proj.weight"].shape == (16, 16)
    payload = dict(source.iter_full())
    assert payload.keys() == metadata.keys()
    for name, tensor in payload.items():
        assert tuple(tensor.shape) == metadata[name].shape
        assert tensor.dtype == metadata[name].dtype


class _CheckpointSource(WeightSource):
    def __init__(self, case, device):
        self.case_id = case.id

    @cached_property
    def metadata(self):
        return [ParamMeta("weight", torch.float32, (1,))]

    def iter_full(self):
        yield "weight", torch.tensor([self.seed], dtype=torch.float32)

    def write_checkpoint(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_file(dict(self.iter_full()), directory / "model.safetensors")
        (directory / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 4, "hidden_size": 8}}))


def test_draft_checkpoint_uses_both_case_factories_and_independent_seeds():
    factory = Mock(side_effect=_CheckpointSource)
    target = replace(GLM53_FLASH_CASE, id="target", hf_overrides={}, weight_source_factory=factory)
    draft = replace(target, id="draft", hf_overrides={"text_config": {"num_hidden_layers": 1}})
    case = DraftWeightUpdateCase("pair", target, draft, "test", "test")
    device = torch.device("cpu")
    sources = weight_source.make_draft_weight_sources(case, device, target_seed=11, draft_seed=12)
    assert factory.call_args_list == [call(target, device), call(draft, device)]
    with weight_source.fixed_startup_checkpoint(sources) as checkpoint:
        path = Path(checkpoint)
        torch.testing.assert_close(load_file(path / "model.safetensors")["weight"], torch.tensor([11.0]))
        torch.testing.assert_close(load_file(path / "draft/model.safetensors")["weight"], torch.tensor([12.0]))
        assert json.loads((path / "config.json").read_text())["text_config"]["num_hidden_layers"] == 4
        assert json.loads((path / "draft/config.json").read_text())["text_config"] == {
            "num_hidden_layers": 1,
            "hidden_size": 8,
        }
    assert not path.exists()
