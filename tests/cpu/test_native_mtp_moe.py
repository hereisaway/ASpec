# Copyright 2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native Qwen3.5-MoE MTP identity, fused-expert layout, parity and fail-closed config."""

import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel
from aspec.models.draft.mtp import NativeMTPConfig, NativeMTPDraftModel
from aspec.models.mtp import MTPModel, mtp_step_weights

ROOT = Path(__file__).parents[2]


def native_config():
    return {
        "model_type": "qwen3_5_moe_text", "hidden_size": 16, "intermediate_size": 32,
        "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
        "num_experts": 4, "num_experts_per_tok": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
        "vocab_size": 32, "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "rms_norm_eps": 1e-6, "attention_dropout": 0.0, "attention_bias": False,
        "hidden_act": "silu", "max_position_embeddings": 128, "mtp_num_hidden_layers": 1,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000,
                            "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2],
                            "mrope_interleaved": True},
    }


def model():
    return NativeMTPDraftModel(NativeMTPConfig(native_config=native_config()))


def test_native_moe_dispatch_uses_the_native_moe_predictor():
    config = AutoDraftModelConfig.from_dict({"architectures": ["NativeMTPDraftModel"],
                                             "native_config": native_config()})
    draft = AutoEagle3DraftModel.from_config(config)
    assert isinstance(draft, NativeMTPDraftModel)
    assert type(draft.midlayer).__name__ == "Qwen3_5MoeDecoderLayer"
    state = draft.state_dict()
    for key in ("midlayer.mlp.experts.gate_up_proj", "midlayer.mlp.experts.down_proj",
                "midlayer.mlp.gate.weight", "midlayer.mlp.shared_expert_gate.weight"):
        assert key in state
    assert "midlayer.mlp.experts.gate_proj" not in state
    assert (draft.native_key("midlayer.mlp.experts.gate_up_proj")
            == "mtp.layers.0.mlp.experts.gate_up_proj")


def test_native_moe_accepts_the_outer_vlm_config():
    config = NativeMTPConfig(native_config={"model_type": "qwen3_5_moe",
                                            "text_config": native_config(),
                                            "vision_config": {"model_type": "unused"}})
    assert config.native_config["model_type"] == "qwen3_5_moe_text"
    assert config.native_config["num_experts"] == 4


@pytest.mark.parametrize("change, match", [
    ({"num_experts": 0}, "num_experts"),
    ({"num_experts_per_tok": 5}, "top-k"),
    ({"moe_intermediate_size": 0}, "moe_intermediate_size"),
    ({"shared_expert_intermediate_size": 0}, "shared_expert_intermediate_size"),
    ({"mtp_num_hidden_layers": 2}, "single native prediction layer"),
    ({"mtp_use_dedicated_embeddings": True}, "dedicated embeddings"),
])
def test_native_moe_config_fails_closed(change, match):
    native = native_config()
    native.update(change)
    with pytest.raises(ValueError, match=match):
        NativeMTPConfig(native_config=native)


def test_native_moe_rejects_replacing_its_native_ffn():
    with pytest.raises(ValueError, match="native FFN"):
        NativeMTPConfig(native_config=native_config(), ffn_type="dense")


def test_native_moe_ce_and_gradients_match_explicit_teacher_forcing():
    torch.manual_seed(91)
    draft = model()
    reference = copy.deepcopy(draft)
    wrapper = MTPModel(draft, length=3, gradient_checkpointing=True)
    ids = torch.randint(0, 32, (1, 13))
    hidden = torch.randn(1, 13, 16)
    mask = torch.ones_like(ids)
    mask[:, :5] = 0
    result = wrapper(ids, hidden, mask, torch.ones_like(ids))
    state = hidden[:, :9]
    positions = torch.arange(9)[None]
    expected = []
    for depth in range(3):
        embeds = reference.pre_fc_norm_embedding(reference.embed_tokens(ids[:, depth + 1:depth + 10]))
        fused = reference.fc(torch.cat((embeds, reference.pre_fc_norm_hidden(state)), -1))
        rotary = reference.rotary_emb(fused, positions[None].expand(3, -1, -1))
        state = reference.norm(reference.midlayer(fused, position_embeddings=rotary,
                                                  attention_mask=None, position_ids=positions))
        labels = ids[:, depth + 2:depth + 11].clone()
        labels[mask[:, depth + 2:depth + 11] == 0] = -100
        expected.append(torch.nn.functional.cross_entropy(
            reference.lm_head(state).flatten(0, 1), labels.flatten(), ignore_index=-100))
    weights = mtp_step_weights(3, 0.6)
    sum(weight * value for weight, value in zip(weights, result[0], strict=True)).backward()
    sum(weight * value for weight, value in zip(weights, expected, strict=True)).backward()
    for actual, target in zip(result[1], expected, strict=True):
        torch.testing.assert_close(actual, target)
    for (name, actual), (_, target) in zip(draft.named_parameters(),
                                           reference.named_parameters(), strict=True):
        if actual.requires_grad:
            torch.testing.assert_close(actual.grad, target.grad)
        else:
            assert actual.grad is target.grad is None, name


def test_qwen36_moe_config_builds_the_fused_expert_predictor():
    raw = json.loads((ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json").read_text())
    config = NativeMTPConfig.from_dict(raw)
    assert config.native_config["model_type"] == "qwen3_5_moe_text"
    assert config.native_config["num_experts"] == 256
    assert config.native_config["num_experts_per_tok"] == 8
    with torch.device("meta"):
        draft = NativeMTPDraftModel(config)
    state = draft.state_dict()
    assert state["midlayer.mlp.experts.gate_up_proj"].shape == (256, 1024, 2048)
    assert state["midlayer.mlp.experts.down_proj"].shape == (256, 2048, 512)
    assert state["midlayer.mlp.gate.weight"].shape == (256, 2048)


def test_native_moe_initialize_native_weights_roundtrip(tmp_path):
    torch.manual_seed(93)
    source = model()
    target = tmp_path / "target"
    target.mkdir()
    save_file(source.state_dict_for_serving(), str(target / "model.safetensors"))
    extracted = model()
    extracted.initialize_native_weights(str(target))
    for key, value in source.state_dict().items():
        if key in {"embed_tokens.weight", "lm_head.weight"}:
            continue
        torch.testing.assert_close(extracted.state_dict()[key], value, rtol=0, atol=0)
