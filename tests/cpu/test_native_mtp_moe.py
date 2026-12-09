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

from aspec.config.draft_structure import resolve_draft_structure
from aspec.config.train_config import load_config
from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel
from aspec.models.draft.mtp import NativeMTPConfig, NativeMTPDraftModel
from aspec.models.mtp import MTPModel, mtp_step_weights
from aspec.planning import compile_execution_plan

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


def write_target(path, state, config=None):
    path.mkdir()
    save_file(state, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config or native_config()))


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


def test_native_moe_outer_config_requires_a_moe_text_config():
    text = native_config()
    text["model_type"] = "qwen3_5_text"
    with pytest.raises(ValueError, match="text_config.model_type"):
        NativeMTPConfig(native_config={"model_type": "qwen3_5_moe", "text_config": text})


def test_native_moe_rope_frequencies_stay_fp32_after_bfloat16_cast():
    draft = model()
    expected = type(draft.rotary_emb)(draft.native).inv_freq.clone()
    assert expected.dtype == torch.float32
    cast = copy.deepcopy(draft).to(torch.bfloat16)
    assert cast.rotary_emb.inv_freq.dtype == torch.float32
    torch.testing.assert_close(cast.rotary_emb.inv_freq, expected, rtol=0, atol=0)
    config = AutoDraftModelConfig.from_dict({"architectures": ["NativeMTPDraftModel"],
                                             "native_config": native_config()})
    auto = AutoEagle3DraftModel.from_config(config, torch_dtype=torch.bfloat16)
    assert auto.rotary_emb.inv_freq.dtype == torch.float32
    torch.testing.assert_close(auto.rotary_emb.inv_freq, expected, rtol=0, atol=0)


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


def test_native_moe_feature_status_does_not_require_eagle_fields():
    from types import SimpleNamespace

    from aspec.training.mtp_trainer import MTPTrainer

    trainer = object.__new__(MTPTrainer)
    trainer.data_fetcher = None
    trainer.args = SimpleNamespace(mtp_steps=3, gradient_checkpointing=True,
                                   attention_backend="sdpa",
                                   draft_context_parallel_size=1)
    trainer.dp_rank = trainer.cache_rank = trainer.cp_rank = 0
    status = trainer.get_feature_contract_status()
    assert status["mtp_steps"] == 3
    assert status["mtp_gradient_checkpointing"] is True


def test_native_moe_feature_status_reports_observed_attention_policy():
    from types import SimpleNamespace

    from aspec.config.draft_attention import (
        resolve_draft_attention,
        resolve_draft_head_layout,
    )
    from aspec.training.mtp_trainer import MTPTrainer

    draft = model()
    raw = draft.config.to_dict()
    attention = getattr(draft.midlayer, "self_attn", None)
    assert attention is not None
    attention.attention_observation = {
        "qkv_format": "thd", "kernel_backend": "fa4",
        "backward_strategy": "fa4_fixed_sparse", "backward_observed": True,
    }

    trainer = object.__new__(MTPTrainer)
    trainer.data_fetcher = None
    trainer.draft_model = draft
    trainer.args = SimpleNamespace(mtp_steps=3, gradient_checkpointing=True,
                                   attention_backend="sdpa",
                                   draft_context_parallel_size=1)
    trainer.dp_rank = trainer.cache_rank = trainer.cp_rank = 0
    status = trainer.get_feature_contract_status()
    policy = resolve_draft_attention(raw)
    policy["head_layout"] = resolve_draft_head_layout(raw)
    assert status["draft_attention"] == {**policy, "forward_observed": True}
    assert status["draft_attention"]["head_layout"]["head_dim"] == 8
    assert "eagle3_target_cache" not in status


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


def test_native_moe_structure_describes_routed_and_shared_experts():
    raw = json.loads((ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json").read_text())
    structure = resolve_draft_structure(raw)
    assert structure == {
        "ffn_type": "native_mtp_moe",
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }
    bad = copy.deepcopy(raw)
    bad["native_config"]["num_experts_per_tok"] = 999
    with pytest.raises(ValueError, match="top-k"):
        resolve_draft_structure(bad)


def test_native_moe_structure_rejects_unapplied_router_training_settings():
    raw = json.loads((ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json").read_text())
    for key in ("router_z_loss_coef", "moe_router_bias_update_rate", "bias_zero_mean_update",
                "expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
        for scope in ("top", "native"):
            bad = copy.deepcopy(raw)
            if scope == "top":
                bad[key] = 0.5
            else:
                bad["native_config"][key] = 0.5
            with pytest.raises(ValueError, match="router training settings"):
                resolve_draft_structure(bad)


def test_native_moe_plan_accepts_the_structure(tmp_path, monkeypatch):
    native = json.loads(
        (ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json").read_text()
    )["native_config"]
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": native,
    }))
    monkeypatch.setenv("ASPEC_TARGET_MODEL", str(target))
    config = load_config(str(ROOT / "configs/recipes/qwen3_5_9b_mtp.yaml"),
                         save_snapshot=False)
    config.model.target_model_path = str(target)
    config.model.draft_model_config = str(
        ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json"
    )
    config.mooncake.hidden_dim = 2048
    plan = compile_execution_plan(config).to_dict()
    assert plan["workload"]["models"]["draft"]["structure"] == {
        "ffn_type": "native_mtp_moe",
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }


def test_native_moe_plan_rejects_unapplied_router_training_settings(tmp_path, monkeypatch):
    from aspec.planning import PlanCompileError

    native = json.loads(
        (ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json").read_text()
    )["native_config"]
    native["router_z_loss_coef"] = 0.5
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": native,
    }))
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps({
        "architectures": ["NativeMTPDraftModel"], "native_config": native,
    }))
    monkeypatch.setenv("ASPEC_TARGET_MODEL", str(target))
    config = load_config(str(ROOT / "configs/recipes/qwen3_5_9b_mtp.yaml"),
                         save_snapshot=False)
    config.model.target_model_path = str(target)
    config.model.draft_model_config = str(draft_path)
    config.mooncake.hidden_dim = 2048
    with pytest.raises(PlanCompileError, match="router training settings"):
        compile_execution_plan(config)


def test_native_moe_initialize_native_weights_roundtrip(tmp_path):
    torch.manual_seed(93)
    source = model()
    target = tmp_path / "target"
    write_target(target, source.state_dict_for_serving())
    extracted = model()
    extracted.initialize_native_weights(str(target))
    for key, value in source.state_dict().items():
        if key in {"embed_tokens.weight", "lm_head.weight"}:
            continue
        torch.testing.assert_close(extracted.state_dict()[key], value, rtol=0, atol=0)


def test_native_moe_loader_rejects_a_different_routing_config(tmp_path):
    source = model()
    config = native_config()
    config["num_experts_per_tok"] = 1
    target = tmp_path / "target"
    write_target(target, source.state_dict_for_serving(), config)
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        model().initialize_native_weights(str(target))


def test_native_moe_loader_rejects_extra_prediction_layers(tmp_path):
    source = model()
    state = source.state_dict_for_serving()
    state["mtp.layers.1.mlp.gate.weight"] = torch.zeros(4, 16)
    target = tmp_path / "target"
    write_target(target, state)
    with pytest.raises(ValueError, match="exactly one native prediction layer"):
        model().initialize_native_weights(str(target))


def test_native_moe_loader_rejects_a_different_rope_config(tmp_path):
    source = model()
    config = native_config()
    config["rope_parameters"] = {
        **config["rope_parameters"], "rope_theta": 17000
    }
    target = tmp_path / "target"
    write_target(target, source.state_dict_for_serving(), config)
    with pytest.raises(ValueError, match="rope_parameters"):
        model().initialize_native_weights(str(target))


def test_list_tensor_keys_reads_legacy_bin_metadata(tmp_path):
    from aspec.models.checkpoint import list_tensor_keys_from_pretrained

    torch.save({"a": torch.ones(2), "b": torch.zeros(3)},
               str(tmp_path / "pytorch_model.bin"))
    assert list_tensor_keys_from_pretrained(str(tmp_path)) == {"a", "b"}


def test_native_moe_serving_config_targets_the_sglang_moe_mtp_draft():
    from aspec.commands.convert_to_hf import _serving_config

    raw = json.loads((ROOT / "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json").read_text())
    config = AutoDraftModelConfig.from_dict(raw).to_dict()
    serving = _serving_config(config)
    assert serving["architectures"] == ["Qwen3_5ForCausalLMMTP"]
    assert serving["model_type"] == "qwen3_5_moe"
    assert serving["text_config"]["model_type"] == "qwen3_5_moe_text"
    assert serving["text_config"]["num_experts"] == 256
    assert serving["text_config"]["num_experts_per_tok"] == 8
    assert serving["num_nextn_predict_layers"] == 1
    assert serving["text_config"]["num_nextn_predict_layers"] == 1


def test_native_moe_strict_export_roundtrip(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from aspec.training.checkpoint import load_initial_draft_weights
    from tools import convert_to_hf

    torch.manual_seed(93)
    source = model()
    original = source.state_dict_for_serving()
    root = tmp_path / "iter_0000017"
    (root / "model").mkdir(parents=True)
    (root / "model/.metadata").touch()
    (root / "draft_config.json").write_text(json.dumps(source.config.to_dict()))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: {
        "draft_model." + key: value for key, value in source.state_dict().items()
    })
    output = tmp_path / "export"
    manifest = convert_to_hf.convert_checkpoint(input_dir=root, output_dir=output)
    assert manifest["algorithm"] == "mtp"
    assert manifest["model_type"] == "qwen3_5_moe"
    assert manifest["draft_structure"]["loader_contract"]["speculative_algorithm"] == "EAGLE"
    assert manifest["draft_structure"]["loader_contract"]["required_patch_features"] == []
    config = json.loads((output / "config.json").read_text())
    assert config["architectures"] == ["Qwen3_5ForCausalLMMTP"]
    assert config["model_type"] == "qwen3_5_moe"
    assert config["text_config"]["num_experts"] == 4
    tensors = load_file(output / "model.safetensors")
    assert set(tensors) == set(original)
    assert len([k for k in tensors if k.startswith("mtp.")]) == 19
    restored = model()
    load_initial_draft_weights(restored, str(output))
    for key, value in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


def test_native_moe_stitch_replaces_only_mtp_and_rejects_wrong_binding(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from tools import convert_to_hf
    from tools.stitch_native_mtp import stitch_native_mtp

    torch.manual_seed(93)
    draft = model()
    target = tmp_path / "target"
    target.mkdir()
    native = native_config()
    raw = {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"],
           "text_config": native}
    (target / "config.json").write_text(json.dumps(raw))
    base = draft.state_dict_for_serving()
    base["model.language_model.embed_tokens.weight"] = base.pop("model.embed_tokens.weight")
    base["model.language_model.norm.weight"] = torch.randn(native["hidden_size"])
    save_file(base, str(target / "model.safetensors"))
    with torch.no_grad():
        draft.fc.weight.add_(1)
    checkpoint = tmp_path / "iter_0000002"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model/.metadata").write_bytes(b"stub")
    (checkpoint / "draft_config.json").write_text(json.dumps(draft.config.to_dict()))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: {
        "model_state.model.draft_model." + k: v for k, v in draft.state_dict().items()
    })
    asset = tmp_path / "asset"
    convert_to_hf.convert_checkpoint(input_dir=checkpoint, output_dir=asset)
    output = tmp_path / "stitched"
    result = stitch_native_mtp(target=target, draft=asset, output=output)
    assert len(result["replaced_tensors"]) == 19
    assert result["duplicate_mtp_keys"] is False
    tensors = {}
    for filename in output.glob("*.safetensors"):
        loaded = load_file(filename)
        assert not tensors.keys() & loaded.keys()
        tensors.update(loaded)
    assert tensors.keys() == base.keys()
    expected = draft.state_dict_for_serving()
    for name, value in tensors.items():
        torch.testing.assert_close(value, expected[name] if name.startswith("mtp.") else base[name], atol=0, rtol=0)
    stitched_config = json.loads((output / "config.json").read_text())
    assert stitched_config["text_config"]["model_type"] == "qwen3_5_moe_text"
    base["lm_head.weight"] = base["lm_head.weight"] + 1
    save_file(base, str(target / "model.safetensors"))
    with pytest.raises(ValueError, match="shared embedding/head"):
        stitch_native_mtp(target=target, draft=asset, output=tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_native_moe_stitch_rejects_wrong_expert_count(tmp_path, monkeypatch):
    from tools import convert_to_hf
    from tools.stitch_native_mtp import stitch_native_mtp

    torch.manual_seed(93)
    draft = model()
    target = tmp_path / "target"
    target.mkdir()
    native = native_config()
    raw = {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"],
           "text_config": native}
    (target / "config.json").write_text(json.dumps(raw))
    base = draft.state_dict_for_serving()
    base["model.language_model.embed_tokens.weight"] = base.pop("model.embed_tokens.weight")
    base["model.language_model.norm.weight"] = torch.randn(native["hidden_size"])
    save_file(base, str(target / "model.safetensors"))
    checkpoint = tmp_path / "iter_0000002"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model/.metadata").write_bytes(b"stub")
    (checkpoint / "draft_config.json").write_text(json.dumps(draft.config.to_dict()))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: {
        "model_state.model.draft_model." + k: v for k, v in draft.state_dict().items()
    })
    asset = tmp_path / "asset"
    convert_to_hf.convert_checkpoint(input_dir=checkpoint, output_dir=asset)
    # Change the verifier's expert count after the export; stitch compares the
    # MoE fields and must reject the disagreement.
    raw["text_config"]["num_experts"] = 999
    (target / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="semantics disagree"):
        stitch_native_mtp(target=target, draft=asset, output=tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_native_moe_stitch_rejects_hidden_act_mismatch(tmp_path, monkeypatch):
    from tools import convert_to_hf
    from tools.stitch_native_mtp import stitch_native_mtp

    torch.manual_seed(93)
    draft = model()
    target = tmp_path / "target"
    target.mkdir()
    native = native_config()
    raw = {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"],
           "text_config": native}
    (target / "config.json").write_text(json.dumps(raw))
    base = draft.state_dict_for_serving()
    base["model.language_model.embed_tokens.weight"] = base.pop("model.embed_tokens.weight")
    base["model.language_model.norm.weight"] = torch.randn(native["hidden_size"])
    save_file(base, str(target / "model.safetensors"))
    checkpoint = tmp_path / "iter_0000002"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model/.metadata").write_bytes(b"stub")
    (checkpoint / "draft_config.json").write_text(json.dumps(draft.config.to_dict()))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: {
        "model_state.model.draft_model." + k: v for k, v in draft.state_dict().items()
    })
    asset = tmp_path / "asset"
    convert_to_hf.convert_checkpoint(input_dir=checkpoint, output_dir=asset)
    raw["text_config"]["hidden_act"] = "gelu"
    (target / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="semantics disagree"):
        stitch_native_mtp(target=target, draft=asset, output=tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_native_moe_export_migrates_legacy_dense_ffn_policy(tmp_path, monkeypatch):
    from aspec.config.draft_algorithm import draft_model_semantics
    from tools import convert_to_hf

    torch.manual_seed(93)
    draft = model()
    checkpoint = tmp_path / "iter_0000009"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model/.metadata").write_bytes(b"stub")
    (checkpoint / "draft_config.json").write_text(json.dumps(draft.config.to_dict()))
    (checkpoint / "meta.json").write_text(json.dumps({
        "training_topology": {
            "draft_algorithm": "mtp",
            "draft_ffn_policy": {"ffn_type": "dense"},
            "draft_model_semantics": draft_model_semantics(draft.config.to_dict()),
        },
    }))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: {
        "draft_model." + key: value for key, value in draft.state_dict().items()
    })
    output = tmp_path / "export"
    convert_to_hf.convert_checkpoint(input_dir=checkpoint, output_dir=output)
    config = json.loads((output / "config.json").read_text())
    assert config["text_config"]["num_experts"] == 4


def test_native_moe_export_rejects_a_genuine_routing_conflict(tmp_path, monkeypatch):
    from tools import convert_to_hf

    torch.manual_seed(93)
    draft = model()
    checkpoint = tmp_path / "iter_0000009"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model/.metadata").write_bytes(b"stub")
    (checkpoint / "draft_config.json").write_text(json.dumps(draft.config.to_dict()))
    (checkpoint / "meta.json").write_text(json.dumps({
        "training_topology": {
            "draft_algorithm": "mtp",
            "draft_ffn_policy": {"ffn_type": "qwen3_moe", "num_experts": 8,
                                 "num_experts_per_tok": 2, "moe_intermediate_size": 8,
                                 "norm_topk_prob": True, "router_aux_loss_coef": 0.001},
        },
    }))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: {
        "draft_model." + key: value for key, value in draft.state_dict().items()
    })
    with pytest.raises(ValueError, match="FFN/routing policy conflicts"):
        convert_to_hf.convert_checkpoint(input_dir=checkpoint, output_dir=tmp_path / "export")
