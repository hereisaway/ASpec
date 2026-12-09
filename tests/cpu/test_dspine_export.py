# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine native export preserves transfer codes and strict weights."""

import json

import pytest
import torch

from aspec.draft_artifact import load_native_draft
from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel
from aspec.models.draft.dspine import official_dspine_config
from aspec.training.checkpoint import load_initial_draft_weights
from tools import convert_to_hf


def _raw_config(**overrides):
    raw = {
        "architectures": ["DSpineDraftModel"],
        "model_type": "dspine",
        "is_causal": True,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 32,
        "num_target_layers": 1,
        "target_hidden_size": 16,
        "target_num_hidden_layers": 4,
        "target_layer_ids": [1],
        "mask_token_id": 31,
        "max_position_embeddings": 128,
        "block_size": 4,
        "dspine_config": {
            "transfer_rank": 8,
            "message_size": 8,
            "top_k": 4,
            "ce_weight": 0.1,
            "alignment_weight": 0.5,
            "alignment_warmup_steps": 146,
            "replacement_layers": 1,
            "replacement_probability": 0.5,
            "replacement_hold_ratio": 1 / 6,
            "replacement_end_ratio": 1 / 3,
            "candidate_mass_threshold": 1e-4,
        },
    }
    raw.update(overrides)
    return raw


def _prepare_source(tmp_path, raw, *, block_size=None, semantics=None, algorithm="dspine"):
    start = "iter_0000002"
    source = tmp_path / start
    (source / "model").mkdir(parents=True)
    (source / "model/.metadata").write_bytes(b"stub")
    (source / "draft_config.json").write_text(json.dumps(raw))
    (source / "meta.json").write_text(json.dumps({"training_topology": {
        "draft_algorithm": algorithm,
        "training_objective": {
            "block_size": raw["block_size"] if block_size is None else block_size,
            "loss": "dspine_backbone_refinement_alignment",
            "loss_decay_gamma": 7.0,
        },
        "draft_model_semantics": semantics or raw,
    }}))
    return source


def _model(raw, dtype=torch.float32):
    config = AutoDraftModelConfig.from_dict(raw)
    return AutoEagle3DraftModel.from_config(config, torch_dtype=dtype)


def _monkeypatch_checkpoint(monkeypatch, model):
    wrapped = {
        "model_state.model.draft_model." + key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: wrapped)


def test_dspine_native_export_roundtrips_every_tensor(tmp_path, monkeypatch):
    raw = _raw_config()
    model = _model(raw)
    with torch.no_grad():
        head = torch.randn(raw["vocab_size"], raw["hidden_size"])
        model.initialize_transfer_space(head)
        for parameter in model.parameters():
            parameter.add_(0.0001234)
    _monkeypatch_checkpoint(monkeypatch, model)
    source = _prepare_source(tmp_path, raw)
    output = tmp_path / "asset"

    manifest = convert_to_hf.convert_checkpoint(
        input_dir=source, output_dir=output, artifact_format="aspec", verify=True,
    )

    assert manifest["storage_format"] == "aspec_native"
    assert manifest["algorithm"] == "dspine"
    assert manifest["training_contract"]["block_size"] == raw["block_size"]
    loader = manifest["draft_structure"]["loader_contract"]
    assert loader["proposal_entrypoint"] == "aspec.draft_artifact.DSpineConsumer"
    assert loader["borrowed_tensors"] == ["Target output head"]
    assert manifest["verified"]["tensors"] == len(model.state_dict())
    exported = json.loads((output / "config.json").read_text())
    for key in ("architectures", "model_type", "block_size", "num_target_layers",
                "target_layer_ids", "is_causal"):
        assert exported[key] == raw[key]
    assert exported["dspine_config"] == raw["dspine_config"]

    loaded = load_native_draft(output)
    assert set(loaded.state_dict()) == set(model.state_dict())
    for key, value in model.state_dict().items():
        assert value.dtype == loaded.state_dict()[key].dtype
        torch.testing.assert_close(value, loaded.state_dict()[key], atol=0, rtol=0)
    assert bool(loaded.transfer_ready)

    warm = _model(raw)
    load_initial_draft_weights(warm, str(output))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(warm.state_dict()[key], value, atol=0, rtol=0)


def test_dspine_native_export_accepts_published_layout(tmp_path, monkeypatch):
    raw = _raw_config()
    model = _model(raw)
    with torch.no_grad():
        model.initialize_transfer_space(torch.randn(raw["vocab_size"], raw["hidden_size"]))
    _monkeypatch_checkpoint(monkeypatch, model)
    published = official_dspine_config(raw)
    source = _prepare_source(tmp_path, published)
    output = tmp_path / "asset-published"
    manifest = convert_to_hf.convert_checkpoint(
        input_dir=source, output_dir=output, artifact_format="aspec",
    )
    assert manifest["algorithm"] == "dspine"
    exported = json.loads((output / "config.json").read_text())
    assert exported["architectures"] == ["DSpineDraftModel"]
    assert exported["dspine_config"] == raw["dspine_config"]
    loaded = load_native_draft(output)
    assert bool(loaded.transfer_ready)


def test_dspine_native_export_rejects_semantics_conflict(tmp_path, monkeypatch):
    raw = _raw_config()
    model = _model(raw)
    with torch.no_grad():
        model.initialize_transfer_space(torch.randn(raw["vocab_size"], raw["hidden_size"]))
    _monkeypatch_checkpoint(monkeypatch, model)
    changed = json.loads(json.dumps(raw))
    changed["dspine_config"]["top_k"] = 8
    source = _prepare_source(tmp_path, raw, semantics=changed)
    with pytest.raises(ValueError, match="semantics"):
        convert_to_hf.convert_checkpoint(
            input_dir=source, output_dir=tmp_path / "bad", artifact_format="aspec",
        )


def test_dspine_native_export_rejects_block_size_conflict(tmp_path, monkeypatch):
    raw = _raw_config()
    model = _model(raw)
    with torch.no_grad():
        model.initialize_transfer_space(torch.randn(raw["vocab_size"], raw["hidden_size"]))
    _monkeypatch_checkpoint(monkeypatch, model)
    source = _prepare_source(tmp_path, raw, block_size=8)
    with pytest.raises(ValueError, match="block_size"):
        convert_to_hf.convert_checkpoint(
            input_dir=source, output_dir=tmp_path / "bad", artifact_format="aspec",
        )


def test_dspine_serving_export_fails_closed():
    raw = _raw_config()
    with pytest.raises(NotImplementedError, match="--format aspec"):
        convert_to_hf._serving_config(raw)
