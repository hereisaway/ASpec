# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Published DSpine config layout maps to and from ASpec's flat layout."""

import json
from pathlib import Path

import pytest

from aspec.models.draft.auto import AutoDraftModelConfig, normalize_published_draft_config
from aspec.models.draft.dspine import (
    DSpineConfig,
    normalize_official_dspine_config,
    official_dspine_config,
)

_TENCENT_FIXTURE = (
    Path(__file__).with_name("fixtures") / "tencent_qwen3_8b_dspine_config.json"
)
_ASPEC_RECIPE_CONFIG = (
    Path(__file__).parents[2] / "aspec" / "config" / "dspine_qwen3_8b_draft_config.json"
)


def _parse_with_tencent(raw):
    """Pinned subset of Tencent/DSpine 75cade7 ``dspine_mlx/config.py``.

    Kept independent of ASpec's normalizer so a self-generated export cannot
    agree with itself by construction.
    """
    dflash = raw["dflash_config"]
    assert dflash["draft_block_causal"] is True
    assert dflash["selected_prefix_decode_mode"] == "serial"
    assert dflash["selected_prefix_feature_writes"] is True
    assert dflash["selected_prefix_feature_write_mode"] == "independent"
    assert dflash["selected_prefix_terminal"] is False
    bridge = dflash["selected_prefix_code_bridge"]
    code_size = int(bridge["code_size"])
    rank = int(bridge["rank"])
    assert code_size > 0 and rank > 0 and float(bridge["eps"]) > 0
    num_layers = int(raw["num_hidden_layers"])
    feature_layers = tuple(
        int(layer) - 1 for layer in dflash["selected_prefix_feature_layers"]
    )
    assert feature_layers == tuple(range(num_layers))
    refine = dflash["selected_prefix_last_write_refine"]
    assert set(refine) == {"kind", "version", "head_topk", "weight"}
    assert refine["kind"] == "exact_sender"
    assert int(refine["version"]) == 1
    assert float(refine["weight"]) >= 0
    head_topk = int(refine["head_topk"])
    second = raw.get("code_bridge_second_pass")
    if second is not None:
        assert second["mode"] == "serial_table"
        assert int(second["first_exact"]) == num_layers - 1
        assert int(second["head_topk"]) == head_topk
    return {
        "code_size": code_size,
        "rank": rank,
        "feature_layers": feature_layers,
        "head_topk": head_topk,
        "target_layer_ids": tuple(int(x) for x in dflash["target_layer_ids"]),
        "num_target_layers": int(raw["num_target_layers"]),
        "block_size": int(raw["block_size"]),
        "mask_token_id": int(dflash["mask_token_id"]),
    }


def _flat_config():
    return {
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
    "num_target_layers": 2,
    "target_hidden_size": 16,
    "target_num_hidden_layers": 6,
    "target_layer_ids": [1, 4],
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
            "replacement_layers": 3,
            "replacement_probability": 0.5,
            "replacement_hold_ratio": 1 / 6,
            "replacement_end_ratio": 1 / 3,
            "candidate_mass_threshold": 1e-4,
        },
    }


def _official_config():
    raw = official_dspine_config(_flat_config())
    return raw


def test_official_config_roundtrip_preserves_effective_semantics():
    official = _official_config()
    assert official["architectures"] == ["DFlashDraftModel"]
    assert official["model_type"] == "qwen3"
    assert official["num_target_layers"] == 6
    nested = official["dflash_config"]
    bridge = nested["selected_prefix_code_bridge"]
    assert bridge["code_size"] == 8
    assert bridge["rank"] == 8
    assert bridge["eps"] == 1e-6
    assert nested["selected_prefix_feature_layers"] == [1, 2]
    assert nested["selected_prefix_last_write_refine"] == {
        "kind": "exact_sender",
        "version": 1,
        "head_topk": 4,
        "weight": 1.0,
    }

    flat = normalize_official_dspine_config(official)
    expected = DSpineConfig.from_dict(_flat_config()).to_dict()
    actual = DSpineConfig.from_dict(flat).to_dict()
    assert expected == actual


def test_pinned_tencent_config_roundtrips_both_directions():
    raw = json.loads(_TENCENT_FIXTURE.read_text(encoding="utf-8"))

    config = AutoDraftModelConfig.from_dict(raw)
    assert isinstance(config, DSpineConfig)
    assert config.dspine_config["transfer_rank"] == 1024
    assert config.dspine_config["message_size"] == 512
    assert config.dspine_config["top_k"] == 16
    assert config.target_layer_ids == [1, 9, 17, 25, 33]
    assert config.num_target_layers == 5
    assert config.target_num_hidden_layers == 36
    assert config.dspine_config["replacement_probability"] == 0.5
    assert config.dspine_config["replacement_hold_ratio"] == 1 / 6
    assert config.dspine_config["replacement_end_ratio"] == 1 / 3
    assert config.dspine_config["replacement_layers"] == 3

    exported = official_dspine_config(config.to_dict())
    parsed = _parse_with_tencent(exported)
    assert parsed["code_size"] == 1024
    assert parsed["rank"] == 512
    assert parsed["head_topk"] == 16
    assert parsed["feature_layers"] == tuple(range(5))
    assert parsed["target_layer_ids"] == (1, 9, 17, 25, 33)
    assert parsed["num_target_layers"] == 36
    assert parsed["block_size"] == 16
    assert parsed["mask_token_id"] == 151669
    assert exported["dflash_config"]["selected_prefix_feature_teacher_layers"] == [1, 2, 3]
    assert exported["dflash_config"]["selected_prefix_feature_teacher_schedule"] == {
        "kind": "block_bernoulli",
        "peak_probability": 0.5,
        "hold_fraction": 1 / 6,
        "zero_fraction": 1 / 3,
    }


def test_export_from_aspec_recipe_config_is_tencent_parseable():
    raw = json.loads(_ASPEC_RECIPE_CONFIG.read_text(encoding="utf-8"))
    exported = official_dspine_config(raw)
    assert exported["head_dim"] == 128
    parsed = _parse_with_tencent(exported)
    assert parsed["code_size"] == 1024
    assert parsed["rank"] == 512
    assert parsed["head_topk"] == 16
    assert parsed["feature_layers"] == tuple(range(5))
    assert parsed["target_layer_ids"] == (1, 9, 17, 25, 33)
    assert exported["dflash_config"]["selected_prefix_feature_teacher_layers"] == [1, 2, 3]
    assert exported["dflash_config"]["selected_prefix_feature_teacher_schedule"] == {
        "kind": "block_bernoulli",
        "peak_probability": 0.5,
        "hold_fraction": 1 / 6,
        "zero_fraction": 1 / 3,
    }


def test_export_rejects_published_incompatible_top_k():
    raw = json.loads(_ASPEC_RECIPE_CONFIG.read_text(encoding="utf-8"))
    raw["dspine_config"]["top_k"] = 9
    with pytest.raises(ValueError, match="power of two"):
        official_dspine_config(raw)


def test_normalizer_maps_published_teacher_schedule_and_layers():
    raw = json.loads(_TENCENT_FIXTURE.read_text(encoding="utf-8"))
    raw["dflash_config"]["selected_prefix_feature_teacher_schedule"] = {
        "kind": "block_bernoulli",
        "peak_probability": 0.2,
        "hold_fraction": 0.1,
        "zero_fraction": 0.4,
    }
    raw["dflash_config"]["selected_prefix_feature_teacher_layers"] = [1, 2]
    flat = normalize_official_dspine_config(raw)
    assert flat["dspine_config"]["replacement_probability"] == 0.2
    assert flat["dspine_config"]["replacement_hold_ratio"] == 0.1
    assert flat["dspine_config"]["replacement_end_ratio"] == 0.4
    assert flat["dspine_config"]["replacement_layers"] == 2


def test_normalizer_rejects_unsupported_teacher_schedule():
    raw = json.loads(_TENCENT_FIXTURE.read_text(encoding="utf-8"))
    raw["dflash_config"]["selected_prefix_feature_teacher_schedule"]["kind"] = "linear"
    with pytest.raises(ValueError, match="teacher_schedule.kind"):
        normalize_official_dspine_config(raw)


def test_normalizer_rejects_noncontiguous_teacher_layers():
    raw = json.loads(_TENCENT_FIXTURE.read_text(encoding="utf-8"))
    raw["dflash_config"]["selected_prefix_feature_teacher_layers"] = [2, 3]
    with pytest.raises(ValueError, match="teacher layers"):
        normalize_official_dspine_config(raw)


@pytest.mark.parametrize("field,value", [("eps", 0.001), ("kappa", 1.0)])
def test_normalizer_rejects_nonreference_bridge_constants(field, value):
    raw = json.loads(_TENCENT_FIXTURE.read_text(encoding="utf-8"))
    raw["dflash_config"]["selected_prefix_code_bridge"][field] = value
    with pytest.raises(ValueError, match=f"bridge.{field}"):
        normalize_official_dspine_config(raw)


def test_normalizer_maps_code_and_message_widths_separately():
    official = _official_config()
    bridge = official["dflash_config"]["selected_prefix_code_bridge"]
    bridge["code_size"] = 6
    bridge["rank"] = 5
    official.pop("dspine_config")
    flat = normalize_official_dspine_config(official)
    assert flat["dspine_config"]["transfer_rank"] == 6
    assert flat["dspine_config"]["message_size"] == 5


def test_normalizer_rejects_partial_feature_layers():
    official = _official_config()
    official["dflash_config"]["selected_prefix_feature_layers"] = [1, 4]
    with pytest.raises(ValueError, match="every draft layer"):
        normalize_official_dspine_config(official)


def test_normalizer_dispatches_from_published_layout():
    flat = normalize_published_draft_config(_official_config())
    assert flat["architectures"] == ["DSpineDraftModel"]
    assert AutoDraftModelConfig.from_dict(flat).model_type == "dspine"


def test_normalizer_accepts_bridge_aliases_and_defaults():
    official = _official_config()
    bridge = official["dflash_config"]["selected_prefix_code_bridge"]
    bridge["code_size"] = 6
    bridge["rank"] = 5
    bridge["head_topk"] = 9
    official["dflash_config"]["selected_prefix_last_write_refine"]["head_topk"] = 9
    official["dflash_config"].pop("draft_block_causal")
    official.pop("dspine_config")
    flat = normalize_official_dspine_config(official)
    assert flat["dspine_config"]["transfer_rank"] == 6
    assert flat["dspine_config"]["message_size"] == 5
    assert flat["dspine_config"]["top_k"] == 9
    assert flat["is_causal"] is True


@pytest.mark.parametrize(
    "refine",
    [
        False,
        {"kind": "approx", "version": 1, "head_topk": 4, "weight": 1.0},
        {"kind": "exact_sender", "version": 2, "head_topk": 4, "weight": 1.0},
        {"kind": "exact_sender", "version": 1, "head_topk": 4, "weight": 0.0},
        {"kind": "exact_sender", "version": 1, "head_topk": 4},
    ],
)
def test_normalizer_rejects_unsupported_refine(refine):
    official = _official_config()
    official["dflash_config"]["selected_prefix_last_write_refine"] = refine
    with pytest.raises(ValueError):
        normalize_official_dspine_config(official)


def test_normalizer_rejects_inconsistent_shortlist_widths():
    official = _official_config()
    official["dflash_config"]["selected_prefix_code_bridge"]["head_topk"] = 4
    official["dflash_config"]["selected_prefix_last_write_refine"]["head_topk"] = 8
    with pytest.raises(ValueError, match="inconsistent shortlist widths"):
        normalize_official_dspine_config(official)


def test_normalizer_rejects_unsupported_published_semantics():
    for key, value in (
        ("draft_block_causal", False),
        ("selected_prefix_feature_gt_training", False),
        ("selected_prefix_feature_write_mode", "shared"),
        ("selected_prefix_feature_writes", False),
        ("selected_prefix_last_write_refine", False),
    ):
        official = _official_config()
        official["dflash_config"][key] = value
        with pytest.raises(ValueError, match=key):
            normalize_official_dspine_config(official)


def test_normalizer_rejects_non_dspine_layouts():
    with pytest.raises(ValueError, match="official DSpine"):
        normalize_official_dspine_config({"dflash_config": {"projector_type": "domino"}})
    with pytest.raises(ValueError, match="target_layer_ids"):
        normalize_official_dspine_config({
            "dflash_config": {"selected_prefix_code_bridge": {}},
            "num_target_layers": 6,
        })


def test_official_export_rejects_non_dspine_config():
    with pytest.raises(ValueError, match="ASpec DSpine"):
        official_dspine_config({"architectures": ["DominoDraftModel"]})
