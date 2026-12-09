# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Published DSpine config layout maps to and from ASpec's flat layout."""

import pytest

from aspec.models.draft.auto import AutoDraftModelConfig, normalize_published_draft_config
from aspec.models.draft.dspine import (
    DSpineConfig,
    normalize_official_dspine_config,
    official_dspine_config,
)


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
    assert "selected_prefix_code_bridge" in nested
    assert nested["selected_prefix_feature_layers"] == [1, 4]

    flat = normalize_official_dspine_config(official)
    expected = DSpineConfig.from_dict(_flat_config()).to_dict()
    actual = DSpineConfig.from_dict(flat).to_dict()
    assert expected == actual


def test_normalizer_dispatches_from_published_layout():
    flat = normalize_published_draft_config(_official_config())
    assert flat["architectures"] == ["DSpineDraftModel"]
    assert AutoDraftModelConfig.from_dict(flat).model_type == "dspine"


def test_normalizer_accepts_bridge_aliases_and_defaults():
    official = _official_config()
    bridge = official["dflash_config"]["selected_prefix_code_bridge"]
    bridge["code_size"] = bridge.pop("transfer_rank")
    bridge["head_topk"] = bridge.pop("top_k")
    bridge["code_size"] = 6
    bridge["head_topk"] = 9
    official["dflash_config"].pop("draft_block_causal")
    official.pop("dspine_config")
    flat = normalize_official_dspine_config(official)
    assert flat["dspine_config"]["transfer_rank"] == 6
    assert flat["dspine_config"]["top_k"] == 9
    assert flat["is_causal"] is True


def test_normalizer_rejects_unsupported_published_semantics():
    for key, value in (
        ("draft_block_causal", False),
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
