# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native DSpine acceptance accounting against a tiny HF Target."""

import json
import sys

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aspec.commands.evaluate_dspine_acceptance import _load_draft_manifest
from aspec.inference.dspine_consumer import DSpineDecoder, HFDSpineVerifier
from aspec.inference.medusa_consumer import HFCausalVerifier
from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel


def _tiny_target(seed=5):
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=128, pad_token_id=0,
    )
    return LlamaForCausalLM(config).eval()


def _tiny_draft(head):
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
        "target_num_hidden_layers": 1,
        "target_layer_ids": [0],
        "mask_token_id": 31,
        "max_position_embeddings": 128,
        "block_size": 4,
        "dspine_config": {
            "transfer_rank": 8,
            "message_size": 8,
            "top_k": 4,
            "replacement_layers": 1,
            "replacement_probability": 0.0,
            "alignment_warmup_steps": 0,
        },
    }
    torch.manual_seed(7)
    config = AutoDraftModelConfig.from_dict(raw)
    model = AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32)
    model.initialize_transfer_space(head.detach().clone())
    with torch.no_grad():
        for write in model.injection.writes:
            write.weight.normal_(0, 0.05)
        model.injection.predecessor_gate.weight.normal_(0, 0.05)
    return model


def test_hf_verifier_matches_manual_greedy_verification():
    target = _tiny_target()
    verifier = HFDSpineVerifier(target, [0], device="cpu")
    prefix = torch.tensor([[1, 2, 3, 4, 5]])
    proposal = torch.tensor([[6, 7, 8]])
    features = verifier.target_features(prefix)
    assert features.shape == (1, 5, 16)
    assert torch.isfinite(features).all()

    accepted, bonus = verifier.verify_proposal(prefix, proposal)
    sequence = torch.cat([prefix, proposal], dim=1)
    with torch.no_grad():
        logits = target(input_ids=sequence).logits[0]
    width = proposal.shape[1]
    target_tokens = logits[-(width + 1):].argmax(dim=-1)
    expected = 0
    for index in range(width):
        if int(proposal[0, index]) != int(target_tokens[index]):
            break
        expected += 1
    assert accepted == expected
    assert bonus == int(target_tokens[expected])


def test_dspine_greedy_decode_matches_target_and_is_repeat_stable():
    target = _tiny_target()
    draft = _tiny_draft(target.lm_head.weight)
    verifier = HFDSpineVerifier(target, [0], device="cpu")
    decoder = DSpineDecoder(draft, verifier, candidate_pool_size=2)
    baseline_verifier = HFCausalVerifier(target, device="cpu")
    prefix = torch.tensor([[1, 2, 3, 4, 5]])
    speculative = decoder.generate(prefix, max_new_tokens=6)
    baseline = baseline_verifier.greedy_generate(prefix, max_new_tokens=6)
    assert speculative["token_ids"].tolist() == baseline["token_ids"].tolist()
    assert speculative["verifier_calls"] >= 1
    assert speculative["acceptance_length"] >= 1.0
    assert speculative["proposed_draft_tokens"] >= speculative["accepted_draft_tokens"]
    repeat = decoder.generate(prefix, max_new_tokens=6)
    assert repeat["token_ids"].tolist() == speculative["token_ids"].tolist()
    assert decoder.consumer.top_k == 2


def test_dspine_decoder_validates_candidate_pool_and_layer_ids():
    target = _tiny_target()
    draft = _tiny_draft(target.lm_head.weight)
    verifier = HFDSpineVerifier(target, [0], device="cpu")
    with pytest.raises(ValueError, match="candidate_pool_size"):
        DSpineDecoder(draft, verifier, candidate_pool_size=0)
    with pytest.raises(ValueError, match="candidate_pool_size"):
        DSpineDecoder(draft, verifier, candidate_pool_size=33)
    other = HFDSpineVerifier(target, [0], device="cpu")
    other.target_layer_ids = (1,)
    with pytest.raises(ValueError, match="target_layer_ids"):
        DSpineDecoder(draft, other)


def test_dspine_acceptance_manifest_requires_native_dspine(tmp_path):
    draft = tmp_path / "draft"
    draft.mkdir()
    with pytest.raises(FileNotFoundError, match="export manifest"):
        _load_draft_manifest(draft)
    (draft / "export_manifest.json").write_text(
        '{"algorithm": "dflash", "storage_format": "aspec_native"}'
    )
    with pytest.raises(ValueError, match="DSpine"):
        _load_draft_manifest(draft)
    (draft / "export_manifest.json").write_text(
        '{"algorithm": "dspine", "storage_format": "sglang"}'
    )
    with pytest.raises(ValueError, match="native"):
        _load_draft_manifest(draft)


def test_evaluate_draft_dispatches_native_dspine(monkeypatch, tmp_path):
    from aspec.commands import evaluate_draft, evaluate_dspine_acceptance

    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "export_manifest.json").write_text(json.dumps({
        "algorithm": "dspine", "storage_format": "aspec_native",
    }))
    data = tmp_path / "data.jsonl"
    data.write_text("")
    output = tmp_path / "out" / "report.json"
    seen = {}
    monkeypatch.setattr(evaluate_dspine_acceptance, "run",
                        lambda args: seen.setdefault("args", args) and {})
    monkeypatch.setattr(sys, "argv", [
        "evaluate_draft", "--target", "tiny-target", "--draft", str(draft),
        "--data", str(data), "--output", str(output), "--samples", "2",
        "--max-new-tokens", "4", "--repeats", "2",
        "--dspine-candidate-pool-size", "8",
    ])
    evaluate_draft.main()
    assert seen["args"].candidate_pool_size == 8
    assert seen["args"].prompts == data
    assert seen["args"].samples == 2
    assert seen["args"].repeats == 2
