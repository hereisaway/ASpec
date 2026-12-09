# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpineConsumer mirrors the training-time adjacent injection and refine path."""

import pytest
import torch
import torch.nn.functional as F

from aspec.draft_artifact import DSpineConsumer
from aspec.models.dflash import _create_dflash_dense_mask
from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel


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
            "replacement_layers": 1,
            "replacement_probability": 0.0,
            "alignment_warmup_steps": 0,
        },
    }
    raw.update(overrides)
    return raw


def _setup(seed=0):
    torch.manual_seed(seed)
    raw = _raw_config()
    config = AutoDraftModelConfig.from_dict(raw)
    model = AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32)
    head = torch.randn(raw["vocab_size"], raw["hidden_size"])
    model.initialize_transfer_space(head)
    with torch.no_grad():
        injection = model.injection
        for write in injection.writes:
            write.weight.normal_(0, 0.05)
        injection.predecessor_gate.weight.normal_(0, 0.05)
    return raw, model, head


def _reference(raw, model, head, input_ids, target_features):
    """Independent call of the training-path DSpineDraftModel for one block."""
    bs = raw["block_size"]
    length = input_ids.shape[1]
    device = input_ids.device
    anchor = torch.tensor([[length - 1]], device=device)
    keep = torch.ones_like(anchor, dtype=torch.bool)

    labels = torch.full((1, 1, bs), raw["mask_token_id"], dtype=torch.long, device=device)
    labels[0, 0, 0] = input_ids[0, -1]
    noise_ids = torch.full((1, bs), raw["mask_token_id"], dtype=torch.long, device=device)
    noise_ids[0, 0] = input_ids[0, -1]
    noise = model.embed_tokens(noise_ids)
    context = model.extract_context_feature(target_features)
    offsets = torch.arange(bs, device=device).view(1, 1, -1)
    draft_pos = (anchor.unsqueeze(-1) + offsets).view(1, bs)
    context_pos = torch.arange(length, device=device).unsqueeze(0)
    mask = _create_dflash_dense_mask(anchor, keep, length, bs, is_causal=True)
    output = model(
        context_feature=context, draft_position_ids=draft_pos,
        context_position_ids=context_pos, draft_attention_mask=mask,
        noise_embedding=noise, block_token_ids=labels,
    )
    hidden = output.hidden_states
    pre = output.pre_injection[..., 1:, :]
    logits = F.linear(hidden[..., 1:, :], head)
    candidates = torch.topk(logits, raw["dspine_config"]["top_k"], dim=-1).indices
    embeds = F.embedding(candidates, head)

    # Independent sequential refinement: predecessor for row k is the token
    # selected at row k-1, starting from the anchor token at the prompt tail.
    predecessor = input_ids[0, -1].reshape(1, 1)
    picked = []
    for position in range(bs - 1):
        refined = model.refine(pre[:, :, position : position + 1, :], predecessor)
        scores = torch.einsum(
            "...h,...kh->...k", refined, embeds[:, :, position : position + 1]
        ).float()
        current = candidates[:, :, position : position + 1].gather(
            -1, scores.argmax(-1, keepdim=True)
        )
        picked.append(current.reshape(1, -1))
        predecessor = current.reshape(1, 1)
    return torch.cat(picked, dim=1)


def test_consumer_matches_training_refine_path():
    raw, model, head = _setup(seed=3)
    consumer = DSpineConsumer(model, block_size=raw["block_size"])
    ids = torch.randint(0, 31, (1, 9))
    feats = torch.randn(1, 9, raw["target_hidden_size"])

    got = consumer.propose(ids, feats, lm_head_weight=head)["token_ids"]
    expected = _reference(raw, model, head, ids, feats)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    assert got.shape == (1, raw["block_size"] - 1)
    assert int(got.max()) < raw["vocab_size"]


def test_consumer_position_guard_allows_last_valid_proposal():
    raw, model, head = _setup(seed=11)
    consumer = DSpineConsumer(model, block_size=raw["block_size"])
    width = raw["target_hidden_size"]
    max_pos = raw["max_position_embeddings"]

    ok_ids = torch.randint(0, 31, (1, max_pos - raw["block_size"] + 1))
    consumer.propose(ok_ids, torch.randn(1, ok_ids.shape[1], width), lm_head_weight=head)

    bad_ids = torch.randint(0, 31, (1, max_pos - raw["block_size"] + 2))
    with pytest.raises(ValueError, match="position range"):
        consumer.propose(bad_ids, torch.randn(1, bad_ids.shape[1], width), lm_head_weight=head)


def test_refinement_uses_previously_selected_token_as_predecessor(monkeypatch):
    raw, model, head = _setup(seed=13)
    consumer = DSpineConsumer(model, block_size=raw["block_size"])
    ids = torch.randint(0, 31, (1, 6))
    feats = torch.randn(1, 6, raw["target_hidden_size"])

    seen = []
    original_refine = model.refine

    def spy_refine(hidden, predecessor_ids):
        seen.append(predecessor_ids.detach().clone())
        return original_refine(hidden, predecessor_ids)

    monkeypatch.setattr(model, "refine", spy_refine)
    tokens = consumer.propose(ids, feats, lm_head_weight=head)["token_ids"]

    assert len(seen) == raw["block_size"] - 1
    assert int(seen[0].item()) == int(ids[0, -1].item())
    for index in range(1, len(seen)):
        assert int(seen[index].item()) == int(tokens[0, index - 1].item())


def test_consumer_is_causal_to_future_target_features():
    raw, model, head = _setup(seed=5)
    consumer = DSpineConsumer(model, block_size=raw["block_size"])
    ids = torch.randint(0, 31, (1, 9))
    feats = torch.randn(1, 9, raw["target_hidden_size"])
    baseline = consumer.propose(ids, feats, lm_head_weight=head)["token_ids"]

    altered = feats.clone()
    altered[0, -1] += 10.0
    current = consumer.propose(ids, altered, lm_head_weight=head)["token_ids"]
    torch.testing.assert_close(current, baseline, atol=0, rtol=0)


def test_consumer_rejects_wrong_asset_and_inputs():
    raw, model, head = _setup(seed=7)
    with pytest.raises(ValueError, match="block size"):
        DSpineConsumer(model, block_size=raw["block_size"] + 1)

    consumer = DSpineConsumer(model, block_size=raw["block_size"])
    ids = torch.randint(0, 31, (1, 6))
    feats = torch.randn(1, 6, raw["target_hidden_size"])
    with pytest.raises(ValueError, match="Target features"):
        consumer.propose(ids, feats[:, :-1], lm_head_weight=head)
    with pytest.raises(ValueError, match="output head"):
        consumer.propose(ids, feats, lm_head_weight=head[:-1])

    corrupt = _setup(seed=7)[1]
    corrupt.transfer_ready.fill_(False)
    with pytest.raises(ValueError, match="transfer space"):
        DSpineConsumer(corrupt, block_size=raw["block_size"])


def test_consumer_rejects_non_dspine_asset():
    raw = {
        "architectures": ["DominoDraftModel"], "model_type": "domino",
        "projector_type": "domino", "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 8, "vocab_size": 32, "num_target_layers": 2,
        "target_hidden_size": 16, "target_num_hidden_layers": 6,
        "target_layer_ids": [1, 4], "mask_token_id": 31, "max_position_embeddings": 128,
        "block_size": 5, "emb_dim": 6, "gru_hidden_dim": 8,
        "shift_label": True, "pure_draft_prefix_len": 1,
    }
    model = AutoEagle3DraftModel.from_config(AutoDraftModelConfig.from_dict(raw))
    with pytest.raises(ValueError, match="DSpine asset"):
        DSpineConsumer(model, block_size=5)
