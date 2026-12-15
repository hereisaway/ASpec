# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native DSpine speculative decode with a Hugging Face Target verifier.

This is a bounded reference evaluator, not a serving runtime. It re-runs the
Target prefix on every step and owns proposal/verification explicitly so the
acceptance accounting is auditable.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor


def _stop_token_ids(eos_token_id) -> frozenset[int]:
    if eos_token_id is None:
        return frozenset()
    if isinstance(eos_token_id, int):
        return frozenset({int(eos_token_id)})
    try:
        return frozenset(int(value) for value in eos_token_id)
    except TypeError as exc:
        raise ValueError(
            "eos_token_id must be an integer or a sequence of integers"
        ) from exc


def _hidden_from_output(output) -> Tensor:
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def _transformer_layers(model: torch.nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(
        "Could not locate transformer layers in the Target model architecture"
    )


def _output_head(model: torch.nn.Module):
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if callable(getter) else None
    if head is None:
        head = getattr(model, "lm_head", None)
    if head is None or not hasattr(head, "weight"):
        raise ValueError("Target model must expose an output head with weights")
    return head


class HFDSpineVerifier:
    """HF Target forward that captures ordered target-layer features and logits."""

    def __init__(self, model: torch.nn.Module, target_layer_ids: Sequence[int], *,
                 device: Any = "cpu"):
        self.model = model.eval()
        self.device = torch.device(device)
        self.base = getattr(model, "model", None)
        if self.base is None or not hasattr(self.base, "forward"):
            raise ValueError("HFDSpineVerifier requires a causal LM exposing model.model")
        layers = _transformer_layers(model)
        ids = [int(layer) for layer in target_layer_ids]
        if not ids or any(layer < 0 or layer >= len(layers) for layer in ids):
            raise ValueError(
                "Target layer ids must be in [0, num_hidden_layers) and nonempty"
            )
        if len(set(ids)) != len(ids):
            raise ValueError("Target layer ids must be unique")
        self.target_layer_ids = tuple(ids)
        self._layers = [layers[layer] for layer in ids]
        self._head = _output_head(model)
        self.lm_head_weight = self._head.weight.detach()
        max_positions = getattr(getattr(model, "config", None),
                                "max_position_embeddings", None)
        self.max_positions = (
            int(max_positions)
            if isinstance(max_positions, int) and max_positions > 0 else None
        )

    @torch.no_grad()
    def _features_and_hidden(self, input_ids: Tensor) -> tuple[Tensor, Tensor]:
        ids = input_ids.reshape(1, -1).long().to(self.device)
        captured: dict[int, Tensor] = {}
        handles = []

        def make_hook(layer_id):
            def hook(_module, _inputs, output):
                captured[layer_id] = _hidden_from_output(output)
            return hook

        for layer_id, layer in zip(self.target_layer_ids, self._layers, strict=True):
            handles.append(layer.register_forward_hook(make_hook(layer_id)))
        try:
            kwargs = {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "use_cache": False,
            }
            try:
                outputs = self.base(**kwargs, output_hidden_states=False)
            except TypeError:
                outputs = self.base(**kwargs)
            hidden = _hidden_from_output(outputs)
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) != len(self.target_layer_ids):
            raise RuntimeError("Failed to capture every requested Target layer")
        features = torch.cat(
            [captured[layer_id].to(ids.device) for layer_id in self.target_layer_ids],
            dim=-1,
        )
        return features, hidden.to(ids.device)

    @torch.no_grad()
    def target_features(self, input_ids: Tensor) -> Tensor:
        return self._features_and_hidden(input_ids)[0]

    @torch.no_grad()
    def verify_proposal(self, prefix_ids: Tensor, proposal_ids: Tensor) -> tuple[int, int]:
        """Return (accepted draft tokens, bonus/corrected Target token)."""
        prefix = prefix_ids.reshape(1, -1).long().to(self.device)
        proposal = proposal_ids.reshape(1, -1).long().to(self.device)
        width = proposal.shape[1]
        if width < 1:
            raise ValueError("Proposal must contain at least one token")
        sequence = torch.cat([prefix, proposal], dim=1)
        _, hidden = self._features_and_hidden(sequence)
        logits = self._head(hidden[:, -(width + 1):, :]).float()
        target_tokens = logits.argmax(dim=-1)[0]
        accepted = 0
        for index in range(width):
            if int(proposal[0, index]) != int(target_tokens[index]):
                break
            accepted += 1
        return accepted, int(target_tokens[accepted])


class DSpineDecoder:
    """Greedy DSpine block drafting with Target verification and acceptance counts."""

    def __init__(self, draft_model: torch.nn.Module, verifier: HFDSpineVerifier, *,
                 candidate_pool_size: int | None = None):
        from aspec.draft_artifact import DSpineConsumer

        self.config = draft_model.config
        block_size = getattr(self.config, "block_size", None)
        if type(block_size) is not int or block_size < 2:
            raise ValueError("DSpine decoder requires an integer block_size >= 2")
        self.block_size = block_size
        self.consumer = DSpineConsumer(draft_model, block_size=block_size)
        if candidate_pool_size is not None:
            if (
                type(candidate_pool_size) is not int
                or not 1 <= candidate_pool_size <= int(self.config.vocab_size)
            ):
                raise ValueError(
                    "candidate_pool_size must be an integer in [1, vocab_size]"
                )
            self.consumer.top_k = candidate_pool_size
        configured = tuple(getattr(self.config, "target_layer_ids", ()) or ())
        if configured != tuple(verifier.target_layer_ids):
            raise ValueError(
                "DSpine draft and Target verifier disagree on target_layer_ids"
            )
        self.verifier = verifier
        self.device = verifier.device
        self.lm_head_weight = verifier.lm_head_weight

    @torch.no_grad()
    def generate(self, prefix_ids: Tensor, *, max_new_tokens: int,
                 eos_token_id=None) -> dict[str, Any]:
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        prefix = prefix_ids.reshape(1, -1).long().to(self.device)
        if prefix.shape[1] < 1:
            raise ValueError("prefix must be nonempty")
        budget = max_new_tokens
        if self.verifier.max_positions is not None:
            budget = min(budget, self.verifier.max_positions - prefix.shape[1])
        if budget <= 0:
            return {
                "token_ids": prefix[0],
                "generated_tokens": 0,
                "verifier_calls": 0,
                "acceptance_length": None,
                "proposed_draft_tokens": 0,
                "accepted_draft_tokens": 0,
            }
        generated = prefix
        generated_tokens = 0
        verifier_calls = 0
        proposed_total = 0
        accepted_total = 0
        stop_ids = _stop_token_ids(eos_token_id)
        while generated_tokens < budget:
            if (
                self.verifier.max_positions is not None
                and generated.shape[1] + self.block_size - 1 > self.verifier.max_positions
            ):
                break
            features = self.verifier.target_features(generated)
            proposal = self.consumer.propose(
                generated, features, lm_head_weight=self.lm_head_weight
            )["token_ids"]
            accepted, bonus = self.verifier.verify_proposal(generated, proposal)
            bonus_tensor = torch.tensor(
                [[bonus]], dtype=torch.long, device=self.device
            )
            new_tokens = torch.cat([proposal[:, :accepted], bonus_tensor], dim=1)
            remaining = budget - generated_tokens
            new_tokens = new_tokens[:, :remaining]
            stops = [index for index, token in enumerate(new_tokens[0].tolist())
                     if token in stop_ids]
            accepted_new = min(accepted, new_tokens.shape[1])
            if stops:
                stop = stops[0]
                accepted_new = min(accepted, stop + 1)
                generated = torch.cat(
                    [generated, new_tokens[:, : stop + 1]], dim=1
                )
                generated_tokens = generated.shape[1] - prefix.shape[1]
            else:
                generated = torch.cat([generated, new_tokens], dim=1)
                generated_tokens += new_tokens.shape[1]
            proposed_total += proposal.shape[1]
            accepted_total += accepted_new
            verifier_calls += 1
            if stops:
                break
        return {
            "token_ids": generated[0],
            "generated_tokens": generated_tokens,
            "verifier_calls": verifier_calls,
            "acceptance_length": (
                generated_tokens / verifier_calls if verifier_calls else None
            ),
            "proposed_draft_tokens": proposed_total,
            "accepted_draft_tokens": accepted_total,
        }
