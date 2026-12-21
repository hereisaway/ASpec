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

# Adapted from vLLM Speculators 7ec7aba9450b533334e8f7992baf4e93be3c1a57,
# src/speculators/models/mtp/core.py (Apache-2.0).
"""Native teacher-forced multi-step CE. No EAGLE TTT suffix cache."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from aspec.models.medusa import should_save_fused_logits
from aspec.models.ops.medusa_ce import medusa_head_ce, use_fused_medusa_ce


def mtp_step_weights(steps, beta):
    # Scale by the largest power to avoid overflow for finite beta > 1.
    raw = [beta ** (k if beta <= 1 else k - steps + 1) for k in range(steps)]
    return [value / sum(raw) for value in raw]


class MTPModel(nn.Module):
    def __init__(self, draft_model, length=3, gradient_checkpointing=False):
        super().__init__()
        self.draft_model = draft_model
        if draft_model.config.num_hidden_layers not in (1, length):
            raise ValueError("Independent MTP predictors require one layer per rollout step")
        self.length = length
        self.gradient_checkpointing = gradient_checkpointing
        self.vocab_pruning = False

    def _predict(self, state, ids, positions, depth, layout=None):
        if self.gradient_checkpointing and self.training:
            return checkpoint(self.draft_model.predict, state, ids, positions, layout,
                              depth=depth, use_reentrant=False)
        return self.draft_model.predict(state, ids, positions, layout, depth=depth)

    def _save_fused_logits(self, tokens, vocab):
        return should_save_fused_logits(
            tokens, vocab, 1, self.training and torch.is_grad_enabled()
        )

    def _reference_mtp_token_loss_chunk(self, features, targets):
        logits = self.draft_model.lm_head(features)
        return (F.cross_entropy(logits.float(), targets, reduction="none"),
                (logits.argmax(-1) == targets).float())

    def _reference_mtp_loss_chunk(self, features, targets):
        nll, hits = self._reference_mtp_token_loss_chunk(features, targets)
        return nll.sum(), hits.sum()

    def _mtp_loss_chunk(self, features, targets):
        """Per-row MTP CE and hits, fusing the LM head when eligible."""
        draft = self.draft_model
        if not getattr(draft, "is_lm_head_factorized", False):
            weight = draft.lm_head.weight
            if use_fused_medusa_ce(features, weight, num_rows=features.shape[0]):
                nll, hits = medusa_head_ce(features, weight, targets)
                return nll.sum(), hits.sum()
        return self._reference_mtp_loss_chunk(features, targets)

    def _fused_mtp_selected_token_loss(self, features, targets):
        weight = self.draft_model.lm_head.weight
        return medusa_head_ce(
            features,
            weight,
            targets,
            save_logits=self._save_fused_logits(
                features.shape[0], weight.shape[0]
            ),
        )

    def _fused_mtp_selected_loss(self, features, targets):
        nll, hits = self._fused_mtp_selected_token_loss(features, targets)
        return nll.sum(), hits.sum()

    def _mtp_selected_token_loss(self, features, targets):
        """Per-token NLL and hits for all selected rows in one fused call."""
        draft = self.draft_model
        if not getattr(draft, "is_lm_head_factorized", False):
            weight = draft.lm_head.weight
            if use_fused_medusa_ce(features, weight, num_rows=features.shape[0]):
                return self._fused_mtp_selected_token_loss(features, targets)
        nll_chunks = []
        hit_chunks = []
        for start in range(0, features.shape[0], 128):
            stop = start + 128
            chunk_features = features[start:stop]
            chunk_targets = targets[start:stop]
            if self.training and torch.is_grad_enabled():
                chunk_nll, chunk_hits = checkpoint(
                    self._reference_mtp_token_loss_chunk, chunk_features,
                    chunk_targets, use_reentrant=False)
            else:
                chunk_nll, chunk_hits = self._reference_mtp_token_loss_chunk(
                    chunk_features, chunk_targets)
            nll_chunks.append(chunk_nll)
            hit_chunks.append(chunk_hits)
        if not nll_chunks:
            return (features.new_zeros((0,), dtype=torch.float32),
                    features.new_zeros((0,), dtype=torch.float32))
        return torch.cat(nll_chunks), torch.cat(hit_chunks)

    def _mtp_selected_loss(self, features, targets):
        """Loss and hits for all selected rows in one call."""
        nll, hits = self._mtp_selected_token_loss(features, targets)
        return nll.sum(), hits.sum()

    def forward(self, input_ids, hidden_states, loss_mask, attention_mask, thd_layout=None):
        if thd_layout is not None:
            return self._forward_thd(hidden_states, thd_layout)
        lengths = attention_mask.sum(-1).long().tolist()
        zero = (sum(p.reshape(-1)[0] for p in self.parameters() if p.requires_grad) * 0.0).float()
        sums = [zero for _ in range(self.length)]
        counts = [zero.detach() for _ in range(self.length)]
        correct = [zero.detach() for _ in range(self.length)]
        features_by_depth = [[] for _ in range(self.length)]
        targets_by_depth = [[] for _ in range(self.length)]
        depth_counts = [0] * self.length
        for row, length in enumerate(lengths):
            steps = min(self.length, max(0, length - 2))
            valid_length = length - steps - 1
            if not steps:
                continue
            state = hidden_states[row:row + 1, :valid_length].detach()
            positions = torch.arange(valid_length, device=state.device)[None]
            for depth in range(steps):
                ids = input_ids[row:row + 1, depth + 1:depth + 1 + valid_length]
                state = self._predict(state, ids, positions, depth)
                # Keep every valid attention position, but supervise only real
                # response labels at t+depth+2. Never shift masks like EAGLE TTT.
                labels = input_ids[row, depth + 2:depth + 2 + valid_length]
                keep = loss_mask[row, depth + 2:depth + 2 + valid_length].bool()
                selected = keep.nonzero().flatten()
                if selected.numel():
                    features_by_depth[depth].append(
                        state[0].index_select(0, selected))
                    targets_by_depth[depth].append(
                        labels.index_select(0, selected))
                counts[depth] = counts[depth] + selected.numel()
                depth_counts[depth] += selected.numel()
        feature_groups = [
            torch.cat(chunks, dim=0) for chunks in features_by_depth if chunks
        ]
        if feature_groups:
            all_features = torch.cat(feature_groups, dim=0)
            all_targets = torch.cat([
                torch.cat(targets_by_depth[depth], dim=0)
                for depth in range(self.length) if targets_by_depth[depth]
            ], dim=0)
            nll, hits = self._mtp_selected_token_loss(all_features, all_targets)
            offset = 0
            for depth in range(self.length):
                count = depth_counts[depth]
                if count:
                    sums[depth] = sums[depth] + nll[offset:offset + count].sum()
                    correct[depth] = (
                        correct[depth]
                        + hits[offset:offset + count].detach().sum()
                    )
                    offset += count
        losses = [value / count.clamp_min(1) for value, count in zip(sums, counts, strict=True)]
        return (losses, [value.detach() for value in losses],
                [value / count.clamp_min(1) for value, count in zip(correct, counts, strict=True)],
                counts, [zero.detach() for _ in range(self.length)])

    def _forward_thd(self, hidden_states, layout):
        """Owner-local recurrent states; only attention Q/K/V cross CP ranks."""
        steps = torch.tensor([min(self.length, max(0, n - 2)) for n in layout.lengths],
                             device=hidden_states.device)
        prefixes = torch.tensor(layout.lengths, device=hidden_states.device) - steps - 1
        # All depths use the same valid prefix, as in the official MTP objective.
        # Integer masks and sparse metadata are built once per batch, not per depth.
        for docs, rope in ((layout.docs, layout.rope), (layout.global_docs, layout.global_rope)):
            valid = (docs >= 0) & (rope < prefixes[docs.clamp_min(0)]) & (steps[docs.clamp_min(0)] > 0)
            docs.masked_fill_(~valid, -1)
        state = hidden_states.detach()
        zeros = []
        depth_counts = []
        features_by_depth = [None] * self.length
        targets_by_depth = [None] * self.length
        for depth in range(self.length):
            requested, same_doc = layout.shifted(depth + 1)
            ids = layout.lookup(layout.full_ids, requested).unsqueeze(0)
            positions = layout.rope.clamp_min(0).unsqueeze(0)
            state = self._predict(state, ids, positions, depth, layout)
            label_positions = layout.positions + depth + 2
            labels = layout.lookup(layout.full_ids, label_positions)
            keep = ((layout.docs >= 0) & (depth < steps[layout.docs.clamp_min(0)]) & same_doc
                    & layout.lookup(layout.full_loss, label_positions).bool())
            selected = keep.nonzero().flatten()
            zeros.append(state.sum() * 0.0)
            count = selected.numel()
            depth_counts.append(count)
            if count:
                targets_by_depth[depth] = labels.index_select(0, selected)
                features_by_depth[depth] = state[0].index_select(0, selected)
        feature_parts = [f for f in features_by_depth if f is not None]
        if feature_parts:
            nll, hits = self._mtp_selected_token_loss(
                torch.cat(feature_parts, dim=0),
                torch.cat([t for t in targets_by_depth if t is not None], dim=0),
            )
        numerators = []
        corrects = []
        offset = 0
        for depth in range(self.length):
            numerator = zeros[depth]
            correct = numerator.detach()
            count = depth_counts[depth]
            if count:
                numerator = numerator + nll[offset:offset + count].sum()
                correct = correct + hits[offset:offset + count].detach().sum()
                offset += count
            numerators.append(numerator)
            corrects.append(correct)
        stats = torch.stack([
            torch.stack((
                numerators[depth].detach().float(),
                corrects[depth].float(),
                numerators[depth].new_tensor(depth_counts[depth]).float(),
            ))
            for depth in range(self.length)
        ])
        if layout.cp_size > 1:
            dist.all_reduce(stats, group=layout.group)
        denominator = stats[:, 2].clamp_min(1)
        results = ([], [], [], [], [])
        for depth in range(self.length):
            results[0].append(
                numerators[depth] / denominator[depth] * layout.cp_size
            )
            results[1].append(stats[depth, 0] / denominator[depth])
            results[2].append(stats[depth, 1] / denominator[depth])
            results[3].append(stats[depth, 2])
            results[4].append(torch.zeros_like(denominator[depth]))
        return results
