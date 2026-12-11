# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the merged SpecForge Domino training path
# (sgl-project/SpecForge PR #571, specforge/core/domino.py, MIT; see
# licenses/SpecForge-MIT.txt). The objective, predecessor alignment and
# label-shift handling follow that implementation and the public Domino method
# (arXiv:2605.29707). Anchor sampling, block masks, reductions and the DFlash
# training workflow stay in the retained ASpec DFlash path.
"""Domino correction-head training objective on the DFlash block backbone."""

import math

import torch

from aspec.models.dflash import DFlashModel
from aspec.models.ops.fused_ce import (
    ce_from_logits,
    parts_ce_from_logits,
    use_fused_ce,
    use_parts_ce,
)


class DominoModel(DFlashModel):
    """Block-parallel DFlash objective mixed with a causal correction head."""

    # The retained block backbone must still isolate blocks and hide future
    # Target features when the CUDA FlexAttention path is unavailable.
    _materialize_cpu_block_mask = True

    def __init__(self, *args, lambda_base=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        config = getattr(self.draft_model, "config", None)
        if getattr(config, "projector_type", None) != "domino":
            raise ValueError("Domino training requires a Domino draft config")
        if not hasattr(self.draft_model, "correct_logits"):
            raise ValueError("Domino training requires a DominoDraftModel")
        if config.block_size != self.block_size:
            raise ValueError("Domino training block_size must match its Draft config")
        if self.mtp_conditioning is not None:
            raise ValueError("Domino does not use the native-MTP conditioning contract")
        if self.draft_context_parallel_size != 1:
            raise NotImplementedError("Domino currently requires draft_context_parallel_size=1")
        if self.loss_objective != "decay":
            raise ValueError("Domino supports the decay/uniform weighting objective only")
        if self.ce_loss_alpha != 1 or self.l1_loss_alpha != 0:
            raise ValueError(
                "Domino replaces the CE/L1 mix with its own objective; set "
                "ce_loss_alpha=1 and l1_loss_alpha=0"
            )
        # Shifted labels start at anchor + 1 and supervise position 0; the
        # unshifted layout keeps DFlash's same-position labels and skips the
        # anchor slot. Both match the two documented Domino layouts.
        self.label_start = 1 if self.draft_model.shift_label else 0
        self.prediction_start = 1 - self.label_start
        # Held-out evaluation can collect backbone-only per-position metrics
        # from the same forward and anchors as the corrected branch.
        self.collect_extra_position_metrics = False
        self._last_backbone_report = None
        self.set_lambda_base(lambda_base)

    def _prepare_draft_prefix(
        self,
        input_ids,
        last_hidden_states,
        attention_mask,
        draft_prefix,
        *packed_metadata,
    ):
        ctx_doc_ids, _, packed_context_positions, packed_document_lengths = packed_metadata
        if any(
            value is not None
            for value in (ctx_doc_ids, packed_context_positions, packed_document_lengths)
        ):
            raise NotImplementedError(
                "Domino supports padded, non-packed inputs only; packed documents "
                "or sharded context are rejected before backbone execution"
            )
        return super()._prepare_draft_prefix(
            input_ids,
            last_hidden_states,
            attention_mask,
            draft_prefix,
            *packed_metadata,
        )

    def set_lambda_base(self, lambda_base) -> None:
        """Set the backbone-only loss weight for the current step."""
        if (
            isinstance(lambda_base, bool)
            or not isinstance(lambda_base, (int, float))
            or not math.isfinite(float(lambda_base))
        ):
            raise ValueError("Domino lambda_base must be a finite number in [0, 1]")
        lambda_base = float(lambda_base)
        if not 0.0 <= lambda_base <= 1.0:
            raise ValueError("Domino lambda_base must be a finite number in [0, 1]")
        self.lambda_base = lambda_base
        self._last_ce_hits = None
        self._last_corrected_hits = None
        self._last_backbone_hits = None

    def _ce_per_token(self, flat_logits, flat_targets):
        if use_fused_ce(flat_logits, flat_targets):
            ce, hits = ce_from_logits(flat_logits, flat_targets)
            self._last_ce_hits = hits
            return ce
        self._last_ce_hits = None
        return super()._ce_per_token(flat_logits, flat_targets)

    def _accuracy_correct(self, flat_logits, flat_targets):
        hits = self._last_corrected_hits
        if hits is not None and hits.numel() == flat_targets.numel():
            return hits.bool()
        return super()._accuracy_correct(flat_logits, flat_targets)

    def _training_loss(
        self,
        *,
        logits,
        draft_hidden,
        target_ids,
        last_hidden_states,
        lm_head_weight,
        safe_label_indices,
        packed_context_positions,
        sequence_length,
        input_ids,
        anchor_positions,
        objective_weight_mask=None,
    ):
        base_logits = logits
        # The retained CE path supplies the reduction-ready per-token values for
        # both the corrected and backbone-only predictions.
        self._last_ce_hits = None
        vocab_size = base_logits.size(-1)
        flat_base = base_logits.reshape(-1, vocab_size)
        flat_targets = target_ids.reshape(-1)
        block_size = self.block_size
        suffix_start = self.draft_model.suffix_start
        report_logits = None
        delta = None
        if (
            not self.uses_target_distribution
            and self.ce_loss_alpha == 1
            and use_fused_ce(flat_base, flat_targets)
        ):
            delta = self.draft_model.correction_delta(
                draft_hidden, input_ids, anchor_positions
            ).to(base_logits.dtype)
            flat_delta = delta.reshape(-1, vocab_size)
            if use_parts_ce(
                flat_base,
                flat_delta,
                flat_targets,
                suffix_start=suffix_start,
                block_size=block_size,
            ):
                # The kernel forms base + delta in registers, so the corrected
                # logits tensor is never materialized. Accuracy uses the fused
                # hits, which lets the reporting logits stay on the backbone.
                base_per_token, base_hits, corrected_per_token, corrected_hits = (
                    parts_ce_from_logits(
                        flat_base,
                        flat_delta,
                        flat_targets,
                        suffix_start=suffix_start,
                        block_size=block_size,
                    )
                )
                report_logits = base_logits
        if report_logits is None:
            if delta is not None:
                corrected_logits = self.draft_model.apply_correction(
                    base_logits, delta
                )
                # The fallback CE calls below no longer read the raw delta; drop
                # its storage before they materialize per-branch intermediates.
                del delta, flat_delta
            else:
                corrected_logits = self.draft_model.correct_logits(
                    draft_hidden, base_logits, input_ids, anchor_positions
                )
            _, corrected_per_token, _ = super()._training_loss(
                logits=corrected_logits,
                draft_hidden=draft_hidden,
                target_ids=target_ids,
                last_hidden_states=last_hidden_states,
                lm_head_weight=lm_head_weight,
                safe_label_indices=safe_label_indices,
                packed_context_positions=packed_context_positions,
                sequence_length=sequence_length,
                input_ids=input_ids,
                anchor_positions=anchor_positions,
            )
            corrected_hits = self._last_ce_hits
            self._last_ce_hits = None
            _, base_per_token, _ = super()._training_loss(
                logits=base_logits,
                draft_hidden=draft_hidden,
                target_ids=target_ids,
                last_hidden_states=last_hidden_states,
                lm_head_weight=lm_head_weight,
                safe_label_indices=safe_label_indices,
                packed_context_positions=packed_context_positions,
                sequence_length=sequence_length,
                input_ids=input_ids,
                anchor_positions=anchor_positions,
            )
            base_hits = self._last_ce_hits
            self._last_ce_hits = None
            report_logits = corrected_logits
        self._last_corrected_hits = corrected_hits
        self._last_backbone_hits = base_hits
        lambda_base = self.lambda_base
        loss_per_token = (
            (1.0 - lambda_base) * corrected_per_token + lambda_base * base_per_token
        )
        # Keep detached per-token values for the trainer's loss-component curves.
        self._last_loss_tokens = {
            "mixed_ce": loss_per_token.detach(),
            "backbone_ce": base_per_token.detach(),
            "corrected_ce": corrected_per_token.detach(),
        }
        if self.collect_extra_position_metrics:
            # Keep the same-forward backbone values for evaluation; the mixed
            # loss and corrected reporting branch are unchanged. Fused hits let
            # us drop the full backbone logits instead of recomputing argmax.
            self._last_backbone_report = (
                base_per_token.detach(),
                base_hits,
                None if base_hits is not None else base_logits.detach(),
            )
        else:
            # Never retain the last evaluation logits across training.
            self._last_backbone_report = None
            self._last_backbone_hits = None
        # Report the corrected objective's per-position value. Accuracy uses the
        # branch hits, so the parts path can report the backbone logits without
        # materializing the corrected tensor.
        return loss_per_token, corrected_per_token, report_logits

    def _extra_position_metrics(
        self,
        *,
        bsz,
        n_blocks,
        target_ids,
        binary_weights,
        count_per_position,
    ):
        if not self.collect_extra_position_metrics or self._last_backbone_report is None:
            return {}
        base_per_token, base_hits, base_logits = self._last_backbone_report
        try:
            block_size = self.block_size
            base_loss_pp = base_per_token.reshape(bsz, n_blocks, block_size)
            if base_hits is not None:
                correct = base_hits.view(bsz, n_blocks, block_size).bool() & (
                    binary_weights > 0.5
                )
            else:
                vocab_size = base_logits.size(-1)
                base_pred = base_logits.reshape(-1, vocab_size).argmax(-1)
                correct = (
                    base_pred.view(bsz, n_blocks, block_size) == target_ids
                ) & (binary_weights > 0.5)
            safe_count = count_per_position.clamp(min=1.0)
            loss_pp = (base_loss_pp * binary_weights).sum(dim=(0, 1)) / safe_count
            acc_pp = correct.float().sum(dim=(0, 1)) / safe_count
            return {
                "backbone_loss_pp": loss_pp.detach(),
                "backbone_acc_pp": acc_pp.detach(),
                "backbone_count_pp": count_per_position.detach(),
            }
        finally:
            # The full logits share storage with the forward graph; keep only
            # the reduced position tensors and release the report immediately.
            self._last_backbone_report = None

    def _extra_training_loss(
        self,
        draft_hidden: torch.Tensor,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        objective_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        tokens = getattr(self, "_last_loss_tokens", None)
        if tokens is None:
            return logits.new_zeros(()), {}
        flat_weights = objective_weights.reshape(-1)
        denominator = flat_weights.sum()
        components = {}
        for name, values in tokens.items():
            numerator = (
                values.reshape(-1).to(flat_weights.dtype) * flat_weights
            ).sum()
            components[name] = (numerator, denominator)
        return logits.new_zeros(()), components
