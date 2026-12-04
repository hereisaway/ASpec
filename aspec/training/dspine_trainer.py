# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine trainer — DFlash backbone with adjacent injection and refinement.

The objective follows SpecForge DSpine: the backbone/refinement terms are
finalized per microbatch, while one detached backbone-CE coefficient
(``alignment_ce``) is shared across every microbatch in an optimizer window.
The trainer therefore replays the accumulation window once without gradients
to pool that coefficient, restores the RNG state, then runs the real
forward/backward pass over the same microbatches.
"""

import torch

from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel
from aspec.models.dspine import DSpineModel
from aspec.models.ops.anchors import anchor_sampling_seed
from aspec.training.dflash_trainer import DFlashTrainer


class DSpineTrainer(DFlashTrainer):
    """DSpine-specific trainer; reuses the DFlash optimizer/checkpoint path."""

    _draft_config_class = DSpineConfig
    _anchor_slot_offset = 1

    def __init__(self, args):
        super().__init__(args)
        self._dspine_step = 0
        self._dspine_total_steps = int(
            getattr(args, "lr_total_steps", None)
            or getattr(args, "num_train_steps", None)
            or 0
        )
        self._window_alignment_ce = None
        if self.ce_loss_alpha != 1.0 or self.l1_loss_alpha != 0.0:
            raise ValueError(
                "DSpine replaces the CE/L1 mix with its own objective; set "
                "dflash_ce_loss_alpha=1.0 and dflash_l1_loss_alpha=0.0"
            )
        if self.loss_objective != "decay":
            raise ValueError("DSpine supports the decay weighting objective only")

    def _build_draft_model(self, config):
        if config.block_size != self.block_size:
            raise ValueError(
                "training.dflash_block_size must match dspine_config.block_size "
                f"({self.block_size} != {config.block_size})"
            )
        if config.num_target_layers != self.num_target_layers:
            raise ValueError(
                "training.dflash_num_target_layers must match the number of "
                f"dspine_config.target_layer_ids ({self.num_target_layers} != "
                f"{config.num_target_layers})"
            )
        return DSpineDraftModel(config)

    def _build_training_wrapper(self, draft_model):
        wrapper = DSpineModel(
            draft_model=draft_model,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
            loss_objective=self.loss_objective,
            dpace_alpha=self.dpace_alpha,
            loss_decay_gamma=self.loss_decay_gamma,
            ce_loss_alpha=self.ce_loss_alpha,
            l1_loss_alpha=self.l1_loss_alpha,
            deterministic_anchor_sampling=getattr(
                self.args, "deterministic_anchor_sampling", False
            ),
            anchor_seed=getattr(self.args, "seed", 0),
            anchor_sampling_scope=getattr(self.args, "anchor_sampling_scope", "row"),
            attention_backend=getattr(self.args, "attention_backend", "flex_attention"),
            draft_context_parallel_size=getattr(
                self.args, "draft_context_parallel_size", 1
            ),
        )
        self._anchor_slot_offset = wrapper.prediction_start
        return wrapper

    def _model_forward_kwargs(self) -> dict:
        return {
            "global_step": self._dspine_step,
            "total_steps": self._dspine_total_steps,
            "alignment_ce": self._window_alignment_ce,
        }

    def _alignment_weight(self) -> float:
        config = getattr(getattr(self, "draft_model", None), "config", None)
        options = getattr(config, "dspine_config", None) or {}
        return float(options.get("alignment_weight", 0.0))

    def _prepass_anchor_seed(self, step, batch_idx):
        if not getattr(self.args, "deterministic_anchor_sampling", False):
            return None
        return anchor_sampling_seed(
            getattr(self.args, "seed", 0), step, batch_idx, self.dp_rank
        )

    def _prepare_train_window(self, batches, step: int, num_batches: int):
        batches = list(batches)
        if len(batches) != num_batches:
            raise RuntimeError(
                f"training step {step} prepared {len(batches)} microbatches; "
                f"expected {num_batches}"
            )
        self._dspine_step = int(step)
        self._window_alignment_ce = None
        if self._alignment_weight() <= 0:
            return batches

        cpu_rng = torch.get_rng_state()
        cuda_rng = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        ce_sum = None
        denominator_sum = None
        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(batches):
                    result = self._forward(
                        batch, anchor_seed=self._prepass_anchor_seed(step, batch_idx)
                    )
                    ce, denominator = result[5]["dspine/backbone_ce"]
                    ce = ce.detach()
                    denominator = denominator.detach()
                    ce_sum = ce if ce_sum is None else ce_sum + ce
                    denominator_sum = (
                        denominator
                        if denominator_sum is None
                        else denominator_sum + denominator
                    )
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

        if ce_sum is None or denominator_sum is None:
            raise RuntimeError("DSpine alignment prepass produced no microbatches")
        safe_denominator = denominator_sum.where(
            denominator_sum > 0, torch.ones_like(denominator_sum)
        )
        self._window_alignment_ce = (ce_sum / safe_denominator).detach()
        return batches

    def _train_step(self, batch, accumulation_steps, step, batch_idx, num_batches):
        self._dspine_step = int(step)
        result = super()._train_step(
            batch=batch,
            accumulation_steps=accumulation_steps,
            step=step,
            batch_idx=batch_idx,
            num_batches=num_batches,
        )
        if batch_idx == num_batches - 1:
            self._window_alignment_ce = None
        return result
