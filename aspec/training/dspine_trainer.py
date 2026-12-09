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
import torch.distributed as dist

from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel
from aspec.models.dspine import DSpineModel
from aspec.models.ops.anchors import anchor_sampling_seed
from aspec.training.data_fetcher import (
    _synchronize_cuda_tensor_devices,
    _take_p2p_receive_leases,
)
from aspec.training.dflash_trainer import DFlashTrainer
from aspec.utils.logging import logger


class DSpineTrainer(DFlashTrainer):
    """DSpine-specific trainer; reuses the DFlash optimizer/checkpoint path."""

    _draft_config_class = DSpineConfig
    _anchor_slot_offset = 1
    _extra_loss_component_keys = [
        "dspine/loss",
        "dspine/backbone_ce",
        "dspine/backbone_l1",
        "dspine/refinement_ce",
        "dspine/refinement_l1",
        "dspine/refinement_loss",
        "dspine/refinement_ce_mean",
        "dspine/refinement_l1_mean",
        "dspine/backbone_acc",
        "dspine/refinement_acc",
        "dspine/alignment_loss",
        "dspine/alignment_ce",
        "dspine/replacement_probability",
    ]

    def __init__(self, args):
        super().__init__(args)
        self._dspine_step = 0
        self._dspine_total_steps = int(
            getattr(args, "lr_total_steps", None)
            or getattr(args, "num_train_steps", None)
            or 0
        )
        self._window_alignment_ce = None
        self._transfer_masters_synced = None
        if self.ce_loss_alpha != 1.0 or self.l1_loss_alpha != 0.0:
            raise ValueError(
                "DSpine replaces the CE/L1 mix with its own objective; set "
                "dflash_ce_loss_alpha=1.0 and dflash_l1_loss_alpha=0.0"
            )
        if self.loss_objective != "decay":
            raise ValueError("DSpine supports the decay weighting objective only")

    def init_model(self, draft_model_config, target_model_path, mooncake_config=None):
        result = super().init_model(
            draft_model_config, target_model_path, mooncake_config
        )
        self._initialize_transfer_space_before_training()
        return result

    def _initialize_transfer_space_before_training(self) -> None:
        """Initialize the transfer space before any forward or optimizer step.

        ``BF16Optimizer`` clones the trainable parameters when it is built and
        copies the fp32 masters back into the model on every step. FSDP2 also
        swaps parameter objects around the first forward. Initializing here,
        while the optimizer still owns these exact parameter objects, keeps
        the readout directions in both the model and the fp32 masters.
        """
        draft = getattr(self, "draft_model", None)
        if draft is None:
            return
        if bool(getattr(draft, "transfer_ready", False)):
            # A resumed checkpoint already carries the initialized readouts
            # and optimizer masters; never copy model values over loaded state.
            self._transfer_masters_synced = True
            return
        head = getattr(self, "target_lm_head_weight", None)
        if head is None:
            raise ValueError(
                "DSpine training requires the Target output head to initialize "
                "the transfer space"
            )
        draft.initialize_transfer_space(head)
        self._sync_transfer_masters()
        self._transfer_masters_synced = True

    def _sync_transfer_masters(self) -> None:
        draft = getattr(self, "draft_model", None)
        optimizer = getattr(self, "optimizer", None)
        params = getattr(optimizer, "model_params", None)
        masters = getattr(optimizer, "fp32_params", None)
        if draft is None or not params or not masters:
            return
        mapping = {id(parameter): master for parameter, master in zip(params, masters)}
        with torch.no_grad():
            for readout in draft.injection.readouts:
                master = mapping.get(id(readout.weight))
                if master is not None:
                    master.copy_(readout.weight.detach().float())

    def _forward(self, batch, *, anchor_seed=None):
        if self._transfer_masters_synced is None:
            self._transfer_masters_synced = bool(self.draft_model.transfer_ready)
        result = super()._forward(batch, anchor_seed=anchor_seed)
        if not self._transfer_masters_synced and bool(self.draft_model.transfer_ready):
            # Fallback for callers that construct the trainer without
            # init_model(); normal training initializes before the first
            # forward and never reaches this branch.
            self._sync_transfer_masters()
            self._transfer_masters_synced = True
        return result

    @staticmethod
    def _clone_window_value(value):
        if torch.is_tensor(value):
            return value.clone()
        if isinstance(value, dict):
            return {
                key: DSpineTrainer._clone_window_value(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [DSpineTrainer._clone_window_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(DSpineTrainer._clone_window_value(item) for item in value)
        return value

    @classmethod
    def _iter_window_tensors(cls, value):
        if torch.is_tensor(value):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from cls._iter_window_tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from cls._iter_window_tensors(item)

    def _materialize_train_window(self, batches):
        """Copy leased microbatches and release their ring slots safely."""
        materialized = []
        for batch in batches:
            leases = _take_p2p_receive_leases(batch)
            if leases:
                try:
                    batch = self._clone_window_value(batch)
                    # CUDA clones are asynchronous; wait before Mooncake can
                    # reuse the ring slot for the next GET.
                    _synchronize_cuda_tensor_devices(
                        list(self._iter_window_tensors(batch))
                    )
                finally:
                    for lease in leases:
                        lease.release()
            materialized.append(batch)
        return materialized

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

    def _reduce_window_statistic(self, ce_sum, denominator_sum):
        group = getattr(self, "dp_group", None)
        if dist.is_available() and dist.is_initialized():
            if dist.get_world_size(group=group) > 1:
                packed = torch.stack((ce_sum, denominator_sum))
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group)
                return packed[0], packed[1]
        return ce_sum, denominator_sum

    def _prepare_train_window(self, batches, step: int, num_batches: int):
        batches = self._materialize_train_window(batches)
        if len(batches) != num_batches:
            raise RuntimeError(
                f"training step {step} prepared {len(batches)} microbatches; "
                f"expected {num_batches}"
            )
        self._dspine_step = int(step)
        self._window_alignment_ce = None
        self._prepass_events = None
        if self._alignment_weight() <= 0:
            return batches

        use_cuda = torch.cuda.is_available()
        prepass_start = torch.cuda.Event(enable_timing=True) if use_cuda else None
        if prepass_start is not None:
            prepass_start.record()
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
        ce_sum, denominator_sum = self._reduce_window_statistic(
            ce_sum, denominator_sum
        )
        safe_denominator = denominator_sum.where(
            denominator_sum > 0, torch.ones_like(denominator_sum)
        )
        self._window_alignment_ce = (ce_sum / safe_denominator).detach()
        if prepass_start is not None:
            prepass_end = torch.cuda.Event(enable_timing=True)
            prepass_end.record()
            self._prepass_events = (prepass_start, prepass_end)
        return batches

    def _aggregate_metrics(self, all_step_metrics, step, *, grad_norm=None):
        metrics = super()._aggregate_metrics(
            all_step_metrics, step, grad_norm=grad_norm
        )
        objective = metrics.get("train/dspine/loss")
        if objective is not None:
            metrics["train/avg_loss"] = objective
        prepass_seconds = float(getattr(self, "_window_prepass_seconds", 0.0) or 0.0)
        if prepass_seconds > 0 and "perf/forward_time" in metrics:
            metrics["perf/forward_time"] += prepass_seconds
            metrics["perf/prepass_time"] = prepass_seconds
        return metrics

    def _aggregate_eval_metrics(self, all_step_metrics):
        metrics = super()._aggregate_eval_metrics(all_step_metrics)
        objective = metrics.get("eval/dspine/loss")
        if objective is None:
            return metrics
        metrics["eval/avg_loss"] = objective
        if not dist.is_initialized() or dist.get_rank() == 0:
            prefix = self._prediction_metric_prefix()
            logger.info(
                "dspine eval: loss=%.4f backbone_ce=%.4f refinement_ce=%.4f "
                "alignment=%.4f backbone_acc=%.4f refinement_acc=%.4f "
                "sim_acc_len=%.2f",
                objective,
                metrics.get("eval/dspine/backbone_ce", 0.0),
                metrics.get("eval/dspine/refinement_ce", 0.0),
                metrics.get("eval/dspine/alignment_loss", 0.0),
                metrics.get("eval/dspine/backbone_acc", 0.0),
                metrics.get("eval/dspine/refinement_acc", 0.0),
                metrics.get(f"eval/{prefix}simulated_acc_len", 0.0),
            )
        return metrics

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
