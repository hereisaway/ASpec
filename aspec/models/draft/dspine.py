# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the public DSpine implementation (Tencent/DSpine, Apache-2.0)
# and the merged SpecForge DSpine training path (PR #965, corrected by PR #1038).
# The adjacent injection, transfer-code space and candidate refinement follow
# those references; ASpec supplies configuration validation and training wiring.
"""DSpine Draft: DFlash backbone with adjacent causal injection and refinement."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from aspec.config.draft_attention import resolve_draft_head_layout
from aspec.models.draft.dflash import DFlashConfig, DFlashDraftModel

# The published DSpine bridge carries these normalization constants alongside
# the code width and message width. ASpec's trained transfer space uses its own
# whitening, but Tencent's pinned parser requires them, so exports keep the
# reference values instead of inventing new semantics.
_PUBLISHED_BRIDGE_EPS = 1e-6
_PUBLISHED_BRIDGE_KAPPA = 10.0


@dataclass(frozen=True)
class DSpineOptions:
    transfer_rank: int = 1024
    message_size: int = 512
    top_k: int = 16
    ce_weight: float = 0.1
    alignment_weight: float = 0.5
    alignment_warmup_steps: int = 146
    replacement_layers: int = 3
    replacement_probability: float = 0.5
    replacement_hold_ratio: float = 1 / 6
    replacement_end_ratio: float = 1 / 3
    candidate_mass_threshold: float = 1e-4

    def validate(self, hidden_size: int, vocab_size: int) -> None:
        for name in (
            "transfer_rank", "message_size", "top_k", "alignment_warmup_steps",
            "replacement_layers",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"DSpine {name} must be an integer")
        for name, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"DSpine {name} must be finite")
        if not 0 < self.transfer_rank <= min(hidden_size, vocab_size - 1):
            raise ValueError(
                "DSpine transfer_rank must be in [1, min(hidden_size, vocab_size - 1)]"
            )
        if self.message_size < 1 or not 1 <= self.top_k <= vocab_size:
            raise ValueError("DSpine requires message_size > 0 and top_k in [1, vocab_size]")
        if not 0 <= self.ce_weight <= 1 or self.alignment_weight < 0:
            raise ValueError(
                "DSpine requires ce_weight in [0, 1] and alignment_weight >= 0"
            )
        if self.alignment_warmup_steps < 0 or self.replacement_layers < 0:
            raise ValueError(
                "DSpine warmup steps and replacement layers must be nonnegative"
            )
        if not 0 <= self.replacement_probability <= 1:
            raise ValueError("DSpine replacement_probability must be in [0, 1]")
        if not 0 <= self.replacement_hold_ratio < self.replacement_end_ratio <= 1:
            raise ValueError(
                "DSpine requires 0 <= replacement_hold_ratio < replacement_end_ratio <= 1"
            )
        if not 0 <= self.candidate_mass_threshold < 1:
            raise ValueError("DSpine candidate_mass_threshold must be in [0, 1)")

    def schedule(self, step: int, total_steps: int | None) -> tuple[float, float]:
        warmup = self.alignment_warmup_steps
        beta = self.alignment_weight * (min(max(step, 0) / warmup, 1) if warmup else 1)
        if not total_steps or total_steps <= 0:
            return beta, 0.0
        progress = max(step, 0) / total_steps
        fraction = (self.replacement_end_ratio - progress) / (
            self.replacement_end_ratio - self.replacement_hold_ratio
        )
        return beta, self.replacement_probability * min(max(fraction, 0), 1)


def _copy_into_tensor(target: torch.Tensor, value: torch.Tensor) -> None:
    """Copy a replicated tensor into a possibly sharded DTensor target."""
    try:
        from torch.distributed.tensor import DTensor, distribute_tensor
    except ImportError:  # pragma: no cover - older torch without DTensor
        DTensor = None
    if DTensor is not None and isinstance(target, DTensor):
        value = distribute_tensor(value, target.device_mesh, target.placements)
    target.copy_(value)


class DSpineConfig(DFlashConfig):
    """DFlash backbone plus DSpine injection/refinement options."""

    model_type = "dspine"

    def __init__(
        self,
        *,
        block_size: int = 16,
        dspine_config: dict | None = None,
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", ["DSpineDraftModel"])
        if architectures != ["DSpineDraftModel"]:
            raise ValueError("DSpine uses exactly one DSpineDraftModel architecture")
        if kwargs.get("is_causal") is False:
            raise ValueError("DSpine requires causal draft attention")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 2:
            raise ValueError("DSpine block_size must be an integer >= 2")
        kwargs["is_causal"] = True
        options = DSpineOptions(**(dspine_config or {}))
        super().__init__(architectures=architectures, block_size=block_size, **kwargs)
        options.validate(self.hidden_size, self.vocab_size)
        if self.ffn_type != "dense":
            raise ValueError("DSpine currently supports dense Draft FFNs only")
        if any(kind != "full_attention" for kind in (self.layer_types or [])):
            raise ValueError("DSpine currently supports full intra-block attention only")
        if getattr(self, "mtp_conditioning", None) is not None:
            raise ValueError("DSpine does not use the native-MTP conditioning contract")
        for stage in ("csa_training_stage", "qsa_training_stage", "dsa_training_stage"):
            if getattr(self, stage, None) is not None:
                raise ValueError("DSpine is not integrated with sparse-attention training")
        self.dspine_config = asdict(options)


def normalize_official_dspine_config(raw: dict) -> dict:
    """Translate the published DSpine config layout into ASpec's flat layout.

    The reference checkpoint publishes ``architectures=["DFlashDraftModel"]``,
    ``model_type="qwen3"`` and nests DSpine fields under ``dflash_config`` with a
    ``selected_prefix_code_bridge`` discriminator. In that layout
    ``num_target_layers`` is the Target decoder depth, while ASpec's flat config
    uses it as the number of captured feature layers. The bridge's injection and
    training options are lifted into the flat ``dspine_config`` dictionary.
    """
    raw = dict(raw)
    nested = raw.pop("dflash_config", None)
    if not isinstance(nested, dict) or "selected_prefix_code_bridge" not in nested:
        raise ValueError("Not an official DSpine draft config")
    bridge = nested.get("selected_prefix_code_bridge") or {}
    if not isinstance(bridge, dict):
        raise ValueError("Official DSpine config has an invalid selected_prefix_code_bridge")
    # ASpec trains with the reference bridge normalization constants and writes
    # them back on export, so a different declared value would be silently
    # rewritten. Reject it instead.
    for key, reference in (
        ("eps", _PUBLISHED_BRIDGE_EPS),
        ("kappa", _PUBLISHED_BRIDGE_KAPPA),
    ):
        value = bridge.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Official DSpine config has invalid selected_prefix_code_bridge.{key}={value!r}"
            )
        if float(value) != reference:
            raise ValueError(
                f"Official DSpine config has unsupported selected_prefix_code_bridge.{key}="
                f"{value!r}; ASpec supports the reference value {reference}"
            )
    # ASpec only supports causal draft blocks with independent feature writes and
    # serial last-write refinement. Reject explicit published settings that
    # disable them instead of silently normalizing them away.
    for key, expected in (
        ("draft_block_causal", True),
        ("selected_prefix_decode_mode", "serial"),
        ("selected_prefix_feature_gt_training", True),
        ("selected_prefix_feature_write_mode", "independent"),
        ("selected_prefix_feature_writes", True),
        ("selected_prefix_terminal", False),
    ):
        value = nested.get(key, expected)
        if value != expected:
            raise ValueError(f"Official DSpine config has unsupported dflash_config.{key}={value!r}")

    layer_ids = nested.get("target_layer_ids", raw.get("target_layer_ids"))
    if not isinstance(layer_ids, list) or not layer_ids:
        raise ValueError("Official DSpine config requires target_layer_ids")
    target_depth = raw.get("num_target_layers")
    if isinstance(target_depth, bool) or not isinstance(target_depth, int) or target_depth < 1:
        raise ValueError("Official DSpine config requires the Target decoder depth")
    num_layers = raw.get("num_hidden_layers")
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("Official DSpine config requires the Draft decoder depth")

    # The published config applies the bridge write at every one-based draft
    # layer, which is exactly what the ASpec consumer does. Reject partial lists
    # or lists copied from the Target feature layers.
    feature_layers = nested.get("selected_prefix_feature_layers")
    if not isinstance(feature_layers, list) or not feature_layers:
        raise ValueError("Official DSpine config requires selected_prefix_feature_layers")
    expected_feature_layers = list(range(1, num_layers + 1))
    if [int(layer) for layer in feature_layers] != expected_feature_layers:
        raise ValueError(
            "Official DSpine config must apply the bridge write at every draft "
            f"layer {expected_feature_layers}, got {feature_layers!r}"
        )

    # The published refinement is an exact_sender object that carries the
    # shortlist width; older ASpec exports used a bare True. Accept both, but
    # reject anything that disables refinement or disagrees with the second-pass
    # width.
    refine = nested.get("selected_prefix_last_write_refine")
    refine_topk = None
    if refine is not None:
        if refine is True:
            pass
        elif isinstance(refine, dict):
            if set(refine) != {"kind", "version", "head_topk", "weight"}:
                raise ValueError(
                    "Official DSpine config has unexpected "
                    f"selected_prefix_last_write_refine keys: {sorted(refine)}"
                )
            if refine["kind"] != "exact_sender":
                raise ValueError("Official DSpine config requires kind=exact_sender")
            if int(refine["version"]) != 1:
                raise ValueError("Official DSpine config has an unsupported refine version")
            if float(refine["weight"]) <= 0:
                raise ValueError("Official DSpine config disables last-write refinement")
            refine_topk = int(refine["head_topk"])
        else:
            raise ValueError(
                "Official DSpine config has unsupported "
                f"selected_prefix_last_write_refine={refine!r}"
            )

    second = raw.get("code_bridge_second_pass")
    second_topk = None
    if second is not None:
        if not isinstance(second, dict):
            raise ValueError("Official DSpine config has an invalid code_bridge_second_pass")
        if not set(second) <= {"mode", "first_exact", "head_topk"}:
            raise ValueError(
                "Official DSpine config has unexpected code_bridge_second_pass keys"
            )
        if second.get("mode") != "serial_table":
            raise ValueError("Official DSpine config supports serial_table second pass only")
        if int(second.get("first_exact", -1)) != num_layers - 1:
            raise ValueError("Official DSpine config must redo the last draft layer only")
        second_topk = int(second["head_topk"])

    bridge_topk = int(bridge["head_topk"]) if "head_topk" in bridge else None
    widths = {width for width in (bridge_topk, refine_topk, second_topk) if width is not None}
    if len(widths) > 1:
        raise ValueError(
            f"Official DSpine config has inconsistent shortlist widths: {sorted(widths)}"
        )

    # The published teacher schedule drives the training-time correct-predecessor
    # replacement; map it onto the equivalent ASpec replacement options instead
    # of silently falling back to ASpec defaults.
    teacher_options = {}
    teacher = nested.get("selected_prefix_feature_teacher_schedule")
    if teacher is not None:
        if not isinstance(teacher, dict):
            raise ValueError(
                "Official DSpine config has an invalid "
                "selected_prefix_feature_teacher_schedule"
            )
        if teacher.get("kind") != "block_bernoulli":
            raise ValueError(
                "Official DSpine config has unsupported "
                f"selected_prefix_feature_teacher_schedule.kind={teacher.get('kind')!r}"
            )
        for published, canonical in (
            ("peak_probability", "replacement_probability"),
            ("hold_fraction", "replacement_hold_ratio"),
            ("zero_fraction", "replacement_end_ratio"),
        ):
            value = teacher.get(published)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    "Official DSpine config has invalid "
                    f"selected_prefix_feature_teacher_schedule.{published}={value!r}"
                )
            teacher_options[canonical] = float(value)
    teacher_layers = nested.get("selected_prefix_feature_teacher_layers")
    if teacher_layers is not None:
        if not isinstance(teacher_layers, list):
            raise ValueError(
                "Official DSpine config requires selected_prefix_feature_teacher_layers"
            )
        try:
            parsed_layers = [int(layer) for layer in teacher_layers]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Official DSpine config has invalid selected_prefix_feature_teacher_layers"
            ) from exc
        if parsed_layers != list(range(1, len(parsed_layers) + 1)):
            raise ValueError(
                "Official DSpine config supports contiguous one-based teacher layers "
                f"starting at 1, got {teacher_layers!r}"
            )
        teacher_options["replacement_layers"] = len(parsed_layers)

    raw["architectures"] = ["DSpineDraftModel"]
    raw["model_type"] = "dspine"
    raw["is_causal"] = True
    raw["block_size"] = nested.get("draft_block_size", raw.get("block_size", 16))
    raw["block_size"] = nested.get("draft_block_size", raw.get("block_size", 16))
    for key in ("mask_token_id", "target_layer_ids", "target_hidden_size"):
        value = nested.get(key, raw.get(key))
        if value is not None:
            raw[key] = value
    raw["target_layer_ids"] = layer_ids
    raw["num_target_layers"] = len(layer_ids)
    raw["target_num_hidden_layers"] = target_depth

    options = dict(raw.get("dspine_config") or {})
    option_keys = (
        "transfer_rank",
        "message_size",
        "top_k",
        "ce_weight",
        "alignment_weight",
        "alignment_warmup_steps",
        "replacement_layers",
        "replacement_probability",
        "replacement_hold_ratio",
        "replacement_end_ratio",
        "candidate_mass_threshold",
    )
    # Resolve nested aliases first, then canonical nested keys. Both forms must
    # override a flat fallback the same way. In the published bridge ``code_size``
    # is the token-code width (``transfer_rank``) and ``rank`` is the projected
    # message width (``message_size``); they are different dimensions.
    for alias, key in (
        ("code_size", "transfer_rank"),
        ("rank", "message_size"),
        ("head_topk", "top_k"),
    ):
        if alias in bridge:
            options[key] = bridge[alias]
    for key in option_keys:
        if key in bridge:
            options[key] = bridge[key]
        elif key in nested:
            options[key] = nested[key]
    if widths:
        options["top_k"] = widths.pop()
    options.update(teacher_options)
    raw["dspine_config"] = options
    raw.pop("auto_map", None)
    raw.pop("max_window_layers", None)
    return raw


def official_dspine_config(raw: dict) -> dict:
    """Translate ASpec's flat DSpine config into the published HF layout."""
    from aspec.config.draft_algorithm import resolve_draft_algorithm

    raw = dict(raw)
    if resolve_draft_algorithm(raw) != "dspine":
        raise ValueError("Not an ASpec DSpine draft config")
    target_depth = raw.get("target_num_hidden_layers")
    layer_ids = raw.get("target_layer_ids")
    if isinstance(target_depth, bool) or not isinstance(target_depth, int) or target_depth < 1:
        raise ValueError("DSpine export requires the Target decoder depth")
    if not isinstance(layer_ids, list) or not layer_ids:
        raise ValueError("DSpine export requires target_layer_ids")

    num_layers = raw.get("num_hidden_layers")
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("DSpine export requires the Draft decoder depth")

    options = raw.get("dspine_config") or {}
    code_size = options.get("transfer_rank")
    message_rank = options.get("message_size")
    top_k = options.get("top_k")
    if isinstance(code_size, bool) or not isinstance(code_size, int) or code_size < 1:
        raise ValueError("DSpine export requires a positive transfer_rank/code_size")
    if isinstance(message_rank, bool) or not isinstance(message_rank, int) or message_rank < 1:
        raise ValueError("DSpine export requires a positive message_size/rank")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("DSpine export requires a positive shortlist width")
    if top_k < 2 or top_k > 64 or top_k & (top_k - 1):
        raise ValueError(
            "DSpine published export requires top_k to be a power of two in [2, 64]; "
            "keep the wider native range with --format aspec"
        )
    mask_token_id = raw.get("mask_token_id")
    if (
        isinstance(mask_token_id, bool)
        or not isinstance(mask_token_id, int)
        or mask_token_id < 0
    ):
        raise ValueError("DSpine export requires mask_token_id")
    head_dim = resolve_draft_head_layout(raw)["head_dim"]
    if head_dim is None:
        raise ValueError("DSpine export requires a resolved head_dim")
    defaults = DSpineOptions()
    replacement_layers = options.get("replacement_layers", defaults.replacement_layers)
    replacement_probability = options.get(
        "replacement_probability", defaults.replacement_probability
    )
    replacement_hold_ratio = options.get(
        "replacement_hold_ratio", defaults.replacement_hold_ratio
    )
    replacement_end_ratio = options.get(
        "replacement_end_ratio", defaults.replacement_end_ratio
    )
    if (
        isinstance(replacement_layers, bool)
        or not isinstance(replacement_layers, int)
        or replacement_layers < 0
    ):
        raise ValueError("DSpine export requires nonnegative replacement_layers")
    for name, value in (
        ("replacement_probability", replacement_probability),
        ("replacement_hold_ratio", replacement_hold_ratio),
        ("replacement_end_ratio", replacement_end_ratio),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"DSpine export requires a finite {name}")

    nested = {
        "selected_prefix_code_bridge": {
            "code_size": code_size,
            "rank": message_rank,
            "eps": _PUBLISHED_BRIDGE_EPS,
            "kappa": _PUBLISHED_BRIDGE_KAPPA,
        },
        "draft_block_size": raw.get("block_size", 16),
        "draft_block_causal": True,
        "selected_prefix_decode_mode": "serial",
        "selected_prefix_feature_gt_training": True,
        "selected_prefix_feature_layers": list(range(1, num_layers + 1)),
        "selected_prefix_feature_teacher_layers": list(range(1, replacement_layers + 1)),
        "selected_prefix_feature_teacher_schedule": {
            "kind": "block_bernoulli",
            "peak_probability": float(replacement_probability),
            "hold_fraction": float(replacement_hold_ratio),
            "zero_fraction": float(replacement_end_ratio),
        },
        "selected_prefix_feature_write_mode": "independent",
        "selected_prefix_feature_writes": True,
        "selected_prefix_last_write_refine": {
            "kind": "exact_sender",
            "version": 1,
            "head_topk": top_k,
            "weight": 1.0,
        },
        "selected_prefix_terminal": False,
        "target_layer_ids": list(layer_ids),
        "mask_token_id": mask_token_id,
    }
    raw["architectures"] = ["DFlashDraftModel"]
    raw["model_type"] = "qwen3"
    raw["num_target_layers"] = target_depth
    raw["head_dim"] = head_dim
    raw["dflash_config"] = nested
    raw.pop("auto_map", None)
    return raw


class DSpineOutput(NamedTuple):
    hidden_states: torch.Tensor
    pre_injection: torch.Tensor
    layer_features: torch.Tensor


class AdjacentInjection(nn.Module):
    """Adjacent-token transfer codes and gated writes between draft layers."""

    def __init__(self, hidden_size: int, num_layers: int, options: DSpineOptions):
        super().__init__()
        self.rank = options.transfer_rank
        self.replacement_layers = options.replacement_layers
        self.readouts = nn.ModuleList(
            nn.Linear(hidden_size, self.rank, bias=False) for _ in range(num_layers)
        )
        self.writes = nn.ModuleList(
            nn.Linear(options.message_size, hidden_size, bias=False)
            for _ in range(num_layers)
        )
        self.message = nn.Linear(self.rank, options.message_size, bias=False)
        self.receiver_gate = nn.Linear(self.rank, options.message_size, bias=False)
        self.predecessor_gate = nn.Linear(self.rank, options.message_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(options.message_size))
        for write in self.writes:
            nn.init.zeros_(write.weight)
        nn.init.zeros_(self.predecessor_gate.weight)

    def feature(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        projected = self.readouts[layer](hidden)
        return (math.sqrt(self.rank) * F.normalize(projected.float(), dim=-1)).to(
            hidden.dtype
        )

    def write(
        self,
        hidden: torch.Tensor,
        receiver: torch.Tensor,
        predecessor: torch.Tensor,
        layer: int,
    ) -> torch.Tensor:
        predecessor = predecessor.to(receiver.dtype)
        gate = torch.sigmoid(
            self.receiver_gate(receiver)
            + self.predecessor_gate(predecessor)
            + self.bias
        )
        delta = self.writes[layer](gate * self.message(predecessor))
        scale = (
            torch.linalg.vector_norm(hidden.float(), dim=-1, keepdim=True)
            / math.sqrt(hidden.shape[-1])
        ).to(hidden.dtype)
        return hidden + scale * delta

    def forward(
        self,
        hidden: torch.Tensor,
        layer: int,
        token_ids: torch.Tensor,
        codes: torch.Tensor,
        replace: torch.Tensor | None = None,
        replacement_layers: int | None = None,
    ) -> torch.Tensor:
        features = self.feature(hidden, layer)
        anchor = math.sqrt(self.rank) * F.embedding(token_ids[..., :1], codes)
        predecessors = torch.cat((anchor, features[..., 1:-1, :]), dim=-2)
        effective_layers = (
            self.replacement_layers if replacement_layers is None else replacement_layers
        )
        if replace is not None and layer < effective_layers:
            correct = math.sqrt(self.rank) * F.embedding(token_ids[..., :-1], codes)
            predecessors = torch.where(replace[..., None, None], correct, predecessors)
        successors = self.write(
            hidden[..., 1:, :], features[..., 1:, :], predecessors, layer
        )
        return torch.cat((hidden[..., :1, :], successors), dim=-2)


class DSpineDraftModel(DFlashDraftModel):
    """DFlash Draft with DSpine adjacent injection and refinement."""

    config_class = DSpineConfig

    def __init__(self, config):
        super().__init__(config)
        self.dspine_config = DSpineOptions(**config.dspine_config)
        self.dspine_config.validate(config.hidden_size, config.vocab_size)
        if config.block_size < 2:
            raise ValueError(
                "DSpine block_size must include an anchor and at least one proposal"
            )
        self.injection = AdjacentInjection(
            config.hidden_size, config.num_hidden_layers, self.dspine_config
        )
        self.register_buffer(
            "transfer_codes",
            torch.zeros(config.vocab_size, self.dspine_config.transfer_rank),
        )
        self.register_buffer("transfer_ready", torch.tensor(False))

    @torch.no_grad()
    def initialize_transfer_space(
        self, head_weight: torch.Tensor, chunk_size: int = 4096
    ) -> None:
        """Initialize whitened token codes and layer readouts from the Target head."""
        if tuple(head_weight.shape) != (
            self.config.vocab_size,
            self.config.hidden_size,
        ):
            raise ValueError(
                "DSpine transfer space requires the Target head's full vocabulary and hidden width"
            )
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        width = head_weight.shape[1]
        covariance = torch.zeros(
            width, width, device=head_weight.device, dtype=torch.float32
        )
        total = covariance.new_zeros(width)
        for rows in head_weight.split(chunk_size):
            normalized = F.normalize(rows.float(), dim=-1)
            total.add_(normalized.sum(dim=0))
            covariance.add_(normalized.T @ normalized)
        mean = total / head_weight.shape[0]
        covariance.sub_(head_weight.shape[0] * torch.outer(mean, mean))
        values, directions = torch.linalg.eigh(covariance)
        values = values[-self.dspine_config.transfer_rank :]
        directions = directions[:, -self.dspine_config.transfer_rank :]
        if not torch.isfinite(values).all() or (values <= 0).any():
            raise ValueError(
                "Target head has insufficient positive principal directions for transfer_rank"
            )
        for start in range(0, head_weight.shape[0], chunk_size):
            rows = head_weight[start : start + chunk_size]
            codes = F.normalize(
                (F.normalize(rows.float(), dim=-1) - mean) @ directions
                / values.sqrt(),
                dim=-1,
            )
            _copy_into_tensor(
                self.transfer_codes[start : start + len(rows)],
                codes.to(self.transfer_codes.dtype),
            )
        for readout in self.injection.readouts:
            _copy_into_tensor(
                readout.weight, directions.T.to(readout.weight.dtype)
            )
        self.transfer_ready.fill_(True)

    def _require_transfer_ready(self) -> None:
        if not bool(self.transfer_ready):
            raise ValueError(
                "Initialize or load the DSpine transfer space before use"
            )

    def forward(
        self,
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        noise_embedding: torch.Tensor | None = None,
        block_token_ids: torch.Tensor | None = None,
        replace_mask: torch.Tensor | None = None,
        draft_attention_mask=None,
        **kwargs,
    ) -> DSpineOutput:
        self._require_transfer_ready()
        if block_mask is None and draft_attention_mask is None:
            raise ValueError(
                "DSpineDraftModel.forward requires block_mask or draft_attention_mask "
                "to keep each block causal"
            )
        if kwargs.pop("use_cache", False) or kwargs.pop("past_key_values", None) is not None:
            raise ValueError("DSpine reference forward requires explicit context without a draft KV cache")
        if block_token_ids is None:
            raise ValueError("DSpine requires block_token_ids for adjacent injection")
        if noise_embedding is None:
            raise ValueError("DSpine requires precomputed noise embeddings")
        batch, blocks, size = block_token_ids.shape
        if size != self.config.block_size or noise_embedding.shape[:2] != (batch, blocks * size):
            raise ValueError("DSpine token blocks and noise embeddings must match block_size")
        hidden = noise_embedding.to(context_feature.dtype)
        layer_features = []
        pre_injection = None
        for index, layer in enumerate(self.layers):
            layer_forward = (
                partial(self._gradient_checkpointing_func, layer)
                if self.gradient_checkpointing and self.training else layer
            )
            hidden = layer_forward(
                draft_hidden=hidden,
                context_hidden=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_mask,
                draft_attention_mask=draft_attention_mask,
            )
            pre_injection = hidden.reshape(batch, blocks, size, -1)
            hidden = self.injection(
                pre_injection, index, block_token_ids, self.transfer_codes,
                replace_mask,
                replacement_layers=self.dspine_config.replacement_layers,
            )
            layer_features.append(self.injection.feature(hidden, index))
            hidden = hidden.reshape(batch, blocks * size, -1)
        return DSpineOutput(
            self.final_norm(hidden).reshape(batch, blocks, size, -1),
            pre_injection,
            torch.stack(layer_features),
        )

    def refine(
        self, hidden: torch.Tensor, predecessor_ids: torch.Tensor
    ) -> torch.Tensor:
        self._require_transfer_ready()
        layer = len(self.layers) - 1
        receiver = self.injection.feature(hidden, layer)
        predecessor = math.sqrt(self.injection.rank) * F.embedding(
            predecessor_ids, self.transfer_codes
        )
        return self.final_norm(
            self.injection.write(hidden, receiver, predecessor, layer)
        )
