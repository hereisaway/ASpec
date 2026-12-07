# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""One-step DSpine parity report with fixed anchors.

This is a validation scaffold, not a training mode. It runs one forward (and
optionally backward) pass on a fixture with explicit anchor positions and writes
a JSON report containing the loss, the objective components, per-position
observations, logits statistics and gradient norms. A second report produced by
another implementation (for example SpecForge) can be compared with ``compare``.

The fixture format is intentionally small: a draft config, a draft state dict,
the collated model inputs, the Target output head, and explicit anchors. Use
``prepare`` for a deterministic tiny fixture or build the same dictionary from a
real checkpoint and tokenized sample for a bounded comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

SCHEMA = "aspec.dspine-one-step-parity/v1"


def _sha256_bytes(tensor: torch.Tensor) -> str:
    value = tensor.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


def tensor_summary(tensor: torch.Tensor, *, digest: bool = False) -> dict:
    value = tensor.detach().float()
    summary = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "mean": float(value.mean()) if value.numel() else 0.0,
        "std": float(value.std(unbiased=False)) if value.numel() else 0.0,
        "abs_sum": float(value.abs().sum()) if value.numel() else 0.0,
    }
    if digest:
        summary["sha256"] = _sha256_bytes(value)
    return summary


def _component_values(components: dict) -> dict[str, float]:
    values = {}
    for key, (numerator, denominator) in components.items():
        den = float(denominator.detach().float().reshape(()))
        num = float(numerator.detach().float().reshape(()))
        values[key] = num / den if den > 0 else 0.0
    return values


def build_config() -> dict:
    return {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "vocab_size": 32,
        "num_target_layers": 1,
        "target_hidden_size": 32,
        "target_num_hidden_layers": 4,
        "target_layer_ids": [1],
        "mask_token_id": 31,
        "max_position_embeddings": 128,
        "block_size": 4,
        "dspine_config": {
            "transfer_rank": 8,
            "message_size": 8,
            "top_k": 4,
            "alignment_warmup_steps": 0,
            "replacement_layers": 1,
            "replacement_probability": 0.0,
        },
    }


def build_fixture(seed: int = 0) -> dict:
    """Create a deterministic tiny fixture suitable for CPU parity checks."""
    from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel
    from aspec.models.dspine import DSpineModel

    torch.manual_seed(seed)
    config = build_config()
    draft_config = DSpineConfig(**config)
    draft = DSpineDraftModel(draft_config)
    draft.freeze_embedding()
    generator = torch.Generator().manual_seed(seed)
    lm_head_weight = torch.randn(32, 32, generator=generator)
    draft.initialize_transfer_space(lm_head_weight)
    model = DSpineModel(
        draft, block_size=draft_config.block_size, num_anchors=3,
        attention_backend="sdpa",
    )
    return {
        "schema_version": SCHEMA,
        "seed": int(seed),
        "config": config,
        "state": {key: value.clone() for key, value in model.state_dict().items()},
        "inputs": {
            "input_ids": torch.randint(0, 31, (1, 12), generator=generator),
            "hidden_states_list": torch.randn(1, 12, 32, generator=generator),
            "loss_mask": torch.ones(1, 12),
            "lm_head_weight": lm_head_weight,
            "last_hidden_states": torch.randn(1, 12, 32, generator=generator),
        },
        "anchors": torch.tensor([[0, 4, 8]]),
        "keep": torch.tensor([[True, True, True]]),
        "global_step": 0,
        "total_steps": 1,
        "attention_backend": "sdpa",
    }


def save_fixture(fixture: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fixture, path)


def load_fixture(path: str | Path) -> dict:
    fixture = torch.load(path, map_location="cpu", weights_only=False)
    if fixture.get("schema_version") != SCHEMA:
        raise ValueError("not a DSpine one-step parity fixture")
    return fixture


def _fixture_digest(fixture: dict) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(fixture["config"], sort_keys=True).encode())
    for name in sorted(fixture["state"]):
        digest.update(name.encode())
        digest.update(_sha256_bytes(fixture["state"][name]).encode())
    for name in sorted(fixture["inputs"]):
        digest.update(name.encode())
        digest.update(_sha256_bytes(fixture["inputs"][name]).encode())
    digest.update(_sha256_bytes(fixture["anchors"]).encode())
    digest.update(_sha256_bytes(fixture["keep"]).encode())
    return digest.hexdigest()


def _build_model(
    fixture: dict,
    device: torch.device,
    dtype: torch.dtype,
    attention_backend: str,
):
    from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel
    from aspec.models.dspine import DSpineModel

    config = DSpineConfig(**fixture["config"])
    draft = DSpineDraftModel(config)
    draft.freeze_embedding()
    model = DSpineModel(
        draft,
        block_size=config.block_size,
        num_anchors=int(fixture["anchors"].shape[1]),
        attention_backend=attention_backend,
    )
    model.load_state_dict(fixture["state"], strict=True)
    return model.to(device=device, dtype=dtype).eval()


def run_fixture(
    fixture: dict,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    backward: bool = True,
    digest_logits: bool = False,
    attention_backend: str | None = None,
) -> dict:
    device = torch.device(device)
    if attention_backend is None:
        attention_backend = fixture.get("attention_backend", "sdpa")
    model = _build_model(fixture, device, dtype, attention_backend)
    inputs = {
        name: value.to(device=device)
        for name, value in fixture["inputs"].items()
    }
    inputs["hidden_states_list"] = inputs["hidden_states_list"].to(dtype)
    inputs["lm_head_weight"] = inputs["lm_head_weight"].to(dtype)
    inputs["last_hidden_states"] = inputs["last_hidden_states"].to(dtype)
    anchors = fixture["anchors"].to(device)
    keep = fixture["keep"].to(device)

    captured = {}

    def capture_hidden(_module, _args, output):
        captured["hidden"] = output.hidden_states

    handle = model.draft_model.register_forward_hook(capture_hidden)
    try:
        (
            loss,
            accuracy,
            loss_pp,
            acc_pp,
            count_pp,
            components,
            _terms,
        ) = model(
            **inputs,
            injected_anchors=anchors,
            injected_keep_mask=keep,
            global_step=int(fixture.get("global_step", 0)),
            total_steps=fixture.get("total_steps"),
        )
    finally:
        handle.remove()

    draft_logits = F.linear(
        captured["hidden"][..., 1:, :].reshape(
            -1, model.block_size - 1, captured["hidden"].shape[-1]
        ),
        inputs["lm_head_weight"],
    )
    report = {
        "schema_version": SCHEMA,
        "fixture_sha256": _fixture_digest(fixture),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "attention_backend": attention_backend,
        "loss": float(loss.detach().float()),
        "accuracy": float(accuracy.detach().float()),
        "components": _component_values(components),
        "loss_per_position": [float(value) for value in loss_pp.detach().float()],
        "acc_per_position": [float(value) for value in acc_pp.detach().float()],
        "count_per_position": [float(value) for value in count_pp.detach().float()],
        "logits": tensor_summary(draft_logits, digest=digest_logits),
        "gradients": {},
    }
    if backward:
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                grad = parameter.grad.detach().float()
                report["gradients"][name] = {
                    "shape": list(grad.shape),
                    "norm": float(grad.norm()),
                    "mean": float(grad.mean()),
                    "abs_sum": float(grad.abs().sum()),
                }
    return report


def _compare_value(name: str, reference, actual, *, rtol: float, atol: float) -> list[str]:
    if isinstance(reference, (int, float)) and isinstance(actual, (int, float)):
        if not math.isclose(float(reference), float(actual), rel_tol=rtol, abs_tol=atol):
            return [f"{name}: reference={reference!r} actual={actual!r}"]
        return []
    if isinstance(reference, dict) and isinstance(actual, dict):
        mismatches = []
        for key in sorted(set(reference) & set(actual)):
            mismatches.extend(
                _compare_value(f"{name}.{key}", reference[key], actual[key], rtol=rtol, atol=atol)
            )
        return mismatches
    if reference != actual:
        return [f"{name}: reference={reference!r} actual={actual!r}"]
    return []


def compare_reports(
    reference: dict,
    actual: dict,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> dict:
    mismatches = []
    if reference.get("schema_version") != actual.get("schema_version"):
        mismatches.append("schema_version differs")
    if reference.get("fixture_sha256") != actual.get("fixture_sha256"):
        mismatches.append("fixture_sha256 differs")
    for key in ("loss", "accuracy"):
        mismatches.extend(
            _compare_value(key, reference.get(key), actual.get(key), rtol=rtol, atol=atol)
        )
    for name in ("loss_per_position", "acc_per_position", "count_per_position"):
        ref_vector = reference.get(name) or []
        got_vector = actual.get(name) or []
        if len(ref_vector) != len(got_vector):
            mismatches.append(f"{name}: length {len(ref_vector)} vs {len(got_vector)}")
            continue
        for index, (ref_value, got_value) in enumerate(zip(ref_vector, got_vector)):
            mismatches.extend(
                _compare_value(
                    f"{name}[{index}]", ref_value, got_value, rtol=rtol, atol=atol
                )
            )
    for section in ("components", "logits", "gradients"):
        ref = reference.get(section) or {}
        got = actual.get(section) or {}
        if set(ref) != set(got):
            mismatches.append(
                f"{section}: keys {sorted(set(ref) ^ set(got))} differ"
            )
        for key in sorted(set(ref) & set(got)):
            mismatches.extend(
                _compare_value(
                    f"{section}.{key}", ref[key], got[key], rtol=rtol, atol=atol
                )
            )
    return {
        "ok": not mismatches,
        "rtol": rtol,
        "atol": atol,
        "mismatches": mismatches,
    }


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if name not in mapping:
        raise ValueError(f"unsupported dtype: {name}")
    return mapping[name]


def _assert_finite(value, path: str = "report") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite measurement at {path}: {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="write a deterministic tiny fixture")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=0)

    run = sub.add_parser("run", help="run one forward/backward pass and write a report")
    run.add_argument("--fixture", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--dtype", default="float32")
    run.add_argument("--attention-backend")
    run.add_argument("--no-backward", action="store_true")
    run.add_argument("--digest-logits", action="store_true")
    run.add_argument("--reference")

    compare = sub.add_parser("compare", help="compare two reports")
    compare.add_argument("--reference", required=True)
    compare.add_argument("--report", required=True)
    compare.add_argument("--rtol", type=float, default=1e-3)
    compare.add_argument("--atol", type=float, default=1e-3)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        save_fixture(build_fixture(args.seed), args.output)
        return 0
    if args.command == "run":
        fixture = load_fixture(args.fixture)
        report = run_fixture(
            fixture,
            device=args.device,
            dtype=_parse_dtype(args.dtype),
            backward=not args.no_backward,
            digest_logits=args.digest_logits,
            attention_backend=args.attention_backend,
        )
        _assert_finite(report)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        if args.reference:
            reference = json.loads(Path(args.reference).read_text())
            _assert_finite(reference, "reference")
            result = compare_reports(reference, report)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["ok"] else 1
        return 0
    reference = json.loads(Path(args.reference).read_text())
    report = json.loads(Path(args.report).read_text())
    _assert_finite(reference, "reference")
    _assert_finite(report, "report")
    result = compare_reports(reference, report, rtol=args.rtol, atol=args.atol)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
