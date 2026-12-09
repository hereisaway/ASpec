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

_REQUIRED_REPORT_FIELDS = (
    "schema_version",
    "fixture_sha256",
    "loss",
    "accuracy",
    "components",
    "loss_per_position",
    "acc_per_position",
    "count_per_position",
    "logits",
    "gradients",
)
_REQUIRED_TENSOR_FIELDS = ("shape", "dtype", "mean", "std", "abs_sum")
_REQUIRED_GRADIENT_FIELDS = ("shape", "norm", "mean", "abs_sum")


def _sha256_bytes(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous().view(torch.uint8)
    digest = hashlib.sha256()
    digest.update(f"{tuple(tensor.shape)}|{tensor.dtype}".encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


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
        summary["sha256"] = _sha256_bytes(tensor)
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
        "loss_decay_gamma": 7.0,
        "mode": "eval",
        "attention_backend": "sdpa",
    }


def save_fixture(fixture: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fixture, path)


def load_fixture(path: str | Path) -> dict:
    fixture = torch.load(path, map_location="cpu", weights_only=True)
    if fixture.get("schema_version") != SCHEMA:
        raise ValueError("not a DSpine one-step parity fixture")
    return fixture


def _fixture_digest(fixture: dict) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(fixture["config"], sort_keys=True).encode())
    digest.update(json.dumps({
        key: fixture.get(key)
        for key in ("global_step", "total_steps", "loss_decay_gamma", "mode")
    }, sort_keys=True).encode())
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
        loss_decay_gamma=float(fixture.get("loss_decay_gamma", 7.0)),
        attention_backend=attention_backend,
    )
    model.load_state_dict(fixture["state"], strict=True)
    mode = fixture.get("mode", "eval")
    if mode not in {"train", "eval"}:
        raise ValueError(f"unsupported fixture mode: {mode!r}")
    return model.to(device=device, dtype=dtype).train(mode == "train")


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
    mode = fixture.get("mode", "eval")
    if mode not in {"train", "eval"}:
        raise ValueError(f"unsupported fixture mode: {mode!r}")
    if mode == "train":
        from aspec.models.draft.dspine import DSpineOptions

        options = DSpineOptions(**fixture["config"].get("dspine_config", {}))
        _, scheduled_replacement = options.schedule(
            int(fixture.get("global_step", 0)), fixture.get("total_steps")
        )
        if scheduled_replacement > 0:
            raise ValueError(
                "the parity scaffold only supports replacement-off comparisons; "
                "set replacement_probability=0, advance the schedule past its end, "
                "or use mode=eval"
            )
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
        "fixture_mode": str(fixture.get("mode", "eval")),
        "loss_decay_gamma": float(fixture.get("loss_decay_gamma", 7.0)),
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


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_summary(summary, path: str, fields, optional=()) -> list[str]:
    problems = []
    if not isinstance(summary, dict):
        return [f"{path}: expected an object"]
    for field in fields:
        if field not in summary:
            problems.append(f"{path}: missing required field {field!r}")
            continue
        value = summary[field]
        if field == "shape":
            valid = isinstance(value, list) and all(
                isinstance(item, int) and not isinstance(item, bool) for item in value
            )
            if not valid:
                problems.append(f"{path}.{field}: expected a list of integers")
        elif field in ("dtype", "sha256"):
            if not isinstance(value, str):
                problems.append(f"{path}.{field}: expected a string")
        elif not _is_number(value):
            problems.append(f"{path}.{field}: expected a finite number")
    for field in optional:
        if field in summary and not isinstance(summary[field], str):
            problems.append(f"{path}.{field}: expected a string")
    return problems


def _validate_report(report, name: str) -> list[str]:
    if not isinstance(report, dict) or not report:
        return [f"{name}: report is empty or not an object"]
    problems = []
    for field in _REQUIRED_REPORT_FIELDS:
        if field not in report:
            problems.append(f"{name}: missing required field {field!r}")
    if problems:
        return problems
    if report["schema_version"] != SCHEMA:
        problems.append(f"{name}: unexpected schema_version {report['schema_version']!r}")
    if not isinstance(report["fixture_sha256"], str):
        problems.append(f"{name}.fixture_sha256: expected a string")
    for field in ("loss", "accuracy"):
        if not _is_number(report[field]):
            problems.append(f"{name}.{field}: expected a finite number")
    components = report["components"]
    if not isinstance(components, dict):
        problems.append(f"{name}.components: expected an object")
    else:
        for key, value in components.items():
            if not _is_number(value):
                problems.append(f"{name}.components.{key}: expected a finite number")
    for field in ("loss_per_position", "acc_per_position", "count_per_position"):
        value = report[field]
        if not isinstance(value, list) or not all(_is_number(item) for item in value):
            problems.append(f"{name}.{field}: expected a list of finite numbers")
    problems.extend(_validate_summary(
        report["logits"], f"{name}.logits", _REQUIRED_TENSOR_FIELDS, optional=("sha256",)
    ))
    gradients = report["gradients"]
    if not isinstance(gradients, dict):
        problems.append(f"{name}.gradients: expected an object")
    else:
        for parameter, entry in gradients.items():
            problems.extend(_validate_summary(
                entry, f"{name}.gradients.{parameter}", _REQUIRED_GRADIENT_FIELDS
            ))
    return problems


def _compare_value(name: str, reference, actual, *, rtol: float, atol: float) -> list[str]:
    if isinstance(reference, (int, float)) and isinstance(actual, (int, float)):
        if not math.isclose(float(reference), float(actual), rel_tol=rtol, abs_tol=atol):
            return [f"{name}: reference={reference!r} actual={actual!r}"]
        return []
    if isinstance(reference, list) and isinstance(actual, list):
        if name == "shape" or name.endswith(".shape"):
            if reference != actual:
                return [f"{name}: reference={reference!r} actual={actual!r}"]
            return []
        if len(reference) != len(actual):
            return [f"{name}: length {len(reference)} vs {len(actual)}"]
        mismatches = []
        for index, (ref_value, got_value) in enumerate(zip(reference, actual)):
            mismatches.extend(
                _compare_value(f"{name}[{index}]", ref_value, got_value, rtol=rtol, atol=atol)
            )
        return mismatches
    if isinstance(reference, dict) and isinstance(actual, dict):
        mismatches = []
        only_reference = sorted(set(reference) - set(actual))
        only_actual = sorted(set(actual) - set(reference))
        if only_reference or only_actual:
            mismatches.append(
                f"{name}: keys only in reference={only_reference}, "
                f"only in actual={only_actual}"
            )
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
    mismatches.extend(_validate_report(reference, "reference"))
    mismatches.extend(_validate_report(actual, "actual"))
    if mismatches:
        return {
            "ok": False,
            "rtol": rtol,
            "atol": atol,
            "mismatches": mismatches,
        }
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
        if args.reference:
            reference_path = Path(args.reference)
            if reference_path.resolve() == Path(args.output).resolve():
                raise ValueError("--output and --reference must be different files")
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
