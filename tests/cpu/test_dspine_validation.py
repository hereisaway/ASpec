# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine one-step parity report helpers on CPU."""

import json

import pytest
import torch

from tools.validation.dspine_one_step_parity import (
    SCHEMA,
    _assert_finite,
    _sha256_bytes,
    build_fixture,
    compare_reports,
    load_fixture,
    main,
    run_fixture,
    save_fixture,
)


def test_sha256_bytes_accepts_non_byte_native_dtypes():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        tensor = torch.arange(8, dtype=torch.float32).to(dtype)
        digest = _sha256_bytes(tensor)
        assert isinstance(digest, str) and len(digest) == 64
        assert digest == _sha256_bytes(tensor.clone())
        assert digest != _sha256_bytes(tensor.reshape(2, 4))
        if dtype != torch.float32:
            assert digest != _sha256_bytes(tensor.float())


def test_prepare_run_and_compare_are_deterministic(tmp_path):
    fixture = build_fixture(seed=7)
    first = run_fixture(fixture)
    second = run_fixture(fixture)

    assert torch.isfinite(torch.tensor(first["loss"]))
    assert first["loss"] == pytest.approx(second["loss"], abs=1e-6)
    assert first["components"]["dspine/loss"] == pytest.approx(
        second["components"]["dspine/loss"], abs=1e-6
    )
    assert first["gradients"]
    assert all(value["norm"] >= 0 for value in first["gradients"].values())
    assert 0.0 <= first["components"]["dspine/refinement_acc"] <= 1.0
    assert compare_reports(first, second)["ok"]

    changed = json.loads(json.dumps(second))
    changed["loss"] += 1.0
    result = compare_reports(first, changed)
    assert not result["ok"]
    assert any("loss" in mismatch for mismatch in result["mismatches"])


def test_compare_rejects_a_different_fixture():
    first = run_fixture(build_fixture(seed=1))
    second = run_fixture(build_fixture(seed=2))
    result = compare_reports(first, second)
    assert not result["ok"]
    assert "fixture_sha256 differs" in result["mismatches"]


def test_compare_rejects_missing_and_per_position_mismatches():
    fixture = build_fixture(seed=9)
    reference = run_fixture(fixture)
    missing = json.loads(json.dumps(reference))
    missing["gradients"] = {}
    result = compare_reports(reference, missing)
    assert not result["ok"]
    assert any("gradients" in mismatch for mismatch in result["mismatches"])

    shifted = json.loads(json.dumps(reference))
    shifted["loss_per_position"][-1] += 1.0
    result = compare_reports(reference, shifted)
    assert not result["ok"]
    assert any("loss_per_position" in mismatch for mismatch in result["mismatches"])

    shortened = json.loads(json.dumps(reference))
    shortened["acc_per_position"] = shortened["acc_per_position"][:-1]
    result = compare_reports(reference, shortened)
    assert not result["ok"]
    assert any("length" in mismatch for mismatch in result["mismatches"])


def test_non_finite_measurements_are_rejected():
    report = {"loss": 1.0, "logits": {"mean": float("inf")}}
    with pytest.raises(ValueError, match="non-finite"):
        _assert_finite(report)


def test_load_fixture_uses_safe_weights_only_unpickling(tmp_path):
    fixture = build_fixture(seed=11)
    path = tmp_path / "fixture.pt"
    save_fixture(fixture, path)
    loaded = load_fixture(path)
    assert loaded["schema_version"] == SCHEMA
    assert torch.equal(loaded["anchors"], fixture["anchors"])


def test_compare_rejects_empty_and_malformed_reports():
    empty = {}
    result = compare_reports(empty, empty)
    assert not result["ok"]
    assert any("empty" in mismatch for mismatch in result["mismatches"])

    missing = {key: value for key, value in _valid_report().items()
               if key not in ("loss", "components")}
    result = compare_reports(_valid_report(), missing)
    assert not result["ok"]
    assert any("missing required field" in mismatch for mismatch in result["mismatches"])

    wrong_schema = dict(_valid_report(), schema_version="wrong")
    result = compare_reports(_valid_report(), wrong_schema)
    assert not result["ok"]
    assert any("schema_version" in mismatch for mismatch in result["mismatches"])


def test_compare_requires_nested_gradient_fields_on_both_sides():
    reference = _valid_report()
    reference["gradients"] = {"p": {"shape": [1], "norm": 1.0, "mean": 0.0, "abs_sum": 1.0}}

    empty_entry = json.loads(json.dumps(reference))
    empty_entry["gradients"]["p"] = {}
    result = compare_reports(reference, empty_entry)
    assert not result["ok"]
    assert any("gradients.p" in mismatch for mismatch in result["mismatches"])

    missing_field = json.loads(json.dumps(reference))
    missing_field["gradients"]["p"].pop("norm")
    result = compare_reports(missing_field, json.loads(json.dumps(missing_field)))
    assert not result["ok"]
    assert any("norm" in mismatch for mismatch in result["mismatches"])


def test_compare_handles_optional_fields_symmetrically():
    reference = _valid_report()
    reference["gradients"] = {}
    actual = json.loads(json.dumps(reference))
    assert compare_reports(reference, actual)["ok"]

    asymmetric = json.loads(json.dumps(reference))
    asymmetric["logits"]["sha256"] = "abc"
    result = compare_reports(reference, asymmetric)
    assert not result["ok"]

    one_sided_grad = _valid_report()
    one_sided_grad["gradients"] = {"p": {"shape": [1], "norm": 1.0, "mean": 0.0, "abs_sum": 1.0}}
    result = compare_reports(reference, one_sided_grad)
    assert not result["ok"]
    assert any("gradients: keys" in mismatch for mismatch in result["mismatches"])


def _valid_report() -> dict:
    return {
        "schema_version": SCHEMA,
        "fixture_sha256": "abc123",
        "loss": 1.0,
        "accuracy": 0.5,
        "components": {"dspine/loss": 1.0},
        "loss_per_position": [0.5, 0.5],
        "acc_per_position": [0.5, 0.5],
        "count_per_position": [1.0, 1.0],
        "logits": {"shape": [1], "dtype": "torch.float32", "mean": 0.0,
                   "std": 1.0, "abs_sum": 1.0},
        "gradients": {},
    }


def test_compare_requires_exact_shape_and_tolerates_measurements():
    reference = _valid_report()
    changed_shape = json.loads(json.dumps(reference))
    changed_shape["logits"]["shape"] = [1025]
    result = compare_reports(reference, changed_shape)
    assert not result["ok"]
    assert any("logits.shape" in mismatch for mismatch in result["mismatches"])

    gradient_shape = json.loads(json.dumps(reference))
    gradient_shape["gradients"] = {
        "p": {"shape": [1], "norm": 1.0, "mean": 0.0, "abs_sum": 1.0}
    }
    changed_gradient_shape = json.loads(json.dumps(gradient_shape))
    changed_gradient_shape["gradients"]["p"]["shape"] = [2]
    result = compare_reports(gradient_shape, changed_gradient_shape)
    assert not result["ok"]
    assert any("gradients.p.shape" in mismatch for mismatch in result["mismatches"])

    near = json.loads(json.dumps(reference))
    near["logits"]["mean"] += 1e-5
    assert compare_reports(reference, near)["ok"]


def test_compare_succeeds_for_valid_reports_with_and_without_backward():
    fixture = build_fixture(seed=5)
    with_grad = run_fixture(fixture, backward=True)
    no_grad = run_fixture(fixture, backward=False)
    assert with_grad["gradients"]
    assert no_grad["gradients"] == {}
    assert compare_reports(with_grad, with_grad)["ok"]
    assert compare_reports(no_grad, no_grad)["ok"]


def test_compare_rejects_missing_parameter_names_and_per_position_values():
    fixture = build_fixture(seed=9)
    reference = run_fixture(fixture)
    missing_name = json.loads(json.dumps(reference))
    missing_name["gradients"].pop(next(iter(missing_name["gradients"])))
    result = compare_reports(reference, missing_name)
    assert not result["ok"]
    assert any("gradients" in mismatch for mismatch in result["mismatches"])

    shifted = json.loads(json.dumps(reference))
    shifted["loss_per_position"][-1] += 1.0
    result = compare_reports(reference, shifted)
    assert not result["ok"]
    assert any("loss_per_position" in mismatch for mismatch in result["mismatches"])


def test_run_rejects_train_mode_with_replacement_enabled():
    fixture = build_fixture(seed=4)
    fixture["mode"] = "train"
    fixture["config"]["dspine_config"]["replacement_probability"] = 0.5
    with pytest.raises(ValueError, match="replacement-off"):
        run_fixture(fixture)

    fixture["mode"] = "train"
    fixture["config"]["dspine_config"]["replacement_probability"] = 0.0
    report = run_fixture(fixture)
    assert report["fixture_mode"] == "train"
    assert report["gradients"]


def test_train_mode_guard_uses_scheduled_replacement():
    fixture = build_fixture(seed=4)
    fixture["mode"] = "train"
    fixture["config"]["dspine_config"].pop("replacement_probability")
    fixture["global_step"] = 0
    fixture["total_steps"] = 1
    with pytest.raises(ValueError, match="replacement-off"):
        run_fixture(fixture)

    fixture["config"]["dspine_config"]["replacement_probability"] = 0.5
    fixture["global_step"] = 50
    fixture["total_steps"] = 100
    report = run_fixture(fixture)
    assert report["fixture_mode"] == "train"


def test_cli_prepare_run_and_compare(tmp_path):
    fixture_path = tmp_path / "fixture.pt"
    report_path = tmp_path / "report.json"
    reference_path = tmp_path / "reference.json"
    assert main(["prepare", "--output", str(fixture_path), "--seed", "3"]) == 0
    fixture = load_fixture(fixture_path)
    save_fixture(fixture, tmp_path / "fixture-roundtrip.pt")
    assert main([
        "run",
        "--fixture", str(fixture_path),
        "--output", str(report_path),
        "--device", "cpu",
    ]) == 0
    assert json.loads(report_path.read_text())["schema_version"]
    reference_path.write_text(report_path.read_text())
    assert main([
        "compare",
        "--reference", str(reference_path),
        "--report", str(report_path),
    ]) == 0

    original_bytes = reference_path.read_bytes()
    with pytest.raises(ValueError, match="must be different files"):
        main([
            "run",
            "--fixture", str(fixture_path),
            "--output", str(reference_path),
            "--reference", str(reference_path),
            "--device", "cpu",
        ])
    assert reference_path.read_bytes() == original_bytes
