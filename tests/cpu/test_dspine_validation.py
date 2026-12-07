# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine one-step parity report helpers on CPU."""

import json

import pytest
import torch

from tools.validation.dspine_one_step_parity import (
    _assert_finite,
    build_fixture,
    compare_reports,
    load_fixture,
    main,
    run_fixture,
    save_fixture,
)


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


def test_cli_prepare_run_and_compare(tmp_path):
    fixture_path = tmp_path / "fixture.pt"
    report_path = tmp_path / "report.json"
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
    assert main([
        "compare",
        "--reference", str(report_path),
        "--report", str(report_path),
    ]) == 0
