# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for the from-logits fused CE dispatch."""

import pytest
import torch

from aspec.models.ops.fused_ce import ce_from_logits, use_fused_ce


def _logits(rows=64, vocab=4097):
    return torch.randn(rows, vocab, dtype=torch.bfloat16)


def test_cpu_logits_fall_back_to_reference():
    logits = _logits()
    targets = torch.zeros(logits.shape[0], dtype=torch.int64)
    assert not use_fused_ce(logits, targets)
    with pytest.raises((RuntimeError, ValueError)):
        ce_from_logits(logits, targets)


def test_contract_rejects_wrong_dtype_and_rows():
    targets = torch.zeros(64, dtype=torch.int64)
    assert not use_fused_ce(torch.randn(64, 4097), targets)
    assert not use_fused_ce(_logits(rows=63), torch.zeros(63, dtype=torch.int64))


def test_contract_rejects_wrong_targets_and_layout():
    logits = _logits()
    assert not use_fused_ce(logits, torch.zeros(64, dtype=torch.int32))
    assert not use_fused_ce(logits, torch.zeros(65, dtype=torch.int64))
    assert not use_fused_ce(logits[:, ::2], torch.zeros(64, dtype=torch.int64))
