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

"""Qwen3.6-35B-A3B native MoE MTP recipe, Plan and model identity."""

import json
from pathlib import Path

import pytest
import torch

from aspec.config.train_config import load_config
from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel
from aspec.models.draft.mtp import NativeMTPDraftModel
from aspec.planning import PlanCompileError, _resolve_target_family, compile_execution_plan
from aspec.training.mtp_trainer import MTPTrainer
from aspec.training.trainer_actor import _trainer_class_for_config
from tools import recipes

ROOT = Path(__file__).parents[1]
RECIPE = "configs/recipes/qwen3_6_35b_a3b_mtp.yaml"
DRAFT = "aspec/config/qwen3_6_35b_a3b_mtp_draft_config.json"


def test_qwen36_moe_mtp_recipe_plan_and_model_contract():
    config = load_config(str(ROOT / RECIPE), save_snapshot=False)
    plan = compile_execution_plan(config)
    assert _resolve_target_family("Qwen/Qwen3.6-35B-A3B") == "qwen3"
    assert plan.workload.objective["family"] == "mtp"
    assert plan.workload.objective["frozen_shared"] == ["embedding", "lm_head"]
    assert set(plan.workload.features["tensors"]) == {"hidden_states", "input_ids"}
    assert plan.workload.features["tensors"]["hidden_states"]["value_stage"] == "post_norm"
    args = plan.to_runtime_args()
    assert args.mtp_steps == 3 and args.freeze_lm_head
    assert args.inference_num_gpus == args.inference_num_gpus_per_engine == 2
    assert args.target_prefill_memory_optimized is False

    raw = json.loads((ROOT / DRAFT).read_text())
    cfg = AutoDraftModelConfig.from_dict(raw)
    assert cfg.native_config["model_type"] == "qwen3_5_moe_text"
    assert cfg.native_config["num_experts"] == 256
    assert _trainer_class_for_config(cfg) is MTPTrainer
    with torch.device("meta"):
        model = AutoEagle3DraftModel.from_config(cfg)
    assert isinstance(model, NativeMTPDraftModel)
    assert type(model.midlayer).__name__ == "Qwen3_5MoeDecoderLayer"


def test_qwen36_moe_mtp_fa4_fails_closed_at_plan_time():
    config = load_config(str(ROOT / RECIPE), save_snapshot=False)
    config.training.attention_backend = "fa4"
    with pytest.raises(PlanCompileError, match="head_dim=256 does not support FA4 backward"):
        compile_execution_plan(config)


def test_qwen36_moe_mtp_is_registered_as_a_release_recipe():
    entry = recipes.catalog()["native-mtp-moe"]
    assert entry == {
        "configs": [RECIPE],
        "model": "Qwen3.6-35B-A3B",
        "nodes": 1,
        "gpus": 3,
        "target_gpus": 2,
        "draft_gpus": 1,
        "native_only_export": True,
    }
