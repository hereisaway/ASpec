# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine integration contracts: registration, Plan, dispatch, replay and resume."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aspec.config.draft_algorithm import draft_model_semantics, resolve_draft_algorithm
from aspec.config.train_config import load_config
from aspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel
from aspec.models.dspine import DSpineModel
from aspec.planning import (
    PlanCompileError,
    _load_draft_descriptor,
    _runtime_values,
    compile_execution_plan,
)
from aspec.training import dflash_trainer as dflash_trainer_module
from aspec.training import dspine_trainer as dspine_trainer_module
from aspec.training.checkpoint import (
    _logical_training_topology,
    _validate_exact_resume_topology,
)
from aspec.training.dflash_trainer import DFlashTrainer
from aspec.training.dspine_trainer import DSpineTrainer
from aspec.training.trainer import Trainer
from aspec.training.trainer_actor import _trainer_class_for_config

_REPO_ROOT = Path(__file__).parents[2]
_EXAMPLE = _REPO_ROOT / "configs" / "examples" / "dspine_qwen3_8b_4k_tcp.yaml"
_DRAFT_JSON = _REPO_ROOT / "aspec" / "config" / "dspine_qwen3_8b_draft_config.json"

_ILLEGAL_OVERRIDES = [
    ("training.dflash_packing=true", PlanCompileError),
    ("training.draft_context_parallel_size=2", NotImplementedError),
    ("training.attention_backend=sdpa", PlanCompileError),
    ("training.attention_backend=fa4", PlanCompileError),
    ("training.attention_backend=cudnn_flex_attention", PlanCompileError),
    ("training.compile_model=true", PlanCompileError),
    ("training.dflash_loss_objective=dpace", PlanCompileError),
    ("training.dflash_ce_loss_alpha=0.5", PlanCompileError),
    ("training.dflash_l1_loss_alpha=0.1", PlanCompileError),
    ("training.dflash_block_size=8", PlanCompileError),
    ("inference.store_last_hidden_states=false", PlanCompileError),
]


def _tiny_config(**overrides):
    raw = dict(
        architectures=["DSpineDraftModel"], model_type="dspine",
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
        target_hidden_size=16, target_num_hidden_layers=4, target_layer_ids=[1],
        num_target_layers=1, mask_token_id=31, max_position_embeddings=128,
        block_size=5, is_causal=True,
        dspine_config={
            "transfer_rank": 8,
            "message_size": 8,
            "top_k": 4,
            "alignment_warmup_steps": 0,
            "replacement_layers": 1,
            "replacement_probability": 0.0,
        },
    )
    raw.update(overrides)
    return AutoDraftModelConfig.from_dict(raw)


def _fake_qwen_target(tmp_path):
    target = tmp_path / "Qwen3-8B-test"
    target.mkdir()
    (target / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 4096,
        "vocab_size": 151936,
        "num_hidden_layers": 36,
        "max_position_embeddings": 40960,
    }), encoding="utf-8")
    return target


def _config(tmp_path, *overrides):
    args = [f"model.target_model_path={_fake_qwen_target(tmp_path)}", *overrides]
    return load_config(config_path=str(_EXAMPLE), cli_args=args), args


def test_registration_resolves_dspine():
    assert resolve_draft_algorithm({"architectures": ["DSpineDraftModel"]}) == "dspine"
    shipped = AutoDraftModelConfig.from_file(str(_DRAFT_JSON))
    assert isinstance(shipped, DSpineConfig)
    assert shipped.block_size == 16
    assert shipped.is_causal is True
    assert shipped.target_layer_ids == [1, 9, 17, 25, 33]
    assert shipped.dspine_config["top_k"] == 16

    tiny = _tiny_config()
    model = AutoEagle3DraftModel.from_config(tiny)
    assert isinstance(model, DSpineDraftModel)
    assert _trainer_class_for_config(tiny) is DSpineTrainer
    semantics = draft_model_semantics(tiny)
    assert semantics["architectures"] == ["DSpineDraftModel"]
    assert semantics["is_causal"] is True
    assert semantics["block_size"] == 5
    assert semantics["dspine_config"]["transfer_rank"] == 8


def test_plan_compiles_with_dspine_objective(tmp_path):
    config, args = _config(tmp_path)
    plan = compile_execution_plan(config, config_path=str(_EXAMPLE), cli_args=args).to_dict()
    draft = plan["workload"]["models"]["draft"]
    assert draft["family"] == "dspine"
    assert draft["attention"]["draft_block_attention"] == "causal"
    objective = plan["workload"]["objective"]
    assert objective["loss"] == "dspine_backbone_refinement_alignment"
    assert objective["block_size"] == 16
    assert objective["prediction_start"] == 1
    assert objective["teacher_feature"] == "last_hidden_states"
    assert objective["ce_loss_alpha"] == 1.0
    assert objective["l1_loss_alpha"] == 0.0
    assert objective["frozen_parts"] == ["target_lm_head"]
    assert objective["dspine"]["transfer_rank"] == 1024
    features = plan["workload"]["features"]
    assert features["aux_hidden_state_layers"] == [1, 9, 17, 25, 33]
    assert "last_hidden_states" in features["tensors"]
    attention = next(
        item for item in plan["capabilities"] if item["name"] == "draft_attention_execution"
    )
    assert attention["requirement"] == "required"

    runtime = _runtime_values(config, _load_draft_descriptor(config))
    assert runtime["draft_algorithm"] == "dspine"
    assert runtime["dflash_ce_loss_alpha"] == 1.0
    assert runtime["dflash_l1_loss_alpha"] == 0.0


def test_plan_rejects_dspine_hidden_width_mismatch(tmp_path):
    raw = json.loads(_DRAFT_JSON.read_text())
    raw["target_hidden_size"] = 2048
    config_path = tmp_path / "dspine_bad_hidden.json"
    config_path.write_text(json.dumps(raw))
    args = [
        f"model.target_model_path={_fake_qwen_target(tmp_path)}",
        f"model.draft_model_config={config_path}",
    ]
    with pytest.raises(PlanCompileError, match="hidden_size"):
        config = load_config(config_path=str(_EXAMPLE), cli_args=args)
        compile_execution_plan(config, config_path=str(_EXAMPLE), cli_args=args)


@pytest.mark.parametrize("override, error", _ILLEGAL_OVERRIDES)
def test_plan_rejects_unsupported_dspine_combinations(tmp_path, override, error):
    target = f"model.target_model_path={_fake_qwen_target(tmp_path)}"
    args = [target, override]
    with pytest.raises(error):
        config = load_config(config_path=str(_EXAMPLE), cli_args=args)
        compile_execution_plan(config, config_path=str(_EXAMPLE), cli_args=args)


def _trainer_args():
    return SimpleNamespace(
        draft_algorithm="dspine", draft_model_config_obj=_tiny_config(), world_size=2,
        dflash_block_size=5, dflash_num_anchors=2, dflash_num_target_layers=1,
        dflash_loss_objective="decay", dflash_dpace_alpha=0.5,
        dflash_loss_decay_gamma=7.0, dflash_ce_loss_alpha=1.0, dflash_l1_loss_alpha=0.0,
        anchor_sampling_scope="row", deterministic_anchor_sampling=False,
        max_seq_length=128, micro_batch_size=1, draft_accumulation_steps=1,
        max_grad_norm=1.0, seed=42, draft_context_parallel_size=1,
        training_num_nodes=1, training_num_gpus_per_node=2,
        attention_backend="flex_attention", fsdp_strategy="REPLICATE",
        sp_ulysses_size=1, sp_ring_size=1, lr_total_steps=100, num_train_steps=8,
    )


def _mount_trainer(monkeypatch, args):
    def base_init(self, args):
        self.args = args
        self.block_size = args.dflash_block_size
        self.num_anchors = args.dflash_num_anchors
        self.num_target_layers = args.dflash_num_target_layers
        self.loss_objective = args.dflash_loss_objective
        self.dpace_alpha = args.dflash_dpace_alpha
        self.loss_decay_gamma = args.dflash_loss_decay_gamma
        self.ce_loss_alpha = args.dflash_ce_loss_alpha
        self.l1_loss_alpha = args.dflash_l1_loss_alpha
        self.dp_rank = 0
        self._anchor_slot_offset = 1

    monkeypatch.setattr(DFlashTrainer, "__init__", base_init)
    return DSpineTrainer(args)


def test_trainer_constructor_propagates_dspine_objective(monkeypatch):
    args = _trainer_args()
    trainer = _mount_trainer(monkeypatch, args)
    wrapper = trainer._build_training_wrapper(DSpineDraftModel(_tiny_config()))
    assert isinstance(wrapper, DSpineModel)
    assert wrapper.block_size == 5
    assert wrapper.loss_decay_gamma == 7.0
    assert wrapper.uses_target_hidden_states is True
    assert trainer._anchor_slot_offset == wrapper.prediction_start

    objective = _logical_training_topology(args, 2)["training_objective"]
    assert objective["loss"] == "dspine_backbone_refinement_alignment"
    assert objective["dspine"]["transfer_rank"] == 8

    trainer.block_size = 4
    with pytest.raises(ValueError, match="block_size"):
        trainer._build_draft_model(_tiny_config())
    trainer.block_size = 5
    trainer.num_target_layers = 2
    with pytest.raises(ValueError, match="num_target_layers"):
        trainer._build_draft_model(_tiny_config())


def test_alignment_prepass_pools_window_and_restores_rng(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    trainer.draft_model = SimpleNamespace(
        config=SimpleNamespace(dspine_config={"alignment_weight": 0.5})
    )
    ce_values = iter([2.0, 3.0])
    denominators = iter([4.0, 6.0])
    calls = []

    def fake_forward(batch, *, anchor_seed=None):
        calls.append((torch.is_grad_enabled(), anchor_seed))
        torch.rand(1)
        return (
            None, None, None, None, None,
            {"dspine/backbone_ce": (
                torch.tensor(next(ce_values)),
                torch.tensor(next(denominators)),
            )},
            None,
        )

    trainer._forward = fake_forward
    batches = [{"row": 0}, {"row": 1}]
    torch.manual_seed(7)
    before = torch.get_rng_state().clone()
    prepared = trainer._prepare_train_window(iter(batches), step=5, num_batches=2)
    assert prepared == batches
    torch.testing.assert_close(torch.get_rng_state(), before)
    assert all(not grad for grad, _ in calls)
    torch.testing.assert_close(
        trainer._window_alignment_ce, torch.tensor((2.0 + 3.0) / (4.0 + 6.0))
    )
    kwargs = trainer._model_forward_kwargs()
    assert kwargs["global_step"] == 5
    assert kwargs["total_steps"] == 100
    torch.testing.assert_close(kwargs["alignment_ce"], trainer._window_alignment_ce)


def test_alignment_prepass_is_skipped_without_alignment_weight(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    trainer.draft_model = SimpleNamespace(
        config=SimpleNamespace(dspine_config={"alignment_weight": 0.0})
    )
    calls = []
    trainer._forward = lambda *args, **kwargs: calls.append(args)
    batches = [{"row": 0}]
    assert trainer._prepare_train_window(iter(batches), step=0, num_batches=1) == batches
    assert not calls
    assert trainer._window_alignment_ce is None


def test_transfer_space_syncs_optimizer_masters(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    weight = torch.nn.Parameter(torch.ones(2, 2))
    readout = SimpleNamespace(weight=weight)
    master = torch.zeros(2, 2)
    trainer.draft_model = SimpleNamespace(
        transfer_ready=torch.ones(1, dtype=torch.bool),
        injection=SimpleNamespace(readouts=[readout]),
    )
    trainer.optimizer = SimpleNamespace(
        model_params=[weight], fp32_params=[master]
    )
    trainer._sync_transfer_masters()
    torch.testing.assert_close(master, torch.ones(2, 2))


def test_prepare_window_copies_leased_batches_and_releases(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    trainer.draft_model = SimpleNamespace(
        config=SimpleNamespace(dspine_config={"alignment_weight": 0.0})
    )

    order = []
    monkeypatch.setattr(
        dspine_trainer_module,
        "_synchronize_cuda_tensor_devices",
        lambda values: order.append(("sync", list(values))),
    )

    class Lease:
        def __init__(self):
            self.released = False

        def release(self):
            self.released = True
            order.append(("release", None))

    lease = Lease()
    tensor = torch.arange(4)
    batch = {"tensor": tensor, "_mooncake_p2p_receive_lease": lease}
    prepared = trainer._prepare_train_window(iter([batch]), step=0, num_batches=1)
    assert lease.released is True
    assert [entry[0] for entry in order] == ["sync", "release"]
    assert "_mooncake_p2p_receive_lease" not in batch
    assert "_mooncake_p2p_receive_lease" not in prepared[0]
    assert prepared[0]["tensor"].data_ptr() != tensor.data_ptr()
    torch.testing.assert_close(prepared[0]["tensor"], tensor)


def test_alignment_window_statistic_reduces_across_dp(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    monkeypatch.setattr(dspine_trainer_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dspine_trainer_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dspine_trainer_module.dist, "get_world_size", lambda group=None: 2
    )
    calls = []

    def fake_all_reduce(packed, op=None, group=None):
        calls.append((op, group))
        packed.add_(torch.tensor([12.0, 4.0]))

    monkeypatch.setattr(dspine_trainer_module.dist, "all_reduce", fake_all_reduce)
    ce_sum, denominator_sum = trainer._reduce_window_statistic(
        torch.tensor(2.0), torch.tensor(2.0)
    )
    torch.testing.assert_close(ce_sum, torch.tensor(14.0))
    torch.testing.assert_close(denominator_sum, torch.tensor(6.0))
    torch.testing.assert_close(ce_sum / denominator_sum, torch.tensor(14.0 / 6.0))
    assert calls == [(dspine_trainer_module.dist.ReduceOp.SUM, None)]


def test_prepass_timing_is_deferred_and_skipped_without_perf():
    class Event:
        def __init__(self, milliseconds):
            self.milliseconds = milliseconds
            self.calls = 0

        def elapsed_time(self, other):
            self.calls += 1
            return self.milliseconds

    start = Event(200.0)
    fake = SimpleNamespace(
        _pending_prepass_events=(start, Event(0.0)),
        _window_prepass_seconds=0.0,
    )
    assert Trainer._finalize_prepass_timing(fake, True, 5.0) == pytest.approx(4.8)
    assert fake._window_prepass_seconds == pytest.approx(0.2)
    assert start.calls == 1
    assert Trainer._finalize_prepass_timing(fake, True, 5.0) == 5.0

    class IncompleteEvent:
        def elapsed_time(self, other):
            raise AssertionError("event timing must not be read without perf")

    fake = SimpleNamespace(
        _pending_prepass_events=(IncompleteEvent(), IncompleteEvent()),
        _window_prepass_seconds=0.0,
    )
    assert Trainer._finalize_prepass_timing(fake, False, 3.0) == 3.0


@pytest.mark.parametrize("perf", [True, False])
def test_train_core_defers_prepass_timing_until_sync(monkeypatch, perf):
    class FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return 100.0

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    trainer = SimpleNamespace()
    trainer.model = SimpleNamespace(train=lambda: None)
    trainer.prof = SimpleNamespace(iterate_train_actor=lambda iterator: iterator)
    trainer.data_fetcher = iter([{"batch": 0}, {"batch": 1}])
    trainer._iter_batches_from_queue = lambda num_batches: iter(
        [{"batch": 0}, {"batch": 1}]
    )
    trainer._enable_perf_metrics = perf
    trainer._work_lifecycle_enabled = False
    trainer._committed_work_by_step = {}
    trainer.global_step = 0

    def prepare(batches, step, num_batches):
        trainer._prepass_events = (FakeEvent(), FakeEvent())
        return list(batches)

    trainer._prepare_train_window = prepare
    trainer._train_step = lambda **kwargs: {
        "_fwd_events": (FakeEvent(), FakeEvent()),
        "_bwd_events": (FakeEvent(), FakeEvent()),
    }
    trainer._maybe_dump = lambda *args, **kwargs: None
    trainer.optimizer = SimpleNamespace(step=lambda: torch.tensor(0.0))
    trainer._after_optimizer_step = lambda *args, **kwargs: None
    trainer._aggregate_metrics = lambda *args, **kwargs: {}
    trainer._finalize_prepass_timing = (
        lambda perf, data_time: Trainer._finalize_prepass_timing(
            trainer, perf, data_time
        )
    )

    Trainer._train_core_from_queue(trainer, step=0, num_batches=2)
    expected_seconds = 0.1 if perf else 0.0
    assert trainer._window_prepass_seconds == pytest.approx(expected_seconds)
    assert trainer._pending_prepass_events is None


def test_loss_component_reducer_keeps_tiny_positive_weight(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    weight = torch.exp(torch.tensor(-16.0))
    steps = [
        {"dspine/refinement_ce": (torch.tensor(2.0) * weight, weight.clone())}
    ]
    reduced = trainer._reduce_loss_components(steps, "train/")
    assert reduced["train/dspine/refinement_ce"] == pytest.approx(2.0, rel=1e-5)


def test_eval_log_uses_final_objective(monkeypatch):
    logs = []
    monkeypatch.setattr(dflash_trainer_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dflash_trainer_module.logger, "info", logs.append)
    fake = SimpleNamespace()
    fake._eval_cache = [{"x": 1}]
    fake.args = SimpleNamespace(micro_batch_size=1)
    fake.model = SimpleNamespace(eval=lambda: None, train=lambda: None)
    fake._eval_collator = lambda chunk: {"x": 1}
    fake.eval_forward = lambda batch: {}
    fake._aggregate_eval_metrics = lambda all_metrics: {
        "eval/avg_loss": 1.75,
        "eval/avg_acc": 0.5,
        "eval/simulated_acc_len": 2.0,
    }
    fake._prediction_metric_prefix = lambda: ""
    DFlashTrainer.eval_from_cache(fake)
    assert any("loss=1.7500" in message for message in logs)
    assert any("sim_acc_len=2.00" in message for message in logs)
    assert not any("loss=0.0000" in message for message in logs)


def test_eval_log_reads_suffix_acceptance_length(monkeypatch):
    logs = []
    monkeypatch.setattr(dflash_trainer_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dflash_trainer_module.logger, "info", logs.append)
    fake = SimpleNamespace()
    fake._eval_cache = [{"x": 1}]
    fake.args = SimpleNamespace(micro_batch_size=1)
    fake.model = SimpleNamespace(eval=lambda: None, train=lambda: None)
    fake._eval_collator = lambda chunk: {"x": 1}
    fake.eval_forward = lambda batch: {}
    fake._aggregate_eval_metrics = lambda all_metrics: {
        "eval/avg_loss": 1.75,
        "eval/avg_acc": 0.5,
        "eval/suffix_simulated_acc_len": 3.5,
    }
    fake._prediction_metric_prefix = lambda: "suffix_"
    DFlashTrainer.eval_from_cache(fake)
    assert any("suffix_sim_acc_len=3.50" in message for message in logs)


def test_dspine_loss_components_pool_like_the_objective(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    steps = [
        {
            "dspine/loss": (torch.tensor(4.0), torch.tensor(2.0)),
            "dspine/backbone_ce": (torch.tensor(6.0), torch.tensor(4.0)),
        },
        {
            "dspine/loss": (torch.tensor(8.0), torch.tensor(2.0)),
            "dspine/backbone_ce": (torch.tensor(6.0), torch.tensor(4.0)),
        },
    ]
    reduced = trainer._reduce_loss_components(steps, "train/")
    assert reduced["train/dspine/loss"] == pytest.approx(3.0)
    assert reduced["train/dspine/backbone_ce"] == pytest.approx(1.5)


def test_dspine_eval_reports_held_out_refinement_accuracy(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    steps = [
        {"dspine/refinement_acc": (torch.tensor(3.0), torch.tensor(4.0))},
        {"dspine/refinement_acc": (torch.tensor(1.0), torch.tensor(2.0))},
    ]
    reduced = trainer._reduce_loss_components(steps, "eval/")
    assert reduced["eval/dspine/refinement_acc"] == pytest.approx(4.0 / 6.0)


def test_dspine_metrics_use_the_optimized_objective(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    monkeypatch.setattr(
        DFlashTrainer,
        "_aggregate_metrics",
        lambda self, all_step_metrics, step, *, grad_norm=None: {
            "train/dspine/loss": 2.5,
            "perf/forward_time": 1.0,
        },
    )
    monkeypatch.setattr(
        DFlashTrainer,
        "_aggregate_eval_metrics",
        lambda self, all_step_metrics: {"eval/dspine/loss": 1.5},
    )
    trainer._window_prepass_seconds = 0.25
    metrics = trainer._aggregate_metrics([], 0, grad_norm=None)
    assert metrics["train/avg_loss"] == 2.5
    assert metrics["perf/forward_time"] == pytest.approx(1.25)
    assert metrics["perf/prepass_time"] == pytest.approx(0.25)
    assert trainer._aggregate_eval_metrics([])["eval/avg_loss"] == 1.5


def test_dspine_eval_logs_held_out_components(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    logs = []
    monkeypatch.setattr(dspine_trainer_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        dspine_trainer_module.logger,
        "info",
        lambda message, *args: logs.append(message % args if args else message),
    )
    monkeypatch.setattr(
        DFlashTrainer,
        "_aggregate_eval_metrics",
        lambda self, all_step_metrics: {
            "eval/dspine/loss": 1.5,
            "eval/dspine/backbone_ce": 2.0,
            "eval/dspine/refinement_ce": 0.5,
            "eval/dspine/alignment_loss": 0.25,
            "eval/dspine/backbone_acc": 0.5,
            "eval/dspine/refinement_acc": 0.25,
            "eval/simulated_acc_len": 1.5,
        },
    )
    metrics = trainer._aggregate_eval_metrics([])
    assert metrics["eval/avg_loss"] == 1.5
    assert any(
        "dspine eval" in message
        and "backbone_ce=2.0000" in message
        and "refinement_acc=0.2500" in message
        for message in logs
    )


def test_dspine_eval_log_uses_prediction_prefix(monkeypatch):
    trainer = _mount_trainer(monkeypatch, _trainer_args())
    logs = []
    monkeypatch.setattr(dspine_trainer_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        dspine_trainer_module.logger,
        "info",
        lambda message, *args: logs.append(message % args if args else message),
    )
    monkeypatch.setattr(
        DSpineTrainer,
        "_prediction_metric_prefix",
        lambda self: "suffix_",
    )
    monkeypatch.setattr(
        DFlashTrainer,
        "_aggregate_eval_metrics",
        lambda self, all_step_metrics: {
            "eval/dspine/loss": 1.0,
            "eval/suffix_simulated_acc_len": 2.5,
        },
    )
    trainer._aggregate_eval_metrics([])
    assert any("sim_acc_len=2.50" in message for message in logs)


@pytest.mark.parametrize(
    "missing",
    ["empty", "dspine", "dspine_total_steps", "loss", "is_causal", "dspine_config"],
)
def test_exact_resume_rejects_incomplete_dspine_topology(missing):
    args = _trainer_args()
    topology = json.loads(json.dumps(_logical_training_topology(args, 2)))
    if missing == "empty":
        topology = {}
    elif missing in {"dspine", "dspine_total_steps", "loss"}:
        del topology["training_objective"][missing]
    else:
        del topology["draft_model_semantics"][missing]
    with pytest.raises(RuntimeError, match="complete DSpine training_topology"):
        _validate_exact_resume_topology(
            args, {"world_size": 2, "training_topology": topology}
        )


def test_exact_resume_requires_topology_for_dspine():
    args = _trainer_args()
    with pytest.raises(RuntimeError, match="training_topology for DSpine"):
        _validate_exact_resume_topology(args, {"world_size": 2})


def test_checkpoint_topology_pins_dspine_objective():
    args = _trainer_args()
    current = _logical_training_topology(args, 2)
    objective = current["training_objective"]
    assert objective["loss"] == "dspine_backbone_refinement_alignment"
    assert objective["dspine"]["alignment_weight"] == 0.5
    assert objective["dspine_total_steps"] == 100
    assert objective["block_size"] == 5
    assert objective["loss_decay_gamma"] == 7.0
    assert current["draft_model_semantics"]["is_causal"] is True
    assert current["draft_model_semantics"]["dspine_config"]["transfer_rank"] == 8
    assert current["draft_attention_policy"]["draft_block_attention"] == "causal"

    metadata = {"world_size": 2, "training_topology": json.loads(json.dumps(current))}
    _validate_exact_resume_topology(args, metadata)
    changed = json.loads(json.dumps(metadata))
    changed["training_topology"]["training_objective"]["dspine"]["transfer_rank"] = 4
    with pytest.raises(RuntimeError):
        _validate_exact_resume_topology(args, changed)
    changed = json.loads(json.dumps(metadata))
    changed["training_topology"]["training_objective"]["dspine_total_steps"] = 50
    with pytest.raises(RuntimeError):
        _validate_exact_resume_topology(args, changed)
