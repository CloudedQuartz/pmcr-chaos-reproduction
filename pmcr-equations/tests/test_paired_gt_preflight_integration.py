"""CPU-only integration tests for paired-gt-v1 preflight hardening.

The fixtures are tiny synthetic models and archives.  No real model, weights,
clinical episode arrays, XPU allocation or held-out artifact is used.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from datetime import UTC, datetime, timedelta
from pathlib import Path

import torch
from torch import nn

# Preload shared dependencies before the temporary import namespace.
from equation_pmcr import (  # noqa: F401
    cli,
    factory,
    losses,
    protocol,
    registry,
    safety,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "paired-gt-v1"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, EXP / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_experiment_modules():
    path_before = list(sys.path)
    modules_before = dict(sys.modules)
    try:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(EXP))
        for name in ("paired_gt_adapted_pcm", "paired_gt_precision_policy"):
            sys.modules.pop(name, None)
        return (
            _load("plan", "plan.py"),
            _load("training", "training.py"),
            _load("preflight", "preflight.py"),
            _load("paired_gt_preflight_run", "run.py"),
        )
    finally:
        sys.path[:] = path_before
        for name in tuple(sys.modules):
            if name not in modules_before:
                del sys.modules[name]
        sys.modules.update(modules_before)


pg_plan, pg_training, pg_preflight, pg_run = _load_experiment_modules()


# --------------------------------------------------------------------------- #
# Synthetic fixtures                                                          #
# --------------------------------------------------------------------------- #


class FakeSolver:
    def __init__(self, metrics: dict) -> None:
        self.last_metrics = metrics


class TinyPCM(nn.Module):
    def __init__(self, solver_metrics: dict | None = None) -> None:
        super().__init__()
        self.mb = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.transport = nn.Parameter(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        self.register_buffer("reference", torch.tensor([[0.5, 0.6], [0.7, 0.8]]))
        self.transport_solver = FakeSolver(
            solver_metrics
            if solver_metrics is not None
            else {
                "failure": "invalid_input",
                "accepted": False,
                "max_castback_l1": float("nan"),
                "marginal_diagnostics": {"row_sum": float("inf")},
            }
        )


class TinyModel(nn.Module):
    def __init__(self, solver_metrics: dict | None = None) -> None:
        super().__init__()
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = nn.Module()
        self.few_shot_seg.encoder.encoder = nn.Linear(48, 4)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.bn = nn.BatchNorm1d(4)
        self.few_shot_seg.encoder.pcm = TinyPCM(solver_metrics)
        self.forward_calls = 0

    @property
    def pcm(self):
        return getattr(self.few_shot_seg.encoder, "pcm", None)

    def export_upstream_state(self):
        return {
            "encoder.weight": self.few_shot_seg.encoder.encoder.weight,
            "encoder.bias": self.few_shot_seg.encoder.encoder.bias,
            "cls_unit.weight": self.few_shot_seg.cls_unit.weight,
        }

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        height, width = support.shape[-2:]
        z = self.few_shot_seg.encoder.encoder(support.reshape(1, -1))
        z = self.bn(torch.cat([z, z], dim=0))[:1]
        logits = z.view(1, 4, 1, 1).expand(-1, -1, height, width)
        latent = torch.zeros((1, height, width), dtype=torch.bool)
        latent.reshape(-1)[0] = True
        pcm = self.pcm
        loss = (pcm.mb - pcm.reference).square().sum()
        return {
            "logits": logits,
            "loss_be": loss,
            "pcm": {
                "loss_be": loss,
                "mb": pcm.mb,
                "reference": pcm.reference,
                "transport": pcm.transport,
                "diagnostics": {
                    "transport_loss": pcm.transport,
                    "rank": 1,
                    "support_foreground_pixels": 1,
                    "normalizer_name": "squared-score-energy",
                    "svd_fn_name": "live_cpu64_native_svd",
                    "transport_for_loss_name": "transport_identity",
                },
            },
            "features": {"latent_mask": latent},
        }


class RecordingGuard:
    def __init__(self, *args, **kwargs) -> None:
        self.max_bytes = kwargs.get("max_bytes", 4 * 1024**3)
        self.checks = 0
        self.last_stage = None
        self.last_step = None
        self.last_metrics = {
            "memory_allocated": 100,
            "memory_reserved": 200,
            "max_memory_allocated": 300,
            "max_memory_reserved": 400,
        }
        self.deadline_alarm = unittest.mock.Mock()

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step


class ExpiringGuard(RecordingGuard):
    def __call__(self, stage, step):
        if stage == "before_preflight_forward":
            raise pg_training.DeadlineExceededError(
                "synthetic boundary deadline exhausted"
            )
        super().__call__(stage, step)


class FakePlan:
    def __init__(self, binding: dict, *, sources=None, upstream=None) -> None:
        self.binding = dict(binding)
        self.sources = {} if sources is None else dict(sources)
        self.upstream = {} if upstream is None else dict(upstream)

    def verify_plan_document(self, document):
        return {}

    def load_manifest(self, path, **kwargs):
        return {}, None

    def bind_episode_records(self, manifest, steps):
        return [dict(self.binding)]

    def verify_archive_files(self, bindings):
        return []

    def source_hashes(self):
        return dict(self.sources)

    def source_manifest_sha256(self, hashes):
        return "source-sha"

    def audit_upstream(self):
        return dict(self.upstream)


def _binding() -> dict:
    return {
        "index": 54,
        "path": "0054.npz",
        "resolved_path": "/synthetic/0054.npz",
        "sha256": "episode-sha",
        "bytes": 1,
        "stage": "gt",
        "class_id": 1,
        "support_patient": "1",
        "query_patient": "2",
    }


def _episode() -> dict:
    support = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    support[0, 0, 0, 0] = 1.0
    mask = torch.zeros((1, 4, 4), dtype=torch.bool)
    mask[0, 0, 0] = True
    target = torch.ones((1, 4, 4), dtype=torch.long)
    return {
        "index": 54,
        "path": "0054.npz",
        "sha256": "episode-sha",
        "class_id": 1,
        "support_patient": "1",
        "query_patient": "2",
        "support": support,
        "query": support.clone(),
        "mask": mask,
        "target": target,
    }


def _plan_document(
    directory: Path,
    *,
    expected_author: str,
    expected_head: str,
    expected_rank: int = 1,
    expected_latent: int = 1,
) -> dict:
    binding = _binding()
    return {
        "manifest": {
            "sha256": "manifest-sha",
            "canonical_sha256": "canonical-sha",
            "path": str(directory / "manifest.json"),
            "preflight_episode": dict(binding),
        },
        "seed": 1234,
        "safety": {"max_bytes": pg_preflight.MAX_BYTES},
        "preflight": {
            "episode_index": 0,
            "expected_latent_foreground_pixels": expected_latent,
            "expected_rank": expected_rank,
        },
        "source_sha256": "source-sha",
        "protocol_sha256": "protocol-sha",
        "plan_sha256": "plan-sha",
        "initialization": {
            "probe_author_state_sha256": expected_author,
            "probe_pcm_head_sha256": expected_head,
            "enforce_at_execution": True,
            "preflight_trusted_alone": False,
        },
        "calibration": {
            "coefficient": pg_plan.CALIBRATION_COEFFICIENT,
            "candidate_author_state_sha256": expected_author,
            "candidate_pcm_head_sha256": expected_head,
        },
        "coco": {"path": "coco", "sha256": "coco-sha"},
        "teacher": {
            "path": "teacher",
            "sha256": "teacher-sha",
            "state_key": "upstream_model",
        },
        "protocol": {"protocol": dict(pg_plan.PROTOCOL)},
        "choices_on": {},
        "sources": {},
        "upstream": {},
    }


def _success_core(captured: dict | None = None):
    def core(model, episode, **kwargs):
        if captured is not None:
            captured.update(kwargs)
        return {
            "schema": pg_preflight.PREFLIGHT_SCHEMA,
            "status": "completed",
            "counts": {
                "optimizer_updates": 0,
                "bank_updates": 0,
                "forwards": 1,
                "autograd_grad_calls": 2,
            },
            "state": {key: True for key in pg_preflight.STATE_RESTORE_KEYS},
        }

    return core


def _execute(
    directory: Path,
    output: Path,
    *,
    plan: dict,
    model: nn.Module,
    core,
    guard_cls=RecordingGuard,
    require_xpu: bool = False,
) -> dict:
    binding = plan["manifest"]["preflight_episode"]
    with (
        unittest.mock.patch.object(
            pg_training,
            "load_sibling_module",
            return_value=FakePlan(binding),
        ),
        unittest.mock.patch.object(pg_preflight, "ExecutionGuard", guard_cls),
        unittest.mock.patch.object(
            pg_preflight.torch,
            "xpu",
            unittest.mock.Mock(
                reset_peak_memory_stats=unittest.mock.Mock(),
                manual_seed_all=unittest.mock.Mock(),
                is_available=unittest.mock.Mock(return_value=True),
                get_rng_state_all=unittest.mock.Mock(
                    return_value=[torch.zeros(1, dtype=torch.uint8)]
                ),
            ),
        ),
        unittest.mock.patch.object(pg_training, "build_model", return_value=model),
        unittest.mock.patch.object(
            pg_training,
            "install_precision_policy",
            return_value={"name": "PrecisionPolicy"},
        ),
        unittest.mock.patch.object(
            pg_training,
            "teacher_state_sha256",
            return_value=plan["initialization"]["probe_author_state_sha256"],
        ),
        unittest.mock.patch.object(
            pg_training, "full_state_sha256", return_value="full"
        ),
        unittest.mock.patch.object(pg_training, "pcm_state_sha256", return_value="pcm"),
        unittest.mock.patch.object(
            pg_training, "parameter_sha256", return_value="param"
        ),
        unittest.mock.patch.object(pg_training, "buffer_sha256", return_value="buffer"),
        unittest.mock.patch.object(
            pg_training,
            "load_episode_tensors",
            return_value=(
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1),
            ),
        ),
        unittest.mock.patch.object(
            pg_preflight, "run_preflight_core", side_effect=core
        ),
        unittest.mock.patch.object(pg_preflight.random, "seed"),
        unittest.mock.patch.object(pg_preflight.np.random, "seed"),
        unittest.mock.patch.object(pg_preflight.torch, "manual_seed"),
    ):
        return pg_preflight.execute_preflight(
            plan,
            output,
            deadline_utc="2030-01-01T00:00:00+00:00",
            manifest_sha256="manifest-sha",
            manifest_canonical_sha256="canonical-sha",
            seed=1234,
            require_xpu=require_xpu,
        )


# --------------------------------------------------------------------------- #
# Probe hash binding                                                          #
# --------------------------------------------------------------------------- #


class ProbeHashIntegrationTests(unittest.TestCase):
    def test_matching_probe_hashes_are_recorded_before_forward(self):
        created_guards: list[RecordingGuard] = []

        class ObservedGuard(RecordingGuard):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                created_guards.append(self)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            output = directory / "preflight"
            model = TinyModel()
            author = pg_training.author_state_sha256(model)
            head = pg_training.pcm_head_sha256(model)
            plan = _plan_document(
                directory,
                expected_author=author,
                expected_head=head,
                expected_rank=2,
                expected_latent=2,
            )
            captured = {}
            events: list[str] = []
            original_verify = pg_training.verify_probe_initial_state

            def verify_spy(model_arg, plan_arg, *, pcm_enabled):
                events.append("verify")
                return original_verify(model_arg, plan_arg, pcm_enabled=pcm_enabled)

            def core_spy(model_arg, episode_arg, **kwargs):
                events.append("core")
                return _success_core(captured)(model_arg, episode_arg, **kwargs)

            model.to = unittest.mock.Mock(
                side_effect=lambda device: events.append("to") or model
            )
            with unittest.mock.patch.object(
                pg_training,
                "verify_probe_initial_state",
                side_effect=verify_spy,
            ) as verify:
                record = _execute(
                    directory,
                    output,
                    plan=plan,
                    model=model,
                    core=core_spy,
                    guard_cls=ObservedGuard,
                )

            self.assertEqual(len(created_guards), 1)
            created_guards[0].deadline_alarm.assert_not_called()
            self.assertEqual(events, ["verify", "to", "core"])
            self.assertEqual(verify.call_count, 1)
            self.assertEqual(captured["expected_rank"], 2)
            self.assertEqual(captured["expected_latent_foreground_pixels"], 2)
            initial = record["initial_state"]
            self.assertEqual(initial["author_state_sha256"], author)
            self.assertEqual(initial["pcm_head_sha256"], head)
            self.assertEqual(initial["probe_author_state_sha256"], author)
            self.assertEqual(initial["probe_pcm_head_sha256"], head)
            self.assertIs(initial["probe_author_match"], True)
            self.assertIs(initial["probe_pcm_head_match"], True)
            self.assertIs(initial["preflight_trusted_alone"], False)
            self.assertEqual(record["status"], "completed")
            saved = json.loads((output / "preflight.json").read_text())
            self.assertEqual(saved["initial_state"], initial)

    def test_author_and_head_mismatches_fail_before_xpu_forward(self):
        cases = ("author", "head")
        for field in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                output = directory / "preflight"
                model = TinyModel()
                author = pg_training.author_state_sha256(model)
                head = pg_training.pcm_head_sha256(model)
                expected_author = "1" * 64 if field == "author" else author
                expected_head = "2" * 64 if field == "head" else head
                plan = _plan_document(
                    directory,
                    expected_author=expected_author,
                    expected_head=expected_head,
                )
                model.to = unittest.mock.Mock(return_value=model)
                core = unittest.mock.Mock(
                    side_effect=AssertionError("preflight core must not run")
                )
                with self.assertRaises(pg_training.ProbeInitialStateError):
                    _execute(
                        directory,
                        output,
                        plan=plan,
                        model=model,
                        core=core,
                    )

                model.to.assert_not_called()
                core.assert_not_called()
                self.assertEqual(model.forward_calls, 0)
                failure = json.loads((output / "failure.json").read_text())
                self.assertEqual(failure["status"], "failed")
                self.assertEqual(failure["classification"], "provenance")
                self.assertEqual(failure["error"]["type"], "ProbeInitialStateError")
                observed = author if field == "author" else head
                expected = expected_author if field == "author" else expected_head
                self.assertIn(observed, failure["error"]["message"])
                self.assertIn(expected, failure["error"]["message"])
                self.assertIs(failure["retry_performed"], False)
                self.assertIs(failure["updates"]["optimizer_constructed"], False)


# --------------------------------------------------------------------------- #
# Exception evidence and strict JSON                                          #
# --------------------------------------------------------------------------- #


class ExceptionEvidenceTests(unittest.TestCase):
    def _run_core_with_error(self, error: BaseException, metrics: dict) -> dict:
        model = TinyModel(solver_metrics=metrics)

        def failing_loss(pcm):
            raise error

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                model,
                _episode(),
                guard=None,
                coefficient=pg_plan.CALIBRATION_COEFFICIENT,
                seed=1234,
                adapted_loss_fn=failing_loss,
            )
        self.assertEqual(model.forward_calls, 1)
        record = caught.exception.record
        self.assertTrue(pg_preflight._state_restored(record))
        json.dumps(record, sort_keys=True, allow_nan=False)
        return record

    def test_input_error_attaches_code_marginal_and_safe_metrics(self):
        error = pg_training.PrecisionPolicyInputError(
            "row must be strictly positive",
            code="zero_marginal",
            marginal="row",
        )
        record = self._run_core_with_error(
            error,
            {
                "failure": "invalid_input",
                "accepted": False,
                "max_castback_l1": float("nan"),
                "marginal_diagnostics": {"row_sum": float("inf")},
            },
        )
        self.assertEqual(record["classification"], "transport_input")
        self.assertEqual(record["error"]["code"], "zero_marginal")
        self.assertEqual(record["error"]["marginal"], "row")
        metrics = record["error"]["precision_policy_metrics"]
        self.assertEqual(metrics["failure"], "invalid_input")
        self.assertIsNone(metrics["max_castback_l1"])
        self.assertIsNone(metrics["marginal_diagnostics"]["row_sum"])

    def test_oom_and_runtime_out_of_memory_remain_resource_failures(self):
        metrics = {
            "failure": "solver_error",
            "message": (
                "Sinkhorn did not converge within the explicit iteration budget: "
                "out of memory"
            ),
            "accepted": False,
        }
        for error in (
            MemoryError("out of memory"),
            RuntimeError("XPU out of memory"),
        ):
            with self.subTest(error=type(error).__name__):
                record = self._run_core_with_error(error, metrics)
                self.assertEqual(record["classification"], "resource")
                self.assertEqual(
                    record["error"]["precision_policy_metrics"]["failure"],
                    "solver_error",
                )
                self.assertIn("out of memory", record["error"]["message"].lower())

    def test_outer_failure_record_is_strict_json(self):
        error = pg_training.PrecisionPolicyInputError(
            "col must be non-negative",
            code="negative_marginal",
            marginal="col",
        )
        record = pg_preflight._preflight_failure_record(
            error=error,
            episode=None,
            guard=RecordingGuard(),
            source_sha256="source-sha",
            protocol_sha256="protocol-sha",
            precision_metrics={
                "failure": "invalid_input",
                "accepted": False,
                "max_castback_l1": float("inf"),
            },
        )
        self.assertEqual(record["classification"], "transport_input")
        self.assertEqual(record["error"]["code"], "negative_marginal")
        self.assertEqual(record["error"]["marginal"], "col")
        self.assertIsNone(
            record["error"]["precision_policy_metrics"]["max_castback_l1"]
        )
        json.dumps(record, sort_keys=True, allow_nan=False)


# --------------------------------------------------------------------------- #
# Deadline and parent timeout                                                 #
# --------------------------------------------------------------------------- #


class DeadlineIntegrationTests(unittest.TestCase):
    def test_invalid_or_expired_deadline_is_rejected_before_output(self):
        for deadline in (
            "not-a-date",
            "2030-01-01T00:00:00",
            "2000-01-01T00:00:00+00:00",
        ):
            with self.subTest(deadline=deadline), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "preflight"
                with self.assertRaises(ValueError):
                    pg_preflight.execute_preflight(
                        {},
                        output,
                        deadline_utc=deadline,
                        manifest_sha256="manifest-sha",
                        manifest_canonical_sha256="canonical-sha",
                        seed=1234,
                        require_xpu=False,
                    )
                self.assertFalse(output.exists())
        future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        self.assertEqual(pg_preflight._validated_deadline_utc(future).tzinfo, UTC)

    def test_guard_boundary_deadline_fails_closed_and_restores_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            output = directory / "preflight"
            model = TinyModel()
            author = pg_training.author_state_sha256(model)
            head = pg_training.pcm_head_sha256(model)
            plan = _plan_document(
                directory,
                expected_author=author,
                expected_head=head,
            )
            model.to = unittest.mock.Mock(return_value=model)
            real_core = pg_preflight.run_preflight_core

            def cpu_core(model_arg, episode_arg, **kwargs):
                kwargs["device"] = "cpu"
                kwargs["require_xpu_rng"] = False
                return real_core(model_arg, episode_arg, **kwargs)

            with self.assertRaises(pg_preflight.PreflightAborted):
                _execute(
                    directory,
                    output,
                    plan=plan,
                    model=model,
                    core=cpu_core,
                    guard_cls=ExpiringGuard,
                )

            self.assertEqual(model.forward_calls, 0)
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["classification"], "guard")
            self.assertEqual(failure["error"]["type"], "DeadlineExceededError")
            self.assertIs(failure["assertions"]["state_restored"], True)
            self.assertIs(failure["retry_performed"], False)
            self.assertIs(failure["updates"]["optimizer_constructed"], False)

    def test_parent_timeout_is_best_effort_without_retry(self):
        calls: list[list[str]] = []

        def runner(command, **kwargs):
            calls.append(list(command))
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 1.0))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [
                    {
                        "name": "preflight",
                        "command": ["preflight"],
                        "result_path": root / "preflight.json",
                    },
                    {
                        "name": "off",
                        "command": ["off"],
                        "result_path": root / "off.json",
                    },
                ],
                log_dir=root / "logs",
                runner=runner,
                timeout_seconds=0.01,
            )
            self.assertEqual(calls, [["preflight"]])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["status"], "timeout")
            self.assertIs(results[0]["timeout_record_persisted"], True)
            record = json.loads((root / "logs" / "preflight.timeout.json").read_text())
            self.assertIs(record["retry_performed"], False)
            self.assertIn("not guaranteed", record["native_kernel_interruption"])


if __name__ == "__main__":
    unittest.main()
