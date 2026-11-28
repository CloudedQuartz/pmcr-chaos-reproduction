"""Review-2 CPU-only tests for paired-gt-v1 preflight hardening.

No real XPU allocation, model weights, clinical episode arrays or held-out
artifact is used.  The models and episodes here are synthetic fixtures.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import torch
from torch import nn

# Preload shared dependencies before the temporary experiment namespace.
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
        )
    finally:
        sys.path[:] = path_before
        for name in tuple(sys.modules):
            if name not in modules_before:
                del sys.modules[name]
        sys.modules.update(modules_before)


pg_plan, pg_training, pg_preflight = _load_experiment_modules()


class TinyPCM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mb = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.transport = nn.Parameter(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        self.register_buffer("reference", torch.tensor([[0.5, 0.6], [0.7, 0.8]]))


class TinyModel(nn.Module):
    def __init__(
        self, *, latent_pixels: int = 1, diagnostic_rank: int | None = None
    ) -> None:
        super().__init__()
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = nn.Module()
        self.few_shot_seg.encoder.encoder = nn.Linear(48, 4)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.bn = nn.BatchNorm1d(4)
        self.few_shot_seg.encoder.pcm = TinyPCM()
        self.latent_pixels = latent_pixels
        self.diagnostic_rank = diagnostic_rank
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
        latent = torch.zeros(
            (1, height, width), dtype=torch.bool, device=support.device
        )
        latent.reshape(-1)[: self.latent_pixels] = True
        pcm = self.pcm
        encoder_term = z.reshape(2, 2) * 0.01
        pcm_mb = pcm.mb + encoder_term
        loss = (pcm_mb - pcm.reference).square().sum()
        return {
            "logits": logits,
            "loss_be": loss,
            "pcm": {
                "loss_be": loss,
                "mb": pcm_mb,
                "reference": pcm.reference,
                "transport": pcm.transport,
                "encoder_term": encoder_term,
                "diagnostics": {
                    "transport_loss": pcm.transport,
                    "rank": (
                        self.diagnostic_rank
                        if self.diagnostic_rank is not None
                        else (1 if self.latent_pixels == 1 else 2)
                    ),
                    "support_foreground_pixels": self.latent_pixels,
                    "normalizer_name": "squared-score-energy",
                    "svd_fn_name": "live_cpu64_native_svd",
                    "transport_for_loss_name": "transport_identity",
                },
            },
            "features": {"latent_mask": latent},
        }


class FakeGuard:
    def __init__(self, *args, **kwargs) -> None:
        self.max_bytes = kwargs.get("max_bytes", pg_preflight.MAX_BYTES)
        self.checks = 0
        self.last_stage = None
        self.last_step = None
        self.last_metrics = {
            "memory_allocated": 100,
            "memory_reserved": 200,
            "max_memory_allocated": 300,
            "max_memory_reserved": 400,
        }

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step


class RecordingGuard(FakeGuard):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.deadline_alarm = unittest.mock.Mock()


class FakePlan:
    def __init__(self, binding: dict) -> None:
        self.binding = dict(binding)

    def verify_plan_document(self, document):
        return {}

    def load_manifest(self, path, **kwargs):
        return {}, None

    def bind_episode_records(self, manifest, steps):
        return [dict(self.binding)]

    def verify_archive_files(self, bindings):
        return []

    def source_hashes(self):
        return {}

    def source_manifest_sha256(self, hashes):
        return "source-sha"

    def audit_upstream(self):
        return {}


def _binding() -> dict:
    return {
        "index": 54,
        "path": "0054.npz",
        "resolved_path": "/synthetic/0054.npz",
        "sha256": "episode-sha",
        "bytes": 1,
        "stage": "gt",
        "class_id": 1,
        "support_patient": "37",
        "query_patient": "15",
    }


def _plan_document(
    directory: Path, *, expected_author: str, expected_head: str
) -> dict:
    return {
        "manifest": {
            "sha256": "manifest-sha",
            "canonical_sha256": "canonical-sha",
            "path": str(directory / "manifest.json"),
            "preflight_episode": dict(_binding()),
        },
        "seed": 1234,
        "safety": {"max_bytes": pg_preflight.MAX_BYTES},
        "preflight": {
            "episode_index": 0,
            "expected_latent_foreground_pixels": 1,
            "expected_rank": 1,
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


def _episode(*, mask_positive: int = 1) -> dict:
    support = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    support[0, 0, 0, 0] = 1.0
    mask = torch.zeros((1, 4, 4), dtype=torch.bool)
    mask.reshape(-1)[:mask_positive] = True
    target = torch.ones((1, 4, 4), dtype=torch.long)
    return {
        "index": 54,
        "path": "0054.npz",
        "sha256": "episode-sha",
        "class_id": 1,
        "support_patient": "37",
        "query_patient": "15",
        "support": support,
        "query": support.clone(),
        "mask": mask,
        "target": target,
    }


def _run_core(model: TinyModel, episode: dict, **kwargs) -> dict:
    return pg_preflight.run_preflight_core(
        model,
        episode,
        guard=FakeGuard(),
        coefficient=pg_plan.CALIBRATION_COEFFICIENT,
        seed=1234,
        **kwargs,
    )


def _execute(
    directory: Path,
    output: Path,
    *,
    plan: dict,
    model: nn.Module,
    core,
) -> dict:
    binding = plan["manifest"]["preflight_episode"]
    xpu = unittest.mock.Mock(
        reset_peak_memory_stats=unittest.mock.Mock(),
        manual_seed_all=unittest.mock.Mock(),
        is_available=unittest.mock.Mock(return_value=True),
        get_rng_state_all=unittest.mock.Mock(
            return_value=[torch.zeros(1, dtype=torch.uint8)]
        ),
    )
    with (
        unittest.mock.patch.object(
            pg_training,
            "load_sibling_module",
            return_value=FakePlan(binding),
        ),
        unittest.mock.patch.object(pg_preflight, "ExecutionGuard", RecordingGuard),
        unittest.mock.patch.object(pg_preflight.torch, "xpu", xpu),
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
            require_xpu=False,
        )


class CpuSnapshotAndRestorationTests(unittest.TestCase):
    def test_cpu_snapshot_is_detached_dtype_preserving_and_not_aliased(self):
        parameter = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        buffer = torch.tensor([1, 2, 3], dtype=torch.int64)
        state = {"parameter": parameter, "buffer": buffer}

        snapshot = pg_preflight._clone_state_cpu(state)

        self.assertEqual(set(snapshot), set(state))
        for name, original in state.items():
            captured = snapshot[name]
            self.assertEqual(captured.device.type, "cpu")
            self.assertEqual(captured.dtype, original.dtype)
            self.assertFalse(captured.requires_grad)
            self.assertIsNot(captured, original)
            self.assertNotEqual(captured.data_ptr(), original.data_ptr())

        snapshot["parameter"].add_(100)
        self.assertFalse(torch.equal(snapshot["parameter"], parameter))
        parameter.add_(1000)
        self.assertFalse(torch.equal(snapshot["parameter"], parameter))

    def test_core_uses_cpu_snapshot_and_restores_state(self):
        model = TinyModel()
        model.bn.eval()
        model.few_shot_seg.encoder.encoder.weight.grad = torch.ones_like(
            model.few_shot_seg.encoder.encoder.weight
        )
        model.few_shot_seg.encoder.pcm.mb.grad = torch.full_like(
            model.few_shot_seg.encoder.pcm.mb, -2.0
        )
        random.seed(77)
        torch.manual_seed(77)
        state_before = pg_training.full_state_sha256(model)
        flags_before = {name: module.training for name, module in model.named_modules()}
        rng_before = pg_training.rng_snapshot("cpu")
        grads_before = pg_training.snapshot_grads(model)
        captured: list[dict[str, torch.Tensor]] = []
        original_clone = pg_preflight._clone_state_cpu

        def spy(state):
            snapshot = original_clone(state)
            captured.append(snapshot)
            return snapshot

        with (
            unittest.mock.patch.object(
                pg_training,
                "clone_state",
                side_effect=AssertionError("training.clone_state must not be used"),
            ),
            unittest.mock.patch.object(
                pg_preflight, "_clone_state_cpu", side_effect=spy
            ),
        ):
            record = _run_core(model, _episode())

        self.assertEqual(record["status"], "completed")
        self.assertTrue(captured)
        for snapshot in captured:
            for tensor in snapshot.values():
                self.assertEqual(tensor.device.type, "cpu")
                self.assertFalse(tensor.requires_grad)
        self.assertEqual(record["state"]["snapshot_device"], "cpu")
        self.assertTrue(record["state"]["snapshot_detached"])
        self.assertTrue(record["state"]["snapshot_dtype_preserved"])
        self.assertFalse(record["state"]["snapshot_allocates_on_xpu"])
        self.assertIn("load_state_dict", record["state"]["restore_method"])
        self.assertTrue(record["state"]["model_state_restored"])
        self.assertTrue(record["state"]["training_mode_restored"])
        self.assertTrue(record["state"]["rng_restored"])
        self.assertTrue(record["state"]["grads_restored"])
        self.assertEqual(state_before, pg_training.full_state_sha256(model))
        self.assertEqual(
            flags_before,
            {name: module.training for name, module in model.named_modules()},
        )
        self.assertTrue(
            pg_training.rng_equal(rng_before, pg_training.rng_snapshot("cpu"))
        )
        self.assertTrue(pg_training.grads_equal(model, grads_before))


class ObservationAndMemoryAccountingTests(unittest.TestCase):
    def test_records_raw_support_count_and_projected_latent_labels(self):
        record = _run_core(TinyModel(), _episode(mask_positive=9))

        observed = record["observed"]
        self.assertEqual(observed["support_mask_positive_pixels"], 9)
        self.assertFalse(observed["support_mask_positive_pixels_is_plan_bound"])
        self.assertIn(
            "original episode support mask",
            observed["support_mask_positive_pixels_basis"],
        )
        self.assertEqual(observed["projected_latent_support_foreground_pixels"], 1)
        self.assertEqual(
            observed["projected_latent_support_foreground_source"],
            "PCM diagnostics.support_foreground_pixels",
        )
        self.assertIs(
            observed["projected_latent_support_foreground_is_raw_support_mask"],
            False,
        )
        self.assertIn(
            "not the original support-mask",
            observed["projected_latent_support_foreground_definition"],
        )

    def test_memory_accounting_states_graph_retention_and_no_equivalence(self):
        record = _run_core(TinyModel(), _episode())

        memory = record["memory_accounting"]
        self.assertFalse(memory["state_snapshot_on_xpu"])
        self.assertTrue(memory["retained_graph"])
        self.assertTrue(memory["dual_autograd"])
        self.assertEqual(memory["autograd_grad_calls"], 2)
        self.assertTrue(memory["peak_may_exceed_real_training"])
        self.assertFalse(memory["equivalence_claimed"])
        self.assertIn("retains the forward graph", memory["note"])
        self.assertIn("not claimed", memory["note"])

    def test_zero_adapted_loss_keeps_graph_with_positive_absolute_masses(self):
        masses: dict[str, float] = {}

        def zero_connected_adapted(pcm):
            masses["matched"] = float(pcm["mb"].detach().abs().sum())
            masses["reference"] = float(pcm["reference"].detach().abs().sum())
            return (pcm["mb"] - pcm["reference"]).sum() * 0.0

        record = _run_core(
            TinyModel(), _episode(), adapted_loss_fn=zero_connected_adapted
        )

        self.assertEqual(record["losses"]["adapted"], 0.0)
        self.assertGreater(masses["matched"], 0.0)
        self.assertGreater(masses["reference"], 0.0)
        self.assertGreater(
            record["adapted_connectivity"]["shared_encoder_connected"], 0
        )
        self.assertGreater(record["adapted_connectivity"]["pcm_head_connected"], 0)
        self.assertIn("zero_value_note", record["adapted_connectivity"])


class PlanExpectationClassificationTests(unittest.TestCase):
    def test_bound_latent_and_rank_mismatches_are_plan_expectations(self):
        cases = (
            ("latent", 1, 2),
            ("rank", 2, 1),
        )
        for name, expected_latent, expected_rank in cases:
            with self.subTest(name=name):
                model = TinyModel(latent_pixels=2)
                with self.assertRaises(pg_preflight.PreflightAborted) as caught:
                    _run_core(
                        model,
                        _episode(),
                        expected_latent_foreground_pixels=expected_latent,
                        expected_rank=expected_rank,
                    )
                record = caught.exception.record
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["classification"], "plan_expectation")
                self.assertEqual(
                    record["error"]["type"], "PreflightPlanExpectationMismatch"
                )
                self.assertIs(record["retry_performed"], False)
                self.assertEqual(model.forward_calls, 1)
                self.assertTrue(pg_preflight._state_restored(record))


class FailureArtifactTests(unittest.TestCase):
    def test_original_failure_survives_auxiliary_safety_write_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            output = directory / "preflight"
            model = TinyModel()
            plan = _plan_document(
                directory,
                expected_author=pg_training.author_state_sha256(model),
                expected_head=pg_training.pcm_head_sha256(model),
            )
            original = pg_preflight.PreflightAborted(
                {
                    "schema": pg_preflight.PREFLIGHT_SCHEMA,
                    "status": "failed",
                    "counts": {
                        "optimizer_updates": 0,
                        "bank_updates": 0,
                        "forwards": 1,
                        "autograd_grad_calls": 2,
                    },
                    "state": {key: True for key in pg_preflight.STATE_RESTORE_KEYS},
                    "classification": "plan_expectation",
                    "error": {
                        "type": "PreflightPlanExpectationMismatch",
                        "message": "synthetic bound expectation mismatch",
                    },
                    "memory_accounting": pg_preflight._memory_accounting_record(),
                }
            )

            def abort_core(model_arg, episode_arg, **kwargs):
                raise original

            written: list[str] = []
            original_write = pg_training.write_json_once

            def selective_write(path, payload):
                name = Path(path).name
                written.append(name)
                if name == "execution-safety.json":
                    raise OSError("synthetic auxiliary write failure")
                return original_write(path, payload)

            with (
                unittest.mock.patch.object(
                    pg_training,
                    "write_json_once",
                    side_effect=selective_write,
                ),
                self.assertRaises(pg_preflight.PreflightAborted) as caught,
            ):
                _execute(
                    directory,
                    output,
                    plan=plan,
                    model=model,
                    core=abort_core,
                )

            self.assertIs(caught.exception, original)
            self.assertEqual(
                caught.exception.record["error"]["message"],
                "synthetic bound expectation mismatch",
            )
            self.assertIn("failure.json", written)
            self.assertIn("preflight.json", written)
            self.assertIn("execution-safety.json", written)
            self.assertFalse((output / "execution-safety.json").exists())
            failure = json.loads((output / "failure.json").read_text())
            preflight = json.loads((output / "preflight.json").read_text())
            self.assertEqual(
                failure["error"]["message"],
                "synthetic bound expectation mismatch",
            )
            self.assertEqual(
                preflight["error"]["message"],
                "synthetic bound expectation mismatch",
            )
            self.assertEqual(failure["classification"], "plan_expectation")
            self.assertIs(failure["retry_performed"], False)


if __name__ == "__main__":
    unittest.main()
