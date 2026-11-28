"""Synthetic CPU-only tests for the paired-GT diagnostic replay.

No real model, weights, clinical episode arrays, XPU allocation or held-out
artifact is used.  The tiny models, checkpoint and ``.npz`` file are synthetic
fixtures.  The real ``training.py`` helpers are imported only for their pure
state/RNG hashing functions, not for model or weight execution.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DIAGNOSTIC_PATH = (
    ROOT
    / "experiments"
    / "paired-gt-v1"
    / "diagnostic-replay-v1"
    / "diagnostic_replay.py"
)
TRAINING_PATH = ROOT / "experiments" / "paired-gt-v1" / "training.py"


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diagnostic = _load_by_path("paired_gt_diagnostic_replay_tests", DIAGNOSTIC_PATH)
pg_training = _load_by_path("paired_gt_training_for_diagnostic_tests", TRAINING_PATH)


class TinySolver:
    def __init__(self, metrics: dict | None = None) -> None:
        self.last_metrics = metrics


class TinyPCM(nn.Module):
    def __init__(self, solver_metrics: dict | None = None) -> None:
        super().__init__()
        for name in diagnostic.PROJECTION_NAMES:
            setattr(self, name, nn.Linear(4, 4, bias=False))
        self.transport_solver = TinySolver(solver_metrics)


class TinyModel(nn.Module):
    def __init__(
        self,
        *,
        mode: str = "positive",
        fail_forward: bool = False,
        fail_after_projections: bool = False,
        fail_with_resource: bool = False,
        raw_eq9_nonfinite: bool = False,
        pcm_raw_eq9_nonfinite: bool = False,
        mutate_grad: bool = True,
        solver_metrics: dict | None = None,
        svd_fn_name: str = "live_cpu64_native_svd",
    ) -> None:
        super().__init__()
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = nn.Module()
        self.few_shot_seg.encoder.encoder = nn.Linear(48, 4)
        self.few_shot_seg.encoder.bn = nn.BatchNorm1d(4)
        self.few_shot_seg.encoder.pcm = TinyPCM(solver_metrics=solver_metrics)
        self.mode = mode
        self.fail_forward = fail_forward
        self.fail_after_projections = fail_after_projections
        self.fail_with_resource = fail_with_resource
        self.raw_eq9_nonfinite = raw_eq9_nonfinite
        self.pcm_raw_eq9_nonfinite = pcm_raw_eq9_nonfinite
        self.mutate_grad = mutate_grad
        self.svd_fn_name = svd_fn_name
        self.forward_calls = 0
        self.few_shot_seg.encoder.encoder.weight.grad = torch.full_like(
            self.few_shot_seg.encoder.encoder.weight,
            7.0,
        )

    @property
    def pcm(self):
        return self.few_shot_seg.encoder.pcm

    def export_upstream_state(self):
        return {
            "encoder.weight": self.few_shot_seg.encoder.encoder.weight,
            "encoder.bias": self.few_shot_seg.encoder.encoder.bias,
        }

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        encoder = self.few_shot_seg.encoder
        z = encoder.encoder(support.reshape(1, -1))
        z = encoder.bn(torch.cat([z, z], dim=0))[:1]
        torch.rand((), device=support.device)
        if self.mutate_grad:
            encoder.encoder.weight.grad = torch.ones_like(encoder.encoder.weight)
        if self.fail_forward:
            raise RuntimeError("synthetic forward failure")

        features = z.repeat(2, 1)
        context = torch.cat([features, features + 0.5], dim=0)
        pcm = self.pcm
        support_q = pcm.support_q(features)
        support_k = pcm.support_k(context)
        support_v = pcm.support_v(context)
        query_q = pcm.query_q(features)
        query_k = pcm.query_k(context)
        query_v = pcm.query_v(context)
        joint = torch.cat([features, features * 2.0], dim=0)
        joint_q = pcm.joint_q(joint)
        joint_k = pcm.joint_k(joint)
        joint_v = pcm.joint_v(joint)
        if self.fail_after_projections:
            raise RuntimeError("synthetic forward failure after projections")
        if self.fail_with_resource:
            raise MemoryError("synthetic out-of-memory after projections")

        mb = support_q @ query_q.transpose(0, 1)
        transport_loss = torch.sigmoid(
            joint_q[:2] @ joint_k[:2].transpose(0, 1)
        ) + 0.5
        reference = query_q @ support_q.transpose(0, 1)
        if self.mode == "zero":
            mb = mb * 0.0
        elif self.mode == "positive":
            mb = torch.ones_like(mb) + mb * 0.01
        elif self.mode == "nonfinite":
            mb = mb * float("inf")
        else:
            raise ValueError(f"unknown synthetic mode {self.mode!r}")
        loss_be = (mb * transport_loss - reference).square().sum()
        if self.raw_eq9_nonfinite:
            loss_be = torch.full(
                (),
                float("inf"),
                dtype=support.dtype,
                device=support.device,
            )
        pcm_loss_be = loss_be
        if self.pcm_raw_eq9_nonfinite:
            pcm_loss_be = torch.full(
                (),
                float("inf"),
                dtype=support.dtype,
                device=support.device,
            )
        return {
            "logits": torch.zeros(
                (1, 4, 4, 4), dtype=support.dtype, device=support.device
            ),
            "loss_be": loss_be,
            "pcm": {
                "loss_be": pcm_loss_be,
                "mb": mb,
                "reference": reference,
                "transport": transport_loss,
                "diagnostics": {
                    "rank": 2,
                    "heads": 1,
                    "head_dim": 4,
                    "mu": 0.1,
                    "normalizer_name": "squared-score-energy",
                    "svd_fn_name": self.svd_fn_name,
                    "transport_for_loss_name": "transport_identity",
                    "support_pixels": int(mask.numel()),
                    "query_pixels": int(mask.numel()),
                    "support_foreground_pixels": int(mask.sum().item()),
                    "transport_loss": transport_loss,
                    "transport_row_l1": 0.0,
                    "transport_col_l1": 0.0,
                },
            },
            "features": {"latent_mask": mask},
        }


class MissingPCMModel(TinyModel):
    def forward(self, support, query, mask, class_id=None):
        outputs = super().forward(support, query, mask, class_id=class_id)
        outputs.pop("pcm")
        return outputs


class RestoreFailModel(TinyModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.load_count = 0

    def load_state_dict(self, state, strict=True):
        self.load_count += 1
        if self.load_count >= 2:
            raise RuntimeError("synthetic restore failure")
        return super().load_state_dict(state, strict=strict)


class OOMForwardModel(TinyModel):
    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        raise torch.OutOfMemoryError("synthetic allocation refusal")


class OOMForwardRestoreFailModel(OOMForwardModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.load_count = 0

    def load_state_dict(self, state, strict=True):
        self.load_count += 1
        if self.load_count >= 2:
            raise RuntimeError("synthetic restore failure after forward OOM")
        return super().load_state_dict(state, strict=strict)


class EarlyFailRestoreFailModel(TinyModel):
    """Fail before any forward mutation, then fail model-state restoration."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.load_count = 0

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        raise RuntimeError("synthetic early forward failure")

    def load_state_dict(self, state, strict=True):
        self.load_count += 1
        if self.load_count >= 2:
            raise RuntimeError("synthetic restore failure")
        return super().load_state_dict(state, strict=strict)


class StageFailGuard:
    def __init__(self, inner, fail_stage):
        self.inner = inner
        self.fail_stage = fail_stage
        self.last_metrics = getattr(inner, "last_metrics", None)
        self.last_stage = getattr(inner, "last_stage", None)
        self.last_step = getattr(inner, "last_step", None)
        self.max_bytes = inner.max_bytes
        self.wall_deadline_utc = inner.wall_deadline_utc
        self.checks = 0

    def __call__(self, stage, step):
        self.last_stage = stage
        self.last_step = step
        if stage == self.fail_stage:
            self.last_metrics = getattr(self.inner, "last_metrics", None)
            raise pg_training.BudgetExceededError(
                f"synthetic guard failure at {stage}"
            )
        result = self.inner(stage, step)
        self.last_metrics = getattr(self.inner, "last_metrics", None)
        self.checks = self.inner.checks
        return result

    def deadline_alarm(self):
        return self.inner.deadline_alarm()


class AlarmFailGuard(StageFailGuard):
    def __init__(self, inner):
        super().__init__(inner, fail_stage="__never__")

    @contextlib.contextmanager
    def deadline_alarm(self):
        raise pg_training.DeadlineExceededError("synthetic deadline alarm")
        yield


def _state_hashes(model: TinyModel) -> dict:
    state = model.state_dict()
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    bn_buffers = {
        name: value
        for name, value in buffers.items()
        if "running_" in name or "num_batches_tracked" in name
    }
    return {
        "model_state_sha256": pg_training.state_dict_sha256(state),
        "author_state_sha256": pg_training.state_dict_sha256(
            model.export_upstream_state()
        ),
        "pcm_state_sha256": pg_training.state_dict_sha256(model.pcm.state_dict()),
        "pcm_head_sha256": pg_training.state_dict_sha256(
            dict(model.pcm.named_parameters())
        ),
        "parameter_sha256": pg_training.state_dict_sha256(parameters),
        "buffer_sha256": pg_training.state_dict_sha256(buffers),
        "bn_buffer_sha256": pg_training.state_dict_sha256(bn_buffers),
        "state_entries": len(state),
        "parameter_entries": len(parameters),
        "buffer_entries": len(buffers),
    }


def _episode_arrays(class_id: int = 4) -> dict:
    generator = np.random.default_rng(11)
    support = generator.normal(size=(1, 3, 4, 4)).astype(np.float32)
    query = generator.normal(size=(1, 3, 4, 4)).astype(np.float32)
    mask = np.ones((1, 4, 4), dtype=np.uint8)
    return {
        "support": support,
        "query": query,
        "mask": mask,
        "class_id": np.asarray(class_id, dtype=np.int64),
        "support_patient": np.asarray("33"),
        "query_patient": np.asarray("39"),
        "support_augment_seed": np.asarray(1806823699, dtype=np.int64),
        "query_augment_seed": np.asarray(732970268, dtype=np.int64),
        "episode_index": np.asarray(25, dtype=np.int64),
    }


def _write_episode(path: Path, *, class_id: int = 4) -> dict:
    np.savez(path, **_episode_arrays(class_id=class_id))
    return {
        "index": 25,
        "path": path.name,
        "resolved_path": str(path),
        "sha256": diagnostic.sha256_file(path),
        "bytes": path.stat().st_size,
        "class_id": class_id,
        "support_patient": "33",
        "query_patient": "39",
        "support_augment_seed": 1806823699,
        "query_augment_seed": 732970268,
        "rejected_draws": 0,
        "stage": "gt",
    }


def _synthetic_plan(directory: Path) -> dict:
    checkpoint_model = TinyModel()
    hashes = _state_hashes(checkpoint_model)
    initial_state = {
        key: hashes[key]
        for key in (
            "model_state_sha256",
            "author_state_sha256",
            "pcm_state_sha256",
            "pcm_head_sha256",
            "parameter_sha256",
            "buffer_sha256",
        )
    }
    rng = diagnostic._cpu_rng_snapshot(torch, np)
    counts = dict(diagnostic.EXPECTED_FAILURE_COUNTS)
    source_map = {"synthetic/source.py": "a" * 64}
    source_manifest = diagnostic.canonical_sha256(source_map)
    protocol_sha = "b" * 64
    checkpoint_path = directory / "failed-state.pt"
    payload = {
        "format": "pmcr-paired-gt-failed-state-v1",
        "status": "failed",
        "arm": "on",
        "pcm_enabled": True,
        "requested_steps": 1000,
        "counts": counts,
        "step": 25,
        "model": checkpoint_model.state_dict(),
        "upstream_model": checkpoint_model.export_upstream_state(),
        "pcm_model": checkpoint_model.pcm.state_dict(),
        "optimizer": {
            "state": {0: {}},
            "param_groups": [{"params": [0]}],
        },
        "scheduler": {"last_epoch": 25, "_step_count": 26},
        "rng": rng,
        "recipe": {
            "plan_sha256": "c" * 64,
            "experiment": "paired-gt-v1",
            "steps": 1000,
            "seed": 1234,
            "arm": "on",
            "pcm_enabled": True,
            "source_sha256": source_manifest,
            "protocol_sha256": protocol_sha,
            "initial_state": initial_state,
        },
        "source_sha256": source_manifest,
        "protocol_sha256": protocol_sha,
        "resume_supported": False,
        "evaluation_started": False,
    }
    torch.save(payload, checkpoint_path)
    episode = _write_episode(directory / "0025.npz")

    plan = {
        "schema": diagnostic.SCHEMA,
        "result_type": diagnostic.RESULT_TYPE,
        "label": diagnostic.LABEL,
        "paths": {
            "checkpoint": str(checkpoint_path),
            "episode": str(directory / "0025.npz"),
        },
        "training_plan": {
            "file_sha256": "d" * 64,
            "canonical_sha256": "e" * 64,
            "source_sha256": source_manifest,
            "protocol_sha256": protocol_sha,
            "seed": 1234,
            "steps": 1000,
            "sources": source_map,
        },
        "initial_state": initial_state,
        "failed_state": {
            "file_sha256": diagnostic.sha256_file(checkpoint_path),
            "file_bytes": checkpoint_path.stat().st_size,
            "format": "pmcr-paired-gt-failed-state-v1",
            "status": "failed",
            "arm": "on",
            "pcm_enabled": True,
            "step": 25,
            "requested_steps": 1000,
            "counts": counts,
            "source_sha256": source_manifest,
            "protocol_sha256": protocol_sha,
            "recipe": dict(payload["recipe"]),
            "initial_state": initial_state,
            "rng_digest": pg_training.rng_digest(rng),
            "rng_xpu_digest": None,
            "rng_xpu_stream_count": 0,
            "model_state_sha256": hashes["model_state_sha256"],
            "author_state_sha256": hashes["author_state_sha256"],
            "pcm_state_sha256": hashes["pcm_state_sha256"],
            "pcm_head_sha256": hashes["pcm_head_sha256"],
            "parameter_sha256": hashes["parameter_sha256"],
            "buffer_sha256": hashes["buffer_sha256"],
            "bn_buffer_sha256": hashes["bn_buffer_sha256"],
            "state_entries": hashes["state_entries"],
            "parameter_entries": hashes["parameter_entries"],
            "buffer_entries": hashes["buffer_entries"],
            "optimizer_state_entries": 1,
            "optimizer_param_count": 1,
            "scheduler_last_epoch": 25,
            "scheduler_step_count": 26,
        },
        "episode": episode,
        "on_failure": {
            "semantics": {
                "status": "failed",
                "classification": "implementation",
                "counts": counts,
                "error": {
                    "type": "ValueError",
                    "message": "matched must have a positive absolute L1 mass",
                    "precision_policy_metrics": None,
                },
                "last_episode": episode,
                "source_sha256": source_manifest,
                "protocol_sha256": protocol_sha,
            }
        },
        "observation": {
            "expected_counts": {
                "forwards": 1,
                "backwards": 0,
                "optimizer_steps": 0,
                "bank_updates": 0,
            },
            "near_zero_abs_threshold": diagnostic.NEAR_ZERO,
            "saturation_epsilon": diagnostic.SATURATION_EPSILON,
            "heads": 1,
            "head_dim": 4,
            "capture_tensor_bytes": diagnostic.CAPTURE_TENSOR_BYTES,
            "capture_total_bytes": diagnostic.CAPTURE_TOTAL_BYTES,
            "expected_diagnostics": {
                "transport_for_loss_name": "transport_identity",
                "normalizer_name": "squared-score-energy",
                "svd_fn_name": "live_cpu64_native_svd",
            },
            "not_exact_prefailure_replay_reasons": ["synthetic test fixture"],
        },
        "safety": {
            "max_bytes": diagnostic.MAX_BYTES,
            "require_xpu": True,
            "whole_model_cpu_fallback": False,
            "fallback": "none",
            "retry": "none",
            "resume": "none",
            "output": "exclusive",
        },
        "diagnostic_source": {
            "path": str(Path(__file__).resolve()),
            "sha256": diagnostic.sha256_file(Path(__file__).resolve()),
        },
        "limitations": ["synthetic test only"],
    }
    plan["plan_sha256"] = diagnostic.canonical_sha256(plan)
    return plan


class FakeAllocator:
    def __init__(self, metrics: dict | None = None) -> None:
        self.metrics = metrics or {
            "memory_allocated": 10,
            "memory_reserved": 20,
            "max_memory_allocated": 30,
            "max_memory_reserved": 40,
        }

    def stats(self) -> dict:
        return dict(self.metrics)


def _guard(
    *,
    deadline: str = "2030-01-01T00:00:00+00:00",
    allocator: FakeAllocator | None = None,
):
    return pg_training.ExecutionGuard(
        deadline,
        max_bytes=diagnostic.MAX_BYTES,
        allocator=allocator or FakeAllocator(),
    )


def _run(
    plan: dict,
    *,
    mode: str = "positive",
    fail_forward: bool = False,
    mutate_grad: bool = True,
    guard=None,
    source_snapshot=None,
    model_factory=None,
    adapted_mod=None,
    reset_peak_stats: bool = False,
):
    holder: dict[str, TinyModel] = {}

    def builder():
        if model_factory is not None:
            model = model_factory()
        else:
            model = TinyModel(
                mode=mode,
                fail_forward=fail_forward,
                mutate_grad=mutate_grad,
            )
        holder["model"] = model
        return model

    record = diagnostic.run_diagnostic(
        plan,
        training_mod=pg_training,
        adapted_mod=(
            pg_training.adapted_pcm if adapted_mod is None else adapted_mod
        ),
        torch_mod=torch,
        np_mod=np,
        model_builder=builder,
        checkpoint_loader=lambda path: torch.load(
            path, map_location="cpu", weights_only=True
        ),
        episode_loader=diagnostic.load_episode_inputs,
        guard=guard or _guard(),
        device="cpu",
        require_xpu_rng=False,
        reset_peak_stats=reset_peak_stats,
        source_snapshot=source_snapshot
        or (lambda: dict(plan["training_plan"]["sources"])),
    )
    return record, holder.get("model")


class DiagnosticReplayTests(unittest.TestCase):
    def test_one_forward_state_rng_bn_grad_restore_and_no_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(plan)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 1)
        self.assertEqual(record["counts"]["optimizer_steps"], 0)
        self.assertEqual(record["counts"]["bank_updates"], 0)
        self.assertEqual(record["counts"]["backwards"], 0)
        self.assertEqual(model.forward_calls, 1)
        self.assertTrue(record["state"]["restored"])
        self.assertTrue(record["rng"]["restored"])
        self.assertTrue(record["grads"]["restored"])
        self.assertTrue(record["training_mode"]["restored"])
        self.assertTrue(record["hooks"]["removed"])
        self.assertFalse(record["optimizer_constructed"])
        self.assertFalse(record["scheduler_constructed"])
        self.assertFalse(record["backward_called"])
        self.assertFalse(record["bank_update_called"])
        self.assertTrue(record["guard"]["stats_available"])
        self.assertTrue(record["guard"]["peaks_ok"])
        self.assertIn("max_memory_allocated", record["guard"]["last_metrics"])
        self.assertIn("max_memory_reserved", record["guard"]["last_metrics"])
        self.assertEqual(
            record["state"]["after_restore"]["hashes"]["model_state_sha256"],
            record["state"]["before"]["hashes"]["model_state_sha256"],
        )
        self.assertEqual(
            record["state"]["after_restore"]["hashes"]["bn_buffer_sha256"],
            record["state"]["before"]["hashes"]["bn_buffer_sha256"],
        )
        self.assertNotEqual(
            record["state"]["after_forward"]["hashes"]["bn_buffer_sha256"],
            record["state"]["before"]["hashes"]["bn_buffer_sha256"],
        )
        self.assertTrue(record["rng"]["consumed_by_forward"])
        self.assertNotEqual(
            record["grads"]["after_forward"]["sha256_non_none"],
            record["grads"]["before"]["sha256_non_none"],
        )
        self.assertEqual(
            record["grads"]["after_restore"]["sha256_non_none"],
            record["grads"]["before"]["sha256_non_none"],
        )
        self.assertEqual(record["episode"]["index"], 25)
        self.assertEqual(record["episode"]["class_id"], 4)

    def test_no_backward_or_optimizer_step_is_called(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                torch.Tensor, "backward", side_effect=AssertionError("backward called")
            ), unittest.mock.patch.object(
                torch.optim.Optimizer,
                "step",
                side_effect=AssertionError("optimizer.step called"),
            ):
                record, _ = _run(plan)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["counts"]["backwards"], 0)
        self.assertEqual(record["counts"]["optimizer_steps"], 0)

    def test_forward_failure_still_restores_and_does_not_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(plan, fail_forward=True)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 0)
        self.assertEqual(model.forward_calls, 1)
        self.assertEqual(record["forward"]["error"]["type"], "RuntimeError")
        self.assertTrue(record["state"]["restored"])
        self.assertTrue(record["rng"]["restored"])
        self.assertTrue(record["grads"]["restored"])
        self.assertTrue(record["training_mode"]["restored"])
        self.assertTrue(record["hooks"]["removed"])
        self.assertTrue(record["guard"]["stats_available"])

    def test_hooks_are_observation_only_and_scores_are_labelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(plan)
        self.assertEqual(record["hooks"]["installed"], 9)
        self.assertEqual(record["hooks"]["missing"], [])
        self.assertNotIn("all_returned_none", record["hooks"])
        self.assertIn(
            "returns None by construction", record["hooks"]["return_contract"]
        )
        self.assertIn(
            "not independently measured", record["hooks"]["return_contract"]
        )
        self.assertTrue(record["attention"]["available"])
        self.assertTrue(record["attention"]["computed_after_forward"])
        self.assertIn("not a live attention capture", record["attention"]["interpretation"])
        for stage in ("support", "query", "joint"):
            item = record["attention"]["stages"][stage]
            self.assertTrue(item["available"])
            self.assertEqual(item["heads"], 1)
            self.assertEqual(item["head_dim"], 4)
            self.assertIn("q_scale", item)
            self.assertIn("k_scale", item)
            self.assertIn("v_scale", item)
            self.assertIn("count_lower_saturated", item)
            self.assertIn("count_upper_saturated", item)
        json.dumps(record, allow_nan=False)

    def test_zero_positive_and_nonfinite_matched_handling(self):
        expectations = {
            "zero": "matched-exact-zero-mass-observed",
            "positive": "adapted-loss-returned",
            "nonfinite": "nonfinite-or-unavailable-mass",
        }
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            records = {
                mode: _run(plan, mode=mode)[0] for mode in expectations
            }
        zero = records["zero"]
        self.assertEqual(zero["status"], "completed")
        self.assertEqual(zero["observation"]["outcome"], expectations["zero"])
        self.assertEqual(zero["observation"]["matched"]["abs_l1_mass"], 0.0)
        self.assertTrue(
            zero["observation"]["matched"]["observed_abs_l1_zero"]
        )
        self.assertEqual(
            zero["observation"]["adapted_loss_reevaluation"]["exception"]["type"],
            "ValueError",
        )
        self.assertIn(
            "positive absolute L1 mass",
            zero["observation"]["adapted_loss_reevaluation"]["exception"]["message"],
        )
        positive = records["positive"]
        self.assertEqual(positive["observation"]["outcome"], "adapted-loss-returned")
        self.assertGreater(
            positive["observation"]["matched"]["abs_l1_mass"], 0.0
        )
        self.assertTrue(
            positive["observation"]["adapted_loss_reevaluation"]["returned"]
        )
        self.assertIsNone(
            positive["observation"]["adapted_loss_reevaluation"]["exception"]
        )
        nonfinite = records["nonfinite"]
        self.assertEqual(nonfinite["status"], "completed")
        self.assertEqual(
            nonfinite["observation"]["outcome"],
            expectations["nonfinite"],
        )
        self.assertFalse(nonfinite["observation"]["operands"]["mb"]["finite"])
        self.assertGreater(
            nonfinite["observation"]["operands"]["mb"]["nonfinite_count"], 0
        )
        self.assertIsNone(nonfinite["observation"]["matched"]["abs_l1_mass"])
        self.assertIn(
            "non-finite",
            nonfinite["observation"]["adapted_loss_reevaluation"]["exception"][
                "message"
            ],
        )
        json.dumps(records, allow_nan=False)

    def test_checkpoint_and_episode_integrity_fail_before_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = _synthetic_plan(directory)
            checkpoint = Path(plan["paths"]["checkpoint"])
            checkpoint.write_bytes(checkpoint.read_bytes() + b"x")
            record, model = _run(plan)
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["counts"]["forwards"], 0)
            self.assertIsNone(model)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = _synthetic_plan(directory)
            episode = Path(plan["paths"]["episode"])
            episode.write_bytes(episode.read_bytes() + b"x")
            record, model = _run(plan)
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["counts"]["forwards"], 0)
            self.assertIsNotNone(model)
            self.assertEqual(model.forward_calls, 0)

    def test_source_integrity_fails_before_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan,
                source_snapshot=lambda: {"synthetic/source.py": "0" * 64},
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertEqual(model.forward_calls, 0)
        self.assertEqual(record["failures"][0]["classification"], "provenance")

    def test_episode_loader_uses_no_target_and_metadata_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with np.load(plan["paths"]["episode"], allow_pickle=False) as archive:
                self.assertNotIn("target", archive.files)
            record, model = _run(plan)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(model.forward_calls, 1)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = _synthetic_plan(directory)
            episode = _write_episode(directory / "0025.npz", class_id=3)
            plan["episode"]["sha256"] = episode["sha256"]
            plan["episode"]["bytes"] = episode["bytes"]
            plan["on_failure"]["semantics"]["last_episode"] = dict(plan["episode"])
            plan["plan_sha256"] = diagnostic.canonical_sha256(
                {key: value for key, value in plan.items() if key != "plan_sha256"}
            )
            record, model = _run(plan)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertEqual(model.forward_calls, 0)
        self.assertEqual(record["failures"][0]["classification"], "provenance")

    def test_guard_budget_missing_stats_and_deadline_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            budget = FakeAllocator(
                {
                    "memory_allocated": 10,
                    "memory_reserved": 20,
                    "max_memory_allocated": 30,
                    "max_memory_reserved": diagnostic.MAX_BYTES + 1,
                }
            )
            record, model = _run(plan, guard=_guard(allocator=budget))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertIsNone(model)
        self.assertEqual(record["failures"][0]["classification"], "guard")
        self.assertFalse(record["guard"]["peaks_ok"])

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            missing = FakeAllocator(
                {
                    "memory_allocated": 10,
                    "memory_reserved": 20,
                    "max_memory_allocated": 30,
                }
            )
            record, model = _run(plan, guard=_guard(allocator=missing))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertIsNone(model)
        self.assertEqual(record["failures"][0]["classification"], "guard")
        self.assertFalse(record["guard"]["stats_available"])

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan,
                guard=_guard(deadline="2000-01-01T00:00:00+00:00"),
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertIsNone(model)
        self.assertEqual(record["failures"][0]["classification"], "guard")

    def test_exclusive_reservation_and_plan_header_rejects_unbounded_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "result.json"
            diagnostic._reserve_output(target, {"status": "reserved"})
            with self.assertRaises(FileExistsError):
                diagnostic._reserve_output(target, {"status": "reserved"})
            diagnostic._write_json_atomic(target, {"status": "completed"})
            self.assertEqual(json.loads(target.read_text())["status"], "completed")
            self.assertEqual(list(Path(tmp).glob("*.tmp*")), [])

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            plan["safety"]["fallback"] = "cpu"
            plan["plan_sha256"] = diagnostic.canonical_sha256(
                {key: value for key, value in plan.items() if key != "plan_sha256"}
            )
            with self.assertRaises(diagnostic.DiagnosticPlanError):
                diagnostic._validate_plan_header(plan)
            plan["safety"]["fallback"] = "none"
            plan["observation"]["expected_counts"]["forwards"] = 2
            plan["plan_sha256"] = diagnostic.canonical_sha256(
                {key: value for key, value in plan.items() if key != "plan_sha256"}
            )
            with self.assertRaises(diagnostic.DiagnosticPlanError):
                diagnostic._validate_plan_header(plan)

    def test_output_contains_no_arrays_and_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(plan)
        text = json.dumps(record, sort_keys=True, allow_nan=False)
        self.assertNotIn('"support": [', text)
        self.assertNotIn('"query": [', text)
        self.assertNotIn('"mask": [', text)
        self.assertNotIn('"target":', text)
        self.assertLess(len(text), 250_000)
        self.assertIn("scalar_masses", record["observation"])
        self.assertIn("zero_support", record["observation"])

    def test_restore_failure_is_reported_and_forward_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan,
                model_factory=lambda: RestoreFailModel(),
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(model.forward_calls, 1)
        self.assertFalse(record["state"]["restored"])
        self.assertTrue(record["state"]["restore_errors"])
        self.assertTrue(record["hooks"]["removed"])

    def test_post_forward_guard_failure_still_restores(self):
        for stage in ("after_forward", "before_restore"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                plan = _synthetic_plan(Path(tmp))
                guard = StageFailGuard(_guard(), stage)
                record, model = _run(plan, guard=guard)
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "guard")
            self.assertEqual(record["counts"]["forwards"], 1)
            self.assertEqual(model.forward_calls, 1)
            self.assertTrue(record["state"]["restored"])
            self.assertTrue(record["rng"]["restored"])
            self.assertTrue(record["grads"]["restored"])
            self.assertTrue(record["guard"]["stats_available"])

    def test_missing_pcm_mapping_is_reported_without_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan,
                model_factory=lambda: MissingPCMModel(),
            )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["adapted_loss_evaluations"], 0)
        self.assertEqual(
            record["observation"]["outcome"], "pcm-mapping-missing"
        )
        self.assertIsInstance(record["observation"]["matched"], dict)
        self.assertEqual(model.forward_calls, 1)
        json.dumps(record, allow_nan=False)

    def test_finalization_failure_does_not_replace_completed_record(self):
        record = {
            "status": "completed",
            "classification": "diagnostic",
            "counts": {"forwards": 1, "optimizer_steps": 0},
            "observation": {
                "scalar_masses": {"matched_abs_l1": 0.0},
                "matched": {"observed_abs_l1_zero": True},
                "adapted_loss_reevaluation": {"exception": None},
            },
            "reproduction": {"status": "non-exact-unverified-metadata"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "result.json"
            written = []

            def failing_writer(path, payload):
                written.append(payload)
                raise OSError("synthetic finalization failure")

            code = diagnostic._finalize_and_report(
                target,
                record,
                writer=failing_writer,
                printer=lambda *args, **kwargs: None,
            )
            self.assertEqual(code, 1)
            self.assertEqual(len(written), 1)
            self.assertIs(written[0], record)
            self.assertFalse(target.exists())

            def succeeding_writer(path, payload):
                written.append(payload)

            def failing_printer(*args, **kwargs):
                raise RuntimeError("synthetic print failure")

            code = diagnostic._finalize_and_report(
                target,
                record,
                writer=succeeding_writer,
                printer=failing_printer,
            )
        self.assertEqual(code, 0)
        self.assertEqual(len(written), 2)
        self.assertIs(written[1], record)

    def test_native_abs_mass_overflow_and_nonfinite_are_separate(self):
        overflow = torch.full((2, 2), 3e38)
        stats = diagnostic._operand_stats(
            "overflow", overflow, torch, diagnostic.NEAR_ZERO
        )
        self.assertTrue(stats["finite"])
        self.assertGreater(stats["abs_l1_mass"], 0.0)
        self.assertIsNone(stats["native_abs_l1_mass"])
        self.assertFalse(stats["native_abs_l1_mass_finite"])
        json.dumps(stats, allow_nan=False)

        nonfinite = torch.tensor(
            [[float("inf"), 1.0], [2.0, 3.0]], dtype=torch.float32
        )
        stats = diagnostic._operand_stats(
            "nonfinite", nonfinite, torch, diagnostic.NEAR_ZERO
        )
        self.assertFalse(stats["finite"])
        self.assertIsNone(stats["native_abs_l1_mass"])
        self.assertFalse(stats["native_abs_l1_mass_finite"])
        json.dumps(stats, allow_nan=False)

        huge = torch.tensor([[1e308, 1e308]], dtype=torch.float64)
        stats = diagnostic._operand_stats(
            "huge", huge, torch, diagnostic.NEAR_ZERO
        )
        self.assertTrue(stats["finite"])
        self.assertIsNone(stats["abs_l1_mass"])
        self.assertIn("cpu64", stats["abs_l1_mass_reason"])
        json.dumps(stats, allow_nan=False)

    def test_production_shaped_initial_state_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            initial = plan.pop("initial_state")
            plan["plan_sha256"] = diagnostic.canonical_sha256(
                {key: value for key, value in plan.items() if key != "plan_sha256"}
            )
            record, _ = _run(plan)
        self.assertEqual(record["checkpoint"]["initial_state"], initial)
        self.assertTrue(
            record["checkpoint"]["initial_vs_failed"]["available"]
        )

    def test_reconstructed_attention_nonfinite_is_not_emitted(self):
        captures = {
            "support_q": {"tensor": torch.full((2, 4), 3e38)},
            "support_k": {"tensor": torch.full((4, 4), 3e38)},
            "support_v": {"tensor": torch.ones((4, 4))},
        }
        result = diagnostic._reconstruct_attention(
            captures,
            heads=1,
            head_dim=4,
            torch_mod=torch,
            saturation_epsilon=diagnostic.SATURATION_EPSILON,
        )
        self.assertFalse(result["available"])
        self.assertFalse(result["stages"]["support"]["available"])
        json.dumps(result, allow_nan=False)

    def test_expected_plan_hash_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
        diagnostic._validate_expected_plan_sha256(
            plan, plan["plan_sha256"]
        )
        with self.assertRaises(diagnostic.DiagnosticPlanError):
            diagnostic._validate_expected_plan_sha256(plan, "0" * 64)
        with self.assertRaises(diagnostic.DiagnosticPlanError):
            diagnostic._validate_expected_plan_sha256(plan, "not-a-hash")

    def test_deadline_alarm_failure_prevents_forward_and_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            guard = AlarmFailGuard(_guard())
            record, model = _run(plan, guard=guard)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "guard")
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertEqual(record["counts"]["forwards_completed"], 0)
        self.assertEqual(record["counts"]["forward_preparations"], 1)
        self.assertEqual(model.forward_calls, 0)
        self.assertTrue(record["forward"]["preparation_attempted"])
        self.assertFalse(record["forward"]["call_started"])
        self.assertTrue(record["state"]["restored"])
        self.assertTrue(record["forward"]["deadline_alarm_available"])
        self.assertFalse(record["forward"]["deadline_alarm_armed"])

    def test_outer_failure_includes_guard_and_zero_forward_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
        guard = _guard()
        guard("before_checkpoint_load", 0)
        record = diagnostic._build_outer_failure(
            plan,
            RuntimeError("synthetic setup failure"),
            stage="synthetic_setup",
            guard=guard,
        )
        self.assertEqual(record["counts"]["forwards"], 0)
        self.assertIn("guard", record)
        self.assertTrue(record["guard"]["stats_available"])
        self.assertEqual(record["classification"], "implementation")

    def test_plan_only_import_does_not_load_torch_or_numpy(self):
        code = f"""
import importlib.util, sys
path = {str(DIAGNOSTIC_PATH)!r}
spec = importlib.util.spec_from_file_location('plan_only_diag', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert 'torch' not in sys.modules, 'torch imported on plan path'
assert 'numpy' not in sys.modules, 'numpy imported on plan path'
print(module.SCHEMA)
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), diagnostic.SCHEMA)

    def test_native_zero_cpu64_positive_is_not_fake_agreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            original_probe = diagnostic._native_abs_l1_probe

            def fake_probe(name, value, torch_mod):
                if name.startswith("matched"):
                    return 0.0, True, None
                return original_probe(name, value, torch_mod)

            with unittest.mock.patch.object(
                diagnostic, "_native_abs_l1_probe", side_effect=fake_probe
            ):
                record, _ = _run(plan, mode="positive")
        matched = record["observation"]["matched"]
        self.assertEqual(matched["native_mass_state"], "exact_zero")
        self.assertEqual(matched["native_abs_l1_mass"], 0.0)
        self.assertTrue(matched["observed_abs_l1_zero"])
        self.assertFalse(matched["observed_abs_l1_positive"])
        self.assertGreater(matched["abs_l1_mass"], 0.0)
        self.assertEqual(matched["cpu64_mass_state"], "positive")
        self.assertFalse(matched["cpu64_observed_abs_l1_zero"])
        self.assertFalse(matched["native_cpu64_mass_agreement"])
        self.assertEqual(
            record["observation"]["outcome"],
            "matched-exact-zero-mass-observed",
        )
        reproduction = record["reproduction"]
        self.assertTrue(reproduction["observed_matched_mass_zero"])
        self.assertFalse(reproduction["observed_cpu64_matched_mass_zero"])
        self.assertTrue(
            reproduction["mass_observation_consistent_with_original"]
        )
        summary = diagnostic._execution_summary(record)
        self.assertTrue(summary["observed_matched_mass_zero"])
        self.assertEqual(summary["matched_native_abs_l1_mass"], 0.0)
        self.assertGreater(summary["matched_cpu64_abs_l1_mass"], 0.0)
        comparison = record["observation"]["adapted_domain_comparison"]
        self.assertFalse(comparison["loss_domain_consistent_with_original"])
        self.assertTrue(
            record["reproduction"]["inconsistent_with_original_report"]
        )
        json.dumps(record, allow_nan=False)

    def test_native_zero_matching_adapted_exception_is_loss_domain_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            original_probe = diagnostic._native_abs_l1_probe

            def fake_probe(name, value, torch_mod):
                if name.startswith("matched"):
                    return 0.0, True, None
                return original_probe(name, value, torch_mod)

            reevaluation = {
                "attempted": True,
                "returned": False,
                "value": None,
                "finite": None,
                "exception": {
                    "type": "ValueError",
                    "message": "matched must have a positive absolute L1 mass",
                },
            }
            with unittest.mock.patch.object(
                diagnostic, "_native_abs_l1_probe", side_effect=fake_probe
            ), unittest.mock.patch.object(
                diagnostic, "_adapted_reevaluation", return_value=reevaluation
            ):
                record, _ = _run(plan, mode="zero")
        comparison = record["observation"]["adapted_domain_comparison"]
        self.assertTrue(comparison["adapted_exception_exact_match"])
        self.assertTrue(comparison["loss_domain_consistent_with_original"])
        self.assertEqual(
            record["reproduction"]["status"],
            "non-exact-consistent-loss-domain-verdict",
        )
        self.assertFalse(
            record["reproduction"]["inconsistent_with_original_report"]
        )

    def test_native_unavailable_cpu64_positive_is_not_interpreted(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            original_probe = diagnostic._native_abs_l1_probe

            def fake_probe(name, value, torch_mod):
                if name.startswith("matched"):
                    return None, False, "simulated native unavailability"
                return original_probe(name, value, torch_mod)

            with unittest.mock.patch.object(
                diagnostic, "_native_abs_l1_probe", side_effect=fake_probe
            ):
                record, _ = _run(plan, mode="positive")
        matched = record["observation"]["matched"]
        self.assertEqual(matched["native_mass_state"], "unavailable")
        self.assertIsNone(matched["native_abs_l1_mass"])
        self.assertIsNone(matched["observed_abs_l1_zero"])
        self.assertIsNone(matched["observed_abs_l1_positive"])
        self.assertGreater(matched["abs_l1_mass"], 0.0)
        self.assertEqual(matched["cpu64_mass_state"], "positive")
        self.assertIsNone(matched["native_cpu64_mass_agreement"])
        self.assertEqual(
            record["observation"]["outcome"],
            "nonfinite-or-unavailable-mass",
        )
        reproduction = record["reproduction"]
        self.assertIsNone(reproduction["observed_matched_mass_zero"])
        self.assertFalse(reproduction["observed_cpu64_matched_mass_zero"])
        self.assertIsNone(reproduction["mass_observation_consistent_with_original"])
        self.assertIsNot(reproduction["inconsistent_with_original_report"], True)
        summary = diagnostic._execution_summary(record)
        self.assertIsNone(summary["observed_matched_mass_zero"])
        self.assertIsNone(summary["matched_native_abs_l1_mass"])
        self.assertGreater(summary["matched_cpu64_abs_l1_mass"], 0.0)
        json.dumps(record, allow_nan=False)

    def test_transport_float_differences_do_not_break_loss_domain_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            plan["on_failure"]["semantics"]["error"][
                "precision_policy_metrics"
            ] = {"precision": "fp32", "scale": 1.0}
            record, _ = _run(
                plan,
                model_factory=lambda: TinyModel(
                    mode="zero",
                    solver_metrics={"precision": "fp32", "scale": 1.0000001},
                ),
            )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(
            record["observation"]["outcome"],
            "matched-exact-zero-mass-observed",
        )
        comparison = record["observation"]["adapted_domain_comparison"]
        self.assertFalse(comparison["transport_metadata_exact_match"])
        self.assertEqual(comparison["status"], "differences")
        self.assertTrue(comparison["adapted_exception_exact_match"])
        self.assertTrue(comparison["loss_domain_consistent_with_original"])
        self.assertTrue(record["observation"]["diagnostics_contract_ok"])
        self.assertEqual(
            record["reproduction"]["status"],
            "non-exact-consistent-loss-domain-verdict",
        )
        self.assertFalse(record["reproduction"]["inconsistent_with_original_report"])
        self.assertFalse(
            record["reproduction"]["transport_metadata_exact_match"]
        )
        json.dumps(record, allow_nan=False)

    def test_matching_transport_metadata_does_not_imply_loss_domain_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            plan["on_failure"]["semantics"]["error"][
                "precision_policy_metrics"
            ] = {"precision": "fp32"}
            record, _ = _run(
                plan,
                model_factory=lambda: TinyModel(
                    mode="positive",
                    solver_metrics={"precision": "fp32"},
                ),
            )
        comparison = record["observation"]["adapted_domain_comparison"]
        self.assertTrue(comparison["transport_metadata_exact_match"])
        self.assertFalse(comparison["adapted_exception_exact_match"])
        self.assertFalse(comparison["loss_domain_consistent_with_original"])
        self.assertEqual(
            record["reproduction"]["status"],
            "non-exact-inconsistent-loss-domain-verdict",
        )
        self.assertTrue(record["reproduction"]["inconsistent_with_original_report"])

    def test_svd_contract_requires_exact_cpu64_native_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(
                plan,
                model_factory=lambda: TinyModel(
                    mode="zero", svd_fn_name="native_svd"
                ),
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "contract")
        self.assertEqual(
            [item["stage"] for item in record["failures"]],
            ["diagnostics_contract"],
        )
        self.assertFalse(record["observation"]["diagnostics_contract_ok"])
        self.assertFalse(
            record["observation"]["diagnostics_contract"]["svd_ok"]
        )
        self.assertEqual(
            record["observation"]["diagnostics_contract"]["svd_observed"],
            "native_svd",
        )
        self.assertIsNone(
            record["reproduction"]["loss_domain_consistent_with_original"]
        )
        self.assertIsNone(
            record["reproduction"]["inconsistent_with_original_report"]
        )
        self.assertEqual(
            record["reproduction"]["status"],
            "non-exact-unverified-loss-domain-verdict",
        )

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            plan["observation"]["expected_diagnostics"]["svd_fn_name"] = "native_svd"
            record, _ = _run(
                plan,
                model_factory=lambda: TinyModel(
                    mode="zero", svd_fn_name="native_svd"
                ),
            )
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["observation"]["diagnostics_contract_ok"])
        self.assertFalse(
            record["observation"]["diagnostics_contract"]["svd_ok"]
        )

    def test_observation_failure_after_completed_forward_is_labelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic,
                "_observe",
                side_effect=RuntimeError("synthetic observation failure"),
            ):
                record, model = _run(plan)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "observation")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 1)
        self.assertEqual(model.forward_calls, 1)
        observation = record["observation"]
        self.assertEqual(observation["outcome"], "observation-failed")
        self.assertNotIn("forward-not-completed", observation["missing"])
        self.assertIn("observation-failed", observation["missing"])
        self.assertEqual(
            observation["observation_error"]["message"],
            "synthetic observation failure",
        )
        self.assertTrue(record["attention"]["available"])
        self.assertNotEqual(
            record["attention"].get("reason"), "forward not completed"
        )
        self.assertEqual(
            [item["stage"] for item in record["failures"]],
            ["observation"],
        )
        record_text = json.dumps(record)
        self.assertNotIn("forward not completed", record_text)
        self.assertNotIn("forward-not-completed", record_text)
        json.dumps(record, allow_nan=False)

    def test_observation_operational_oom_in_helpers_fails_closed(self):
        cases = (
            ("native-probe", "_native_abs_l1_probe", 0),
            ("matched-stats", "_matched_stats", 0),
            ("attention", "_reconstruct_attention", 1),
        )
        for name, attribute, expected_adapted in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                plan = _synthetic_plan(Path(tmp))
                with unittest.mock.patch.object(
                    diagnostic,
                    attribute,
                    side_effect=torch.OutOfMemoryError("synthetic helper OOM"),
                ):
                    record, model = _run(plan)
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["classification"], "observation")
                self.assertEqual(record["counts"]["forwards"], 1)
                self.assertEqual(record["counts"]["forwards_completed"], 1)
                self.assertEqual(
                    record["counts"]["adapted_loss_evaluations"],
                    expected_adapted,
                )
                self.assertEqual(model.forward_calls, 1)
                self.assertIsNone(
                    record["observation"]["adapted_domain_comparison"]
                )
                self.assertIsNone(
                    record["reproduction"]["loss_domain_consistent_with_original"]
                )
                self.assertIsNone(
                    record["reproduction"]["inconsistent_with_original_report"]
                )
                observation_failures = [
                    item
                    for item in record["failures"]
                    if item["stage"] == "observation"
                ]
                self.assertEqual(len(observation_failures), 1)
                self.assertEqual(
                    observation_failures[0]["classification"], "resource"
                )
                json.dumps(record, allow_nan=False)

    def test_observation_precision_metrics_oom_fails_closed(self):
        class OOMMetricsSolver:
            @property
            def last_metrics(self):
                raise torch.OutOfMemoryError("synthetic metrics OOM")

        def factory():
            model = TinyModel()
            model.pcm.transport_solver = OOMMetricsSolver()
            return model

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(plan, model_factory=factory)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "observation")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["adapted_loss_evaluations"], 0)
        self.assertEqual(model.forward_calls, 1)
        self.assertIsNone(record["observation"]["adapted_domain_comparison"])
        self.assertIsNone(
            record["reproduction"]["loss_domain_consistent_with_original"]
        )
        self.assertIsNone(
            record["reproduction"]["inconsistent_with_original_report"]
        )
        observation_failures = [
            item for item in record["failures"] if item["stage"] == "observation"
        ]
        self.assertEqual(len(observation_failures), 1)
        self.assertEqual(observation_failures[0]["classification"], "resource")
        json.dumps(record, allow_nan=False)

    def test_forward_failure_collects_partial_diagnostics_before_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan,
                model_factory=lambda: TinyModel(
                    fail_after_projections=True,
                    solver_metrics={"precision": "fp32"},
                ),
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 0)
        self.assertEqual(model.forward_calls, 1)
        partial = record["observation"]["partial_diagnostics"]
        self.assertTrue(partial["collected_before_clear"])
        self.assertEqual(partial["failure_classification"], "implementation")
        self.assertEqual(
            partial["precision_policy_metrics"], {"precision": "fp32"}
        )
        self.assertEqual(
            sum(
                1
                for item in partial["captures"].values()
                if item["captured"]
            ),
            len(diagnostic.PROJECTION_NAMES),
        )
        self.assertTrue(partial["attention_reconstructed"])
        self.assertTrue(record["attention"]["available"])
        self.assertEqual(
            record["forward"]["error"]["message"],
            "synthetic forward failure after projections",
        )
        json.dumps(record, allow_nan=False)

    def test_resource_forward_failure_skips_attention_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic,
                "_capture_state",
                side_effect=AssertionError("state capture called"),
            ), unittest.mock.patch.object(
                diagnostic,
                "_observe",
                side_effect=AssertionError("observe called"),
            ), unittest.mock.patch.object(
                diagnostic,
                "_reconstruct_attention",
                side_effect=AssertionError("attention recomputed"),
            ):
                record, model = _run(
                    plan,
                    model_factory=lambda: TinyModel(
                        fail_with_resource=True,
                        solver_metrics={"precision": "fp32"},
                    ),
                )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(model.forward_calls, 1)
        partial = record["observation"]["partial_diagnostics"]
        self.assertEqual(partial["failure_classification"], "resource")
        self.assertFalse(partial["attention_reconstructed"])
        self.assertIn("resource", partial["attention_skipped_reason"])
        self.assertEqual(
            partial["precision_policy_metrics"], {"precision": "fp32"}
        )
        self.assertFalse(record["attention"]["available"])
        self.assertIn("resource", record["attention"]["reason"])
        self.assertTrue(record["state"]["after_forward"]["skipped"])
        self.assertFalse(record["rng"]["consumed_by_forward"])
        self.assertTrue(record["state"]["restored"])
        json.dumps(record, allow_nan=False)

    def test_guard_failure_after_forward_skips_allocating_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            guard = StageFailGuard(_guard(), "after_forward")
            with unittest.mock.patch.object(
                diagnostic,
                "_capture_state",
                side_effect=AssertionError("state capture called"),
            ), unittest.mock.patch.object(
                diagnostic,
                "_observe",
                side_effect=AssertionError("observe called"),
            ), unittest.mock.patch.object(
                diagnostic,
                "_reconstruct_attention",
                side_effect=AssertionError("attention recomputed"),
            ):
                record, model = _run(plan, guard=guard)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "guard")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 1)
        self.assertEqual(model.forward_calls, 1)
        observation = record["observation"]
        self.assertEqual(
            observation["outcome"],
            "observation-skipped-after-guard-failure",
        )
        self.assertNotIn("forward-not-completed", observation["missing"])
        self.assertIn("observation-skipped-after-guard-failure", observation["missing"])
        self.assertIn("guard/resource failure", observation["matched"]["reason"])
        partial = observation["partial_diagnostics"]
        self.assertEqual(partial["failure_classification"], "guard")
        self.assertFalse(partial["attention_reconstructed"])
        self.assertFalse(record["attention"]["available"])
        self.assertTrue(record["state"]["after_forward"]["skipped"])
        self.assertFalse(record["rng"]["consumed_by_forward"])
        self.assertTrue(record["state"]["restored"])
        self.assertTrue(record["guard"]["stats_available"])
        json.dumps(record, allow_nan=False)

    def test_state_capture_error_does_not_mask_forward_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic,
                "_capture_state",
                side_effect=RuntimeError("synthetic capture failure"),
            ):
                record, model = _run(plan, fail_forward=True)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 0)
        self.assertEqual(model.forward_calls, 1)
        stages = [item["stage"] for item in record["failures"]]
        self.assertEqual(stages, ["forward", "after_forward_state"])
        self.assertEqual(
            record["failures"][0]["message"],
            "synthetic forward failure",
        )
        self.assertIn(
            "synthetic capture failure",
            record["state"]["after_forward"]["error"],
        )
        json.dumps(record, allow_nan=False)

    def test_training_path_raw_eq9_rejection_is_labelled_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(
                plan,
                model_factory=lambda: TinyModel(
                    mode="positive", raw_eq9_nonfinite=True
                ),
            )
        observation = record["observation"]
        self.assertFalse(observation["raw_eq9"]["finite"])
        self.assertTrue(observation["adapted_loss_reevaluation"]["returned"])
        training_path = observation["training_path"]
        self.assertFalse(training_path["training_executed"])
        self.assertEqual(
            training_path["outcome"],
            "inferred-pcm-raw-eq9-gate-rejected-before-adapted-objective",
        )
        self.assertFalse(training_path["pcm_raw_eq9_gate_passed"])
        self.assertIsNone(training_path["adapted_objective_reached"])
        self.assertFalse(training_path["inferred_adapted_objective_reached"])
        self.assertFalse(
            training_path["observed_adapted_reevaluation_matches_training_order"]
        )
        self.assertIn("before calling adapted_pcm_loss", training_path["note"])
        self.assertIn("no training step was executed", training_path["note"])
        self.assertIn(
            "inferred training raw-Eq.9 gate rejects non-finite raw Eq.9",
            observation["outcome_scope"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(plan, mode="positive")
        training_path = record["observation"]["training_path"]
        self.assertFalse(training_path["training_executed"])
        self.assertEqual(
            training_path["outcome"],
            "inferred-pcm-raw-eq9-gate-passed-adapted-objective-conditional",
        )
        self.assertTrue(training_path["pcm_raw_eq9_gate_passed"])
        self.assertIsNone(training_path["adapted_objective_reached"])
        self.assertTrue(training_path["inferred_adapted_objective_reached"])
        self.assertIsNone(
            training_path["observed_adapted_reevaluation_matches_training_order"]
        )

    def test_training_path_uses_pcm_loss_be_not_top_level_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(
                plan,
                model_factory=lambda: TinyModel(
                    mode="positive", pcm_raw_eq9_nonfinite=True
                ),
            )
        observation = record["observation"]
        self.assertTrue(observation["raw_eq9"]["finite"])
        training_path = observation["training_path"]
        self.assertEqual(
            training_path["raw_eq9_source"], "pcm_output['loss_be']"
        )
        self.assertFalse(training_path["raw_eq9_finite"])
        self.assertEqual(
            training_path["outcome"],
            "inferred-pcm-raw-eq9-gate-rejected-before-adapted-objective",
        )
        self.assertFalse(training_path["pcm_raw_eq9_gate_passed"])
        self.assertIn(
            "no training step was executed", training_path["note"]
        )

    def test_replay_reason_constant_does_not_claim_rng_consumed(self):
        joined = " ".join(diagnostic.NOT_EXACT_PREFAILURE_REPLAY_REASONS)
        self.assertIn("BN buffers", joined)
        self.assertIn("unchanged", joined)
        self.assertIn("kernel numerical determinism", joined)
        self.assertNotIn("RNG state in the checkpoint already includes", joined)
        self.assertIn(
            "does not establish whether the failing forward consumed RNG",
            joined,
        )

    def test_adapted_oom_unexpected_and_contract_errors_fail_closed(self):
        cases = (
            ("oom", torch.OutOfMemoryError("synthetic allocation refusal"), "resource", "raise"),
            ("guard", pg_training.BudgetExceededError("synthetic adapted guard"), "guard", "raise"),
            ("runtime", RuntimeError("synthetic adapted failure"), "implementation", "raise"),
            ("value", ValueError("synthetic unlisted value failure"), "implementation", "raise"),
            ("contract", None, "implementation", "non-scalar"),
            ("nonfinite-nan", None, "implementation", "nan"),
            ("nonfinite-inf", None, "implementation", "inf"),
        )
        for name, error, classification, kind in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                plan = _synthetic_plan(Path(tmp))
                if kind == "raise":
                    patcher = unittest.mock.patch.object(
                        pg_training.adapted_pcm,
                        "adapted_pcm_loss",
                        side_effect=error,
                    )
                else:
                    returned = {
                        "non-scalar": torch.zeros(2),
                        "nan": torch.tensor(float("nan")),
                        "inf": torch.tensor(float("inf")),
                    }[kind]
                    patcher = unittest.mock.patch.object(
                        pg_training.adapted_pcm,
                        "adapted_pcm_loss",
                        return_value=returned,
                    )
                with patcher:
                    record, model = _run(plan)
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["classification"], "observation")
                self.assertEqual(record["counts"]["forwards"], 1)
                self.assertEqual(record["counts"]["forwards_completed"], 1)
                self.assertEqual(record["counts"]["adapted_loss_evaluations"], 1)
                self.assertEqual(model.forward_calls, 1)
                reevaluation = record["observation"]["adapted_loss_reevaluation"]
                self.assertTrue(reevaluation["attempted"])
                self.assertFalse(reevaluation["returned"])
                self.assertIsNone(reevaluation["exception"])
                self.assertIsNotNone(reevaluation["failure"])
                self.assertIsNone(record["observation"]["adapted_domain_comparison"])
                self.assertIsNone(
                    record["reproduction"]["loss_domain_consistent_with_original"]
                )
                self.assertIsNone(
                    record["reproduction"]["inconsistent_with_original_report"]
                )
                observation_failures = [
                    item
                    for item in record["failures"]
                    if item["stage"] == "observation"
                ]
                self.assertEqual(len(observation_failures), 1)
                self.assertEqual(
                    observation_failures[0]["classification"], classification
                )
                json.dumps(record, allow_nan=False)

    def test_known_adapted_value_error_is_a_measured_domain_outcome(self):
        class DomainValueErrorAdapted:
            def adapted_pcm_loss(self, pcm_output):
                raise ValueError(
                    "matched must have a positive absolute L1 mass"
                )

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan,
                mode="positive",
                adapted_mod=DomainValueErrorAdapted(),
            )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["failures"], [])
        self.assertEqual(record["counts"]["adapted_loss_evaluations"], 1)
        self.assertEqual(model.forward_calls, 1)
        reevaluation = record["observation"]["adapted_loss_reevaluation"]
        self.assertEqual(reevaluation["exception"]["type"], "ValueError")
        self.assertIsNone(reevaluation["failure"])
        comparison = record["observation"]["adapted_domain_comparison"]
        self.assertTrue(comparison["adapted_exception_exact_match"])
        self.assertFalse(comparison["loss_domain_consistent_with_original"])
        self.assertEqual(
            record["reproduction"]["status"],
            "non-exact-inconsistent-loss-domain-verdict",
        )
        json.dumps(record, allow_nan=False)

    def test_failed_restore_operations_are_not_reported_restored_with_unchanged_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            real_rng_restore = pg_training.rng_restore
            rng_calls = {"count": 0}

            def failing_second_rng_restore(snapshot):
                rng_calls["count"] += 1
                if rng_calls["count"] >= 2:
                    raise RuntimeError("synthetic rng restore failure")
                return real_rng_restore(snapshot)

            with unittest.mock.patch.object(
                diagnostic,
                "_restore_grads",
                side_effect=RuntimeError("synthetic gradient restore failure"),
            ), unittest.mock.patch.object(
                diagnostic,
                "_restore_training_modes",
                side_effect=RuntimeError("synthetic mode restore failure"),
            ), unittest.mock.patch.object(
                pg_training,
                "rng_restore",
                side_effect=failing_second_rng_restore,
            ):
                record, model = _run(
                    plan, model_factory=lambda: EarlyFailRestoreFailModel()
                )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["forwards_completed"], 0)
        self.assertEqual(model.forward_calls, 1)
        self.assertFalse(record["state"]["restored"])
        self.assertFalse(record["rng"]["restored"])
        self.assertFalse(record["grads"]["restored"])
        self.assertFalse(record["training_mode"]["restored"])
        verification = record["state"]["after_restore"]["verification"]
        self.assertFalse(verification["model_state_restored"])
        self.assertFalse(verification["grads_restored"])
        self.assertFalse(verification["rng_restored"])
        self.assertFalse(verification["training_mode_restored"])
        self.assertEqual(len(record["state"]["restore_errors"]), 4)
        # These values were already unchanged before restoration; only the
        # failed restore operations make the restored flags false.
        self.assertEqual(
            record["state"]["after_restore"]["hashes"]["model_state_sha256"],
            record["state"]["before"]["hashes"]["model_state_sha256"],
        )
        self.assertEqual(
            record["state"]["after_restore"]["hashes"]["bn_buffer_sha256"],
            record["state"]["before"]["hashes"]["bn_buffer_sha256"],
        )
        self.assertEqual(
            record["grads"]["after_restore"]["sha256_non_none"],
            record["grads"]["before"]["sha256_non_none"],
        )
        self.assertEqual(
            record["training_mode"]["after_restore"]["sha256"],
            record["training_mode"]["before"]["sha256"],
        )
        self.assertEqual(
            record["rng"]["after_restore_digest"],
            record["rng"]["before_forward_digest"],
        )
        self.assertEqual(
            [item["stage"] for item in record["failures"]],
            ["forward", "state_restore"],
        )
        json.dumps(record, allow_nan=False)

    def test_restore_verification_errors_are_retained_and_not_reported_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic,
                "_grads_equal",
                side_effect=RuntimeError(
                    "synthetic gradient verification failure"
                ),
            ):
                record, _ = _run(plan)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        self.assertFalse(record["state"]["restored"])
        self.assertFalse(record["grads"]["restored"])
        self.assertTrue(record["rng"]["restored"])
        self.assertTrue(record["training_mode"]["restored"])
        verification = record["state"]["after_restore"]["verification"]
        self.assertTrue(verification["model_state_restored"])
        self.assertTrue(verification["rng_restored"])
        self.assertTrue(verification["training_mode_restored"])
        self.assertIn(
            "gradient verification failed",
            " ".join(record["state"]["restore_errors"]),
        )
        json.dumps(record, allow_nan=False)

    def test_restore_state_hash_error_marks_model_state_unrestored(self):
        real_state_hashes = diagnostic._state_hashes
        calls = {"count": 0}

        def failing_third_state_hashes(model, training_mod):
            calls["count"] += 1
            if calls["count"] >= 3:
                raise RuntimeError("synthetic state hash failure")
            return real_state_hashes(model, training_mod)

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic,
                "_state_hashes",
                side_effect=failing_third_state_hashes,
            ):
                record, _ = _run(plan)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        self.assertFalse(record["state"]["restored"])
        verification = record["state"]["after_restore"]["verification"]
        self.assertFalse(verification["model_state_restored"])
        self.assertIn(
            "state hash verification failed",
            " ".join(record["state"]["restore_errors"]),
        )
        json.dumps(record, allow_nan=False)

    def test_restore_summary_error_prevents_aggregate_restored(self):
        real_summary = diagnostic._summarize_grads
        calls = {"count": 0}

        def failing_third_summary(snapshot, training_mod):
            calls["count"] += 1
            if calls["count"] >= 3:
                raise RuntimeError("synthetic gradient summary failure")
            return real_summary(snapshot, training_mod)

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic,
                "_summarize_grads",
                side_effect=failing_third_summary,
            ):
                record, _ = _run(plan)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        verification = record["state"]["after_restore"]["verification"]
        self.assertTrue(verification["model_state_restored"])
        self.assertTrue(verification["grads_restored"])
        self.assertTrue(verification["rng_restored"])
        self.assertTrue(verification["training_mode_restored"])
        self.assertFalse(record["state"]["restored"])
        self.assertIn(
            "gradient summary failed",
            " ".join(record["state"]["restore_errors"]),
        )
        json.dumps(record, allow_nan=False)

    def test_forward_oom_is_classified_resource_and_state_restore_keeps_precedence(self):
        self.assertEqual(
            diagnostic._classify_failure(
                torch.OutOfMemoryError("synthetic allocation refusal"),
                pg_training,
            ),
            "resource",
        )
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(plan, model_factory=lambda: OOMForwardModel())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "resource")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(model.forward_calls, 1)
        forward_failures = [
            item for item in record["failures"] if item["stage"] == "forward"
        ]
        self.assertEqual(len(forward_failures), 1)
        self.assertEqual(forward_failures[0]["classification"], "resource")
        self.assertEqual(forward_failures[0]["type"], "OutOfMemoryError")

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, model = _run(
                plan, model_factory=lambda: OOMForwardRestoreFailModel()
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertFalse(record["state"]["restored"])
        failures = {item["stage"]: item for item in record["failures"]}
        self.assertEqual(failures["forward"]["classification"], "resource")
        self.assertEqual(
            failures["state_restore"]["classification"], "state_restore"
        )
        json.dumps(record, allow_nan=False)

    def test_capture_caps_fail_closed_even_with_authorized_plan_hash(self):
        cases = (
            ("tensor", diagnostic.CAPTURE_TENSOR_BYTES + 1,
             diagnostic.CAPTURE_TOTAL_BYTES),
            ("total", diagnostic.CAPTURE_TENSOR_BYTES,
             diagnostic.CAPTURE_TOTAL_BYTES + 1),
            ("tensor-exceeds-total", 2, 1),
        )
        for name, tensor_cap, total_cap in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                plan = _synthetic_plan(directory)
                plan["observation"]["capture_tensor_bytes"] = tensor_cap
                plan["observation"]["capture_total_bytes"] = total_cap
                plan["plan_sha256"] = diagnostic.canonical_sha256(
                    {k: v for k, v in plan.items() if k != "plan_sha256"}
                )
                with self.assertRaises(diagnostic.DiagnosticPlanError):
                    diagnostic._validate_plan_header(plan)
                with self.assertRaises(diagnostic.DiagnosticPlanError):
                    _run(plan)

                plan_path = directory / "plan.json"
                plan_path.write_text(json.dumps(plan))
                target = directory / "result.json"
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = diagnostic._execute(
                        plan_path,
                        target,
                        "2030-01-01T00:00:00+00:00",
                        plan["plan_sha256"],
                    )
                self.assertEqual(code, 2)
                self.assertFalse(target.exists())
                report = json.loads(stderr.getvalue())
                self.assertEqual(report["classification"], "provenance")

    def test_output_refuses_plan_path_and_keeps_exclusive_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = _synthetic_plan(directory)
            plan_path = directory / "plan.json"
            plan_path.write_text(json.dumps(plan))
            original = plan_path.read_bytes()
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = diagnostic._execute(
                    plan_path,
                    plan_path,
                    "2030-01-01T00:00:00+00:00",
                    plan["plan_sha256"],
                )
            self.assertEqual(code, 2)
            self.assertEqual(plan_path.read_bytes(), original)
            report = json.loads(stderr.getvalue())
            self.assertEqual(report["classification"], "provenance")
            with self.assertRaises(diagnostic.EvidenceIntegrityError):
                diagnostic._assert_output_not_protected(
                    plan_path, plan, plan_path
                )

            target = directory / "result.json"
            target.write_text("existing")
            with self.assertRaises(FileExistsError):
                diagnostic._reserve_output(target, {})
            self.assertEqual(target.read_text(), "existing")

    def test_peak_reset_runs_once_before_model_build_and_scope_is_reported(self):
        order = []

        def fake_reset(torch_mod, device):
            order.append("reset")
            return {
                "requested": True,
                "attempted": True,
                "reset": True,
                "reason": None,
            }

        def builder():
            order.append("build")
            return TinyModel()

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic, "_reset_peak_stats", side_effect=fake_reset
            ) as reset:
                record, _ = _run(
                    plan,
                    model_factory=builder,
                    reset_peak_stats=True,
                )
        self.assertEqual(order, ["reset", "build"])
        self.assertEqual(reset.call_count, 1)
        self.assertTrue(record["guard"]["peak_stats_reset"]["reset"])
        self.assertIn("reset once", record["guard"]["peak_scope"])

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            record, _ = _run(plan)
        self.assertFalse(record["guard"]["peak_stats_reset"]["requested"])
        self.assertIn("not fresh", record["guard"]["peak_scope"])

    def test_peak_reset_helper_reports_failures(self):
        class FakeXPU:
            def __init__(self, error=None):
                self.calls = 0
                self.error = error

            def reset_peak_memory_stats(self):
                self.calls += 1
                if self.error is not None:
                    raise self.error

        xpu = FakeXPU()
        result = diagnostic._reset_peak_stats(
            types.SimpleNamespace(xpu=xpu), "xpu"
        )
        self.assertTrue(result["reset"])
        self.assertEqual(xpu.calls, 1)
        result = diagnostic._reset_peak_stats(
            types.SimpleNamespace(xpu=xpu), "cpu"
        )
        self.assertFalse(result["attempted"])
        self.assertEqual(xpu.calls, 1)
        failing = FakeXPU(torch.OutOfMemoryError("synthetic reset failure"))
        with self.assertRaises(torch.OutOfMemoryError):
            diagnostic._reset_peak_stats(
                types.SimpleNamespace(xpu=failing), "xpu"
            )
        result = diagnostic._reset_peak_stats(types.SimpleNamespace(), "xpu")
        self.assertFalse(result["attempted"])
        self.assertIn("unavailable", result["reason"])

    def test_peak_reset_operational_failure_aborts_run(self):
        def failing_reset(torch_mod, device):
            raise torch.OutOfMemoryError("synthetic reset OOM")

        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
            with unittest.mock.patch.object(
                diagnostic, "_reset_peak_stats", side_effect=failing_reset
            ):
                record, model = _run(plan, reset_peak_stats=True)
        self.assertIsNone(model)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "resource")
        self.assertEqual(record["counts"]["forwards"], 0)
        reset = record["guard"]["peak_stats_reset"]
        self.assertTrue(reset["requested"])
        self.assertTrue(reset["attempted"])
        self.assertFalse(reset["reset"])
        self.assertIn("did not complete", reset["reason"])
        self.assertIn("not reset", record["guard"]["peak_scope"])
        json.dumps(record, allow_nan=False)

    def test_environment_classification_and_runtime_identity(self):
        error = diagnostic.DiagnosticEnvironmentError("synthetic environment")
        self.assertEqual(
            diagnostic._classify_failure(error, pg_training), "environment"
        )
        with tempfile.TemporaryDirectory() as tmp:
            plan = _synthetic_plan(Path(tmp))
        outer = diagnostic._build_outer_failure(
            plan, error, stage="runtime_identity"
        )
        self.assertEqual(outer["classification"], "environment")
        base_identity = {
            "executable": str(diagnostic.EXPECTED_RUNTIME_PYTHON),
            "prefix": str(diagnostic.EXPECTED_RUNTIME_VENV),
            "python_version": "3.12.3",
            "torch_version": "2.12.0+xpu",
        }
        self.assertEqual(
            diagnostic._runtime_identity_problems(base_identity), []
        )
        for key, value in (
            ("executable", "/tmp/wrong/.venv/bin/python"),
            ("prefix", "/tmp/wrong/.venv"),
            ("python_version", "3.11.9"),
            ("torch_version", "2.12.0"),
        ):
            with self.subTest(key=key):
                identity = dict(base_identity)
                identity[key] = value
                self.assertTrue(
                    diagnostic._runtime_identity_problems(identity)
                )

    def test_missing_xpu_in_execute_is_environment_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = _synthetic_plan(directory)
            plan_path = directory / "plan.json"
            plan_path.write_text(json.dumps(plan))
            target = directory / "result.json"
            fake_torch = types.ModuleType("torch")
            summary = {"training_plan": {}, "plan_mod": object()}
            identity = {
                "python_version": "3.12.3",
                "torch_version": "2.12.0+xpu",
                "executable": str(diagnostic.EXPECTED_RUNTIME_PYTHON),
            }
            with unittest.mock.patch.object(
                diagnostic, "_enforce_runtime_identity", return_value=identity
            ), unittest.mock.patch.object(
                diagnostic, "_reserve_output"
            ), unittest.mock.patch.object(
                diagnostic, "verify_diagnostic_plan", return_value=summary
            ), unittest.mock.patch.dict(sys.modules, {"torch": fake_torch}), contextlib.redirect_stdout(
                io.StringIO()
            ):
                code = diagnostic._execute(
                    plan_path,
                    target,
                    "2030-01-01T00:00:00+00:00",
                    plan["plan_sha256"],
                )
            record = json.loads(target.read_text())
        self.assertEqual(code, 1)
        self.assertFalse(hasattr(fake_torch, "xpu"))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "environment")
        self.assertEqual(record["failures"][0]["type"], "DiagnosticEnvironmentError")
        self.assertEqual(record["runtime_identity"]["torch_version"], "2.12.0+xpu")
        json.dumps(record, allow_nan=False)

    def test_execute_rejects_wrong_runtime_before_reserving_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plan = _synthetic_plan(directory)
            plan_path = directory / "plan.json"
            plan_path.write_text(json.dumps(plan))
            target = directory / "result.json"
            stderr = io.StringIO()
            with unittest.mock.patch.object(
                diagnostic,
                "_enforce_runtime_identity",
                side_effect=diagnostic.DiagnosticEnvironmentError(
                    "synthetic wrong runtime"
                ),
            ), unittest.mock.patch.object(
                diagnostic, "_reserve_output"
            ) as reserve, contextlib.redirect_stderr(stderr):
                code = diagnostic._execute(
                    plan_path,
                    target,
                    "2030-01-01T00:00:00+00:00",
                    plan["plan_sha256"],
                )
            self.assertEqual(code, 2)
            reserve.assert_not_called()
            self.assertFalse(target.exists())
            report = json.loads(stderr.getvalue())
            self.assertEqual(report["classification"], "environment")


if __name__ == "__main__":
    unittest.main()
