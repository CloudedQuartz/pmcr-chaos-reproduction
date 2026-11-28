"""Focused CPU-only tests for the joint-softmax-occupancy-v1 experiment.

These tests use tiny synthetic PCMs, a synthetic 256x256 episode, synthetic
plans and fake guards.  They do not freeze a real plan, load a real teacher or
COCO checkpoint, read episode arrays, held-out data or XPU state, and they do
not launch real training.  Ancestor JSON metadata is read for provenance and the
ancestor failed-state payload is read only as bytes for hashing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from equation_pmcr import pcm as base_pcm
from equation_pmcr import transport
from equation_pmcr.model import (
    PMCR,
    EncoderEquationBridge,
    nearest_mask_projector,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "joint-softmax-occupancy-v1"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, EXP / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


op_plan = _load("test_occupancy_plan", "plan.py")
op_proj = _load("test_occupancy_projector", "occupancy_projector.py")
op_adapter = _load("test_occupancy_adapter", "occupancy_adapter.py")
op_runner = _load("test_occupancy_runner", "runner.py")
op_run = _load("test_occupancy_run", "run.py")
legacy_training = op_runner.legacy_training
joint_pcm = op_runner.joint_pcm


def _projector_sha() -> str:
    return hashlib.sha256((EXP / "occupancy_projector.py").read_bytes()).hexdigest()


def _pcm_sha() -> str:
    return hashlib.sha256(
        (ROOT / "experiments" / "joint-softmax-v1" / "joint_softmax_pcm.py").read_bytes()
    ).hexdigest()


def _outer_solver(cost, row, col, mu):
    return row[:, None] * col[None, :]


def _pcm_kwargs(**overrides):
    kwargs = {
        "channels": 4,
        "prototypes": 2,
        "heads": 2,
        "mu": 0.1,
        "normalizer": base_pcm.squared_score_energy,
        "head_initializer": base_pcm.torch_default_head_initializer,
        "svd_fn": base_pcm.native_svd,
        "transport_solver": _outer_solver,
        "transport_for_loss": transport.transport_identity,
    }
    kwargs.update(overrides)
    return kwargs


@contextmanager
def _no_xpu():
    """Fail if a synthetic CPU test touches an XPU state/allocation API."""
    if not hasattr(torch, "xpu"):
        yield
        return
    unavailable = unittest.mock.patch.object(
        torch.xpu, "is_available", return_value=False
    )
    tripwires = [
        unittest.mock.patch.object(
            torch.xpu,
            name,
            side_effect=AssertionError(f"unexpected XPU API call: {name}"),
        )
        for name in (
            "get_rng_state_all",
            "reset_peak_memory_stats",
            "memory_allocated",
            "memory_reserved",
            "max_memory_allocated",
            "max_memory_reserved",
        )
    ]
    with ExitStack() as stack:
        stack.enter_context(unavailable)
        stack.enter_context(
            unittest.mock.patch.object(torch.xpu, "manual_seed_all", return_value=None)
        )
        for tripwire in tripwires:
            stack.enter_context(tripwire)
        yield


# --------------------------------------------------------------------------- #
# Projector contract                                                          #
# --------------------------------------------------------------------------- #


class ProjectorTests(unittest.TestCase):
    def _mask(self) -> torch.Tensor:
        return torch.zeros(1, 256, 256, dtype=torch.bool)

    def test_exact_output_contract(self):
        mask = self._mask()
        mask[0, 0, 0] = True
        output = op_proj.occupancy_mask_projector(mask, (32, 32))
        self.assertEqual(tuple(output.shape), (1, 32, 32))
        self.assertIs(output.dtype, torch.bool)
        self.assertEqual(output.device, mask.device)

    def test_boundary_cells(self):
        cases = {
            (0, 0): (0, 0),
            (0, 7): (0, 0),
            (7, 7): (0, 0),
            (8, 0): (1, 0),
            (0, 8): (0, 1),
            (255, 255): (31, 31),
            (248, 248): (31, 31),
            (247, 255): (30, 31),
            (15, 16): (1, 2),
            (16, 15): (2, 1),
        }
        for source, expected in cases.items():
            mask = self._mask()
            mask[0, source[0], source[1]] = True
            output = op_proj.occupancy_mask_projector(mask, (32, 32))
            self.assertEqual(
                torch.nonzero(output).tolist(),
                [[0, expected[0], expected[1]]],
                msg=f"source {source}",
            )

    def test_whole_cell_foreground_even_for_one_pixel(self):
        mask = self._mask()
        mask[0, 3, 5] = True
        output = op_proj.occupancy_mask_projector(mask, (32, 32))
        self.assertEqual(int(output.sum()), 1)
        self.assertTrue(bool(output[0, 0, 0]))
        # The source cell has 64 pixels; the projection is one cell-level bool.
        self.assertEqual(int(mask[0, 0:8, 0:8].sum()), 1)

    def test_sparse_nonempty_input_always_nonempty(self):
        generator = torch.Generator().manual_seed(1234)
        for trial in range(20):
            mask = self._mask()
            count = int(torch.randint(1, 8, (1,), generator=generator).item())
            indices = torch.randint(0, 256, (count, 2), generator=generator)
            for row, col in indices.tolist():
                mask[0, row, col] = True
            self.assertTrue(bool(mask.any()))
            output = op_proj.occupancy_mask_projector(mask, (32, 32))
            self.assertTrue(bool(output.any()), msg=f"trial {trial}")

    def test_dense_foreground(self):
        mask = torch.ones(1, 256, 256, dtype=torch.bool)
        output = op_proj.occupancy_mask_projector(mask, (32, 32))
        self.assertTrue(bool(output.all()))
        self.assertEqual(int(output.sum()), 32 * 32)

    def test_empty_input_stays_empty_and_is_not_repaired(self):
        mask = self._mask()
        output = op_proj.occupancy_mask_projector(mask, (32, 32))
        self.assertFalse(bool(output.any()))

    def test_input_not_mutated(self):
        mask = self._mask()
        mask[0, 9, 10] = True
        before = mask.clone()
        op_proj.occupancy_mask_projector(mask, (32, 32))
        self.assertTrue(torch.equal(mask, before))

    def test_bad_geometry_rejected(self):
        for shape in (
            (1, 255, 256),
            (1, 256, 255),
            (256, 256),
            (2, 256, 256),
            (1, 1, 256, 256),
            (1, 256, 256, 1),
            (1, 257, 256),
        ):
            with self.assertRaises((TypeError, ValueError), msg=str(shape)):
                op_proj.occupancy_mask_projector(
                    torch.zeros(shape, dtype=torch.bool), (32, 32)
                )

    def test_bad_target_size_rejected(self):
        mask = self._mask()
        for size in (
            (31, 32),
            (32, 31),
            (32, 32, 1),
            (True, 32),
            "32",
            [32, 32],
            None,
        ):
            with self.assertRaises((TypeError, ValueError), msg=repr(size)):
                op_proj.occupancy_mask_projector(mask, size)

    def test_bad_types_and_nonbinary_nonfinite_rejected(self):
        bad_values = (
            None,
            [[[False] * 256] * 256],
            np.zeros((1, 256, 256), dtype=bool),
            torch.zeros(1, 256, 256, dtype=torch.int64),
            torch.zeros(1, 256, 256, dtype=torch.uint8),
            torch.zeros(1, 256, 256, dtype=torch.float32),
        )
        for value in bad_values:
            with self.assertRaises((TypeError, ValueError)):
                op_proj.occupancy_mask_projector(value, (32, 32))
        nonbinary = torch.zeros(1, 256, 256, dtype=torch.float32)
        nonbinary[0, 0, 0] = 0.5
        with self.assertRaises(ValueError):
            op_proj.occupancy_mask_projector(nonbinary, (32, 32))
        for bad in (float("nan"), float("inf"), float("-inf")):
            nonfinite = torch.zeros(1, 256, 256, dtype=torch.float32)
            nonfinite[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                op_proj.occupancy_mask_projector(nonfinite, (32, 32))

    def test_projector_has_no_target_argument(self):
        parameters = list(
            inspect.signature(op_proj.occupancy_mask_projector).parameters
        )
        self.assertEqual(parameters, ["mask", "size"])
        mask = self._mask()
        with self.assertRaises(TypeError):
            op_proj.occupancy_mask_projector(mask, (32, 32), "target")
        with self.assertRaises(TypeError):
            op_proj.occupancy_mask_projector(
                mask, (32, 32), target=torch.zeros(1, 256, 256)
            )

    def test_contract_declares_no_repair_and_exact_geometry(self):
        contract = op_proj.PROJECTOR_CONTRACT
        self.assertEqual(contract["kernel_size"], 8)
        self.assertEqual(contract["stride"], 8)
        self.assertEqual(contract["padding"], 0)
        self.assertEqual(contract["input_shape"], [1, 256, 256])
        self.assertEqual(contract["output_shape"], [1, 32, 32])
        self.assertEqual(contract["input_dtype"], "torch.bool")
        self.assertEqual(contract["output_dtype"], "torch.bool")
        self.assertTrue(contract["whole_cell_foreground"])
        self.assertTrue(contract["nonempty_input_nonempty_output"])
        for key in (
            "fallback",
            "rounding",
            "threshold_repair",
            "silent_resampling",
            "interpolation",
        ):
            self.assertEqual(contract[key], "none")
        self.assertEqual(contract["parameters"], 0)
        self.assertEqual(contract["buffers"], 0)
        self.assertFalse(contract["global_monkeypatch"])


# --------------------------------------------------------------------------- #
# Instance-local installation and compatibility snapshot                      #
# --------------------------------------------------------------------------- #


class _TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 3, kernel_size=1, bias=False)

    def forward(self, x, low_level=False):
        if low_level:
            raise AssertionError("the author path uses low_level=False")
        return F.adaptive_avg_pool2d(self.projection(x), (32, 32))


class _TinyAuthor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _TinyEncoder()
        self.cls_unit = nn.Linear(1, 1, bias=False)
        self.config = {"align": False}


class AdapterTests(unittest.TestCase):
    def _model(self):
        return PMCR(
            _TinyAuthor(),
            pcm=None,
            crr=None,
            mask_projector=nearest_mask_projector,
            num_classes=1,
            ssl=False,
        )

    def _install(self, model):
        return op_adapter.install_occupancy_projector(
            model, expected_source_sha256=_projector_sha()
        )

    def test_install_replaces_placeholder_and_updates_compatibility(self):
        model = self._model()
        state_before = tuple(model.state_dict())
        values_before = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        params_before = tuple(name for name, _ in model.named_parameters())
        buffers_before = tuple(name for name, _ in model.named_buffers())
        record = self._install(model)
        self.assertIs(
            model.encoder_bridge.mask_projector,
            op_adapter.occupancy_mask_projector,
        )
        self.assertEqual(
            model.encoder_bridge.mask_projector_name, op_proj.PROJECTOR_NAME
        )
        self.assertIs(model.mask_projector, op_adapter.occupancy_mask_projector)
        self.assertEqual(tuple(model.state_dict()), state_before)
        for name, value in values_before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]), name)
        self.assertEqual(
            tuple(name for name, _ in model.named_parameters()), params_before
        )
        self.assertEqual(
            tuple(name for name, _ in model.named_buffers()), buffers_before
        )
        self.assertEqual(
            model.compatibility["mask_projector"], op_proj.PROJECTOR_NAME
        )
        self.assertNotEqual(model.compatibility["mask_projector"], "nearest")
        self.assertNotEqual(
            model.compatibility["mask_projector"], "nearest_mask_projector"
        )
        self.assertEqual(model.compatibility["mask_projector_mode"], "custom")
        self.assertEqual(
            model.compatibility["mask_projector_algorithm"],
            op_proj.PROJECTOR_ALGORITHM,
        )
        self.assertEqual(
            model.compatibility["mask_projector_geometry"]["input_shape"],
            [1, 256, 256],
        )
        self.assertEqual(
            model.compatibility["mask_projector_geometry"]["output_shape"],
            [1, 32, 32],
        )
        self.assertEqual(
            model.compatibility["mask_projector_factory_choice_value"],
            "nearest",
        )
        self.assertEqual(
            model.compatibility["mask_projector_factory_runtime_name"],
            "nearest_mask_projector",
        )
        self.assertEqual(
            model.compatibility["mask_projector_factory_runtime_mode"], "custom"
        )
        self.assertTrue(
            model.compatibility["mask_projector_factory_placeholder_replaced"]
        )
        self.assertEqual(record["factory_choice_value"], "nearest")
        self.assertEqual(record["factory_runtime_callable"], "nearest_mask_projector")
        self.assertEqual(record["factory_runtime_name"], "nearest_mask_projector")
        self.assertEqual(
            record["factory_runtime_compatibility_value"], "nearest_mask_projector"
        )
        self.assertEqual(record["factory_runtime_compatibility_mode"], "custom")
        self.assertEqual(record["installed_name"], op_proj.PROJECTOR_NAME)
        self.assertEqual(record["source_sha256"], _projector_sha())
        self.assertFalse(record["global_monkeypatch"])
        self.assertEqual(record["added_parameters"], 0)
        self.assertEqual(record["added_buffers"], 0)
        self.assertEqual(record["verification"]["installed_name"], op_proj.PROJECTOR_NAME)
        self.assertTrue(record["verification"]["callable_identity_exact"])
        self.assertTrue(record["verification"]["signature_exact"])

    def test_real_factory_runtime_label_and_effective_bridge_projection(self):
        model = self._model()
        bridge = model.encoder_bridge
        self.assertIsInstance(bridge, EncoderEquationBridge)
        self.assertIs(bridge.mask_projector, nearest_mask_projector)
        self.assertEqual(bridge.mask_projector_name, "nearest_mask_projector")
        self.assertEqual(
            bridge.compatibility["mask_projector"], "nearest_mask_projector"
        )
        self.assertEqual(bridge.compatibility["mask_projector_mode"], "custom")
        self.assertEqual(
            model.compatibility["mask_projector"], "nearest_mask_projector"
        )
        self.assertEqual(model.compatibility["mask_projector_mode"], "custom")
        self._install(model)
        mask = torch.zeros(1, 256, 256, dtype=torch.bool)
        # This pixel is inside the first 8x8 cell but is not the source pixel
        # selected by the factory nearest downsample.
        mask[0, 3, 5] = True
        bridge.begin_episode(mask)
        try:
            output = bridge(torch.zeros(2, 3, 256, 256))
            result = bridge.pop_result()
        finally:
            bridge.end_episode()
        self.assertEqual(tuple(output.shape), (2, 3, 32, 32))
        latent = result["latent_mask"]
        expected = op_adapter.occupancy_mask_projector(mask, (32, 32))
        self.assertTrue(torch.equal(latent, expected))
        nearest = nearest_mask_projector(mask, (32, 32))
        self.assertFalse(bool(nearest.any()))
        self.assertTrue(bool(latent[0, 0, 0]))
        self.assertFalse(torch.equal(latent, nearest))

    def test_contract_values_are_deep_copied(self):
        model = self._model()
        record = self._install(model)
        record["verification"]["contract"]["input_shape"][0] = 999
        self.assertEqual(
            op_adapter.PROJECTOR_CONTRACT["input_shape"], [1, 256, 256]
        )
        self.assertEqual(op_proj.PROJECTOR_CONTRACT["input_shape"], [1, 256, 256])
        self.assertEqual(
            model.compatibility["mask_projector_contract"]["input_shape"],
            [1, 256, 256],
        )
        model.compatibility["mask_projector_contract"]["input_shape"][0] = 777
        self.assertEqual(
            op_adapter.PROJECTOR_CONTRACT["input_shape"], [1, 256, 256]
        )
        self.assertEqual(op_proj.PROJECTOR_CONTRACT["input_shape"], [1, 256, 256])

    def test_second_install_rejected(self):
        model = self._model()
        self._install(model)
        with self.assertRaises(ValueError):
            self._install(model)

    def test_wrong_placeholder_rejected(self):
        model = self._model()
        model.encoder_bridge.mask_projector = lambda mask, size: mask
        with self.assertRaises(TypeError):
            self._install(model)

    def test_same_named_wrapper_rejected_by_identity(self):
        model = self._model()

        def nearest_mask_projector(mask, size):
            return mask

        model.encoder_bridge.mask_projector = nearest_mask_projector
        self.assertEqual(
            getattr(model.encoder_bridge.mask_projector, "__name__", None),
            "nearest_mask_projector",
        )
        with self.assertRaises(TypeError):
            self._install(model)

    def test_source_hash_mismatch_rejected_before_replacement(self):
        model = self._model()
        with self.assertRaises(RuntimeError):
            op_adapter.install_occupancy_projector(
                model, expected_source_sha256="0" * 64
            )
        self.assertIs(model.encoder_bridge.mask_projector, nearest_mask_projector)

    def test_verification_rejects_tampered_identity_and_snapshot(self):
        model = self._model()
        self._install(model)
        model.encoder_bridge.mask_projector = nearest_mask_projector
        with self.assertRaises(RuntimeError):
            op_adapter.verify_occupancy_projector_installed(
                model, expected_source_sha256=_projector_sha()
            )
        model.encoder_bridge.mask_projector = op_adapter.occupancy_mask_projector
        model.compatibility["mask_projector"] = "nearest"
        with self.assertRaises(RuntimeError):
            op_adapter.verify_occupancy_projector_installed(
                model, expected_source_sha256=_projector_sha()
            )

    def test_projector_uses_only_mask_and_feature_geometry(self):
        model = self._model()
        record = self._install(model)
        mask = torch.zeros(1, 256, 256, dtype=torch.bool)
        mask[0, 0, 0] = True
        output = model.mask_projector(mask, (32, 32))
        self.assertEqual(tuple(output.shape), (1, 32, 32))
        self.assertTrue(bool(output[0, 0, 0]))
        self.assertEqual(record["verification"]["signature_exact"], True)


# --------------------------------------------------------------------------- #
# Plan/source binding and tamper rejection                                    #
# --------------------------------------------------------------------------- #


def _self_plan() -> dict:
    fake = {path: "0" * 64 for path in op_plan.SOURCE_FILES}
    fake[op_plan.PCM_MODULE_REL] = "b" * 64
    fake[op_plan.PROJECTOR_MODULE_REL] = "a" * 64
    protocol = {
        "schema": op_plan.PROTOCOL_SCHEMA,
        "experiment": op_plan.EXPERIMENT,
        "arms": ["on"],
        "pcm": {"on": True},
        "attention_adaptation": dict(op_plan.ATTENTION_MODE),
        "projector": {
            "name": op_plan.PROJECTOR_NAME,
            "factory_choice_value": op_plan.FACTORY_PLACEHOLDER_CHOICE,
            "factory_runtime_name": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
            "factory_runtime_mode": op_plan.FACTORY_PLACEHOLDER_RUNTIME_MODE,
        },
    }
    plan = {
        "schema": op_plan.SCHEMA,
        "experiment": op_plan.EXPERIMENT,
        "status": "plan-only",
        "arm": {
            "name": "on",
            "pcm_enabled": True,
            "crr_enabled": False,
            "dice_enabled": False,
        },
        "steps": op_plan.STEPS,
        "seed": op_plan.SEED,
        "checkpoint_steps": list(op_plan.CHECKPOINT_STEPS),
        "attention_adaptation": dict(op_plan.ATTENTION_MODE),
        "pcm_implementation": op_plan.pcm_implementation(fake),
        "projector_implementation": op_plan.projector_implementation(fake),
        "projector_installation": {
            "factory_choice_key": "mask_projection",
            "factory_choice_value": op_plan.FACTORY_PLACEHOLDER_CHOICE,
            "factory_runtime_callable": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
            "factory_runtime_name": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
            "factory_runtime_compatibility_value": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
            "factory_runtime_compatibility_mode": op_plan.FACTORY_PLACEHOLDER_RUNTIME_MODE,
            "factory_placeholder_only": True,
            "replacement_target": "model.encoder_bridge.mask_projector",
            "replacement_stage": "after factory build and PCM swap, before any forward",
            "exact_callable_identity_required": True,
            "exact_source_sha256_required": True,
            "exact_geometry_required": True,
            "compatibility_snapshot_update_required": True,
            "verified_before_first_forward": True,
            "verified_after_training": True,
            "nearest_executed_label_forbidden": True,
            "global_monkeypatch": False,
            "added_parameters": 0,
            "added_buffers": 0,
        },
        "protocol": protocol,
        "protocol_sha256": op_plan.canonical_sha256(protocol),
        "sources": fake,
        "source_sha256": op_plan.source_manifest_sha256(fake),
        "safety": {
            "max_bytes": op_plan.MAX_BYTES,
            "fallback": "none",
            "retry": "none",
            "resume": "none",
            "repair": "none",
            "clamp": "none",
            "epsilon": "none",
            "floor": "none",
            "skip": "none",
            "drop": "none",
        },
        "measurement": {
            "telemetry": {
                "record_cap": op_plan.STEPS,
                "fields": list(op_plan.TELEMETRY_FIELDS),
                "does_not_alter_outputs_or_train_path": True,
            },
            "comparison": {
                "automatic": False,
                "only_equal_checkpoint_steps": True,
                "heldout_evaluation": False,
                "on_1000_vs_on_113_automatic_comparison": False,
                "success_not_inferred_from_completed_loss": True,
            },
        },
        "design": {
            "arm": "on",
            "pcm_enabled": True,
            "crr_enabled": False,
            "dice_enabled": False,
            "augmentation": False,
            "batch_size": 1,
            "single_process": True,
            "preflight": "none",
            "screening_forward": "none",
            "fresh_run": True,
            "prior_optimizer_updates_reused": 0,
            "prior_checkpoints_reused": 0,
        },
        "fresh_run": {
            "is_fresh": True,
            "shares_optimizer_updates_with_previous_arms": False,
            "reuses_previous_checkpoints": False,
            "new_optimizer_updates": op_plan.STEPS,
        },
        "episode_stream": {
            "count": op_plan.STEPS,
            "all_1000_records_recorded_in_plan": True,
            "heldout_paths_forbidden": True,
        },
        "calibration": {
            "coefficient": op_plan.COEFFICIENT,
            "candidate_id": op_plan.legacy_plan.CANDIDATE_ID,
            "candidate_author_state_sha256": op_plan.PROBE_AUTHOR_STATE_SHA256,
            "candidate_pcm_head_sha256": op_plan.PROBE_PCM_HEAD_SHA256,
        },
        "initialization": {
            "seed": op_plan.SEED,
            "author_role": "author",
            "pcm_role": "pcm",
            "probe_candidate_id": op_plan.legacy_plan.CANDIDATE_ID,
            "probe_author_state_sha256": op_plan.PROBE_AUTHOR_STATE_SHA256,
            "probe_pcm_head_sha256": op_plan.PROBE_PCM_HEAD_SHA256,
            "enforce_at_execution": True,
            "preflight_trusted_alone": False,
            "no_preflight": True,
            "pcm_state_equivalent_to_superclass": True,
            "projector_adds_no_parameters_or_buffers": True,
            "source_binding_required": True,
        },
        "failure_policy": {
            "terminal": True,
            "retry_performed": False,
            "resume_supported": False,
            "auto_restart": False,
            "fallback": False,
            "silent_repair": False,
        },
        "execution": {
            "plan_only_default": True,
            "requires_execute_flag": True,
            "single_arm": "on",
            "single_process": True,
            "no_subprocess_restart": True,
            "no_torch_on_plan_path": True,
            "interpreter_enforced": True,
        },
        "comparator": {
            "automatic_comparison": False,
            "heldout_evaluation": False,
            "historical_pcm_off": {
                "matched_equivalence_claimed": False,
                "compare_only_equal_checkpoint_steps": True,
            },
            "failed_predecessor": {"completed_updates": 113, "automatic_comparison": False},
        },
        "disclosures": {
            "adaptive_exploration": True,
            "earlier_development_updates": {
                "paired_gt_v1_on_failed_updates": 25,
                "joint_softmax_v1_on_failed_updates": 113,
                "paired_gt_v1_off_completed_updates": 1000,
            },
            "prior_heldout_findings": "not reused",
            "causal_or_generalization_claim": False,
        },
        "legacy": {"frozen_plan_v3": {"sha256": "5" * 64}},
        "ancestors": {
            "status": "failed",
            "completed_updates": 113,
            "updates_or_checkpoints_reused": False,
        },
        "no_preflight": True,
        "heldout_data": False,
        "evaluation_started": False,
    }
    plan["plan_sha256"] = op_plan.plan_sha256(plan)
    return plan


class PlanBindingTests(unittest.TestCase):
    def test_source_set_covers_new_and_ancestor_runtime_closure(self):
        sources = set(op_plan.SOURCE_FILES)
        for required in (
            "experiments/joint-softmax-occupancy-v1/occupancy_projector.py",
            "experiments/joint-softmax-occupancy-v1/occupancy_adapter.py",
            "experiments/joint-softmax-v1/joint_softmax_pcm.py",
            "experiments/joint-softmax-v1/plan.py",
            "experiments/joint-softmax-v1/runner.py",
            "experiments/joint-softmax-v1/frozen-plan-v1.json",
            "experiments/paired-gt-v1/plan.py",
            "experiments/paired-gt-v1/training.py",
            "experiments/paired-gt-v1/frozen-plan-v3.json",
            "equation_pmcr/factory.py",
            "equation_pmcr/model.py",
            "equation_pmcr/pcm.py",
            "upstream/ssl-alpnet/models/grid_proto_fewshot.py",
            "run.py",
        ):
            self.assertIn(required, sources)
        self.assertEqual(
            op_plan.legacy_plan.CHOICES_ON["mask_projection"], "nearest"
        )
        self.assertEqual(op_plan.FACTORY_PLACEHOLDER_CHOICE, "nearest")
        self.assertEqual(
            op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME, "nearest_mask_projector"
        )
        self.assertEqual(op_plan.FACTORY_PLACEHOLDER_RUNTIME_MODE, "custom")
        self.assertNotEqual(op_plan.PROJECTOR_NAME, "nearest")

    def test_ancestor_failed_state_bytes_are_hash_bound(self):
        binding = op_plan.ancestor_binding()
        self.assertEqual(
            binding["failed_state"]["json_sha256"],
            op_plan.ANCESTOR_FAILED_STATE_JSON_SHA256,
        )
        self.assertEqual(
            binding["failed_state"]["pt_sha256"],
            op_plan.ANCESTOR_FAILED_STATE_PT_SHA256,
        )
        self.assertEqual(
            binding["source_hashes"]["failed_state_json_sha256"],
            op_plan.ANCESTOR_FAILED_STATE_JSON_SHA256,
        )
        self.assertEqual(
            binding["source_hashes"]["failed_state_pt_sha256"],
            op_plan.ANCESTOR_FAILED_STATE_PT_SHA256,
        )
        self.assertIs(binding["failed_state"]["hash_only"], True)
        self.assertIs(binding["failed_state"]["deserialized"], False)
        self.assertEqual(
            binding["failed_state"]["json_path"],
            str(op_plan.ANCESTOR_FAILED_STATE_JSON_PATH.resolve()),
        )
        self.assertEqual(
            binding["failed_state"]["pt_path"],
            str(op_plan.ANCESTOR_FAILED_STATE_PT_PATH.resolve()),
        )

    def test_projector_implementation_binding(self):
        fake = {path: "0" * 64 for path in op_plan.SOURCE_FILES}
        fake[op_plan.PROJECTOR_MODULE_REL] = "a" * 64
        implementation = op_plan.projector_implementation(fake)
        self.assertEqual(implementation["module"], op_plan.PROJECTOR_MODULE_REL)
        self.assertEqual(implementation["sha256"], "a" * 64)
        self.assertEqual(implementation["callable"], op_plan.PROJECTOR_CALLABLE)
        self.assertEqual(implementation["installed_name"], op_plan.PROJECTOR_NAME)
        self.assertEqual(implementation["contract"], op_plan.PROJECTOR_CONTRACT)
        self.assertEqual(implementation["contract"], op_proj.PROJECTOR_CONTRACT)
        self.assertEqual(
            implementation["contract"]["input_shape"], [1, 256, 256]
        )
        self.assertEqual(
            implementation["contract"]["output_shape"], [1, 32, 32]
        )
        implementation["contract"]["input_shape"][0] = 999
        self.assertEqual(
            op_plan.PROJECTOR_CONTRACT["input_shape"], [1, 256, 256]
        )
        self.assertEqual(
            implementation["factory_placeholder"]["choice_value"],
            "nearest",
        )
        self.assertEqual(
            implementation["factory_placeholder"]["runtime_name"],
            "nearest_mask_projector",
        )
        self.assertEqual(
            implementation["factory_placeholder"]["runtime_compatibility_mode"],
            "custom",
        )
        self.assertNotEqual(
            implementation["installed_name"],
            implementation["factory_placeholder"]["runtime_name"],
        )
        self.assertTrue(implementation["verification"]["verified_after_training"])
        with self.assertRaises(op_plan.ProvenanceError):
            op_plan.projector_implementation({})

    def test_source_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in op_plan.SOURCE_FILES:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"# synthetic {relative}\n", encoding="utf-8")
            hashes = op_plan.source_hashes(root)
            frozen = {
                "sources": hashes,
                "source_sha256": op_plan.source_manifest_sha256(hashes),
            }
            op_plan.verify_plan_sources(frozen, root=root)
            target = root / op_plan.PROJECTOR_MODULE_REL
            target.write_text("# tampered\n", encoding="utf-8")
            with self.assertRaises(op_plan.ProvenanceError):
                op_plan.verify_plan_sources(frozen, root=root)

    def test_plan_self_hash_and_projector_tamper(self):
        plan = _self_plan()
        self.assertEqual(op_plan.verify_plan_self(plan), plan["plan_sha256"])
        mutations = [
            lambda p: p.__setitem__("steps", 999),
            lambda p: p["attention_adaptation"].__setitem__("activation", "sigmoid"),
            lambda p: p["projector_implementation"].__setitem__(
                "installed_name", "nearest"
            ),
            lambda p: p["projector_implementation"][
                "factory_placeholder"
            ].__setitem__("runtime_name", "nearest"),
            lambda p: p["projector_installation"].__setitem__(
                "factory_runtime_name", "nearest"
            ),
            lambda p: p["initialization"].__setitem__(
                "probe_candidate_id", "0" * 64
            ),
            lambda p: p["projector_implementation"].__setitem__("sha256", "9" * 64),
            lambda p: p["fresh_run"].__setitem__(
                "shares_optimizer_updates_with_previous_arms", True
            ),
            lambda p: p["disclosures"]["earlier_development_updates"].__setitem__(
                "joint_softmax_v1_on_failed_updates", 112
            ),
            lambda p: p["ancestors"].__setitem__(
                "updates_or_checkpoints_reused", True
            ),
            lambda p: p["projector_installation"].__setitem__(
                "verified_after_training", False
            ),
            lambda p: p["protocol"]["projector"].__setitem__("name", "nearest"),
            lambda p: p["legacy"].pop("frozen_plan_v3"),
        ]
        for mutate in mutations:
            bad = json.loads(json.dumps(plan))
            mutate(bad)
            bad["plan_sha256"] = op_plan.plan_sha256(bad)
            with self.assertRaises(op_plan.ProvenanceError):
                op_plan.verify_plan_self(bad)

    def test_probe_candidate_id_matches_frozen_constant(self):
        plan = _self_plan()
        op_plan.verify_initialization(plan)
        bad = json.loads(json.dumps(plan))
        bad["initialization"]["probe_candidate_id"] = "0" * 64
        with self.assertRaises(op_plan.ProvenanceError):
            op_plan.verify_initialization(bad)
        bad = json.loads(json.dumps(plan))
        bad["calibration"]["candidate_id"] = "0" * 64
        with self.assertRaises(op_plan.ProvenanceError):
            op_plan.verify_initialization(bad)

    def test_plan_source_set_tamper(self):
        plan = _self_plan()
        bad = json.loads(json.dumps(plan))
        bad["sources"].pop(op_plan.PROJECTOR_MODULE_REL)
        bad["plan_sha256"] = op_plan.plan_sha256(bad)
        with self.assertRaises(op_plan.ProvenanceError):
            op_plan.verify_plan_self(bad)

    def test_plan_import_does_not_import_torch(self):
        code = (
            "import importlib.util, sys\n"
            f"spec=importlib.util.spec_from_file_location('p',{str(EXP / 'plan.py')!r})\n"
            "m=importlib.util.module_from_spec(spec)\n"
            "sys.modules['p']=m\n"
            "spec.loader.exec_module(m)\n"
            "assert 'torch' not in sys.modules, 'torch imported by plan path'\n"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


# --------------------------------------------------------------------------- #
# PCM state and forward contract                                              #
# --------------------------------------------------------------------------- #


class PCMContractTests(unittest.TestCase):
    def test_state_keys_names_values_and_forward_contract(self):
        base = base_pcm.PaperPCM(**_pcm_kwargs())
        adapted = joint_pcm.JointSoftmaxPaperPCM(**_pcm_kwargs())
        adapted.load_state_dict(base.state_dict(), strict=True)
        self.assertEqual(tuple(adapted.state_dict()), tuple(base.state_dict()))
        for name, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, adapted.state_dict()[name]), name)
        self.assertEqual(
            tuple(name for name, _ in adapted.named_parameters()),
            tuple(name for name, _ in base.named_parameters()),
        )
        self.assertEqual(
            tuple(name for name, _ in adapted.named_buffers()),
            tuple(name for name, _ in base.named_buffers()),
        )
        self.assertEqual(adapted.ATTENTION_MODE, op_plan.ATTENTION_MODE)
        generator = torch.Generator().manual_seed(7)
        support = torch.randn(4, 6, 6, generator=generator)
        query = torch.randn(4, 6, 6, generator=generator)
        mask = torch.zeros(6, 6, dtype=torch.bool)
        mask[0, 0] = True
        base_out = base(support, query, mask)
        adapted_out = adapted(support, query, mask)
        self.assertEqual(set(adapted_out), set(base_out))
        for key in ("loss_be", "mb", "reference", "transport", "diagnostics"):
            self.assertIn(key, adapted_out)
        self.assertEqual(adapted_out["mb"].shape, base_out["mb"].shape)
        self.assertEqual(adapted_out["transport"].shape, base_out["transport"].shape)
        self.assertTrue(bool(torch.isfinite(adapted_out["loss_be"])))

    def test_forward_has_no_target_input(self):
        parameters = list(
            inspect.signature(joint_pcm.JointSoftmaxPaperPCM.forward).parameters
        )
        self.assertEqual(parameters, ["self", "support", "query", "mask"])
        self.assertNotIn("target", parameters)


# --------------------------------------------------------------------------- #
# Runner fail-stop and synthetic orchestration                                #
# --------------------------------------------------------------------------- #


class _FakeGuard:
    def __init__(
        self,
        _deadline,
        *,
        max_bytes,
        remaining=1.0,
        fail_at=None,
        error=None,
    ):
        self.max_bytes = max_bytes
        self.remaining = remaining
        self.checks = 0
        self.last_metrics = {
            "memory_allocated": 1,
            "memory_reserved": 2,
            "max_memory_allocated": 3,
            "max_memory_reserved": 4,
        }
        self.last_stage = None
        self.last_step = None
        self.fail_at = fail_at
        self.error = error or MemoryError("synthetic guard failure")

    def seconds_remaining(self):
        return self.remaining

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        if self.fail_at == stage:
            raise self.error


def _write_episode(directory: Path, *, random_features: bool = False) -> dict:
    if random_features:
        generator = np.random.default_rng(1234)
        support = generator.normal(size=(1, 3, 256, 256)).astype(np.float32)
        query = generator.normal(size=(1, 3, 256, 256)).astype(np.float32)
    else:
        support = np.zeros((1, 3, 256, 256), dtype=np.float32)
        support[0, 0, 0, 0] = 1.0
        query = support.copy()
    mask = np.zeros((1, 256, 256), dtype=np.uint8)
    mask[0, 0, 0] = 1
    target = np.ones((1, 256, 256), dtype=np.int64)
    path = directory / "episode-0000.npz"
    np.savez(
        path,
        support=support,
        query=query,
        mask=mask,
        target=target,
        support_patient=np.array("1"),
        query_patient=np.array("2"),
        class_id=np.array(1),
    )
    return {
        "index": 0,
        "path": path.name,
        "resolved_path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "stage": "gt",
        "class_id": 1,
        "support_patient": "1",
        "query_patient": "2",
        "support_augment_seed": None,
        "query_augment_seed": None,
        "rejected_draws": None,
    }


class _OccupancyBridge(EncoderEquationBridge):
    def __init__(self, pcm):
        super().__init__(
            _TinyEncoder(),
            pcm=pcm,
            crr=None,
            mask_projector=nearest_mask_projector,
            num_classes=1,
            ssl=False,
        )


class _TinyOccupancyModel(nn.Module):
    def __init__(self, pcm):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = _OccupancyBridge(pcm)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.compatibility = dict(self.encoder_bridge.compatibility)
        self.forward_calls = 0
        self.last_latent_mask = None

    @property
    def encoder_bridge(self):
        return self.few_shot_seg.encoder

    @property
    def pcm(self):
        return self.few_shot_seg.encoder.pcm

    @property
    def mask_projector(self):
        return self.encoder_bridge.mask_projector

    def export_upstream_state(self):
        return {
            "logit_scale": self.logit_scale,
            "cls_unit.weight": self.few_shot_seg.cls_unit.weight,
        }

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        latent = self.mask_projector(mask, (32, 32))
        self.last_latent_mask = latent.detach().clone()
        support_features = F.adaptive_avg_pool2d(
            support[0] * self.logit_scale, (32, 32)
        )
        query_features = F.adaptive_avg_pool2d(
            query[0] * self.logit_scale, (32, 32)
        )
        pcm_output = self.pcm(support_features, query_features, latent[0])
        height, width = support.shape[-2:]
        logits = self.logit_scale * torch.cat(
            [
                torch.zeros(1, 1, height, width, device=support.device),
                torch.ones(1, 1, height, width, device=support.device),
            ],
            dim=1,
        )
        return {
            "logits": logits,
            "pcm": pcm_output,
            "loss_be": pcm_output["loss_be"],
        }


def _exec_parent_pcm():
    def live_cpu64_transport(cost, row, col, mu):
        return _outer_solver(cost, row, col, mu)

    live_cpu64_transport.__name__ = "live_cpu64_transport"
    return base_pcm.PaperPCM(
        channels=3,
        prototypes=2,
        heads=1,
        mu=0.1,
        normalizer=base_pcm.squared_score_energy,
        head_initializer=base_pcm.torch_default_head_initializer,
        svd_fn=base_pcm.native_svd,
        transport_solver=live_cpu64_transport,
        transport_for_loss=transport.transport_identity,
    )


class PrecisionPolicy:
    def __init__(self, inner):
        self.inner = inner
        self.last_metrics = {"accepted": True, "synthetic": True}

    def __call__(self, cost, row, col, mu):
        return self.inner(cost, row, col, mu)


def _fake_install_policy(model, _protocol_values, _choices):
    adapted = model.pcm
    adapted.transport_solver = PrecisionPolicy(adapted.transport_solver)
    return {
        "name": "PrecisionPolicy",
        "factory_solver_replaced": "live_cpu64_transport",
        "synthetic": True,
    }


def _run_plan(sources: dict, ancestors: dict) -> dict:
    projector = op_plan.projector_implementation(sources)
    installation = {
        "factory_choice_key": "mask_projection",
        "factory_choice_value": op_plan.FACTORY_PLACEHOLDER_CHOICE,
        "factory_runtime_callable": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
        "factory_runtime_name": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
        "factory_runtime_compatibility_value": op_plan.FACTORY_PLACEHOLDER_RUNTIME_NAME,
        "factory_runtime_compatibility_mode": op_plan.FACTORY_PLACEHOLDER_RUNTIME_MODE,
        "factory_placeholder_only": True,
        "replacement_target": "model.encoder_bridge.mask_projector",
        "replacement_stage": "after factory build and PCM swap, before any forward",
        "exact_callable_identity_required": True,
        "exact_source_sha256_required": True,
        "exact_geometry_required": True,
        "compatibility_snapshot_update_required": True,
        "verified_before_first_forward": True,
        "verified_after_training": True,
        "nearest_executed_label_forbidden": True,
        "global_monkeypatch": False,
        "added_parameters": 0,
        "added_buffers": 0,
    }
    plan = _self_plan()
    plan.update(
        {
            "steps": 1,
            "checkpoint_steps": [0, 1],
            "sources": dict(sources),
            "source_sha256": op_plan.source_manifest_sha256(sources),
            "ancestors": dict(ancestors),
            "projector_implementation": projector,
            "projector_installation": installation,
            "pcm_implementation": op_plan.pcm_implementation(sources),
            "choices_on": dict(op_plan.legacy_plan.CHOICES_ON),
            "protocol": {
                "protocol": dict(op_plan.legacy_plan.PROTOCOL),
                "optimizer": {
                    "learning_rate": 0.001,
                    "momentum": 0.9,
                    "weight_decay": 0.0005,
                },
                "scheduler": {"step_size": 1000, "gamma": 0.95},
            },
            "manifest": {
                "path": "/synthetic/manifest.json",
                "sha256": "d" * 64,
                "canonical_sha256": "e" * 64,
                "archive_hashes_sha256": "f" * 64,
                "order_sha256": "0" * 64,
            },
            "teacher": {
                "path": "/synthetic/teacher.pt",
                "sha256": "1" * 64,
                "state_key": "upstream_model",
                "summary_path": "/synthetic/teacher-summary.json",
                "summary_sha256": "2" * 64,
                "recipe_path": "/synthetic/teacher-recipe.json",
                "recipe_sha256": "3" * 64,
            },
            "coco": {"path": "/synthetic/coco.pth", "sha256": "4" * 64},
            "legacy": {"frozen_plan_v3": {"sha256": "5" * 64}},
            "limitations": ["synthetic"],
            "runtime": op_plan.runtime_record(),
            "disclosures": {
                "adaptive_exploration": True,
                "earlier_development_updates": {
                    "paired_gt_v1_on_failed_updates": 25,
                    "joint_softmax_v1_on_failed_updates": 113,
                    "paired_gt_v1_off_completed_updates": 1000,
                },
                "prior_heldout_findings": "not reused",
                "causal_or_generalization_claim": False,
            },
            "fresh_run": {
                "is_fresh": True,
                "shares_optimizer_updates_with_previous_arms": False,
                "reuses_previous_checkpoints": False,
                "new_optimizer_updates": 1,
            },
        }
    )
    plan["protocol_sha256"] = "c" * 64
    plan["plan_sha256"] = op_plan.plan_sha256(plan)
    return plan


class RunnerFailstopTests(unittest.TestCase):
    def test_xpu_guard_fails_before_output(self):
        with (
            unittest.mock.patch.object(
                torch.xpu, "is_available", return_value=False
            ),
            self.assertRaises(RuntimeError),
        ):
            op_runner._require_xpu()

    def test_prepare_execution_xpu_guard_is_called_before_output(self):
        plan = {
            "arm": {"name": "on", "pcm_enabled": True},
            "fresh_run": {
                "is_fresh": True,
                "shares_optimizer_updates_with_previous_arms": False,
            },
            "steps": 1,
            "seed": 1234,
            "manifest": {
                "sha256": "d" * 64,
                "canonical_sha256": "e" * 64,
                "archive_hashes_sha256": "f" * 64,
                "order_sha256": "0" * 64,
            },
            "safety": {"max_bytes": op_plan.MAX_BYTES},
        }
        called = {"xpu": 0}

        def require_xpu():
            called["xpu"] += 1
            raise RuntimeError("synthetic XPU unavailable")

        with (
            unittest.mock.patch.object(
                op_runner.plan_mod,
                "load_manifest",
                return_value=(
                    {},
                    {"sha256": "d" * 64, "canonical_sha256": "e" * 64},
                ),
            ),
            unittest.mock.patch.object(
                op_runner.plan_mod, "bind_episode_records", return_value=[{}]
            ),
            unittest.mock.patch.object(
                op_runner.plan_mod, "archive_mapping_digest", return_value="f" * 64
            ),
            unittest.mock.patch.object(
                op_runner.plan_mod, "episode_order_digest", return_value="0" * 64
            ),
            unittest.mock.patch.object(
                op_runner.plan_mod, "verify_archive_files", return_value=[{}]
            ),
            self.assertRaises(RuntimeError),
        ):
            op_runner._prepare_execution(
                plan,
                deadline_utc="2099-01-01T00:00:00+00:00",
                manifest_sha256="d" * 64,
                manifest_canonical_sha256="e" * 64,
                steps=1,
                seed=1234,
                guard_factory=_FakeGuard,
                require_xpu_fn=require_xpu,
                verify_plan=False,
            )
        self.assertEqual(called["xpu"], 1)

    def test_output_outside_experiment_rejected(self):
        with self.assertRaises(op_runner.PrevalidationError):
            op_runner._experiment_output_path("/tmp/occupancy-outside")

    def test_cpu_test_seam_requires_unverified_plan(self):
        output = EXP / "should-not-exist-synthetic-output"
        with self.assertRaises(op_runner.PrevalidationError):
            op_runner.execute_arm(
                {},
                output,
                deadline_utc="2099-01-01T00:00:00+00:00",
                manifest_sha256="a" * 64,
                manifest_canonical_sha256="b" * 64,
                steps=1,
                seed=1234,
                _test_cpu_synthetic=True,
                verify_plan=True,
            )
        self.assertFalse(output.exists())

    def _run_orchestration(
        self,
        root: Path,
        *,
        zero_domain: bool = False,
        metadata_failure: bool = False,
        build_model_fn=None,
        install_policy_fn=None,
    ):
        binding = _write_episode(root, random_features=True)
        parent = _exec_parent_pcm()
        if zero_domain:
            with torch.no_grad():
                parent.joint_v.weight.zero_()
        model = _TinyOccupancyModel(parent)
        expected_teacher = legacy_training.author_state_sha256(model)
        expected_head = legacy_training.pcm_head_sha256(model)
        sources = op_plan.source_hashes()
        ancestors = op_plan.ancestor_binding()
        plan = _run_plan(sources, ancestors)
        plan["initialization"]["probe_author_state_sha256"] = expected_teacher
        plan["initialization"]["probe_pcm_head_sha256"] = expected_head
        plan["plan_sha256"] = op_plan.plan_sha256(plan)
        guard = _FakeGuard(
            "2099-01-01T00:00:00+00:00", max_bytes=plan["safety"]["max_bytes"]
        )
        calls = {"verify": 0, "telemetry": 0}
        original_verify = op_runner._verify_core_metadata
        original_telemetry = op_runner._write_telemetry

        def counting_verify(*args, **kwargs):
            calls["verify"] += 1
            return original_verify(*args, **kwargs)

        def counting_telemetry(*args, **kwargs):
            calls["telemetry"] += 1
            return original_telemetry(*args, **kwargs)

        source_integrity = {
            "sources_unchanged": True,
            "upstream_unchanged": True,
            "legacy_v3_unchanged": True,
            "pcm_source_unchanged": True,
            "projector_source_unchanged": True,
            "ancestor_sources_unchanged": True,
            "protected_inputs_unchanged": True,
        }
        output = root / "run"
        patches = [
            unittest.mock.patch.object(
                op_runner, "_prepare_execution", return_value=(guard, [binding], {})
            ),
            unittest.mock.patch.object(
                op_runner, "_source_integrity", return_value=source_integrity
            ),
            unittest.mock.patch.object(
                op_runner, "_write_telemetry", side_effect=counting_telemetry
            ),
        ]
        if metadata_failure:
            patches.append(
                unittest.mock.patch.object(
                    op_runner,
                    "_verify_core_metadata",
                    side_effect=RuntimeError("synthetic metadata failure"),
                )
            )
        else:
            patches.append(
                unittest.mock.patch.object(
                    op_runner, "_verify_core_metadata", side_effect=counting_verify
                )
            )
        with ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            stack.enter_context(_no_xpu())
            record = op_runner.execute_arm(
                plan,
                output,
                deadline_utc="2099-01-01T00:00:00+00:00",
                manifest_sha256=plan["manifest"]["sha256"],
                manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                steps=1,
                seed=plan["seed"],
                build_model_fn=(
                    build_model_fn
                    if build_model_fn is not None
                    else (lambda *_args, **_kwargs: model)
                ),
                install_policy_fn=(
                    install_policy_fn
                    if install_policy_fn is not None
                    else _fake_install_policy
                ),
                verify_teacher_fn=lambda *_args: expected_teacher,
                verify_probe_fn=lambda *_args, **_kwargs: {"synthetic": True},
                _test_cpu_synthetic=True,
                verify_plan=False,
            )
        return record, output, model, plan, calls

    def test_synthetic_success_and_no_rerun(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, model, plan, calls = self._run_orchestration(root)
            self.assertEqual(record["status"], "completed")
            self.assertTrue(record["metadata_verified"])
            self.assertEqual(model.forward_calls, 1)
            self.assertEqual(calls["verify"], 1)
            self.assertEqual(calls["telemetry"], 1)
            self.assertEqual(record["projector_verification_before"]["installed_name"], op_proj.PROJECTOR_NAME)
            self.assertEqual(record["projector_verification_after"]["installed_name"], op_proj.PROJECTOR_NAME)
            self.assertEqual(
                record["projector_implementation"]["installed_name"],
                op_proj.PROJECTOR_NAME,
            )
            self.assertNotEqual(
                record["projector_implementation"]["installed_name"], "nearest"
            )
            self.assertEqual(
                model.compatibility["mask_projector"], op_proj.PROJECTOR_NAME
            )
            self.assertFalse((output / "failure.json").exists())
            recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(
                recipe["projector_adaptation"]["factory_choices_mask_projection"],
                "nearest",
            )
            self.assertEqual(
                recipe["projector_adaptation"]["factory_choice_value"], "nearest"
            )
            self.assertEqual(
                recipe["projector_adaptation"]["factory_runtime_name"],
                "nearest_mask_projector",
            )
            self.assertEqual(
                recipe["projector_adaptation"][
                    "factory_runtime_compatibility_mode"
                ],
                "custom",
            )
            self.assertEqual(
                recipe["projector_adaptation"]["executed_projector"]["installed_name"],
                op_proj.PROJECTOR_NAME,
            )
            self.assertNotEqual(
                recipe["projector_adaptation"]["executed_projector"][
                    "installed_name"
                ],
                "nearest_mask_projector",
            )
            self.assertTrue(
                recipe["projector_adaptation"][
                    "nearest_executed_label_forbidden"
                ]
            )
            self.assertEqual(
                recipe["teacher"]["state_sha256"],
                record["teacher_state_sha256"],
            )
            self.assertEqual(
                recipe["teacher"]["state_sha256"],
                plan["initialization"]["probe_author_state_sha256"],
            )
            self.assertEqual(
                recipe["protocol"]["optimizer"], plan["protocol"]["optimizer"]
            )
            self.assertEqual(
                recipe["protocol"]["scheduler"], plan["protocol"]["scheduler"]
            )
            self.assertEqual(recipe["optimizer"]["name"], "SGD")
            self.assertEqual(
                recipe["optimizer"]["learning_rate"],
                plan["protocol"]["optimizer"]["learning_rate"],
            )
            self.assertEqual(
                recipe["optimizer"]["author_parameter_count"],
                len(recipe["optimizer"]["author_parameter_names"]),
            )
            self.assertGreater(recipe["optimizer"]["pcm_parameter_count"], 0)
            self.assertEqual(recipe["scheduler"]["name"], "StepLR")
            self.assertEqual(
                recipe["scheduler"]["step_size"],
                plan["protocol"]["scheduler"]["step_size"],
            )
            for step in plan["checkpoint_steps"]:
                checkpoint = output / "checkpoints" / f"step-{step:04d}.pt"
                sidecar = output / "checkpoints" / f"step-{step:04d}.json"
                self.assertTrue(checkpoint.is_file())
                self.assertTrue(sidecar.is_file())
                sidecar_payload = json.loads(sidecar.read_text(encoding="utf-8"))
                self.assertTrue(sidecar_payload["saved_payload_verified"])
                self.assertIs(
                    sidecar_payload["state_unchanged_while_serializing"], True
                )
                self.assertEqual(
                    sidecar_payload["recipe_sha256"],
                    op_runner._canonical_sha256(recipe),
                )
                if step == 0:
                    self.assertEqual(
                        sidecar_payload["author_state_sha256"],
                        plan["initialization"]["probe_author_state_sha256"],
                    )
                    self.assertEqual(
                        sidecar_payload["pcm_head_sha256"],
                        plan["initialization"]["probe_pcm_head_sha256"],
                    )
            telemetry = json.loads(
                (output / "telemetry-summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(telemetry["record_count"], 1)
            self.assertEqual(telemetry["checkpoint_alignment"], "none")
            self.assertEqual(record["counts"]["forwards"], 1)
            self.assertEqual(record["counts"]["optimizer_steps"], 1)
            self.assertEqual(record["execution_safety"]["max_memory_allocated"], 3)
            self.assertEqual(record["execution_safety"]["max_memory_reserved"], 4)
            with self.assertRaises(op_runner.PrevalidationError):
                op_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=1,
                    seed=plan["seed"],
                    build_model_fn=lambda *_args, **_kwargs: model,
                    install_policy_fn=_fake_install_policy,
                    verify_teacher_fn=lambda *_args: legacy_training.author_state_sha256(model),
                    verify_probe_fn=lambda *_args, **_kwargs: {"synthetic": True},
                    _test_cpu_synthetic=True,
                    verify_plan=False,
                )
            self.assertEqual(model.forward_calls, 1)

    def test_core_metadata_rejects_tampered_step0_and_teacher_state(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            _record, output, model, plan, _calls = self._run_orchestration(root)
            recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
            summary = json.loads(
                (output / "summary.json").read_text(encoding="utf-8")
            )
            bindings = recipe["episode_bindings"]

            def verify():
                return op_runner._verify_core_metadata(
                    output,
                    plan,
                    summary=summary,
                    bindings=bindings,
                    device="cpu",
                    model=model,
                )

            verify()
            sidecar_path = output / "checkpoints" / "step-0000.json"
            original_sidecar = sidecar_path.read_text(encoding="utf-8")
            tampered = json.loads(original_sidecar)
            tampered["state_unchanged_while_serializing"] = False
            sidecar_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "state changed"):
                verify()
            sidecar_path.write_text(original_sidecar, encoding="utf-8")

            tampered = json.loads(original_sidecar)
            tampered["pcm_head_sha256"] = "0" * 64
            sidecar_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "PCM-head hash"):
                verify()
            sidecar_path.write_text(original_sidecar, encoding="utf-8")

            recipe_path = output / "recipe.json"
            original_recipe = recipe_path.read_text(encoding="utf-8")
            tampered_recipe = json.loads(original_recipe)
            tampered_recipe["teacher"]["state_sha256"] = "0" * 64
            recipe_path.write_text(json.dumps(tampered_recipe), encoding="utf-8")
            tampered_sha = op_runner._canonical_sha256(tampered_recipe)
            for step in plan["checkpoint_steps"]:
                path = output / "checkpoints" / f"step-{step:04d}.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["recipe_sha256"] = tampered_sha
                path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "teacher state hash"):
                verify()
            recipe_path.write_text(original_recipe, encoding="utf-8")

    def test_after_factory_failure_preserves_built_model(self):
        def fail_after_factory(*_args, **_kwargs):
            raise RuntimeError("synthetic after-factory failure")

        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, _model, _plan, _calls = self._run_orchestration(
                root, install_policy_fn=fail_after_factory
            )
            self.assertEqual(record["status"], "failed")
            self.assertIn("synthetic after-factory failure", record["error"]["message"])
            self.assertTrue((output / "failed-state.pt").is_file())
            self.assertTrue((output / "failed-state.json").is_file())
            self.assertFalse((output / "recipe.json").exists())
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["schema"], op_runner.RUNNER_FAILED_STATE_SCHEMA)
            self.assertEqual(preservation["status"], "preserved")
            self.assertIs(preservation["failed_state_preserved"], True)
            self.assertEqual(preservation["model_construction_state"], "built")
            self.assertIs(preservation["model_preservation_attempted"], True)
            self.assertEqual(preservation["recipe_source"], "unavailable")
            self.assertIs(preservation["recipe_complete"], False)
            payload = torch.load(
                output / "failed-state.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(
                payload["recipe"]["status"], "incomplete-pre-loop-recipe"
            )
            self.assertIs(payload["recipe"]["complete"], False)
            self.assertIsNone(payload["optimizer"])
            self.assertIsNone(payload["scheduler"])

    def test_before_factory_failure_marks_no_model_built(self):
        def fail_before_factory(*_args, **_kwargs):
            raise RuntimeError("synthetic before-factory failure")

        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, _model, _plan, _calls = self._run_orchestration(
                root, build_model_fn=fail_before_factory
            )
            self.assertEqual(record["status"], "failed")
            self.assertIn("synthetic before-factory failure", record["error"]["message"])
            self.assertFalse((output / "failed-state.pt").exists())
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "unavailable")
            self.assertIs(preservation["failed_state_preserved"], False)
            self.assertEqual(preservation["model_construction_state"], "not-built")
            self.assertIs(preservation["model_preservation_attempted"], False)
            self.assertIn("no model was constructed", preservation["reason"])
            self.assertEqual(preservation["recipe_source"], "unavailable")
            self.assertIs(preservation["recipe_complete"], False)

    def test_after_factory_failure_preservation_error_does_not_mask_primary(self):
        def fail_after_factory(*_args, **_kwargs):
            raise RuntimeError("synthetic after-factory failure")

        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            with unittest.mock.patch.object(
                op_runner.ancestor_runner.legacy_training,
                "_save_failed_state",
                side_effect=RuntimeError("synthetic preservation failure"),
            ):
                record, output, _model, _plan, _calls = self._run_orchestration(
                    root, install_policy_fn=fail_after_factory
                )
            self.assertEqual(record["status"], "failed")
            self.assertIn("synthetic after-factory failure", record["error"]["message"])
            self.assertFalse((output / "failed-state.pt").exists())
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "failed")
            self.assertIs(preservation["failed_state_preserved"], False)
            self.assertEqual(preservation["model_construction_state"], "built")
            self.assertIs(preservation["model_preservation_attempted"], True)
            self.assertIn("synthetic preservation failure", preservation["error"])

    def test_synthetic_zero_domain_failure_is_terminal(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, model, _plan, calls = self._run_orchestration(
                root, zero_domain=True
            )
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "implementation")
            self.assertFalse(record["retry_performed"])
            self.assertFalse(record["resume_supported"])
            self.assertEqual(record["counts"]["forwards"], 1)
            self.assertEqual(record["counts"]["optimizer_steps"], 0)
            self.assertEqual(model.forward_calls, 1)
            self.assertEqual(calls["telemetry"], 1)
            self.assertTrue((output / "failure.json").is_file())
            self.assertTrue((output / "failed-state.pt").is_file())
            self.assertTrue((output / "failed-state.json").is_file())
            self.assertFalse((output / "summary.json").exists())
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "preserved-by-inherited-loop")
            self.assertIs(preservation["failed_state_preserved"], True)
            self.assertEqual(
                preservation["schema"],
                op_runner.FAILED_STATE_VERIFICATION_SCHEMA,
            )
            self.assertEqual(
                preservation["verified_sidecar_schema"],
                "pmcr-paired-gt-failed-state-record-v1",
            )
            self.assertNotEqual(
                preservation["schema"], preservation["verified_sidecar_schema"]
            )
            sidecar = json.loads(
                (output / "failed-state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                sidecar["schema"], "pmcr-paired-gt-failed-state-record-v1"
            )
            self.assertNotEqual(sidecar["schema"], preservation["schema"])
            self.assertFalse((output / "timeout-sentinel.json").exists())
            self.assertNotEqual(
                record["projector_verification_before"]["installed_name"], "nearest"
            )

    def test_post_loop_metadata_failure_is_authoritative(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, model, _plan, calls = self._run_orchestration(
                root, metadata_failure=True
            )
            self.assertEqual(record["status"], "failed")
            self.assertFalse(record["metadata_verified"])
            self.assertEqual(calls["telemetry"], 1)
            self.assertTrue((output / "runner-failure.json").is_file())
            self.assertTrue((output / "run-record.json").is_file())
            self.assertTrue((output / "failed-state.json").is_file())
            self.assertEqual(record["authoritative_record"], "run-record.json")
            self.assertTrue(record["inherited_summary_may_be_completed"])
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "preserved")
            self.assertIs(preservation["failed_state_preserved"], True)
            self.assertEqual(preservation["model_construction_state"], "built")
            self.assertEqual(preservation["recipe_source"], "durable-recipe.json")
            self.assertIs(preservation["recipe_complete"], True)
            self.assertIsNone(preservation["recipe_error"])
            self.assertEqual(
                preservation["recipe_path"],
                str((output / "recipe.json").resolve()),
            )
            on_disk_recipe = json.loads(
                (output / "recipe.json").read_text(encoding="utf-8")
            )
            failed_payload = torch.load(
                output / "failed-state.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(failed_payload["recipe"], on_disk_recipe)
            self.assertNotIn("pre_loop_recipe", failed_payload["recipe"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(model.forward_calls, 1)
            self.assertNotEqual(
                record["projector_verification_before"]["installed_name"], "nearest"
            )


# --------------------------------------------------------------------------- #
# CLI dispatch and fail-stop                                                  #
# --------------------------------------------------------------------------- #


class CLITests(unittest.TestCase):
    def test_cli_has_no_all_preflight_or_retry_options(self):
        parser = op_run.build_parser()
        subparsers = next(
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        self.assertEqual(set(subparsers.choices), {"plan", "verify", "arm"})
        arm_parser = subparsers.choices["arm"]
        options = {
            option for action in arm_parser._actions for option in action.option_strings
        }
        self.assertFalse(
            any("retry" in option or "resume" in option for option in options)
        )
        self.assertFalse(
            any("restart" in option or "preflight" in option for option in options)
        )

    def test_cli_plan_and_verify_dispatch_in_process(self):
        calls = []

        class FakePlanModule:
            @staticmethod
            def main(argv):
                calls.append(list(argv))
                return 0

        with unittest.mock.patch.object(
            op_run, "_plan_module", return_value=FakePlanModule
        ):
            self.assertEqual(op_run.main([]), 0)
            self.assertEqual(calls[-1], ["plan"])
            self.assertEqual(op_run.main(["plan", "--out", "synthetic-plan.json"]), 0)
            self.assertEqual(calls[-1], ["plan", "--out", "synthetic-plan.json"])
            self.assertEqual(
                op_run.main(["verify", "--plan", "synthetic-plan.json"]), 0
            )
            self.assertEqual(calls[-1], ["verify", "--plan", "synthetic-plan.json"])

    def test_cli_arm_preview_forwards_plan_and_creates_no_output(self):
        plan = _run_plan(
            {path: "0" * 64 for path in op_plan.SOURCE_FILES},
            {"status": "failed", "completed_updates": 113},
        )
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = Path(tmp) / "out"
            fake_plan = types.SimpleNamespace(verify_plan_document=unittest.mock.Mock())
            with (
                unittest.mock.patch.object(
                    op_run, "_plan_module", return_value=fake_plan
                ),
                unittest.mock.patch.object(
                    op_run,
                    "_load_path_module",
                    side_effect=AssertionError("arm preview must not load the runner"),
                ),
                redirect_stdout(io.StringIO()) as captured,
            ):
                status = op_run.main(
                    [
                        "arm",
                        "--plan",
                        str(plan_path),
                        "--out",
                        str(output),
                        "--manifest-sha256",
                        plan["manifest"]["sha256"],
                        "--manifest-canonical-sha256",
                        plan["manifest"]["canonical_sha256"],
                        "--seed",
                        str(plan["seed"]),
                        "--steps",
                        str(plan["steps"]),
                        "--deadline-utc",
                        "2099-01-01T00:00:00+00:00",
                    ]
                )
            preview = json.loads(captured.getvalue())
            self.assertEqual(status, 0)
            self.assertEqual(preview["status"], "plan-only")
            self.assertTrue(preview["execute_required"])
            self.assertEqual(preview["arm"], plan["arm"])
            self.assertEqual(preview["manifest_sha256"], plan["manifest"]["sha256"])
            self.assertEqual(preview["attention_mode"], plan["attention_adaptation"])
            self.assertEqual(
                preview["projector_implementation"]["installed_name"],
                op_proj.PROJECTOR_NAME,
            )
            fake_plan.verify_plan_document.assert_called_once()
            self.assertFalse(output.exists())

    def test_cli_arm_execute_forwards_arguments_and_reports_status(self):
        plan = _run_plan(
            {path: "0" * 64 for path in op_plan.SOURCE_FILES},
            {"status": "failed", "completed_updates": 113},
        )
        deadline = "2099-01-01T00:00:00+00:00"
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = Path(tmp) / "out"
            result = {
                "status": "completed",
                "plan_sha256": plan["plan_sha256"],
                "out": str(output.resolve()),
                "projector_implementation": plan["projector_implementation"],
                "classification": None,
            }
            fake_runner = types.SimpleNamespace(
                PrevalidationError=op_runner.PrevalidationError,
                execute_arm=unittest.mock.Mock(return_value=result),
            )
            fake_plan = types.SimpleNamespace(verify_plan_document=unittest.mock.Mock())
            argv = [
                "arm",
                "--plan",
                str(plan_path),
                "--out",
                str(output),
                "--manifest-sha256",
                plan["manifest"]["sha256"],
                "--manifest-canonical-sha256",
                plan["manifest"]["canonical_sha256"],
                "--seed",
                str(plan["seed"]),
                "--steps",
                str(plan["steps"]),
                "--deadline-utc",
                deadline,
                "--execute",
            ]
            with (
                unittest.mock.patch.object(
                    op_run, "_plan_module", return_value=fake_plan
                ),
                unittest.mock.patch.object(
                    op_run, "_load_path_module", return_value=fake_runner
                ),
                redirect_stdout(io.StringIO()) as captured,
            ):
                status = op_run.main(argv)
                self.assertEqual(status, 0)
                call_args, call_kwargs = fake_runner.execute_arm.call_args
                self.assertEqual(call_args[0]["plan_sha256"], plan["plan_sha256"])
                self.assertEqual(call_args[1], str(output))
                self.assertEqual(call_kwargs["deadline_utc"], deadline)
                self.assertEqual(
                    call_kwargs["manifest_sha256"], plan["manifest"]["sha256"]
                )
                self.assertEqual(
                    call_kwargs["manifest_canonical_sha256"],
                    plan["manifest"]["canonical_sha256"],
                )
                self.assertEqual(call_kwargs["steps"], plan["steps"])
                self.assertEqual(call_kwargs["seed"], plan["seed"])
                payload = json.loads(captured.getvalue())
                self.assertEqual(payload["status"], "completed")
                self.assertFalse(output.exists())
                fake_runner.execute_arm.return_value = {
                    **result,
                    "status": "failed",
                    "classification": "guard",
                }
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(op_run.main(argv), 1)

    def test_cli_prevalidation_without_xpu_or_plan_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(
                [
                    sys.executable,
                    str(EXP / "run.py"),
                    "arm",
                    "--plan",
                    str(Path(tmp) / "missing-plan.json"),
                    "--out",
                    str(output),
                    "--manifest-sha256",
                    "a" * 64,
                    "--manifest-canonical-sha256",
                    "b" * 64,
                    "--seed",
                    str(op_plan.SEED),
                    "--steps",
                    str(op_plan.STEPS),
                    "--deadline-utc",
                    "2099-01-01T00:00:00+00:00",
                    "--execute",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertFalse(output.exists())
            payload = json.loads(result.stderr)
            self.assertFalse(payload["output_created"])
            self.assertFalse(payload["retry_performed"])
            self.assertFalse(payload["heldout_data"])


if __name__ == "__main__":
    unittest.main()
