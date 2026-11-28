"""Focused CPU-only tests for the joint-softmax-v1 Eq.5 experiment.

These tests use tiny synthetic PCMs, synthetic episode archives and fake guard
objects.  They do not load a real checkpoint, COCO weights, episode arrays,
held-out data or XPU state, and they do not freeze a real plan or launch
training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import io
import json
import math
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
from torch import nn

from equation_pmcr import pcm as base_pcm
from equation_pmcr import transport

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "joint-softmax-v1"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, EXP / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


jp_plan = _load("test_joint_softmax_plan", "plan.py")
jp_pcm = _load("test_joint_softmax_pcm", "joint_softmax_pcm.py")
jp_runner = _load("test_joint_softmax_runner", "runner.py")
jp_run = _load("test_joint_softmax_run", "run.py")
legacy_training = jp_runner.legacy_training


# --------------------------------------------------------------------------- #
# Synthetic PCM fixtures                                                      #
# --------------------------------------------------------------------------- #


def _outer_solver(cost, row, col, mu):
    return row[:, None] * col[None, :]


def _pcm_kwargs(**overrides):
    kwargs = {
        "channels": 4,
        "prototypes": 2,
        "heads": 2,
        "mu": 0.1,
        "normalizer": base_pcm.softmax_dot_mean,
        "head_initializer": base_pcm.torch_default_head_initializer,
        "svd_fn": base_pcm.native_svd,
        "transport_solver": _outer_solver,
        "transport_for_loss": transport.transport_identity,
    }
    kwargs.update(overrides)
    return kwargs


def _make_pair(**overrides):
    kwargs = _pcm_kwargs(**overrides)
    base = base_pcm.PaperPCM(**kwargs)
    adapted = jp_pcm.JointSoftmaxPaperPCM(**kwargs)
    adapted.load_state_dict(base.state_dict(), strict=True)
    return base, adapted


def _make_input(channels=4, size=3, *, seed=0, requires_grad=False):
    generator = torch.Generator().manual_seed(seed)
    support = torch.randn(
        channels, size, size, generator=generator, requires_grad=requires_grad
    )
    query = torch.randn(
        channels, size, size, generator=generator, requires_grad=requires_grad
    )
    mask = torch.zeros(size, size, dtype=torch.bool)
    mask[0, 0] = True
    return support, query, mask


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
        # torch.manual_seed() may fan out to the device seeding helper even for
        # a CPU-only synthetic loop.  Suppress that call; it reads no XPU state.
        stack.enter_context(
            unittest.mock.patch.object(torch.xpu, "manual_seed_all", return_value=None)
        )
        for tripwire in tripwires:
            stack.enter_context(tripwire)
        yield


class DummyBridge(nn.Module):
    def __init__(self, pcm):
        super().__init__()
        self.pcm = pcm


class DummyModel(nn.Module):
    def __init__(self, pcm):
        super().__init__()
        self.bridge = DummyBridge(pcm)
        self.equation_recipe = {"test": "synthetic"}

    @property
    def encoder_bridge(self):
        return self.bridge

    @property
    def pcm(self):
        return self.bridge.pcm

    def export_upstream_state(self):
        return {"dummy": torch.tensor(0.0)}


# --------------------------------------------------------------------------- #
# Plan provenance and source binding                                          #
# --------------------------------------------------------------------------- #


def _write_source_tree(root: Path) -> dict[str, str]:
    for relative in jp_plan.SOURCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# synthetic source {relative}\n", encoding="utf-8")
    return jp_plan.source_hashes(root=root)


def _synthetic_plan(sources: dict[str, str]) -> dict:
    implementation = jp_plan.pcm_implementation(sources)
    protocol = {
        "schema": jp_plan.PROTOCOL_SCHEMA,
        "experiment": jp_plan.EXPERIMENT,
        "arms": ["on"],
        "pcm": {"on": True},
        "attention_adaptation": dict(jp_plan.ATTENTION_MODE),
        "steps": jp_plan.STEPS,
        "seed": jp_plan.SEED,
        "checkpoint_steps": list(jp_plan.CHECKPOINT_STEPS),
        "choices": dict(jp_plan.legacy_plan.CHOICES_ON),
        "loss": {"lambda": jp_plan.COEFFICIENT},
    }
    plan = {
        "schema": jp_plan.SCHEMA,
        "experiment": jp_plan.EXPERIMENT,
        "status": "plan-only",
        "arm": {
            "name": "on",
            "pcm_enabled": True,
            "crr_enabled": False,
            "dice_enabled": False,
        },
        "steps": jp_plan.STEPS,
        "seed": jp_plan.SEED,
        "checkpoint_steps": list(jp_plan.CHECKPOINT_STEPS),
        "attention_adaptation": dict(jp_plan.ATTENTION_MODE),
        "pcm_implementation": implementation,
        "protocol": protocol,
        "protocol_sha256": jp_plan.canonical_sha256(protocol),
        "sources": dict(sources),
        "source_sha256": jp_plan.source_manifest_sha256(sources),
        "safety": {
            "max_bytes": jp_plan.MAX_BYTES,
            "fallback": "none",
            "retry": "none",
            "resume": "none",
            "repair": "none",
            "clamp": "none",
            "epsilon": "none",
            "floor": "none",
        },
        "measurement": {
            "telemetry": {
                "record_cap": jp_plan.STEPS,
                "fields": list(jp_plan.TELEMETRY_FIELDS),
                "does_not_alter_outputs_or_train_path": True,
            },
            "comparison": {
                "automatic": False,
                "only_equal_checkpoint_steps": True,
                "heldout_evaluation": False,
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
        },
        "episode_stream": {
            "count": jp_plan.STEPS,
            "all_1000_records_recorded_in_plan": True,
            "heldout_paths_forbidden": True,
        },
        "calibration": {"coefficient": jp_plan.COEFFICIENT},
        "initialization": {
            "seed": jp_plan.SEED,
            "author_role": "author",
            "pcm_role": "pcm",
            "enforce_at_execution": True,
            "preflight_trusted_alone": False,
            "no_preflight": True,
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
        },
        "legacy": {"frozen_plan_v3": {"sha256": "0" * 64}},
        "no_preflight": True,
        "heldout_data": False,
        "evaluation_started": False,
    }
    plan["plan_sha256"] = jp_plan.plan_sha256(plan)
    return plan


class PlanBindingTests(unittest.TestCase):
    def test_teacher_files_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher = root / "teacher.pt"
            teacher.write_bytes(b"synthetic teacher path marker")
            summary = root / "summary.json"
            recipe = root / "recipe.json"
            summary.write_text(
                json.dumps(
                    {
                        "checkpoint_sha256": jp_plan.legacy_plan.TEACHER_SHA256,
                        "checkpoint": str(teacher.resolve()),
                    }
                ),
                encoding="utf-8",
            )
            recipe.write_text(
                json.dumps({"manifest_sha256": jp_plan.TEACHER_RECIPE_MANIFEST_SHA256}),
                encoding="utf-8",
            )
            jp_plan.verify_teacher_files(teacher, summary, recipe)
            bad_summary = json.loads(summary.read_text(encoding="utf-8"))
            bad_summary["checkpoint_sha256"] = "0" * 64
            summary.write_text(json.dumps(bad_summary), encoding="utf-8")
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_teacher_files(teacher, summary, recipe)
            summary.write_text(
                json.dumps(
                    {
                        "checkpoint_sha256": jp_plan.legacy_plan.TEACHER_SHA256,
                        "checkpoint": str(teacher.resolve()),
                    }
                ),
                encoding="utf-8",
            )
            bad_recipe = json.loads(recipe.read_text(encoding="utf-8"))
            bad_recipe["manifest_sha256"] = "0" * 64
            recipe.write_text(json.dumps(bad_recipe), encoding="utf-8")
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_teacher_files(teacher, summary, recipe)

    def test_attention_mode_and_telemetry_constants_match_pcm(self):
        self.assertEqual(jp_plan.ATTENTION_MODE, jp_pcm.ATTENTION_MODE)
        self.assertEqual(jp_plan.ATTENTION_MODE["activation"], "softmax")
        self.assertEqual(jp_plan.ATTENTION_MODE["dim"], -1)
        self.assertEqual(jp_plan.ATTENTION_MODE["temperature"], 1.0)
        self.assertEqual(jp_plan.ATTENTION_MODE["eq3"], "sigmoid")
        self.assertEqual(jp_plan.ATTENTION_MODE["eq4"], "sigmoid")
        self.assertEqual(jp_plan.ATTENTION_MODE["scope"], "only-eq5-activation")
        self.assertEqual(
            tuple(jp_plan.TELEMETRY_FIELDS), tuple(jp_pcm.TELEMETRY_FIELDS)
        )

    def test_plan_document_records_softmax_and_runtime_caveats(self):
        text = (EXP / "PLAN.md").read_text(encoding="utf-8")
        self.assertIn("convex weighted average", text)
        self.assertIn("nearly one-hot", text)
        self.assertIn("feasibility result only", text)
        self.assertIn("only-eq5-activation", text)
        self.assertIn("2.12.0+xpu", text)
        self.assertIn("version_binding", text)
        self.assertIn("recorded only", text)
        self.assertIn("ordinal observation", text)
        self.assertIn("no record is claimed to align with a checkpoint", text)

    def test_sources_cover_new_and_inherited_code(self):
        self.assertIn("experiments/joint-softmax-v1/PLAN.md", jp_plan.SOURCE_FILES)
        self.assertIn(jp_plan.PCM_MODULE_REL, jp_plan.SOURCE_FILES)
        self.assertIn(jp_plan.LEGACY_PLAN_REL, jp_plan.SOURCE_FILES)
        self.assertIn(jp_plan.LEGACY_TRAINING_REL, jp_plan.SOURCE_FILES)
        self.assertIn("equation_pmcr/pcm.py", jp_plan.SOURCE_FILES)
        self.assertIn(
            "experiments/adapted-pcm-v1/adapted_pcm_loss.py", jp_plan.SOURCE_FILES
        )
        self.assertIn(
            "experiments/pcm-ambiguity-probes-v1/precision_policy.py",
            jp_plan.SOURCE_FILES,
        )
        self.assertEqual(len(jp_plan.SOURCE_FILES), len(set(jp_plan.SOURCE_FILES)))
        self.assertEqual(
            set(jp_plan.SOURCE_FILES),
            set(jp_plan.NEW_SOURCE_FILES) | set(jp_plan.INHERITED_SOURCE_FILES),
        )
        frozen = json.loads(
            jp_plan.LEGACY_FROZEN_PLAN_V3_PATH.read_text(encoding="utf-8")
        )
        frozen_sources = frozen["sources"]
        self.assertEqual(len(frozen_sources), 30)
        self.assertTrue(set(frozen_sources) <= set(jp_plan.SOURCE_FILES))
        for relative in (
            "experiments/paired-gt-v1/preflight.py",
            "experiments/paired-gt-v1/run.py",
            "run.py",
        ):
            self.assertIn(relative, jp_plan.SOURCE_FILES)
        live = jp_plan.source_hashes()
        self.assertEqual(set(live), set(jp_plan.SOURCE_FILES))
        for relative, digest in frozen_sources.items():
            self.assertEqual(live[relative], digest, relative)

    def test_source_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = _write_source_tree(root)
            plan = _synthetic_plan(sources)
            self.assertEqual(jp_plan.verify_plan_sources(plan, root=root), sources)
            target = root / jp_plan.PCM_MODULE_REL
            target.write_text("# tampered\n", encoding="utf-8")
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_sources(plan, root=root)
            target.write_text(
                f"# synthetic source {jp_plan.PCM_MODULE_REL}\n",
                encoding="utf-8",
            )
            for relative in (
                "experiments/paired-gt-v1/preflight.py",
                "experiments/paired-gt-v1/run.py",
                "run.py",
            ):
                legacy_only = root / relative
                legacy_only.write_text("# tampered\n", encoding="utf-8")
                with self.assertRaises(jp_plan.ProvenanceError):
                    jp_plan.verify_plan_sources(plan, root=root)
                legacy_only.write_text(
                    f"# synthetic source {relative}\n", encoding="utf-8"
                )

    def test_plan_self_hash_and_attention_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = _synthetic_plan(_write_source_tree(root))
            self.assertEqual(jp_plan.verify_plan_self(plan), plan["plan_sha256"])

            bad = json.loads(json.dumps(plan))
            bad["steps"] = 999
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_self(bad)

            bad = json.loads(json.dumps(plan))
            bad["attention_adaptation"]["dim"] = 0
            bad["plan_sha256"] = jp_plan.plan_sha256(bad)
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_self(bad)

            bad = json.loads(json.dumps(plan))
            bad["pcm_implementation"]["sha256"] = "0" * 64
            bad["plan_sha256"] = jp_plan.plan_sha256(bad)
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_self(bad)

            bad = json.loads(json.dumps(plan))
            bad["safety"]["epsilon"] = "1e-6"
            bad["plan_sha256"] = jp_plan.plan_sha256(bad)
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_self(bad)

            bad = json.loads(json.dumps(plan))
            bad["measurement"]["comparison"]["automatic"] = True
            bad["plan_sha256"] = jp_plan.plan_sha256(bad)
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_self(bad)

            bad = json.loads(json.dumps(plan))
            bad["plan_sha256"] = "f" * 64
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_plan_self(bad)

    def test_manifest_block_records_all_1000_and_tamper(self):
        bindings = [
            {
                "index": index,
                "path": f"episodes/{index:04d}.npz",
                "resolved_path": f"/synthetic/episodes/{index:04d}.npz",
                "sha256": f"{index:064x}",
                "bytes": index + 1,
                "stage": "gt",
                "class_id": 1,
                "support_patient": "1",
                "query_patient": "2",
                "support_augment_seed": None,
                "query_augment_seed": None,
                "rejected_draws": None,
            }
            for index in range(1000)
        ]
        manifest = {
            "stage": "gt",
            "split": {
                "train_ids": ["1", "2"],
                "query_ids": ["3"],
                "train_classes": [1, 3, 4],
                "novel_classes": [2],
            },
        }
        record = {
            "path": "/synthetic/manifest.json",
            "sha256": "a" * 64,
            "canonical_sha256": "b" * 64,
            "count": 1000,
        }
        block = jp_plan.manifest_block(
            manifest, record, bindings, archives_verified=True
        )
        self.assertEqual(len(block["episode_records"]), 1000)
        self.assertEqual(len(block["order"]), 1000)
        jp_plan.verify_manifest_block(block, manifest, record, bindings)
        bad = json.loads(json.dumps(block))
        bad["episode_records"][999]["sha256"] = "0" * 64
        with self.assertRaises(jp_plan.ProvenanceError):
            jp_plan.verify_manifest_block(bad, manifest, record, bindings)
        bad = json.loads(json.dumps(block))
        bad["order"][999] = "episodes/0000.npz"
        with self.assertRaises(jp_plan.ProvenanceError):
            jp_plan.verify_manifest_block(bad, manifest, record, bindings)

    def test_legacy_v3_and_protocol_binding(self):
        live = jp_plan.legacy_binding()
        self.assertEqual(
            live["frozen_plan_v3"]["sha256"],
            jp_plan.LEGACY_FROZEN_PLAN_V3_SHA256,
        )
        self.assertEqual(
            live["protocol_sha256"],
            jp_plan.LEGACY_FROZEN_PLAN_V3_PROTOCOL_SHA256,
        )
        self.assertEqual(live["frozen_plan_v3"]["steps"], 1000)
        self.assertEqual(
            live["frozen_plan_v3"]["checkpoint_steps"], list(jp_plan.CHECKPOINT_STEPS)
        )
        plan = {"legacy": live}
        self.assertEqual(jp_plan.verify_legacy_binding(plan), live)
        bad = json.loads(json.dumps(live))
        bad["protocol_sha256"] = "0" * 64
        with self.assertRaises(jp_plan.ProvenanceError):
            jp_plan.verify_legacy_binding({"legacy": bad})

    def test_legacy_binding_rejects_changed_historical_source(self):
        frozen = json.loads(
            jp_plan.LEGACY_FROZEN_PLAN_V3_PATH.read_text(encoding="utf-8")
        )
        tampered = dict(frozen["sources"])
        first = next(iter(tampered))
        tampered[first] = "0" * 64
        with (
            unittest.mock.patch.object(
                jp_plan.legacy_plan, "hash_file_set", return_value=tampered
            ),
            self.assertRaises(jp_plan.ProvenanceError),
        ):
            jp_plan.legacy_binding()

    def test_runtime_binding_is_exact(self):
        runtime = jp_plan.runtime_record()
        self.assertEqual(runtime["python_executable"], sys.executable)
        self.assertEqual(runtime["required_interpreter"], jp_plan.REQUIRED_INTERPRETER)
        self.assertEqual(sys.executable, jp_plan.REQUIRED_INTERPRETER)
        self.assertEqual(
            runtime["python_version"],
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        )
        jp_plan.verify_runtime({"runtime": runtime})
        bad = dict(runtime)
        bad["python_executable"] = "/different/python"
        with self.assertRaises(jp_plan.ProvenanceError):
            jp_plan.verify_runtime({"runtime": bad})
        bad = dict(runtime)
        bad["required_interpreter"] = "/different/required/python"
        with self.assertRaises(jp_plan.ProvenanceError):
            jp_plan.verify_runtime({"runtime": bad})

    def test_torch_distribution_version_is_exact_not_only_recorded(self):
        runtime = jp_plan.runtime_record()
        self.assertEqual(runtime["torch_version"], jp_plan.REQUIRED_TORCH_VERSION)
        self.assertEqual(
            runtime["required_torch_version"], jp_plan.REQUIRED_TORCH_VERSION
        )
        real_version = jp_plan.metadata.version

        def fake_version(name):
            if name == "torch":
                return "2.12.0"
            return real_version(name)

        with unittest.mock.patch.object(
            jp_plan.metadata, "version", side_effect=fake_version
        ):
            arbitrary = jp_plan.runtime_record()
            self.assertEqual(arbitrary["torch_version"], "2.12.0")
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan._require_torch_version()
            with self.assertRaises(jp_plan.ProvenanceError):
                jp_plan.verify_runtime({"runtime": arbitrary})

        tampered = dict(runtime)
        tampered["torch_version"] = "2.12.0"
        with (
            unittest.mock.patch.object(
                jp_plan, "runtime_record", return_value=tampered
            ),
            self.assertRaises(jp_plan.ProvenanceError),
        ):
            jp_plan.verify_runtime({"runtime": tampered})

    def test_exclusive_plan_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with unittest.mock.patch.object(jp_plan, "HERE", root):
                path = root / "plan.json"
                plan = {"schema": "synthetic"}
                jp_plan.write_plan_exclusive(path, plan)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), plan)
                with self.assertRaises(FileExistsError):
                    jp_plan.write_plan_exclusive(path, plan)

    def test_exclusive_plan_write_rejects_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            experiment = root / "experiment"
            experiment.mkdir()
            with unittest.mock.patch.object(jp_plan, "HERE", experiment):
                with self.assertRaises(ValueError):
                    jp_plan.write_plan_exclusive(outside / "plan.json", {})
                link = experiment / "link"
                link.symlink_to(outside, target_is_directory=True)
                with self.assertRaises(ValueError):
                    jp_plan.write_plan_exclusive(link / "plan.json", {})

    def test_plan_import_does_not_import_torch(self):
        code = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            "spec=importlib.util.spec_from_file_location('plan_probe', Path(sys.argv[1]))\n"
            "module=importlib.util.module_from_spec(spec)\n"
            "sys.modules['plan_probe']=module\n"
            "spec.loader.exec_module(module)\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
            "assert 'numpy' not in sys.modules, 'numpy imported'\n"
            "print('plan-import-ok')\n"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-c", code, str(EXP / "plan.py")],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("plan-import-ok", result.stdout)

    def test_run_module_import_does_not_import_torch(self):
        code = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            "spec=importlib.util.spec_from_file_location('run_probe', Path(sys.argv[1]))\n"
            "module=importlib.util.module_from_spec(spec)\n"
            "sys.modules['run_probe']=module\n"
            "spec.loader.exec_module(module)\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
            "assert 'numpy' not in sys.modules, 'numpy imported'\n"
            "print('run-import-ok')\n"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-c", code, str(EXP / "run.py")],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("run-import-ok", result.stdout)


class SyntheticBuildVerifyTests(unittest.TestCase):
    def test_build_and_verify_with_synthetic_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = _write_source_tree(root)
            bindings = [
                {
                    "index": index,
                    "path": f"episodes/{index:04d}.npz",
                    "resolved_path": f"/synthetic/episodes/{index:04d}.npz",
                    "sha256": f"{index:064x}",
                    "bytes": index + 1,
                    "stage": "gt",
                    "class_id": 1,
                    "support_patient": "1",
                    "query_patient": "2",
                    "support_augment_seed": None,
                    "query_augment_seed": None,
                    "rejected_draws": None,
                }
                for index in range(1000)
            ]
            manifest = {
                "stage": "gt",
                "split": {
                    "train_ids": ["1", "2"],
                    "query_ids": ["3"],
                    "train_classes": [1, 3, 4],
                    "novel_classes": [2],
                },
            }
            manifest_record = {
                "path": str(root / "manifest.json"),
                "sha256": "a" * 64,
                "canonical_sha256": "b" * 64,
                "count": 1000,
            }
            calibration = {
                "coefficient": jp_plan.COEFFICIENT,
                "candidate_author_state_sha256": jp_plan.PROBE_AUTHOR_STATE_SHA256,
                "candidate_pcm_head_sha256": jp_plan.PROBE_PCM_HEAD_SHA256,
            }
            legacy = {
                "experiment": jp_plan.LEGACY_EXPERIMENT,
                "plan_source": jp_plan.LEGACY_PLAN_REL,
                "plan_source_sha256": "c" * 64,
                "training_source": jp_plan.LEGACY_TRAINING_REL,
                "training_source_sha256": "d" * 64,
                "frozen_plan_v3": {
                    "path": "/synthetic/frozen-plan-v3.json",
                    "sha256": "e" * 64,
                    "plan_sha256": "f" * 64,
                    "protocol_sha256": "0" * 64,
                    "steps": jp_plan.STEPS,
                    "seed": jp_plan.SEED,
                    "checkpoint_steps": list(jp_plan.CHECKPOINT_STEPS),
                    "coefficient": jp_plan.COEFFICIENT,
                },
                "protocol": {"synthetic": True},
                "protocol_sha256": jp_plan.canonical_sha256({"synthetic": True}),
            }
            protocol = {
                "schema": jp_plan.PROTOCOL_SCHEMA,
                "experiment": jp_plan.EXPERIMENT,
                "arms": ["on"],
                "pcm": {"on": True},
                "attention_adaptation": dict(jp_plan.ATTENTION_MODE),
                "steps": jp_plan.STEPS,
                "seed": jp_plan.SEED,
                "checkpoint_steps": list(jp_plan.CHECKPOINT_STEPS),
                "choices": dict(jp_plan.legacy_plan.CHOICES_ON),
                "loss": {"lambda": jp_plan.COEFFICIENT},
            }
            off_path = root / "off-summary.json"
            off_path.write_text("synthetic off summary", encoding="utf-8")
            off_hash = hashlib.sha256(off_path.read_bytes()).hexdigest()

            def fake_sha(path):
                key = str(Path(path))
                mapping = {
                    str(
                        jp_plan.legacy_plan.TEACHER_PATH
                    ): jp_plan.legacy_plan.TEACHER_SHA256,
                    str(jp_plan.legacy_plan.COCO_PATH): jp_plan.legacy_plan.COCO_SHA256,
                    str(jp_plan.legacy_plan.TEACHER_SUMMARY_PATH): "1" * 64,
                    str(jp_plan.legacy_plan.TEACHER_RECIPE_PATH): "2" * 64,
                    str(off_path): off_hash,
                }
                if key not in mapping:
                    raise AssertionError(f"unexpected SHA request: {key}")
                return mapping[key]

            def fake_sources(_root=jp_plan.ROOT):
                return dict(sources)

            def fake_load_manifest():
                return manifest, manifest_record

            def fake_bind(_manifest, *, steps=jp_plan.STEPS):
                return bindings[:steps]

            def fake_verify_archives(items):
                return list(items)

            def fake_legacy_binding():
                return json.loads(json.dumps(legacy))

            def fake_protocol(_calibration):
                return json.loads(json.dumps(protocol))

            patches = {
                "_sha256_file": fake_sha,
                "source_hashes": fake_sources,
                "extract_calibration": lambda: json.loads(json.dumps(calibration)),
                "load_manifest": fake_load_manifest,
                "bind_episode_records": fake_bind,
                "verify_archive_files": fake_verify_archives,
                "legacy_binding": fake_legacy_binding,
                "protocol_document": fake_protocol,
                "audit_upstream": lambda: {"commit": "synthetic", "clean": True},
                "verify_teacher_files": lambda *_args, **_kwargs: None,
                "LEGACY_OFF_SUMMARY_PATH": off_path,
                "LEGACY_OFF_SUMMARY_SHA256": off_hash,
            }
            with unittest.mock.patch.multiple(jp_plan, **patches):
                plan = jp_plan.build_plan()
                plan = json.loads(json.dumps(plan, allow_nan=False))
                result = jp_plan.verify_plan_document(plan)
                self.assertEqual(result["status"], "verified")
                self.assertEqual(len(plan["manifest"]["episode_records"]), 1000)
                self.assertEqual(plan["attention_adaptation"], jp_plan.ATTENTION_MODE)

                bad = json.loads(json.dumps(plan))
                bad["steps"] = 999
                with self.assertRaises(jp_plan.ProvenanceError):
                    jp_plan.verify_plan_document(bad)

                bad = json.loads(json.dumps(plan))
                bad["manifest"]["episode_records"][0]["sha256"] = "9" * 64
                bad["plan_sha256"] = jp_plan.plan_sha256(bad)
                with self.assertRaises(jp_plan.ProvenanceError):
                    jp_plan.verify_plan_document(bad)

                bad = json.loads(json.dumps(plan))
                bad["safety"]["epsilon"] = "1e-6"
                bad["plan_sha256"] = jp_plan.plan_sha256(bad)
                with self.assertRaises(jp_plan.ProvenanceError):
                    jp_plan.verify_plan_document(bad)

                bad = json.loads(json.dumps(plan))
                bad["legacy"]["frozen_plan_v3"]["sha256"] = "8" * 64
                bad["plan_sha256"] = jp_plan.plan_sha256(bad)
                with self.assertRaises(jp_plan.ProvenanceError):
                    jp_plan.verify_plan_document(bad)


# --------------------------------------------------------------------------- #
# Adapted PCM invariants                                                      #
# --------------------------------------------------------------------------- #


class AdaptedPCMTests(unittest.TestCase):
    def test_state_keys_names_and_values_match_superclass(self):
        base, adapted = _make_pair()
        self.assertIsInstance(adapted, base_pcm.PaperPCM)
        self.assertIs(type(adapted), jp_pcm.JointSoftmaxPaperPCM)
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
        self.assertEqual(len(list(adapted.parameters())), len(list(base.parameters())))
        self.assertEqual(len(list(adapted.buffers())), len(list(base.buffers())))
        self.assertEqual(
            legacy_training.state_dict_sha256(adapted.state_dict()),
            legacy_training.state_dict_sha256(base.state_dict()),
        )
        self.assertFalse(hasattr(adapted, "target"))

    def test_degenerate_logits_make_full_outputs_identical(self):
        # rank=1 gives two joint context keys.  With zero joint Q/K scores,
        # sigmoid(0)=0.5 and softmax over two keys is also 0.5, so every
        # downstream value must be identical.
        base, adapted = _make_pair(prototypes=1, heads=1)
        with torch.no_grad():
            for module in (base, adapted):
                module.joint_q.weight.zero_()
                module.joint_k.weight.zero_()
        support, query, mask = _make_input(size=2, seed=3)
        expected = base(support, query, mask)
        actual = adapted(support, query, mask)
        for key in ("loss_be", "mb", "reference", "transport"):
            self.assertTrue(torch.equal(expected[key], actual[key]), key)
        self.assertEqual(set(expected["diagnostics"]), set(actual["diagnostics"]))
        for key in (
            "rank",
            "heads",
            "head_dim",
            "mu",
            "support_foreground_pixels",
            "transport_row_l1",
            "transport_col_l1",
            "normalizer_name",
            "svd_fn_name",
            "transport_for_loss_name",
        ):
            self.assertEqual(
                expected["diagnostics"][key], actual["diagnostics"][key], key
            )
        for key in (
            "singular_values",
            "row_marginal",
            "col_marginal",
            "transport_loss",
            "matched",
        ):
            self.assertTrue(
                torch.equal(expected["diagnostics"][key], actual["diagnostics"][key]),
                key,
            )

    def test_nonzero_joint_logits_change_only_joint_stage(self):
        base, adapted = _make_pair()
        support, query, mask = _make_input(size=3, seed=4)
        expected = base(support, query, mask)
        actual = adapted(support, query, mask)
        self.assertFalse(torch.equal(expected["mb"], actual["mb"]))
        self.assertFalse(torch.equal(expected["loss_be"], actual["loss_be"]))
        self.assertTrue(torch.equal(expected["reference"], actual["reference"]))

        calls = {"eq3": 0, "eq4": 0, "joint": 0}
        original_joint = jp_pcm._joint_softmax_attention

        def eq3(*args, **kwargs):
            calls["eq3"] += 1
            return base_pcm.equation_3_attention(*args, **kwargs)

        def eq4(*args, **kwargs):
            calls["eq4"] += 1
            return base_pcm.equation_4_attention(*args, **kwargs)

        def joint(*args, **kwargs):
            calls["joint"] += 1
            return original_joint(*args, **kwargs)

        with (
            unittest.mock.patch.object(jp_pcm, "equation_3_attention", eq3),
            unittest.mock.patch.object(jp_pcm, "equation_4_attention", eq4),
            unittest.mock.patch.object(jp_pcm, "_joint_softmax_attention", joint),
            unittest.mock.patch.object(
                base_pcm,
                "equation_5_attention",
                side_effect=AssertionError("base sigmoid Eq.5 was called"),
            ),
        ):
            jp_pcm.JointSoftmaxPaperPCM.forward(adapted, support, query, mask)
        self.assertEqual(calls, {"eq3": 1, "eq4": 1, "joint": 1})

    def test_eq5_dim_is_last_context_axis(self):
        tokens = torch.randn(3, 4, dtype=torch.float64)
        context = torch.randn(5, 4, dtype=torch.float64)
        q_fixed = torch.randn(3, 4, dtype=torch.float64)
        k_fixed = torch.randn(5, 4, dtype=torch.float64)
        v_fixed = torch.randn(5, 4, dtype=torch.float64)
        attended, weights, scores = jp_pcm._joint_softmax_attention(
            tokens,
            context,
            q_proj=lambda _x: q_fixed,
            k_proj=lambda _x: k_fixed,
            v_proj=lambda _x: v_fixed,
            heads=2,
        )
        head_dim = 2
        q = q_fixed.reshape(3, 2, head_dim).transpose(0, 1)
        k = k_fixed.reshape(5, 2, head_dim).transpose(0, 1)
        v = v_fixed.reshape(5, 2, head_dim).transpose(0, 1)
        expected_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
        expected_weights = torch.softmax(expected_scores, dim=-1)
        expected_attended = (
            torch.matmul(expected_weights, v).transpose(0, 1).reshape(3, 4)
        )
        self.assertTrue(torch.equal(scores, expected_scores))
        self.assertTrue(torch.equal(weights, expected_weights))
        self.assertTrue(torch.equal(attended, expected_attended))
        self.assertTrue(
            torch.allclose(weights.sum(dim=-1), torch.ones(2, 3, dtype=torch.float64))
        )
        wrong_axis = torch.softmax(expected_scores, dim=-2)
        self.assertFalse(torch.allclose(weights, wrong_axis))

    def test_large_signed_logits_are_finite_and_differentiable(self):
        tokens = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        context = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
        q_proj = nn.Linear(4, 4, bias=False, dtype=torch.float64)
        k_proj = nn.Linear(4, 4, bias=False, dtype=torch.float64)
        v_proj = nn.Linear(4, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            q_proj.weight.copy_(torch.eye(4, dtype=torch.float64) * 1e3)
            k_proj.weight.copy_(torch.eye(4, dtype=torch.float64) * 1e3)
            v_proj.weight.copy_(torch.eye(4, dtype=torch.float64))
        attended, weights, scores = jp_pcm._joint_softmax_attention(
            tokens,
            context,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            heads=2,
        )
        for tensor in (attended, weights, scores):
            self.assertTrue(bool(torch.isfinite(tensor).all()))
            self.assertFalse(bool(torch.isnan(tensor).any()))
        self.assertTrue(
            torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)))
        )
        attended.square().sum().backward()
        for parameter in (q_proj.weight, k_proj.weight, v_proj.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))

    def test_output_contract_matches_superclass(self):
        base, adapted = _make_pair()
        support, query, mask = _make_input(size=3, seed=5)
        expected = base(support, query, mask)
        actual = adapted(support, query, mask)
        self.assertEqual(set(expected), set(actual))
        self.assertEqual(set(expected["diagnostics"]), set(actual["diagnostics"]))
        self.assertEqual(tuple(expected["mb"].shape), tuple(actual["mb"].shape))
        self.assertEqual(
            tuple(expected["reference"].shape), tuple(actual["reference"].shape)
        )
        self.assertEqual(
            tuple(expected["transport"].shape), tuple(actual["transport"].shape)
        )
        self.assertEqual(expected["loss_be"].numel(), 1)
        self.assertEqual(actual["loss_be"].numel(), 1)

    def test_validation_messages_match_superclass(self):
        base, adapted = _make_pair()
        support, query, mask = _make_input(size=3, seed=6)
        cases = [
            (support.nan_to_num().fill_(float("nan")), query, mask),
            (support, query, torch.zeros_like(mask)),
            (support, query, mask.float()),
            (support[:3], query[:3], mask),
            (support, query, mask[:-1]),
            (support, query, None),
        ]
        for index, (case_support, case_query, case_mask) in enumerate(cases):
            errors = []
            for module in (base, adapted):
                try:
                    module(case_support, case_query, case_mask)
                except Exception as error:  # noqa: BLE001 - comparing exact inherited errors
                    errors.append((type(error), str(error)))
                else:
                    self.fail(f"case {index} did not raise")
            self.assertEqual(errors[0], errors[1], index)

    def test_no_target_input(self):
        signature = inspect.signature(jp_pcm.JointSoftmaxPaperPCM.forward)
        self.assertEqual(
            list(signature.parameters), ["self", "support", "query", "mask"]
        )
        self.assertNotIn("target", signature.parameters)
        _base, adapted = _make_pair()
        support, query, mask = _make_input(size=3, seed=7)
        with self.assertRaises(TypeError):
            adapted(support, query, mask, torch.zeros(1, 3, 3))

    def test_telemetry_preserves_outputs_and_state(self):
        _, without = _make_pair()
        _, with_telemetry = _make_pair()
        with_telemetry.load_state_dict(without.state_dict(), strict=True)
        before_state = {
            name: value.detach().clone()
            for name, value in with_telemetry.state_dict().items()
        }
        collector = jp_pcm.JointSoftmaxTelemetry(4)
        collector.attach(with_telemetry)
        with_telemetry.telemetry = collector
        self.assertEqual(
            tuple(with_telemetry.state_dict()),
            tuple(before_state),
        )
        support, query, mask = _make_input(size=3, seed=8)
        expected = without(support, query, mask)
        actual = with_telemetry(support, query, mask)
        for key in ("loss_be", "mb", "reference", "transport"):
            self.assertTrue(torch.equal(expected[key], actual[key]), key)
        summary = collector.finalize()
        self.assertEqual(summary["record_count"], 1)

    def test_telemetry_records_bounded_scalars_and_gradients(self):
        _, adapted = _make_pair()
        collector = jp_pcm.JointSoftmaxTelemetry(1)
        collector.attach(adapted)
        adapted.telemetry = collector
        support, query, mask = _make_input(size=3, seed=9)
        output = adapted(support, query, mask)
        output["loss_be"].backward()
        summary = collector.finalize()
        self.assertEqual(summary["record_count"], 1)
        record = collector.records[0]
        self.assertEqual(set(record), set(jp_pcm.TELEMETRY_FIELDS))
        self.assertEqual(record["joint_attention"]["shape"], [2, 2, 2])
        self.assertAlmostEqual(record["joint_attention"]["row_sum_min"], 1.0, places=5)
        self.assertAlmostEqual(record["joint_attention"]["row_sum_max"], 1.0, places=5)
        self.assertTrue(math.isfinite(record["native_l1"]["mb"]))
        self.assertTrue(math.isfinite(record["native_l1"]["matched"]))
        self.assertIsNotNone(record["gradient_l2"]["joint_attention_weights"])
        self.assertTrue(math.isfinite(record["gradient_l2"]["joint_attention_weights"]))
        self.assertEqual(
            set(record["gradient_l2"]["pcm_parameters"]),
            {"joint_q.weight", "joint_k.weight", "joint_v.weight"},
        )
        self.assertTrue(
            all(
                math.isfinite(value)
                for value in record["gradient_l2"]["pcm_parameters"].values()
            )
        )

        _, capped = _make_pair()
        capped_collector = jp_pcm.JointSoftmaxTelemetry(1)
        capped_collector.attach(capped)
        capped.telemetry = capped_collector
        capped(support, query, mask)
        capped(support, query, mask)
        capped_summary = capped_collector.finalize()
        self.assertEqual(capped_summary["record_count"], 1)
        self.assertEqual(capped_summary["dropped_records"], 1)
        self.assertEqual(capped_summary["observation_attempts"], 2)
        self.assertEqual(capped_summary["failed_observations"], 0)
        self.assertEqual(capped_summary["checkpoint_alignment"], "none")
        self.assertIn("ordinal", capped_summary["record_identity"])
        self.assertIn("CPU synthetic tests", capped_summary["verification_scope"])
        self.assertEqual(capped_collector.records[0]["index"], 0)

    def test_telemetry_counts_failed_observations_without_inventing_records(self):
        _, adapted = _make_pair()
        collector = jp_pcm.JointSoftmaxTelemetry(3)
        collector.attach(adapted)
        adapted.telemetry = collector
        support, query, mask = _make_input(size=3, seed=15)
        adapted(support, query, mask)
        adapted(support, query, mask)
        with self.assertRaises(AttributeError):
            collector.observe(
                weights=None,
                scores=None,
                mb=None,
                matched=None,
                transport=None,
            )
        summary = collector.finalize()
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["record_count"], 2)
        self.assertEqual(summary["observation_attempts"], 3)
        self.assertEqual(summary["failed_observations"], 1)
        self.assertEqual(summary["dropped_records"], 0)
        self.assertEqual([record["index"] for record in collector.records], [0, 1])

    def test_terminal_telemetry_errors_are_recognized_by_type(self):
        self.assertTrue(
            jp_pcm.is_terminal_telemetry_error(OSError("synthetic disk failure"))
        )
        self.assertTrue(
            jp_pcm.is_terminal_telemetry_error(
                torch.OutOfMemoryError("synthetic device fault without the phrase")
            )
        )
        self.assertTrue(
            jp_pcm.is_terminal_telemetry_error(MemoryError("synthetic OOM"))
        )
        self.assertTrue(
            jp_pcm.is_terminal_telemetry_error(
                jp_pcm.ExecutionSafetyError("synthetic safety failure")
            )
        )
        self.assertFalse(
            jp_pcm.is_terminal_telemetry_error(
                RuntimeError("synthetic operational telemetry failure")
            )
        )
        self.assertFalse(
            jp_pcm.is_terminal_telemetry_error(ValueError("synthetic bad value"))
        )

    def test_broken_telemetry_does_not_change_outputs(self):
        class BrokenTelemetry:
            def __init__(self):
                self.failures = 0

            def observe(self, **_kwargs):
                raise RuntimeError("synthetic telemetry failure")

            def record_failure(self, _error):
                self.failures += 1

        _, without = _make_pair()
        _, broken = _make_pair()
        broken.load_state_dict(without.state_dict(), strict=True)
        collector = BrokenTelemetry()
        broken.telemetry = collector
        support, query, mask = _make_input(size=3, seed=10)
        expected = without(support, query, mask)
        actual = broken(support, query, mask)
        for key in ("loss_be", "mb", "reference", "transport"):
            self.assertTrue(torch.equal(expected[key], actual[key]), key)
        self.assertEqual(collector.failures, 1)

    def test_telemetry_preserves_gradients(self):
        _, without = _make_pair()
        _, with_telemetry = _make_pair()
        with_telemetry.load_state_dict(without.state_dict(), strict=True)
        collector = jp_pcm.JointSoftmaxTelemetry(4)
        collector.attach(with_telemetry)
        with_telemetry.telemetry = collector
        support, query, mask = _make_input(size=3, seed=11)
        expected = without(support, query, mask)
        actual = with_telemetry(support, query, mask)
        expected["loss_be"].backward()
        actual["loss_be"].backward()
        expected_grads = dict(without.named_parameters())
        actual_grads = dict(with_telemetry.named_parameters())
        self.assertEqual(set(expected_grads), set(actual_grads))
        for name, parameter in expected_grads.items():
            other = actual_grads[name]
            if parameter.grad is None:
                self.assertIsNone(other.grad, name)
            else:
                self.assertIsNotNone(other.grad, name)
                self.assertTrue(torch.equal(parameter.grad, other.grad), name)
        collector.finalize()

    def test_terminal_telemetry_errors_propagate(self):
        class OOMTelemetry:
            def __init__(self):
                self.failures = 0

            def observe(self, **_kwargs):
                raise MemoryError("synthetic telemetry OOM")

            def record_failure(self, _error):
                self.failures += 1

        _, adapted = _make_pair()
        collector = OOMTelemetry()
        adapted.telemetry = collector
        support, query, mask = _make_input(size=3, seed=12)
        with self.assertRaises(MemoryError):
            adapted(support, query, mask)
        self.assertEqual(collector.failures, 0)

    def test_attach_failure_cleans_partial_hooks(self):
        _, adapted = _make_pair()
        collector = jp_pcm.JointSoftmaxTelemetry(1)
        with (
            unittest.mock.patch.object(
                adapted.joint_k.weight,
                "register_hook",
                side_effect=RuntimeError("synthetic hook registration failure"),
            ),
            self.assertRaises(RuntimeError),
        ):
            collector.attach(adapted)
        self.assertEqual(collector._handles, [])
        self.assertIsNone(collector._module)

    def test_terminal_telemetry_hook_error_propagates(self):
        _, adapted = _make_pair()
        collector = jp_pcm.JointSoftmaxTelemetry(1)
        collector.attach(adapted)
        adapted.telemetry = collector

        def failing_weight_hook(_grad):
            raise MemoryError("synthetic hook OOM")

        collector._record_weight_grad = failing_weight_hook
        support, query, mask = _make_input(size=3, seed=13)
        output = adapted(support, query, mask)
        with self.assertRaises(MemoryError):
            output["loss_be"].backward()


# --------------------------------------------------------------------------- #
# Replacement and precision policy                                            #
# --------------------------------------------------------------------------- #


class ReplacementTests(unittest.TestCase):
    def test_replace_swaps_state_equivalent_instance(self):
        parent = base_pcm.PaperPCM(**_pcm_kwargs())
        model = DummyModel(parent)
        record = jp_pcm.replace_paper_pcm(model, initialization_seed=1234)
        adapted = record["pcm"]
        self.assertIs(model.pcm, adapted)
        self.assertIs(type(adapted), jp_pcm.JointSoftmaxPaperPCM)
        self.assertEqual(tuple(adapted.state_dict()), tuple(parent.state_dict()))
        for name, value in parent.state_dict().items():
            self.assertTrue(torch.equal(value, adapted.state_dict()[name]), name)
        self.assertEqual(
            record["parent_parameter_count"], len(list(adapted.parameters()))
        )
        self.assertEqual(record["added_parameters"], 0)
        self.assertEqual(record["added_buffers"], 0)
        self.assertFalse(record["global_monkeypatch"])
        with self.assertRaises(ValueError):
            jp_pcm.replace_paper_pcm(model, initialization_seed=1234)

    def test_replacement_refuses_non_paper_pcm(self):
        class NotPCM(nn.Module):
            pass

        model = DummyModel(NotPCM())
        with self.assertRaises(TypeError):
            jp_pcm.replace_paper_pcm(model, initialization_seed=1234)

    def test_precision_policy_installs_on_replaced_object(self):
        def live_cpu64_transport(cost, row, col, mu):
            return _outer_solver(cost, row, col, mu)

        live_cpu64_transport.__name__ = "live_cpu64_transport"
        parent = base_pcm.PaperPCM(**_pcm_kwargs(transport_solver=live_cpu64_transport))
        model = DummyModel(parent)
        adapted = jp_pcm.replace_paper_pcm(model, initialization_seed=1234)["pcm"]
        choices = dict(jp_plan.legacy_plan.CHOICES_ON)
        protocol_values = dict(jp_plan.legacy_plan.PROTOCOL)
        model.equation_recipe = {"choices": choices, "protocol": protocol_values}
        record = legacy_training.install_precision_policy(
            model, protocol_values, choices
        )
        self.assertIs(model.pcm, adapted)
        self.assertEqual(type(model.pcm.transport_solver).__name__, "PrecisionPolicy")
        self.assertEqual(record["factory_solver_replaced"], "live_cpu64_transport")
        self.assertEqual(
            model.equation_recipe, {"choices": choices, "protocol": protocol_values}
        )

    def test_model_builder_installs_policy_on_actual_replacement(self):
        def live_cpu64_transport(cost, row, col, mu):
            return _outer_solver(cost, row, col, mu)

        live_cpu64_transport.__name__ = "live_cpu64_transport"
        parent = base_pcm.PaperPCM(**_pcm_kwargs(transport_solver=live_cpu64_transport))
        model = DummyModel(parent)
        protocol_values = dict(jp_plan.legacy_plan.PROTOCOL)
        choices = dict(jp_plan.legacy_plan.CHOICES_ON)
        model.equation_recipe = {"choices": choices, "protocol": protocol_values}
        expected_teacher = legacy_training.author_state_sha256(model)
        expected_head = legacy_training.pcm_head_sha256(model)
        plan = _recipe_plan()
        plan["seed"] = jp_plan.SEED
        plan["choices_on"] = choices
        plan["protocol"] = {"protocol": protocol_values}
        plan["teacher"] = {
            "path": "/synthetic/teacher.pt",
            "sha256": "1" * 64,
            "state_key": "upstream_model",
        }
        plan["coco"] = {"path": "/synthetic/coco.pth", "sha256": "2" * 64}
        plan["initialization"] = {"probe_pcm_head_sha256": expected_head}
        plan["attention_adaptation"] = dict(jp_pcm.ATTENTION_MODE)
        plan["pcm_implementation"]["sha256"] = hashlib.sha256(
            (EXP / "joint_softmax_pcm.py").read_bytes()
        ).hexdigest()

        def fake_build(_choices, _protocol, **_kwargs):
            return model

        record = jp_runner._build_adapted_model(
            plan,
            build_model_fn=fake_build,
            verify_teacher_fn=lambda *_args: expected_teacher,
            verify_probe_fn=lambda *_args, **_kwargs: {"synthetic": True},
        )
        self.assertIs(record["model"], model)
        self.assertIs(model.pcm, record["adapted"])
        self.assertEqual(type(model.pcm.transport_solver).__name__, "PrecisionPolicy")
        self.assertEqual(record["pcm_head_sha256"], expected_head)
        self.assertFalse(any(module is record["parent"] for module in model.modules()))


# --------------------------------------------------------------------------- #
# Runner fail-stop and entry-path checks                                      #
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


def _minimal_plan() -> dict:
    return {
        "experiment": jp_plan.EXPERIMENT,
        "plan_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "protocol_sha256": "c" * 64,
        "arm": {
            "name": "on",
            "pcm_enabled": True,
            "crr_enabled": False,
            "dice_enabled": False,
        },
        "steps": jp_plan.STEPS,
        "seed": jp_plan.SEED,
        "checkpoint_steps": list(jp_plan.CHECKPOINT_STEPS),
        "attention_adaptation": dict(jp_plan.ATTENTION_MODE),
        "manifest": {
            "sha256": "d" * 64,
            "canonical_sha256": "e" * 64,
            "archive_hashes_sha256": "f" * 64,
            "order_sha256": "0" * 64,
        },
        "safety": {"max_bytes": jp_plan.MAX_BYTES},
    }


def _recipe_plan() -> dict:
    plan = _minimal_plan()
    plan.update(
        {
            "choices_on": dict(jp_plan.legacy_plan.CHOICES_ON),
            "protocol": {"protocol": dict(jp_plan.legacy_plan.PROTOCOL)},
            "calibration": {"coefficient": jp_plan.COEFFICIENT},
            "teacher": {"path": "/synthetic/teacher.pt", "sha256": "1" * 64},
            "coco": {"path": "/synthetic/coco.pth", "sha256": "2" * 64},
            "initialization": {"probe_pcm_head_sha256": "3" * 64},
            "pcm_implementation": {
                "module": jp_plan.PCM_MODULE_REL,
                "sha256": "4" * 64,
                "class": jp_plan.PCM_MODULE_CLASS,
                "superclass": jp_plan.PCM_SUPERCLASS,
            },
            "attention_adaptation": dict(jp_plan.ATTENTION_MODE),
            "legacy": {"frozen_plan_v3": {"sha256": "5" * 64}},
            "runtime": jp_plan.runtime_record(),
            "limitations": ["synthetic"],
        }
    )
    return plan


def _write_episode(directory: Path, *, random_features: bool = False) -> dict:
    if random_features:
        generator = np.random.default_rng(1234)
        support = generator.normal(size=(1, 3, 4, 4)).astype(np.float32)
        query = generator.normal(size=(1, 3, 4, 4)).astype(np.float32)
    else:
        support = np.zeros((1, 3, 4, 4), dtype=np.float32)
        support[0, 0, 0, 0] = 1.0
        query = support.copy()
    mask = np.zeros((1, 4, 4), dtype=np.uint8)
    mask[0, 0, 0] = 1
    target = np.ones((1, 4, 4), dtype=np.int64)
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


class _ZeroMatchedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self._pcm = nn.Linear(1, 1, bias=False)
        self.forward_calls = 0

    @property
    def pcm(self):
        return self._pcm

    def export_upstream_state(self):
        return {"scale": self.scale}

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        height, width = support.shape[-2:]
        logits = self.scale * torch.cat(
            [
                torch.zeros(1, 1, height, width, device=support.device),
                torch.ones(1, 1, height, width, device=support.device),
            ],
            dim=1,
        )
        transport_plan = self.scale * torch.ones(
            2, 2, dtype=support.dtype, device=support.device
        )
        pcm_output = {
            "loss_be": self.scale * 0.0,
            "mb": torch.zeros(2, 2, dtype=support.dtype, device=support.device),
            "reference": self.scale
            * torch.ones(2, 2, dtype=support.dtype, device=support.device),
            "transport": transport_plan,
            "diagnostics": {
                "transport_loss": transport_plan,
                "rank": 2,
                "support_foreground_pixels": 1,
                "normalizer_name": "squared-score-energy",
                "svd_fn_name": "live_cpu64_native_svd",
                "transport_for_loss_name": "transport_identity",
            },
        }
        return {"logits": logits, "loss_be": pcm_output["loss_be"], "pcm": pcm_output}


class PrecisionPolicy:
    def __init__(self, inner):
        self.inner = inner
        self.last_metrics = {"accepted": True, "synthetic": True}

    def __call__(self, cost, row, col, mu):
        return self.inner(cost, row, col, mu)


class _AttachFailingTelemetry:
    """Synthetic collector whose attach fails before any observation."""

    def __init__(self, error):
        self.error = error
        self.records = []
        self.finalized = False

    def attach(self, _module):
        raise self.error

    def finalize(self):
        self.finalized = True
        return {
            "schema": "pmcr-joint-softmax-telemetry-v1",
            "status": "completed",
            "record_cap": 1,
            "record_count": 0,
        }


class _AlarmGuard(_FakeGuard):
    """Fake guard whose alarm context tracks that it stayed armed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alarm_active = False

    @contextmanager
    def deadline_alarm(self):
        self.alarm_active = True
        try:
            yield self
        finally:
            self.alarm_active = False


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


def _fake_install_policy(model, _protocol_values, _choices):
    adapted = model.pcm
    adapted.transport_solver = PrecisionPolicy(adapted.transport_solver)
    return {
        "name": "PrecisionPolicy",
        "factory_solver_replaced": "live_cpu64_transport",
        "synthetic": True,
    }


class _TinyExecModel(nn.Module):
    def __init__(self, pcm):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = DummyBridge(pcm)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.forward_calls = 0

    @property
    def encoder_bridge(self):
        return self.few_shot_seg.encoder

    @property
    def pcm(self):
        return self.few_shot_seg.encoder.pcm

    def export_upstream_state(self):
        return {
            "logit_scale": self.logit_scale,
            "cls_unit.weight": self.few_shot_seg.cls_unit.weight,
        }

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        pcm_output = self.pcm(
            support[0] * self.logit_scale, query[0] * self.logit_scale, mask[0]
        )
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


def _orchestration_plan() -> dict:
    plan = _recipe_plan()
    plan.update(
        {
            "steps": 1,
            "checkpoint_steps": [0, 1],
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
            "manifest": {
                "path": "/synthetic/manifest.json",
                "sha256": "5" * 64,
                "canonical_sha256": "6" * 64,
                "archive_hashes_sha256": "7" * 64,
                "order_sha256": "8" * 64,
            },
            "pcm_implementation": {
                "module": jp_plan.PCM_MODULE_REL,
                "sha256": hashlib.sha256(
                    (EXP / "joint_softmax_pcm.py").read_bytes()
                ).hexdigest(),
                "class": jp_plan.PCM_MODULE_CLASS,
                "superclass": jp_plan.PCM_SUPERCLASS,
            },
            "attention_adaptation": dict(jp_plan.ATTENTION_MODE),
            "sources": jp_plan.source_hashes(),
        }
    )
    plan["protocol"]["optimizer"] = {
        "learning_rate": 0.001,
        "momentum": 0.9,
        "weight_decay": 0.0005,
    }
    plan["protocol"]["scheduler"] = {"step_size": 1000, "gamma": 0.95}
    plan["plan_sha256"] = jp_plan.plan_sha256(plan)
    return plan


class RunnerFailstopTests(unittest.TestCase):
    def test_prevalidation_wrong_budget_creates_no_output(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"
            with (
                unittest.mock.patch.object(jp_runner, "HERE", root),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=999,
                    seed=plan["seed"],
                    verify_plan=False,
                )
            self.assertFalse(output.exists())

    def test_prevalidation_wrong_manifest_creates_no_output(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"
            with (
                unittest.mock.patch.object(jp_runner, "HERE", root),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256="0" * 64,
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=plan["steps"],
                    seed=plan["seed"],
                    verify_plan=False,
                )
            self.assertFalse(output.exists())

    def test_deadline_exhaustion_creates_no_output_and_no_xpu(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"

            def forbidden_xpu():
                raise AssertionError("XPU must not be reached after deadline failure")

            with (
                unittest.mock.patch.object(jp_runner, "HERE", root),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=plan["steps"],
                    seed=plan["seed"],
                    guard_factory=lambda _deadline, *, max_bytes: _FakeGuard(
                        _deadline, max_bytes=max_bytes, remaining=0.0
                    ),
                    require_xpu_fn=forbidden_xpu,
                    verify_plan=False,
                )
            self.assertFalse(output.exists())

    def test_deadline_rechecked_after_archive_verification(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"
            guard = _FakeGuard(
                "2099-01-01T00:00:00+00:00",
                max_bytes=plan["safety"]["max_bytes"],
                remaining=0.0,
            )
            with (
                unittest.mock.patch.object(
                    jp_runner, "_prepare_execution", return_value=(guard, [], {})
                ),
                unittest.mock.patch.object(jp_runner, "HERE", root),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=plan["steps"],
                    seed=plan["seed"],
                    verify_plan=False,
                )
            self.assertFalse(output.exists())

    def test_cpu_test_seam_requires_unverified_plan(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            with self.assertRaises(jp_runner.PrevalidationError):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=plan["steps"],
                    seed=plan["seed"],
                    _test_cpu_synthetic=True,
                    verify_plan=True,
                )
            self.assertFalse(output.exists())

    def test_output_outside_experiment_is_rejected_before_preparation(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            with unittest.mock.patch.object(jp_runner, "_prepare_execution") as prepare:
                with self.assertRaises(jp_runner.PrevalidationError):
                    jp_runner.execute_arm(
                        plan,
                        output,
                        deadline_utc="2099-01-01T00:00:00+00:00",
                        manifest_sha256=plan["manifest"]["sha256"],
                        manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                        steps=plan["steps"],
                        seed=plan["seed"],
                        verify_plan=False,
                    )
                prepare.assert_not_called()
            self.assertFalse(output.exists())

    def test_output_symlink_escape_is_rejected(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            experiment = root / "experiment"
            experiment.mkdir()
            outside = root / "outside"
            outside.mkdir()
            link = experiment / "link"
            link.symlink_to(outside, target_is_directory=True)
            with (
                unittest.mock.patch.object(jp_runner, "HERE", experiment),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    link / "out",
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=plan["steps"],
                    seed=plan["seed"],
                    verify_plan=False,
                )
            self.assertFalse((outside / "out").exists())

    def test_zero_domain_failure_is_terminal_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binding = _write_episode(directory)
            model = _ZeroMatchedModel()
            output = directory / "out"
            checkpoint_steps = (0, 1)
            with (
                _no_xpu(),
                self.assertRaises(legacy_training.TrainingAborted) as caught,
            ):
                legacy_training.run_training_loop(
                    model=model,
                    loss_fn=lambda outputs, target: legacy_training.combined_loss(
                        outputs["logits"],
                        target,
                        outputs.get("pcm"),
                        arm="on",
                        coefficient=jp_plan.COEFFICIENT,
                    ),
                    bindings=[binding],
                    output=output,
                    arm="on",
                    pcm_enabled=True,
                    steps=1,
                    seed=jp_plan.SEED,
                    checkpoint_steps=checkpoint_steps,
                    guard=_FakeGuard(
                        "2099-01-01T00:00:00+00:00", max_bytes=jp_plan.MAX_BYTES
                    ),
                    recipe={"test": "synthetic"},
                    protocol_sha256="p",
                    source_sha256="s",
                    manifest={},
                    teacher={},
                    coco={},
                    config={},
                    device="cpu",
                    require_xpu_rng=False,
                )
            record = caught.exception.record
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "implementation")
            self.assertEqual(record["optimizer_steps"], 0)
            self.assertTrue(record["partial"])
            self.assertFalse(record["retry_performed"])
            self.assertFalse(record["resume_supported"])
            self.assertEqual(model.forward_calls, 1)
            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "summary.json").exists())
            self.assertFalse((output / "checkpoints" / "step-0001.pt").exists())

    def test_missing_metadata_cannot_be_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with self.assertRaises(RuntimeError):
                jp_runner._verify_core_metadata(
                    output,
                    {"steps": 1, "checkpoint_steps": [0, 1]},
                    summary={"status": "completed"},
                    bindings=[],
                )

    def test_complete_metadata_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            output.mkdir()
            (output / "checkpoints").mkdir()
            bindings = [
                {
                    "index": 0,
                    "path": "episodes/0000.npz",
                    "resolved_path": "/synthetic/episodes/0000.npz",
                    "sha256": "1" * 64,
                    "bytes": 12,
                    "stage": "gt",
                    "class_id": 1,
                    "support_patient": "1",
                    "query_patient": "2",
                    "support_augment_seed": None,
                    "query_augment_seed": None,
                    "rejected_draws": None,
                }
            ]
            plan = _recipe_plan()
            plan.update(
                {
                    "steps": 1,
                    "checkpoint_steps": [0, 1],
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
                    "initialization": {"probe_pcm_head_sha256": "7" * 64},
                }
            )
            build_record = {
                "swap": {
                    "pcm": nn.Linear(1, 1, bias=False),
                    "parent_class": "PaperPCM",
                    "adapted_class": "JointSoftmaxPaperPCM",
                    "state_dict_keys_identical": True,
                    "state_dict_values_identical": True,
                    "named_parameters_identical": True,
                    "named_buffers_identical": True,
                    "added_parameters": 0,
                    "added_buffers": 0,
                    "global_monkeypatch": False,
                },
                "teacher_state_sha256": "5" * 64,
                "precision": {"name": "PrecisionPolicy"},
                "pcm_head_sha256": "7" * 64,
                "parent_pcm_head_sha256": "7" * 64,
            }
            recipe = jp_runner._recipe_document(
                plan,
                build_record=build_record,
                telemetry_status={"status": "enabled", "record_cap": 1},
                protocol_values={},
            )
            recipe.update(
                {
                    "schema": "pmcr-paired-gt-recipe-v1",
                    "arm": "on",
                    "pcm_enabled": True,
                    "crr_enabled": False,
                    "dice_enabled": False,
                    "augmentation": False,
                    "steps": 1,
                    "seed": plan["seed"],
                    "device": "xpu",
                    "environment": {},
                    "optimizer": {},
                    "scheduler": {},
                    "initial_state": {},
                    "source_sha256": plan["source_sha256"],
                    "protocol_sha256": plan["protocol_sha256"],
                    "manifest": jp_runner.plan_mod.execution_manifest_block(
                        plan["manifest"]
                    ),
                    "teacher": {
                        **plan["teacher"],
                        "state_sha256": build_record["teacher_state_sha256"],
                    },
                    "coco": plan["coco"],
                    "episode_bindings": [dict(item) for item in bindings],
                    "episode_bindings_sha256": jp_runner._canonical_sha256(
                        [dict(item) for item in bindings]
                    ),
                    "heldout_data": False,
                    "evaluation_started": False,
                    "retry": "none",
                    "resume": "none",
                }
            )
            recipe_sha = jp_runner._canonical_sha256(recipe)
            (output / "recipe.json").write_text(
                json.dumps(recipe, sort_keys=True, allow_nan=False), encoding="utf-8"
            )
            summary = {
                "status": "completed",
                "steps_completed": 1,
                "optimizer_steps": 1,
                "bank_updates": 0,
                "checkpoints_saved": 2,
                "device": "xpu",
                "seed": plan["seed"],
                "source_sha256": plan["source_sha256"],
                "protocol_sha256": plan["protocol_sha256"],
                "heldout_data": False,
                "evaluation_started": False,
                "checkpoints": ["step-0000.pt", "step-0001.pt"],
            }
            (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (output / "input-integrity.json").write_text(
                json.dumps(
                    {
                        "plan_sha256": plan["plan_sha256"],
                        "source_sha256": plan["source_sha256"],
                        "protocol_sha256": plan["protocol_sha256"],
                        "attention_mode": plan["attention_adaptation"],
                        "archives_verified": 1,
                        "archive_hashes_sha256": plan["manifest"][
                            "archive_hashes_sha256"
                        ],
                        "order_sha256": plan["manifest"]["order_sha256"],
                    }
                ),
                encoding="utf-8",
            )
            (output / "source-integrity.json").write_text(
                json.dumps(
                    {
                        "sources_unchanged": True,
                        "upstream_unchanged": True,
                        "legacy_v3_unchanged": True,
                        "pcm_source_unchanged": True,
                        "protected_inputs_unchanged": True,
                    }
                ),
                encoding="utf-8",
            )
            (output / "execution-safety.json").write_text(
                json.dumps(
                    {
                        "schema": jp_runner.SAFETY_SCHEMA,
                        "arm": "on",
                        "max_bytes": plan["safety"]["max_bytes"],
                        "peak_scope": jp_runner.SAFETY_PEAK_SCOPE,
                        "metrics": {
                            "memory_allocated": 1,
                            "memory_reserved": 2,
                            "max_memory_allocated": 3,
                            "max_memory_reserved": 4,
                        },
                    }
                ),
                encoding="utf-8",
            )
            for step in (0, 1):
                checkpoint = output / "checkpoints" / f"step-{step:04d}.pt"
                checkpoint.write_bytes(f"checkpoint-{step}".encode("ascii"))
                actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                sidecar = {
                    "arm": "on",
                    "step": step,
                    "checkpoint_sha256": actual,
                    "readback_sha256": actual,
                    "saved_payload_verified": True,
                    "recipe_sha256": recipe_sha,
                    "source_sha256": plan["source_sha256"],
                    "protocol_sha256": plan["protocol_sha256"],
                    "teacher_sha256": plan["teacher"]["sha256"],
                    "manifest_sha256": plan["manifest"]["sha256"],
                    "manifest_canonical_sha256": plan["manifest"]["canonical_sha256"],
                    "seed": plan["seed"],
                }
                (output / "checkpoints" / f"step-{step:04d}.json").write_text(
                    json.dumps(sidecar), encoding="utf-8"
                )
            (output / "steps.jsonl").write_text(
                json.dumps({"step": 1, "optimizer_steps": 1, "episode_index": 0})
                + "\n",
                encoding="utf-8",
            )
            verification = jp_runner._verify_core_metadata(
                output, plan, summary={"status": "completed"}, bindings=bindings
            )
            self.assertEqual(len(verification["checkpoints"]), 2)
            self.assertEqual(
                verification["execution_safety"]["max_memory_allocated"], 3
            )
            self.assertEqual(verification["execution_safety"]["max_memory_reserved"], 4)
            self.assertEqual(
                verification["execution_safety"]["max_bytes"],
                jp_plan.MAX_BYTES,
            )

    def test_execution_safety_gate_rejects_missing_or_excess_peaks(self):
        plan = {"safety": {"max_bytes": jp_plan.MAX_BYTES}}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = output / "execution-safety.json"
            valid = {
                "schema": jp_runner.SAFETY_SCHEMA,
                "arm": "on",
                "max_bytes": jp_plan.MAX_BYTES,
                "peak_scope": jp_runner.SAFETY_PEAK_SCOPE,
                "metrics": {
                    "memory_allocated": 1,
                    "memory_reserved": 2,
                    "max_memory_allocated": 3,
                    "max_memory_reserved": 4,
                },
            }
            path.write_text(json.dumps(valid), encoding="utf-8")
            verified = jp_runner._verify_execution_safety(output, plan)
            self.assertEqual(verified["max_memory_allocated"], 3)
            self.assertEqual(verified["max_memory_reserved"], 4)
            self.assertEqual(verified["peak_scope"], jp_runner.SAFETY_PEAK_SCOPE)
            self.assertIn("not a hard shared-device cap", verified["scope"])

            cases = {
                "missing peak": lambda value: value["metrics"].pop(
                    "max_memory_reserved"
                ),
                "excess peak": lambda value: value["metrics"].update(
                    {"max_memory_allocated": jp_plan.MAX_BYTES + 1}
                ),
                "wrong max_bytes": lambda value: value.update(
                    {"max_bytes": jp_plan.MAX_BYTES - 1}
                ),
                "missing metrics": lambda value: value.pop("metrics"),
                "wrong peak scope": lambda value: value.update(
                    {"peak_scope": "hard shared-device cap"}
                ),
            }
            for name, mutate in cases.items():
                with self.subTest(name):
                    tampered = json.loads(json.dumps(valid))
                    mutate(tampered)
                    path.write_text(json.dumps(tampered), encoding="utf-8")
                    with self.assertRaises((RuntimeError, TypeError)):
                        jp_runner._verify_execution_safety(output, plan)
            path.unlink()
            with self.assertRaises(RuntimeError):
                jp_runner._verify_execution_safety(output, plan)

    def test_source_integrity_binds_protected_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher = root / "teacher.pt"
            summary = root / "teacher-summary.json"
            recipe = root / "teacher-recipe.json"
            coco = root / "coco.pth"
            manifest = root / "manifest.json"
            for path, payload in (
                (teacher, b"teacher"),
                (summary, b"summary"),
                (recipe, b"recipe"),
                (coco, b"coco"),
                (manifest, b"manifest"),
            ):
                path.write_bytes(payload)
            live_sources = jp_plan.source_hashes()
            plan = {
                "sources": live_sources,
                "source_sha256": jp_plan.source_manifest_sha256(live_sources),
                "upstream": {"commit": "synthetic", "clean": True},
                "pcm_implementation": {
                    "sha256": hashlib.sha256(
                        (EXP / "joint_softmax_pcm.py").read_bytes()
                    ).hexdigest()
                },
                "teacher": {
                    "path": str(teacher),
                    "sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(),
                    "summary_path": str(summary),
                    "summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
                    "recipe_path": str(recipe),
                    "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
                },
                "coco": {
                    "path": str(coco),
                    "sha256": hashlib.sha256(coco.read_bytes()).hexdigest(),
                },
                "manifest": {
                    "path": str(manifest),
                    "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                },
            }
            with (
                unittest.mock.patch.object(
                    jp_runner.plan_mod, "source_hashes", return_value=live_sources
                ),
                unittest.mock.patch.object(
                    jp_runner.plan_mod, "audit_upstream", return_value=plan["upstream"]
                ),
            ):
                record = jp_runner._source_integrity(plan)
                self.assertTrue(record["sources_unchanged"])
                self.assertTrue(record["protected_inputs_unchanged"])
                self.assertTrue(record["legacy_v3_unchanged"])
                self.assertTrue(record["pcm_source_unchanged"])
                coco.write_bytes(b"tampered")
                tampered = jp_runner._source_integrity(plan)
                self.assertFalse(tampered["coco_unchanged"])
                self.assertFalse(tampered["protected_inputs_unchanged"])

    def test_existing_output_is_prevalidation_failure(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "existing"
            output.mkdir()
            with (
                unittest.mock.patch.object(jp_runner, "HERE", root),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=plan["steps"],
                    seed=plan["seed"],
                    verify_plan=False,
                )
            self.assertTrue(output.is_dir())
            self.assertFalse((output / "input-integrity.json").exists())

    def test_recipe_swap_record_is_json_safe_and_bound(self):
        plan = _recipe_plan()
        build_record = {
            "swap": {
                "pcm": nn.Linear(1, 1, bias=False),
                "parent_class": "PaperPCM",
                "adapted_class": "JointSoftmaxPaperPCM",
            },
            "teacher_state_sha256": "6" * 64,
            "precision": {"name": "PrecisionPolicy"},
            "pcm_head_sha256": "7" * 64,
            "parent_pcm_head_sha256": "7" * 64,
        }
        recipe = jp_runner._recipe_document(
            plan,
            build_record=build_record,
            telemetry_status={"status": "enabled", "record_cap": 1000},
            protocol_values={},
        )
        json.dumps(recipe, allow_nan=False, sort_keys=True)
        self.assertNotIn("pcm", recipe["pcm_adaptation"]["swap"])
        self.assertEqual(
            recipe["pcm_adaptation"]["attention_mode"],
            plan["attention_adaptation"],
        )
        self.assertEqual(
            recipe["pcm_adaptation"]["source_sha256"],
            plan["pcm_implementation"]["sha256"],
        )

    def test_move_model_helper_uses_xpu_without_cpu_fallback(self):
        class Movable(nn.Module):
            def __init__(self):
                super().__init__()
                self.device = None

            def to(self, device):
                self.device = device
                return self

        model = Movable()
        moved = jp_runner._move_model_to_xpu(model)
        self.assertIs(moved, model)
        self.assertEqual(model.device, "xpu")

    def test_timeout_sentinel_is_durable_and_no_restart(self):
        plan = {"experiment": jp_plan.EXPERIMENT, "plan_sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            error = jp_runner.DeadlineExceededError("synthetic deadline")
            record = jp_runner._timeout_sentinel(
                output,
                plan,
                deadline_utc="2099-01-01T00:00:00+00:00",
                error=error,
            )
            self.assertEqual(record["status"], "timeout")
            self.assertFalse(record["retry_performed"])
            self.assertFalse(record["resume_supported"])
            self.assertFalse(record["auto_restart"])
            self.assertTrue((output / "timeout-sentinel.json").is_file())
            stored = json.loads(
                (output / "timeout-sentinel.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stored["status"], "timeout")
            self.assertFalse(stored["retry_performed"])

    def _run_orchestration(
        self,
        root: Path,
        *,
        zero_domain: bool = False,
        guard=None,
        metadata_failure: bool = False,
        telemetry_factory=None,
        failed_state_error: BaseException | None = None,
        failed_state_sha: str | None = None,
    ):
        binding = _write_episode(root, random_features=True)
        parent = _exec_parent_pcm()
        if zero_domain:
            with torch.no_grad():
                parent.joint_v.weight.zero_()
        model = _TinyExecModel(parent)
        expected_teacher = legacy_training.author_state_sha256(model)
        expected_head = legacy_training.pcm_head_sha256(model)
        plan = _orchestration_plan()
        plan["initialization"]["probe_pcm_head_sha256"] = expected_head
        guard = guard or _FakeGuard(
            "2099-01-01T00:00:00+00:00", max_bytes=plan["safety"]["max_bytes"]
        )
        calls = {"verify": 0, "telemetry": 0}
        original_verify = jp_runner._verify_core_metadata
        original_telemetry = jp_runner._write_telemetry

        def counting_verify(*args, **kwargs):
            calls["verify"] += 1
            return original_verify(*args, **kwargs)

        def counting_telemetry(*args, **kwargs):
            calls["telemetry"] += 1
            calls["guard_alarm_active"] = bool(getattr(guard, "alarm_active", False))
            return original_telemetry(*args, **kwargs)

        source_integrity = {
            "sources_unchanged": True,
            "upstream_unchanged": True,
            "legacy_v3_unchanged": True,
            "pcm_source_unchanged": True,
            "protected_inputs_unchanged": True,
        }
        output = root / "run"
        patches = [
            unittest.mock.patch.object(
                jp_runner, "_prepare_execution", return_value=(guard, [binding], {})
            ),
            unittest.mock.patch.object(
                jp_runner, "_source_integrity", return_value=source_integrity
            ),
            unittest.mock.patch.object(
                jp_runner, "_write_telemetry", side_effect=counting_telemetry
            ),
        ]
        if metadata_failure:
            patches.append(
                unittest.mock.patch.object(
                    jp_runner,
                    "_verify_core_metadata",
                    side_effect=RuntimeError("synthetic post-loop metadata failure"),
                )
            )
        else:
            patches.append(
                unittest.mock.patch.object(
                    jp_runner, "_verify_core_metadata", side_effect=counting_verify
                )
            )
        if failed_state_error is not None:
            patches.append(
                unittest.mock.patch.object(
                    legacy_training,
                    "_save_failed_state",
                    side_effect=failed_state_error,
                )
            )
        elif failed_state_sha is not None:
            patches.append(
                unittest.mock.patch.object(
                    legacy_training, "_save_failed_state", return_value=failed_state_sha
                )
            )
        with ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            stack.enter_context(_no_xpu())
            record = jp_runner.execute_arm(
                plan,
                output,
                deadline_utc="2099-01-01T00:00:00+00:00",
                manifest_sha256=plan["manifest"]["sha256"],
                manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                steps=1,
                seed=plan["seed"],
                build_model_fn=lambda *_args, **_kwargs: model,
                install_policy_fn=_fake_install_policy,
                verify_teacher_fn=lambda *_args: expected_teacher,
                verify_probe_fn=lambda *_args, **_kwargs: {"synthetic": True},
                telemetry_factory=telemetry_factory,
                _test_cpu_synthetic=True,
                verify_plan=False,
            )
        return record, output, model, plan, calls

    def test_execute_arm_synthetic_success_and_no_rerun(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, model, plan, calls = self._run_orchestration(root)
            self.assertEqual(record["status"], "completed")
            self.assertTrue(record["metadata_verified"])
            self.assertEqual(model.forward_calls, 1)
            self.assertEqual(calls["verify"], 1)
            self.assertEqual(calls["telemetry"], 1)
            self.assertEqual(model.forward_calls, 1)
            self.assertTrue((output / "run-record.json").is_file())
            self.assertFalse((output / "failure.json").exists())
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(
                recipe["pcm_adaptation"]["attention_mode"],
                plan["attention_adaptation"],
            )
            for step in plan["checkpoint_steps"]:
                self.assertTrue(
                    (output / "checkpoints" / f"step-{step:04d}.pt").is_file()
                )
                self.assertTrue(
                    (output / "checkpoints" / f"step-{step:04d}.json").is_file()
                )
            telemetry = json.loads(
                (output / "telemetry-summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(telemetry["record_count"], 1)
            self.assertEqual(telemetry["checkpoint_alignment"], "none")
            self.assertEqual(record["execution_safety"]["max_memory_allocated"], 3)
            self.assertEqual(record["execution_safety"]["max_memory_reserved"], 4)
            self.assertEqual(
                record["execution_safety"]["max_bytes"],
                plan["safety"]["max_bytes"],
            )
            self.assertNotIn("episode_records", recipe["manifest"])
            self.assertEqual(len(recipe["episode_bindings"]), 1)
            self.assertEqual(record["telemetry"]["status"], "completed")

            with self.assertRaises(jp_runner.PrevalidationError):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=1,
                    seed=plan["seed"],
                    build_model_fn=lambda *_args, **_kwargs: model,
                    install_policy_fn=_fake_install_policy,
                    verify_teacher_fn=lambda *_args: (
                        legacy_training.author_state_sha256(model)
                    ),
                    verify_probe_fn=lambda *_args, **_kwargs: {"synthetic": True},
                    _test_cpu_synthetic=True,
                    verify_plan=False,
                )
            self.assertEqual(model.forward_calls, 1)

    def test_execute_arm_zero_domain_failure_is_terminal(self):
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
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "preserved-by-inherited-loop")
            self.assertIs(preservation["failed_state_preserved"], True)
            self.assertFalse((output / "summary.json").exists())
            self.assertFalse((output / "timeout-sentinel.json").exists())

    def test_execute_arm_timeout_sentinel(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            plan = _orchestration_plan()
            guard = _FakeGuard(
                "2099-01-01T00:00:00+00:00",
                max_bytes=plan["safety"]["max_bytes"],
                fail_at="after_loss",
                error=jp_runner.DeadlineExceededError("synthetic deadline"),
            )
            record, output, _model, plan, calls = self._run_orchestration(
                root, guard=guard
            )
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "guard")
            self.assertEqual(record["counts"]["optimizer_steps"], 0)
            self.assertTrue((output / "failure.json").is_file())
            self.assertTrue((output / "timeout-sentinel.json").is_file())
            self.assertFalse((output / "summary.json").exists())
            self.assertEqual(calls["telemetry"], 1)
            sentinel = json.loads(
                (output / "timeout-sentinel.json").read_text(encoding="utf-8")
            )
            self.assertEqual(sentinel["status"], "timeout")
            self.assertFalse(sentinel["retry_performed"])
            self.assertFalse(sentinel["auto_restart"])

    def test_execute_arm_post_loop_metadata_failure_is_authoritative(self):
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
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "preserved")
            self.assertIs(preservation["failed_state_preserved"], True)
            self.assertEqual(preservation["failed_state_sidecar"], "written")
            self.assertEqual(record["authoritative_record"], "run-record.json")
            self.assertTrue(record["inherited_summary_may_be_completed"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(model.forward_calls, 1)

    def test_runner_sidecar_write_failure_reports_hash_and_missing_sidecar(self):
        original_write = legacy_training.write_json_once

        def write_without_failed_state_sidecar(path, payload):
            if Path(path).name == "failed-state.json":
                raise OSError("synthetic failed-state sidecar write failure")
            return original_write(path, payload)

        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            with unittest.mock.patch.object(
                legacy_training,
                "write_json_once",
                side_effect=write_without_failed_state_sidecar,
            ):
                record, output, _model, _plan, _calls = self._run_orchestration(
                    root, metadata_failure=True
                )
            preservation = record["failed_state_preservation"]
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["error"]["type"], "RuntimeError")
            self.assertIn(
                "synthetic post-loop metadata failure",
                record["error"]["message"],
            )
            self.assertEqual(preservation["status"], "failed")
            self.assertIs(preservation["failed_state_preserved"], False)
            artifact_sha = hashlib.sha256(
                (output / "failed-state.pt").read_bytes()
            ).hexdigest()
            self.assertEqual(preservation["failed_state_sha256"], artifact_sha)
            self.assertEqual(preservation["failed_state_sidecar"], "missing")
            self.assertIn(
                "synthetic failed-state sidecar write failure",
                preservation["failed_state_sidecar_error"],
            )
            self.assertIn("sidecar", preservation["error"])
            self.assertTrue((output / "failed-state.pt").is_file())
            self.assertFalse((output / "failed-state.json").exists())
            runner_failure = json.loads(
                (output / "runner-failure.json").read_text(encoding="utf-8")
            )
            self.assertEqual(runner_failure["error"]["type"], "RuntimeError")
            run_record = json.loads(
                (output / "run-record.json").read_text(encoding="utf-8")
            )
            persisted = run_record["failed_state_preservation"]
            self.assertEqual(persisted["failed_state_sha256"], artifact_sha)
            self.assertEqual(persisted["failed_state_sidecar"], "missing")
            self.assertIn(
                "synthetic failed-state sidecar write failure",
                persisted["failed_state_sidecar_error"],
            )
            self.assertEqual(run_record["error"]["type"], "RuntimeError")
            self.assertIn(
                "synthetic post-loop metadata failure",
                run_record["error"]["message"],
            )
            self.assertFalse(run_record["retry_performed"])

    def test_runner_sidecar_write_failure_with_partial_file_reports_error(self):
        original_write = legacy_training.write_json_once

        def write_partial_failed_state_sidecar(path, payload):
            target = Path(path)
            if target.name == "failed-state.json":
                target.write_text('{"status": "preserved"', encoding="utf-8")
                raise OSError("synthetic partial sidecar write failure")
            return original_write(path, payload)

        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            with unittest.mock.patch.object(
                legacy_training,
                "write_json_once",
                side_effect=write_partial_failed_state_sidecar,
            ):
                record, output, _model, _plan, _calls = self._run_orchestration(
                    root, metadata_failure=True
                )
            preservation = record["failed_state_preservation"]
            self.assertEqual(record["status"], "failed")
            self.assertEqual(preservation["status"], "failed")
            self.assertIs(preservation["failed_state_preserved"], False)
            artifact_sha = hashlib.sha256(
                (output / "failed-state.pt").read_bytes()
            ).hexdigest()
            self.assertEqual(preservation["failed_state_sha256"], artifact_sha)
            self.assertEqual(preservation["failed_state_sidecar"], "error")
            self.assertIn(
                "synthetic partial sidecar write failure",
                preservation["failed_state_sidecar_error"],
            )
            self.assertTrue((output / "failed-state.pt").is_file())
            self.assertTrue((output / "failed-state.json").is_file())
            persisted = json.loads(
                (output / "run-record.json").read_text(encoding="utf-8")
            )["failed_state_preservation"]
            self.assertEqual(persisted["failed_state_sha256"], artifact_sha)
            self.assertEqual(persisted["failed_state_sidecar"], "error")

    def test_checkpoint_and_sidecar_write_failures_keep_both_errors(self):
        original_write = legacy_training.write_json_once

        def write_without_failed_state_sidecar(path, payload):
            if Path(path).name == "failed-state.json":
                raise OSError("synthetic sidecar write failure")
            return original_write(path, payload)

        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            with unittest.mock.patch.object(
                legacy_training,
                "write_json_once",
                side_effect=write_without_failed_state_sidecar,
            ):
                record, output, _model, _plan, _calls = self._run_orchestration(
                    root,
                    metadata_failure=True,
                    failed_state_error=OSError("synthetic checkpoint write failure"),
                )
            preservation = record["failed_state_preservation"]
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["error"]["type"], "RuntimeError")
            self.assertEqual(preservation["status"], "failed")
            self.assertIs(preservation["failed_state_preserved"], False)
            self.assertNotIn("failed_state_sha256", preservation)
            self.assertIn("synthetic checkpoint write failure", preservation["error"])
            self.assertIn("synthetic sidecar write failure", preservation["error"])
            self.assertEqual(preservation["failed_state_sidecar"], "missing")
            self.assertFalse((output / "failed-state.pt").exists())
            self.assertFalse((output / "failed-state.json").exists())
            run_record = json.loads(
                (output / "run-record.json").read_text(encoding="utf-8")
            )
            persisted = run_record["failed_state_preservation"]
            self.assertIn("synthetic checkpoint write failure", persisted["error"])
            self.assertIn("synthetic sidecar write failure", persisted["error"])
            self.assertEqual(run_record["error"]["type"], "RuntimeError")
            self.assertIn(
                "synthetic post-loop metadata failure",
                run_record["error"]["message"],
            )
            self.assertFalse(run_record["retry_performed"])

    def test_attach_failure_gap_is_preserved_in_telemetry_and_run_record(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, model, _plan, _calls = self._run_orchestration(
                root,
                telemetry_factory=lambda _steps: _AttachFailingTelemetry(
                    RuntimeError("synthetic attach unavailable")
                ),
            )
            self.assertEqual(record["status"], "completed")
            self.assertEqual(model.forward_calls, 1)
            self.assertEqual(record["telemetry"]["status"], "unavailable")
            self.assertIn("synthetic attach unavailable", record["telemetry"]["error"])
            self.assertEqual(record["telemetry"]["record_count"], 0)
            stored = json.loads(
                (output / "telemetry-summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stored["status"], "unavailable")
            self.assertEqual(stored["error"], record["telemetry"]["error"])
            self.assertNotEqual(stored["status"], "completed")
            self.assertFalse(stored["collector_used_for_summary"])
            recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(recipe["telemetry"]["status"], "unavailable")
            self.assertEqual(recipe["telemetry"]["error"], record["telemetry"]["error"])

    def test_terminal_telemetry_oserror_is_not_downgraded_to_gap(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, _model, _plan, _calls = self._run_orchestration(
                root,
                telemetry_factory=lambda _steps: _AttachFailingTelemetry(
                    OSError("synthetic telemetry disk failure")
                ),
            )
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "os")
            self.assertFalse(record["retry_performed"])
            self.assertFalse(record["resume_supported"])
            self.assertFalse((output / "summary.json").exists())
            telemetry = json.loads(
                (output / "telemetry-summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(telemetry["status"], "unavailable")
            self.assertIn("synthetic telemetry disk failure", telemetry["error"])

    def test_telemetry_write_oserror_is_not_downgraded_to_gap(self):
        class Collector:
            def __init__(self):
                self.records = []

            def finalize(self):
                return {
                    "schema": "pmcr-joint-softmax-telemetry-v1",
                    "status": "completed",
                    "record_cap": 1,
                    "record_count": 0,
                }

        with (
            tempfile.TemporaryDirectory() as tmp,
            unittest.mock.patch.object(
                Path,
                "open",
                side_effect=OSError("synthetic telemetry disk full"),
            ),
            self.assertRaises(OSError),
        ):
            jp_runner._write_telemetry(Path(tmp), Collector(), steps=1)

    def test_terminal_telemetry_out_of_memory_type_is_not_downgraded(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            error = torch.OutOfMemoryError("synthetic device fault")
            record, output, _model, _plan, _calls = self._run_orchestration(
                root,
                telemetry_factory=lambda _steps: _AttachFailingTelemetry(error),
            )
            self.assertEqual(record["status"], "failed")
            self.assertFalse(record["retry_performed"])
            self.assertFalse((output / "summary.json").exists())
            telemetry = json.loads(
                (output / "telemetry-summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(telemetry["status"], "unavailable")
            self.assertIn("synthetic device fault", telemetry["error"])

    def test_failed_state_write_failure_is_not_reported_as_preserved(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, _model, _plan, _calls = self._run_orchestration(
                root,
                zero_domain=True,
                failed_state_error=OSError("synthetic failed-state write failure"),
            )
            self.assertEqual(record["status"], "failed")
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "failed")
            self.assertIs(preservation["failed_state_preserved"], False)
            self.assertIn("synthetic failed-state write failure", preservation["error"])
            self.assertFalse((output / "failed-state.pt").exists())
            failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["error"]["type"], "ValueError")
            self.assertIn("matched", failure["error"]["message"])
            # The failed-state verification error is auxiliary; it does not
            # replace the primary inherited-loop failure in failure.json or the
            # run-record error field.
            self.assertEqual(record["error"]["type"], "TrainingAborted")
            self.assertIn(
                "synthetic failed-state write failure",
                record["failed_state_preservation"]["error"],
            )

    def test_unverified_failed_state_hash_is_not_reported_as_preserved(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            record, output, _model, _plan, _calls = self._run_orchestration(
                root,
                zero_domain=True,
                failed_state_sha="0" * 64,
            )
            preservation = record["failed_state_preservation"]
            self.assertEqual(preservation["status"], "failed")
            self.assertIs(preservation["failed_state_preserved"], False)
            self.assertIn("failed-state.pt is missing", preservation["error"])
            self.assertFalse((output / "failed-state.pt").exists())
            record_on_disk = json.loads(
                (output / "failed-state.json").read_text(encoding="utf-8")
            )
            self.assertIs(record_on_disk["failed_state_preserved"], True)
            self.assertEqual(record_on_disk["failed_state_sha256"], "0" * 64)

    def test_preserved_failed_state_points_state_to_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            artifact = b"synthetic failed-state artifact"
            sha = hashlib.sha256(artifact).hexdigest()
            failure_record = {
                "status": "failed",
                "classification": "implementation",
                "optimizer_steps": 0,
                "steps_completed": 0,
                "failed_state_sha256": sha,
            }
            (output / "failure.json").write_text(
                json.dumps(failure_record), encoding="utf-8"
            )
            (output / "failed-state.pt").write_bytes(artifact)
            (output / "failed-state.json").write_text(
                json.dumps(
                    {
                        "status": "preserved",
                        "failed_state_preserved": True,
                        "failed_state_sha256": sha,
                    }
                ),
                encoding="utf-8",
            )
            result = jp_runner._verify_inherited_failed_state(
                output, failure_record=failure_record
            )
            self.assertEqual(result["status"], "preserved-by-inherited-loop")
            self.assertIs(result["failed_state_preserved"], True)
            self.assertEqual(result["optimizer_state"], "see failed-state.pt")
            self.assertEqual(result["scheduler_state"], "see failed-state.pt")

    def test_unavailable_failed_state_does_not_point_to_failure_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            sha = "a" * 64
            failure_record = {
                "status": "failed",
                "classification": "implementation",
                "optimizer_steps": 0,
                "steps_completed": 0,
                "failed_state_sha256": sha,
            }
            (output / "failure.json").write_text(
                json.dumps(failure_record), encoding="utf-8"
            )
            (output / "failed-state.json").write_text(
                json.dumps(
                    {
                        "status": "preserved",
                        "failed_state_preserved": True,
                        "failed_state_sha256": sha,
                    }
                ),
                encoding="utf-8",
            )
            result = jp_runner._verify_inherited_failed_state(
                output, failure_record=failure_record
            )
            self.assertEqual(result["status"], "failed")
            self.assertIs(result["failed_state_preserved"], False)
            self.assertEqual(result["optimizer_state"], "unavailable")
            self.assertEqual(result["scheduler_state"], "unavailable")

    def test_missing_failed_state_evidence_is_unknown_with_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            failure_record = {
                "status": "failed",
                "classification": "implementation",
                "optimizer_steps": 0,
                "steps_completed": 0,
            }
            (output / "failure.json").write_text(
                json.dumps(failure_record), encoding="utf-8"
            )
            result = jp_runner._verify_inherited_failed_state(
                output, failure_record=failure_record
            )
            self.assertEqual(result["status"], "unknown")
            self.assertIsNone(result["failed_state_preserved"])
            self.assertIn("failed-state.json is missing", result["error"])
            self.assertEqual(result["optimizer_state"], "unknown")
            self.assertEqual(result["scheduler_state"], "unknown")

    def test_guard_before_completed_blocks_completed_record(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            plan = _orchestration_plan()
            guard = _FakeGuard(
                "2099-01-01T00:00:00+00:00",
                max_bytes=plan["safety"]["max_bytes"],
                fail_at="before_completed",
                error=jp_runner.DeadlineExceededError(
                    "synthetic finalization deadline"
                ),
            )
            record, output, model, _plan, _calls = self._run_orchestration(
                root, guard=guard
            )
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "guard")
            self.assertTrue((output / "timeout-sentinel.json").is_file())
            self.assertEqual(
                json.loads((output / "run-record.json").read_text(encoding="utf-8"))[
                    "status"
                ],
                "failed",
            )
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(model.forward_calls, 1)

    def test_deadline_alarm_stays_armed_through_finalization(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            plan = _orchestration_plan()
            guard = _AlarmGuard(
                "2099-01-01T00:00:00+00:00",
                max_bytes=plan["safety"]["max_bytes"],
            )
            record, _output, _model, _plan, calls = self._run_orchestration(
                root, guard=guard
            )
            self.assertEqual(record["status"], "completed")
            self.assertTrue(calls["guard_alarm_active"])
            self.assertEqual(guard.last_stage, "before_completed")

    def test_prepare_execution_without_xpu_creates_no_output(self):
        plan = _minimal_plan()
        plan["steps"] = 1
        plan["checkpoint_steps"] = [0, 1]
        bindings = [
            {
                "index": 0,
                "path": "episodes/0000.npz",
                "resolved_path": "/synthetic/episodes/0000.npz",
                "sha256": "1" * 64,
                "bytes": 12,
            }
        ]
        manifest_record = {
            "path": "/synthetic/manifest.json",
            "sha256": plan["manifest"]["sha256"],
            "canonical_sha256": plan["manifest"]["canonical_sha256"],
            "count": 1,
        }

        def forbidden_xpu():
            raise RuntimeError("synthetic XPU unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"
            with (
                unittest.mock.patch.object(jp_runner, "HERE", root),
                unittest.mock.patch.object(
                    jp_runner.plan_mod,
                    "load_manifest",
                    return_value=({}, manifest_record),
                ),
                unittest.mock.patch.object(
                    jp_runner.plan_mod,
                    "bind_episode_records",
                    return_value=bindings,
                ),
                unittest.mock.patch.object(
                    jp_runner.plan_mod,
                    "archive_mapping_digest",
                    return_value=plan["manifest"]["archive_hashes_sha256"],
                ),
                unittest.mock.patch.object(
                    jp_runner.plan_mod,
                    "episode_order_digest",
                    return_value=plan["manifest"]["order_sha256"],
                ),
                unittest.mock.patch.object(
                    jp_runner.plan_mod,
                    "verify_archive_files",
                    return_value=bindings,
                ),
                self.assertRaises(jp_runner.PrevalidationError),
            ):
                jp_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=1,
                    seed=plan["seed"],
                    guard_factory=lambda _deadline, *, max_bytes: _FakeGuard(
                        _deadline, max_bytes=max_bytes
                    ),
                    require_xpu_fn=forbidden_xpu,
                    verify_plan=False,
                )
            self.assertFalse(output.exists())

    def test_cli_has_no_all_or_preflight(self):
        parser = jp_run.build_parser()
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
            jp_run, "_plan_module", return_value=FakePlanModule
        ):
            self.assertEqual(jp_run.main([]), 0)
            self.assertEqual(calls[-1], ["plan"])
            self.assertEqual(jp_run.main(["plan", "--out", "synthetic-plan.json"]), 0)
            self.assertEqual(calls[-1], ["plan", "--out", "synthetic-plan.json"])
            self.assertEqual(
                jp_run.main(["verify", "--plan", "synthetic-plan.json"]), 0
            )
            self.assertEqual(calls[-1], ["verify", "--plan", "synthetic-plan.json"])

    def test_cli_arm_preview_forwards_plan_and_creates_no_output(self):
        plan = _minimal_plan()
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = Path(tmp) / "out"
            fake_plan = types.SimpleNamespace(verify_plan_document=unittest.mock.Mock())
            with (
                unittest.mock.patch.object(
                    jp_run, "_plan_module", return_value=fake_plan
                ),
                unittest.mock.patch.object(
                    jp_run,
                    "_load_path_module",
                    side_effect=AssertionError(
                        "the arm preview must not load the runner"
                    ),
                ),
                redirect_stdout(io.StringIO()) as captured,
            ):
                status = jp_run.main(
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
            fake_plan.verify_plan_document.assert_called_once()
            self.assertFalse(output.exists())

    def test_cli_arm_execute_forwards_arguments_and_reports_status(self):
        plan = _minimal_plan()
        deadline = "2099-01-01T00:00:00+00:00"
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = Path(tmp) / "out"
            result = {
                "status": "completed",
                "plan_sha256": plan["plan_sha256"],
                "out": str(output.resolve()),
                "classification": None,
            }
            fake_runner = types.SimpleNamespace(
                PrevalidationError=jp_runner.PrevalidationError,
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
                    jp_run, "_plan_module", return_value=fake_plan
                ),
                unittest.mock.patch.object(
                    jp_run, "_load_path_module", return_value=fake_runner
                ),
                redirect_stdout(io.StringIO()) as captured,
            ):
                status = jp_run.main(argv)
                self.assertEqual(status, 0)
                call_args, call_kwargs = fake_runner.execute_arm.call_args
                self.assertEqual(call_args[0]["plan_sha256"], plan["plan_sha256"])
                self.assertEqual(call_args[1], str(output))
                self.assertEqual(call_kwargs["deadline_utc"], deadline)
                self.assertEqual(
                    call_kwargs["manifest_sha256"],
                    plan["manifest"]["sha256"],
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
                    self.assertEqual(jp_run.main(argv), 1)

    def test_cli_prevalidation_without_xpu(self):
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
                    str(jp_plan.SEED),
                    "--steps",
                    str(jp_plan.STEPS),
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
