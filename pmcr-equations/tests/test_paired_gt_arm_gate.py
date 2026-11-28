"""Synthetic, CPU-only tests for the supplemental paired-gt-v1 arm gate.

Every artifact, plan, source file, arm directory and preflight directory used
here is created under a temporary directory.  No real run directory, checkpoint,
failure record, episode archive, model, weight, XPU device or held-out artifact
is read.  The tests verify the strict completed-pair gate only; they do not
validate a partial prefix and they do not execute telemetry.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "paired-gt-v1"
REAL_RUNS = EXP / "runs"


def _load_gate():
    spec = importlib.util.spec_from_file_location(
        "paired_gt_arm_gate_under_test", EXP / "arm_gate.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("arm_gate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return gate._hash_fd(path)[0]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tree_hashes(*directories: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for directory in directories:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.is_symlink():
                result[str(path)] = _sha_file(path)
    return result


class PairFixture:
    """Temporary, fully synthetic completed-pair fixture."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.source_root = root / "source"
        self.off = root / "off"
        self.on = root / "on"
        self.preflight = root / "preflight"
        self.plan_path = root / "frozen-plan.json"
        self.telemetry_path = root / "telemetry-plan.json"
        self.out = root / "gate.json"

        self.probe_author = "4fc9e9c0d85fa2333e65a7c320e760edf558a3f94cb5640b9c4fd9d214cff5f8"
        self.probe_head = "8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b"
        self.teacher_state_sha = "9" * 64
        self.bindings = [
            {
                "index": index,
                "path": f"{index:04d}.npz",
                "sha256": hashlib.sha256(f"episode-{index}".encode()).hexdigest(),
            }
            for index in range(gate.STEPS)
        ]
        self.bindings_sha = gate._canonical_sha256(self.bindings)
        self.choices = {
            "normalizer": "squared-score-energy",
            "head_init": "torch-default",
        }

        self._create_sources()
        self._create_plans()
        self._create_preflight()
        for arm, directory in (("off", self.off), ("on", self.on)):
            self._create_arm(arm, directory)
        self.expectations = {
            "training_plan_file_sha256": self.plan_file_sha,
            "training_plan_document_sha256": self.plan["plan_sha256"],
            "telemetry_plan_file_sha256": self.telemetry_file_sha,
            "telemetry_plan_document_sha256": self.telemetry["plan_sha256"],
        }

    def _create_sources(self) -> None:
        self.source_contents = {
            "experiments/paired-gt-v1/run.py": b"# synthetic run source; never imported\n",
            "equation_pmcr/__init__.py": b"# synthetic package init\n",
        }
        self.telemetry_source_contents = {
            **self.source_contents,
            "experiments/paired-gt-v1/telemetry.py": b"# synthetic telemetry source\n",
            "experiments/paired-gt-v1/telemetry_execute.py": b"# synthetic telemetry execute\n",
            "experiments/pcm-ambiguity-probes-v1/frozen-plan-v2.json": b"{}\n",
        }
        for relative, data in self.telemetry_source_contents.items():
            path = self.source_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.source_hashes = {
            relative: _sha_bytes(data)
            for relative, data in self.source_contents.items()
        }
        self.telemetry_source_hashes = {
            relative: _sha_bytes(data)
            for relative, data in self.telemetry_source_contents.items()
        }

    def _create_plans(self) -> None:
        protocol = {
            "schema": "pmcr-paired-gt-protocol-v1",
            "arms": ["off", "on"],
            "steps": gate.STEPS,
            "seed": gate.SEED,
            "checkpoint_steps": list(gate.CHECKPOINT_STEPS),
            "optimizer": {
                "name": "SGD",
                "learning_rate": 0.001,
                "momentum": 0.9,
                "weight_decay": 0.0005,
            },
            "scheduler": {"name": "StepLR", "step_size": 1000, "gamma": 0.95},
            "loss": {"lambda": 0.05711696582864091},
            "choices": dict(self.choices),
            "crr": False,
            "dice": False,
            "augmentation": False,
            "heldout_data": False,
            "evaluation_started": False,
        }
        initialization = {
            "author_role": "author",
            "pcm_role": "pcm",
            "component_rng": "SHA256(seed:role)",
            "enforce_at_execution": True,
            "initial_pcm_head": "frozen probe construction",
            "probe_author_state_sha256": self.probe_author,
            "probe_candidate_id": "7b0eeef1f465a74b045f038a1ae9ad81cb642980e5c2bffc58ea7ab9ff5fa658",
            "probe_pcm_head_sha256": self.probe_head,
            "seed": gate.SEED,
            "preflight_trusted_alone": False,
        }
        calibration = {
            "schema": "pmcr-paired-gt-calibration-v1",
            "candidate_author_state_sha256": self.probe_author,
            "candidate_pcm_head_sha256": self.probe_head,
            "coefficient": 0.05711696582864091,
        }
        manifest = {
            "sha256": "4" * 64,
            "canonical_sha256": "5" * 64,
            "archive_hashes_sha256": "6" * 64,
            "order_sha256": "7" * 64,
            "count": gate.STEPS,
            "path": str(self.root / "manifest.json"),
        }
        teacher = {
            "path": str(self.root / "teacher.pt"),
            "sha256": "8" * 64,
            "state_key": "upstream_model",
        }
        coco = {"path": str(self.root / "coco.pth"), "sha256": "a" * 64}
        plan = {
            "schema": gate.TRAINING_PLAN_SCHEMA,
            "experiment": "paired-gt-v1",
            "status": "plan-only",
            "steps": gate.STEPS,
            "seed": gate.SEED,
            "checkpoint_steps": list(gate.CHECKPOINT_STEPS),
            "sources": dict(self.source_hashes),
            "source_sha256": gate._canonical_sha256(self.source_hashes),
            "protocol": protocol,
            "protocol_sha256": gate._canonical_sha256(protocol),
            "initialization": initialization,
            "calibration": calibration,
            "manifest": manifest,
            "teacher": teacher,
            "coco": coco,
            "choices_on": dict(self.choices),
            "safety": {"max_bytes": gate.MAX_BYTES},
            "upstream": {"commit": "synthetic", "clean": True, "files_sha256": {}},
        }
        plan["plan_sha256"] = gate._canonical_sha256(plan)
        _write_json(self.plan_path, plan)
        self.plan = plan
        self.plan_file_sha = _sha_file(self.plan_path)

        episodes = [
            {
                "index": index,
                "path": f"{index:04d}.npz",
                "sha256": hashlib.sha256(f"episode-{index}".encode()).hexdigest(),
            }
            for index in gate.EPISODE_INDICES
        ]
        next_bindings = {}
        for step in gate.CHECKPOINT_STEPS:
            if step < gate.STEPS:
                next_bindings[str(step)] = {
                    "index": step,
                    "path": self.bindings[step]["path"],
                    "sha256": self.bindings[step]["sha256"],
                }
            else:
                next_bindings[str(step)] = {"index": step, "path": None, "sha256": None}
        telemetry_manifest = {
            **manifest,
            "episode_bindings_sha256": self.bindings_sha,
            "checkpoint_next_episode_bindings": next_bindings,
        }
        telemetry_protocol = {
            "timeline": list(gate.CHECKPOINT_STEPS),
            "episode_indices": list(gate.EPISODE_INDICES),
            "episode_metadata_sha256": gate._canonical_sha256(episodes),
            "training_only": True,
            "heldout_data": False,
            "selection": False,
            "ranking": False,
            "promotion": False,
            "seed": gate.SEED,
            "device": "xpu",
            "head_state_caveat": "synthetic caveat",
        }
        execution = {
            "requires_execute_flag": True,
            "requires_xpu": True,
            "requires_deadline_utc": True,
            "checkpoint_files_read_only": True,
            "no_training": True,
            "no_optimizer": True,
            "no_bank_update": True,
            "no_heldout": True,
            "no_selection": True,
            "no_ranking": True,
            "no_promotion": True,
            "no_retry": True,
            "no_resume": True,
            "no_repair": True,
            "offline_after_training": True,
            "max_bytes": gate.MAX_BYTES,
        }
        paired = {
            "path": str(self.plan_path),
            "file_sha256": self.plan_file_sha,
            "plan_sha256": plan["plan_sha256"],
            "source_sha256": plan["source_sha256"],
            "protocol_sha256": plan["protocol_sha256"],
            "checkpoint_steps": list(gate.CHECKPOINT_STEPS),
            "seed": gate.SEED,
            "initialization": initialization,
            "training_protocol": protocol,
            "manifest": manifest,
            "teacher": teacher,
            "coco": coco,
            "calibration": calibration,
            "choices_on": dict(self.choices),
            "steps": gate.STEPS,
        }
        telemetry = {
            "schema": gate.TELEMETRY_PLAN_SCHEMA,
            "experiment": "paired-gt-v1-offline-telemetry",
            "status": "plan-only",
            "timeline": list(gate.CHECKPOINT_STEPS),
            "episode_indices": list(gate.EPISODE_INDICES),
            "episodes": episodes,
            "episode_metadata_sha256": gate._canonical_sha256(episodes),
            "archives_verified_at_plan_time": True,
            "sources": dict(self.telemetry_source_hashes),
            "source_sha256": gate._canonical_sha256(self.telemetry_source_hashes),
            "protocol": telemetry_protocol,
            "protocol_sha256": gate._canonical_sha256(telemetry_protocol),
            "paired_plan": paired,
            "manifest": telemetry_manifest,
            "initialization": initialization,
            "choices_on": dict(self.choices),
            "checkpoint_layout": {
                "off_run": str(self.off.resolve()),
                "on_run": str(self.on.resolve()),
                "checkpoint_template": "{run}/checkpoints/step-{step:04d}.pt",
                "sidecar_template": "{run}/checkpoints/step-{step:04d}.json",
            },
            "execution": execution,
            "probe_plan": {
                "episode_indices": list(gate.EPISODE_INDICES),
                "file_sha256": "b" * 64,
            },
            "head_state_caveat": "synthetic caveat",
            "limitations": ["synthetic fixture only"],
            "safety": {"max_bytes": gate.MAX_BYTES},
        }
        telemetry["plan_sha256"] = gate._canonical_sha256(telemetry)
        _write_json(self.telemetry_path, telemetry)
        self.telemetry = telemetry
        self.telemetry_file_sha = _sha_file(self.telemetry_path)

    def _metrics(self) -> dict[str, int]:
        return {
            "memory_allocated": 100,
            "memory_reserved": 200,
            "max_memory_allocated": 300,
            "max_memory_reserved": 400,
        }

    def _create_preflight(self) -> None:
        _write_json(
            self.preflight / "preflight.json",
            {
                "schema": gate.PREFLIGHT_SCHEMA,
                "status": "completed",
                "seed": gate.SEED,
                "counts": {
                    "optimizer_updates": 0,
                    "bank_updates": 0,
                    "forwards": 1,
                    "autograd_grad_calls": 2,
                },
                "updates": {
                    "optimizer_constructed": False,
                    "optimizer_step_calls": 0,
                    "bank_update_calls": 0,
                    "basis": "synthetic structural zero",
                },
                "assertions": {
                    "optimizer_created": False,
                    "optimizer_step_called": False,
                    "bank_updated": False,
                    "bank_update_called": False,
                    "training_budget_consumed": 0,
                    "state_restored": True,
                    "zero_update_basis": "synthetic structural zero",
                },
                "plan_sha256": self.plan["plan_sha256"],
                "source_sha256": self.plan["source_sha256"],
                "protocol_sha256": self.plan["protocol_sha256"],
                "initial_state": {
                    "author_state_sha256": self.probe_author,
                    "pcm_state_sha256": "12" * 32,
                    "pcm_head_sha256": self.probe_head,
                    "probe_author_state_sha256": self.probe_author,
                    "probe_pcm_head_sha256": self.probe_head,
                    "probe_author_match": True,
                    "probe_pcm_head_match": True,
                    "preflight_trusted_alone": False,
                },
                "precision_policy": {"available": True},
            },
        )
        _write_json(
            self.preflight / "source-integrity.json",
            {
                "source_sha256_before": self.plan["source_sha256"],
                "source_sha256_after": self.plan["source_sha256"],
                "sources_unchanged": True,
                "upstream_unchanged": True,
            },
        )
        _write_json(
            self.preflight / "execution-safety.json",
            {
                "schema": gate.SAFETY_SCHEMA,
                "arm": "preflight",
                "max_bytes": gate.MAX_BYTES,
                "checks": 10,
                "last_stage": "final",
                "last_step": 1,
                "metrics": self._metrics(),
            },
        )

    def _recipe(self, arm: str) -> dict[str, Any]:
        initial = {
            "model_state_sha256": "10" * 32 if arm == "off" else "11" * 32,
            "author_state_sha256": self.probe_author,
            "pcm_state_sha256": None if arm == "off" else "12" * 32,
            "pcm_head_sha256": None if arm == "off" else self.probe_head,
            "parameter_sha256": "13" * 32 if arm == "off" else "14" * 32,
            "buffer_sha256": "15" * 32 if arm == "off" else "16" * 32,
            "probe_author_state_sha256": self.probe_author,
            "probe_pcm_head_sha256": self.probe_head,
            "probe_author_match": True,
            "probe_pcm_head_match": arm == "on",
            "preflight_trusted_alone": False,
        }
        optimizer = {
            "name": "SGD",
            "learning_rate": 0.001,
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "author_parameter_names": ["author.a", "author.b"],
            "author_parameter_count": 2,
            "pcm_parameter_names": [] if arm == "off" else ["pcm.a"],
            "pcm_parameter_count": 0 if arm == "off" else 1,
        }
        return {
            "schema": gate.RECIPE_SCHEMA,
            "arm": arm,
            "pcm_enabled": arm == "on",
            "crr_enabled": False,
            "dice_enabled": False,
            "augmentation": False,
            "steps": gate.STEPS,
            "seed": gate.SEED,
            "device": "xpu",
            "optimizer": optimizer,
            "scheduler": self.plan["protocol"]["scheduler"],
            "initial_state": initial,
            "source_sha256": self.plan["source_sha256"],
            "protocol_sha256": self.plan["protocol_sha256"],
            "manifest": self.plan["manifest"],
            "teacher": {**self.plan["teacher"], "state_sha256": self.teacher_state_sha},
            "teacher_state_sha256": self.teacher_state_sha,
            "coco": self.plan["coco"],
            "episode_bindings": self.bindings,
            "episode_bindings_sha256": self.bindings_sha,
            "plan_sha256": self.plan["plan_sha256"],
            "choices": self.plan["choices_on"],
            "protocol": self.plan["protocol"],
            "initialization": self.plan["initialization"],
            "calibration": self.plan["calibration"],
            "precision_policy": None if arm == "off" else {"available": True},
            "heldout_data": False,
            "evaluation_started": False,
            "retry": "none",
            "resume": "none",
        }

    def _create_arm(self, arm: str, directory: Path) -> None:
        checkpoint_steps = list(gate.CHECKPOINT_STEPS)
        recipe = self._recipe(arm)
        _write_json(directory / "recipe.json", recipe)
        recipe_sha = gate._canonical_sha256(recipe)
        metrics = self._metrics()
        expected_checkpoints = [
            str((directory / "checkpoints" / f"step-{step:04d}.pt").resolve())
            for step in checkpoint_steps
        ]
        _write_json(
            directory / "summary.json",
            {
                "schema": gate.SUMMARY_SCHEMA,
                "status": "completed",
                "arm": arm,
                "pcm_enabled": arm == "on",
                "steps_requested": gate.STEPS,
                "steps_completed": gate.STEPS,
                "optimizer_steps": gate.STEPS,
                "episodes_loaded": gate.STEPS,
                "forwards": gate.STEPS,
                "losses": gate.STEPS,
                "backwards": gate.STEPS,
                "bank_updates": 0,
                "checkpoints_saved": len(checkpoint_steps),
                "checkpoints": expected_checkpoints,
                "seed": gate.SEED,
                "device": "xpu",
                "source_sha256": self.plan["source_sha256"],
                "protocol_sha256": self.plan["protocol_sha256"],
                "guard": {
                    "available": True,
                    "checks": 50,
                    "last_stage": "final",
                    "last_step": gate.STEPS,
                    "max_bytes": gate.MAX_BYTES,
                    "metrics": metrics,
                },
                "guard_metrics": metrics,
                "heldout_data": False,
                "evaluation_started": False,
                "resume_supported": False,
            },
        )
        _write_json(
            directory / "source-integrity.json",
            {
                "source_sha256_before": self.plan["source_sha256"],
                "source_sha256_after": self.plan["source_sha256"],
                "sources_unchanged": True,
                "upstream_unchanged": True,
            },
        )
        _write_json(
            directory / "execution-safety.json",
            {
                "schema": gate.SAFETY_SCHEMA,
                "arm": arm,
                "max_bytes": gate.MAX_BYTES,
                "checks": 50,
                "last_stage": "final",
                "last_step": gate.STEPS,
                "metrics": metrics,
                "peak_scope": "synthetic per-process peaks",
            },
        )
        _write_json(
            directory / "input-integrity.json",
            {
                "schema": gate.INPUT_INTEGRITY_SCHEMA,
                "arm": arm,
                "source_sha256": self.plan["source_sha256"],
                "protocol_sha256": self.plan["protocol_sha256"],
                "plan_sha256": self.plan["plan_sha256"],
                "manifest": self.plan["manifest"],
                "teacher": self.plan["teacher"],
                "coco": self.plan["coco"],
                "archives_verified": gate.STEPS,
                "archive_hashes_sha256": self.plan["manifest"]["archive_hashes_sha256"],
                "order_sha256": self.plan["manifest"]["order_sha256"],
            },
        )
        (directory / "steps.jsonl").write_text(
            "".join(
                json.dumps({"step": step, "arm": arm}, sort_keys=True) + "\n"
                for step in range(1, gate.STEPS + 1)
            ),
            encoding="utf-8",
        )
        checkpoints = directory / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        for index, step in enumerate(checkpoint_steps):
            checkpoint = checkpoints / f"step-{step:04d}.pt"
            checkpoint.write_bytes(f"checkpoint-{arm}-{step:04d}".encode())
            file_sha = _sha_file(checkpoint)
            author = (
                self.probe_author
                if step == 0
                else hashlib.sha256(f"author-{arm}-{step}".encode()).hexdigest()
            )
            pcm_head = (
                None
                if arm == "off"
                else (
                    self.probe_head
                    if step == 0
                    else hashlib.sha256(f"pcm-head-{arm}-{step}".encode()).hexdigest()
                )
            )
            pcm_state = (
                None
                if arm == "off"
                else hashlib.sha256(f"pcm-state-{arm}-{step}".encode()).hexdigest()
            )
            next_binding = self.telemetry["manifest"]["checkpoint_next_episode_bindings"][
                str(step)
            ]
            _write_json(
                checkpoints / f"step-{step:04d}.json",
                {
                    "schema": gate.SIDECAR_SCHEMA,
                    "arm": arm,
                    "pcm_enabled": arm == "on",
                    "step": step,
                    "next_episode_index": next_binding["index"],
                    "next_episode_path": next_binding["path"],
                    "next_episode_sha256": next_binding["sha256"],
                    "checkpoint_path": str(checkpoint.resolve()),
                    "checkpoint_sha256": file_sha,
                    "readback_sha256": file_sha,
                    "seed": gate.SEED,
                    "source_sha256": self.plan["source_sha256"],
                    "protocol_sha256": self.plan["protocol_sha256"],
                    "recipe_sha256": recipe_sha,
                    "manifest_sha256": self.plan["manifest"]["sha256"],
                    "manifest_canonical_sha256": self.plan["manifest"][
                        "canonical_sha256"
                    ],
                    "teacher_sha256": self.plan["teacher"]["sha256"],
                    "model_state_sha256": hashlib.sha256(
                        f"model-{arm}-{step}".encode()
                    ).hexdigest(),
                    "author_state_sha256": author,
                    "pcm_state_sha256": pcm_state,
                    "pcm_head_sha256": pcm_head,
                    "parameter_sha256": hashlib.sha256(
                        f"parameter-{arm}-{step}".encode()
                    ).hexdigest(),
                    "buffer_sha256": hashlib.sha256(
                        f"buffer-{arm}-{step}".encode()
                    ).hexdigest(),
                    "state_unchanged_while_serializing": True,
                    "saved_payload_verified": True,
                    "rng_digest": hashlib.sha256(
                        f"rng-{arm}-{step}".encode()
                    ).hexdigest(),
                    "rng_streams": {
                        "python": True,
                        "numpy": True,
                        "torch_cpu": True,
                        "torch_xpu": True,
                    },
                    "counts": {
                        "steps_completed": step,
                        "optimizer_steps": step,
                        "episodes_loaded": step,
                        "forwards": step,
                        "losses": step,
                        "backwards": step,
                        "bank_updates": 0,
                        "checkpoints_saved": index,
                        "guard_checks": 10,
                    },
                    "resume_supported": False,
                    "evaluation_started": False,
                },
            )

    def config(self, **overrides: Any) -> dict[str, Any]:
        config = {
            "plan": str(self.plan_path),
            "telemetry_plan": str(self.telemetry_path),
            "off": str(self.off),
            "on": str(self.on),
            "preflight": str(self.preflight),
            "out": str(self.out),
            "ack_processes_exited": True,
            "attestation": None,
        }
        config.update(overrides)
        return config

    def run(self, **overrides: Any) -> dict[str, Any]:
        return gate.run_gate(
            self.config(**overrides),
            expectations=self.expectations,
            source_root=self.source_root,
        )

    def rewrite_recipe(self, arm: str, mutator) -> None:
        directory = self.off if arm == "off" else self.on
        recipe_path = directory / "recipe.json"
        recipe = _read_json(recipe_path)
        mutator(recipe)
        _write_json(recipe_path, recipe)
        recipe_sha = gate._canonical_sha256(recipe)
        for step in gate.CHECKPOINT_STEPS:
            sidecar_path = directory / "checkpoints" / f"step-{step:04d}.json"
            sidecar = _read_json(sidecar_path)
            sidecar["recipe_sha256"] = recipe_sha
            _write_json(sidecar_path, sidecar)


class ArmGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.fixture = PairFixture(Path(self._temp.name))

    def assert_failure(self, result: dict[str, Any], code: str) -> None:
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["telemetry_permitted"])
        self.assertFalse(result["scoring_permitted"])
        codes = {item["code"] for item in result["failures"]}
        self.assertIn(code, codes, f"expected {code!r}; got {sorted(codes)}")
        self.assertTrue(Path(result["output_path"]).is_file())

    def test_completed_pair_passes_and_hashes_all_inputs(self) -> None:
        seen: list[Path] = []
        original_open = gate._open_fd

        def recorder(path):
            seen.append(Path(path).resolve())
            return original_open(path)

        before = _tree_hashes(self.fixture.off, self.fixture.on, self.fixture.preflight)
        gate._open_fd = recorder
        try:
            result = self.fixture.run()
        finally:
            gate._open_fd = original_open
        after = _tree_hashes(self.fixture.off, self.fixture.on, self.fixture.preflight)

        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["telemetry_permitted"])
        self.assertFalse(result["scoring_permitted"])
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["comparison"]["status"], "matched")
        self.assertEqual(result["plans"]["training"]["file_sha256"], self.fixture.plan_file_sha)
        self.assertEqual(
            result["plans"]["training"]["expected_file_sha256"],
            self.fixture.expectations["training_plan_file_sha256"],
        )
        self.assertEqual(result["gate_script"]["sha256"], _sha_file(EXP / "arm_gate.py"))
        self.assertTrue(result["process_exit_attestation"]["acknowledged"])
        self.assertFalse(result["process_exit_attestation"]["verified_by_script"])
        self.assertFalse(result["heldout_data"])
        self.assertFalse(result["metrics_ranking"])
        self.assertFalse(result["conclusions"])
        self.assertFalse(result["artifacts_modified"])
        self.assertEqual(before, after)

        roles = {item["role"]: item for item in result["inputs"]}
        for arm in ("off", "on"):
            for step in gate.CHECKPOINT_STEPS:
                checkpoint_role = f"{arm}/checkpoints/step-{step:04d}.pt"
                sidecar_role = f"{arm}/checkpoints/step-{step:04d}.json"
                directory = self.fixture.off if arm == "off" else self.fixture.on
                self.assertIn(checkpoint_role, roles)
                self.assertEqual(
                    roles[checkpoint_role]["sha256"],
                    _sha_file(directory / "checkpoints" / f"step-{step:04d}.pt"),
                )
                self.assertIn(sidecar_role, roles)
                self.assertEqual(
                    roles[sidecar_role]["sha256"],
                    _sha_file(directory / "checkpoints" / f"step-{step:04d}.json"),
                )
        for path in seen:
            self.assertFalse(
                path == REAL_RUNS or REAL_RUNS in path.parents,
                f"gate unexpectedly opened real run path {path}",
            )

    def test_plan_only_reads_no_run_paths_and_writes_nothing(self) -> None:
        seen: list[Path] = []
        original_open = gate._open_fd

        def recorder(path):
            seen.append(Path(path).resolve())
            return original_open(path)

        out = Path(self._temp.name) / "never.json"
        gate._open_fd = recorder
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buffer:
                code = gate.main(
                    [
                        "--off",
                        str(REAL_RUNS / "paired-v1" / "off"),
                        "--on",
                        str(REAL_RUNS / "paired-v1" / "on"),
                        "--preflight",
                        str(REAL_RUNS / "preflight"),
                        "--out",
                        str(out),
                    ]
                )
        finally:
            gate._open_fd = original_open
        payload = json.loads(buffer.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["status"], "plan-only")
        self.assertFalse(out.exists())
        for path in seen:
            self.assertFalse(path == REAL_RUNS or REAL_RUNS in path.parents)

    def test_missing_acknowledgement_blocks_before_reads(self) -> None:
        seen: list[Path] = []
        original_open = gate._open_fd

        def recorder(path):
            seen.append(Path(path).resolve())
            return original_open(path)

        gate._open_fd = recorder
        try:
            result = self.fixture.run(ack_processes_exited=False)
        finally:
            gate._open_fd = original_open
        self.assert_failure(result, "process-exit-attestation-missing")
        for path in seen:
            self.assertFalse(path == REAL_RUNS or REAL_RUNS in path.parents)
            self.assertFalse(path in self.fixture.off.resolve().parents)
            self.assertNotEqual(path, self.fixture.off.resolve())
            self.assertNotEqual(path, self.fixture.on.resolve())
            self.assertNotEqual(path, self.fixture.preflight.resolve())

    def test_explicit_attestation_is_recorded_not_verified(self) -> None:
        result = self.fixture.run(attestation="operator saw both arm processes exit")
        self.assertEqual(result["status"], "passed")
        attestation = result["process_exit_attestation"]
        self.assertTrue(attestation["acknowledged"])
        self.assertEqual(attestation["statement"], "operator saw both arm processes exit")
        self.assertTrue(attestation["caller_supplied"])
        self.assertFalse(attestation["verified_by_script"])

    def test_completed_summary_with_failure_json_is_rejected(self) -> None:
        _write_json(
            self.fixture.off / "failure.json",
            {"schema": gate.FAILURE_SCHEMA, "status": "failed", "arm": "off"},
        )
        self.assertEqual(_read_json(self.fixture.off / "summary.json")["status"], "completed")
        result = self.fixture.run()
        self.assert_failure(result, "off-failure-file")
        self.assertIn("comparison-off-no-failure-file", {item["code"] for item in result["failures"]})

    def test_missing_summary_is_rejected(self) -> None:
        (self.fixture.on / "summary.json").unlink()
        result = self.fixture.run()
        self.assert_failure(result, "on-summary-missing")

    def test_wrong_final_source_integrity_is_rejected(self) -> None:
        path = self.fixture.off / "source-integrity.json"
        document = _read_json(path)
        document["source_sha256_after"] = "f" * 64
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "off-source-integrity-after")

    def test_missing_source_integrity_is_rejected(self) -> None:
        (self.fixture.on / "source-integrity.json").unlink()
        result = self.fixture.run()
        self.assert_failure(result, "on-source-integrity-missing")

    def test_symlinked_sidecar_is_rejected(self) -> None:
        sidecar = self.fixture.off / "checkpoints" / "step-0020.json"
        target = self.fixture.on / "checkpoints" / "step-0020.json"
        sidecar.unlink()
        os.symlink(target, sidecar)
        result = self.fixture.run()
        self.assert_failure(result, "off-step-0020-sidecar-symlink")

    def test_mutation_during_json_read_is_detected(self) -> None:
        target = (self.fixture.off / "checkpoints" / "step-0020.json").resolve()
        original = gate._read_fd
        calls: dict[Path, int] = {}

        def flaky(path):
            data, metadata = original(path)
            resolved = Path(path).resolve()
            if resolved == target:
                calls[resolved] = calls.get(resolved, 0) + 1
                if calls[resolved] == 2:
                    return data + b" ", metadata
            return data, metadata

        gate._read_fd = flaky
        try:
            result = self.fixture.run()
        finally:
            gate._read_fd = original
        self.assert_failure(result, "off-step-0020-sidecar-race")

    def test_wrong_checkpoint_sha_is_rejected(self) -> None:
        path = self.fixture.off / "checkpoints" / "step-0100.json"
        document = _read_json(path)
        document["checkpoint_sha256"] = "0" * 64
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "off-step-0100-checkpoint-sha")

    def test_missing_allocator_statistics_are_rejected(self) -> None:
        summary_path = self.fixture.on / "summary.json"
        summary = _read_json(summary_path)
        del summary["guard_metrics"]["max_memory_reserved"]
        del summary["guard"]["metrics"]["max_memory_reserved"]
        _write_json(summary_path, summary)
        safety_path = self.fixture.on / "execution-safety.json"
        safety = _read_json(safety_path)
        del safety["metrics"]["max_memory_reserved"]
        _write_json(safety_path, safety)
        result = self.fixture.run()
        self.assert_failure(result, "on-summary-guard-metrics-max_memory_reserved")
        self.assert_failure(result, "on-safety-metrics-max_memory_reserved")

    def test_execution_safety_failure_field_is_rejected_even_null(self) -> None:
        path = self.fixture.on / "execution-safety.json"
        document = _read_json(path)
        document["failure"] = None
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "on-safety-failure-field")

    def test_mismatched_episode_order_is_rejected(self) -> None:
        self.fixture.rewrite_recipe(
            "on", lambda recipe: recipe.__setitem__("episode_bindings_sha256", "0" * 64)
        )
        result = self.fixture.run()
        self.assert_failure(result, "on-recipe-episode-order")
        self.assert_failure(result, "comparison-matched-episode-order")

    def test_mismatched_initial_author_is_rejected(self) -> None:
        self.fixture.rewrite_recipe(
            "on",
            lambda recipe: recipe["initial_state"].__setitem__(
                "author_state_sha256", "d" * 64
            ),
        )
        result = self.fixture.run()
        self.assert_failure(result, "on-recipe-initial-author")
        self.assert_failure(result, "comparison-matched-author-initial-state")

    def test_mismatched_optimizer_is_rejected(self) -> None:
        self.fixture.rewrite_recipe(
            "on", lambda recipe: recipe["optimizer"].__setitem__("momentum", 0.8)
        )
        result = self.fixture.run()
        self.assert_failure(result, "on-recipe-optimizer")
        self.assert_failure(result, "comparison-matched-optimizer")

    def test_missing_preflight_is_rejected(self) -> None:
        shutil.rmtree(self.fixture.preflight)
        result = self.fixture.run()
        self.assert_failure(result, "preflight-dir-missing")

    def test_failed_preflight_is_rejected(self) -> None:
        path = self.fixture.preflight / "preflight.json"
        document = _read_json(path)
        document["status"] = "failed"
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "preflight-status")

    def test_output_is_exclusive_and_never_overwritten(self) -> None:
        self.fixture.out.write_text("sentinel\n", encoding="utf-8")
        with self.assertRaises(gate.GateInvocationError):
            self.fixture.run()
        self.assertEqual(self.fixture.out.read_text(encoding="utf-8"), "sentinel\n")

        self.fixture.out.unlink()
        first = self.fixture.run()
        self.assertEqual(first["status"], "passed")
        first_bytes = self.fixture.out.read_bytes()
        first_sha = _sha_bytes(first_bytes)
        with self.assertRaises(gate.GateInvocationError):
            self.fixture.run()
        self.assertEqual(_sha_bytes(self.fixture.out.read_bytes()), first_sha)

    def test_output_inside_input_tree_is_rejected(self) -> None:
        out = self.fixture.off / "gate.json"
        with self.assertRaises(gate.GateInvocationError):
            self.fixture.run(out=str(out))
        self.assertFalse(out.exists())

    def test_plan_pin_mismatch_is_rejected(self) -> None:
        expectations = dict(self.fixture.expectations)
        expectations["training_plan_file_sha256"] = "0" * 64
        result = gate.run_gate(
            self.fixture.config(),
            expectations=expectations,
            source_root=self.fixture.source_root,
        )
        self.assert_failure(result, "training-plan-file-sha256")

    def test_live_source_mismatch_is_rejected(self) -> None:
        path = self.fixture.source_root / "equation_pmcr" / "__init__.py"
        path.write_bytes(b"changed synthetic source\n")
        result = self.fixture.run()
        self.assert_failure(result, "training-source-equation_pmcr___init__.py")

    def test_malformed_json_is_rejected(self) -> None:
        (self.fixture.on / "summary.json").write_text("{not-json", encoding="utf-8")
        result = self.fixture.run()
        self.assert_failure(result, "on-summary-json")

    def test_wrong_count_type_is_rejected(self) -> None:
        path = self.fixture.on / "summary.json"
        document = _read_json(path)
        document["optimizer_steps"] = "1000"
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "on-summary-counts")

    def test_missing_checkpoint_file_is_rejected(self) -> None:
        (self.fixture.on / "checkpoints" / "step-0100.pt").unlink()
        result = self.fixture.run()
        self.assert_failure(result, "on-step-0100-checkpoint-missing")

    def test_checkpoint_directory_symlink_is_rejected(self) -> None:
        checkpoints = self.fixture.off / "checkpoints"
        moved = Path(self._temp.name) / "moved-checkpoints"
        shutil.move(str(checkpoints), str(moved))
        os.symlink(moved, checkpoints)
        result = self.fixture.run()
        self.assert_failure(result, "off-checkpoints-dir-symlink")

    def test_sidecar_verification_flags_are_required(self) -> None:
        path = self.fixture.off / "checkpoints" / "step-0000.json"
        document = _read_json(path)
        document["saved_payload_verified"] = False
        document["state_unchanged_while_serializing"] = False
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "off-step-0000-sidecar-verified")
        self.assert_failure(result, "off-step-0000-sidecar-state-unchanged")

    def test_next_episode_binding_is_checked(self) -> None:
        path = self.fixture.off / "checkpoints" / "step-0020.json"
        document = _read_json(path)
        document["next_episode_sha256"] = "0" * 64
        _write_json(path, document)
        result = self.fixture.run()
        self.assert_failure(result, "off-step-0020-sidecar-next-episode")

    def test_no_torch_or_numpy_import_on_plan_path(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(EXP)!r})\n"
            "sys.dont_write_bytecode = True\n"
            "import arm_gate\n"
            "print(int('torch' in sys.modules), int('numpy' in sys.modules))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.stdout.strip(), "0 0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
