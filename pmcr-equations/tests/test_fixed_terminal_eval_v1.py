"""Synthetic CPU-only tests for fixed-terminal-eval-v1.

No checkpoint payload/weights, real held-out array, XPU allocation or real
evaluation is accessed.  Most on/off artifacts, evaluation archives and
checkpoint payloads are tiny temporary fixtures.  The completed occupancy/off
trees are read only as paths, JSON metadata and SHA-256 input bytes so the real
output binding and gate path are exercised without deserializing weights.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "fixed-terminal-eval-v1"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

from fte import aggregate, evaluation, gate, loader, plan

NOW = datetime(2026, 1, 3, tzinfo=timezone.utc)
FINISHED = "2026-01-01T00:00:00+00:00"
ATTESTED = "2026-01-02T00:00:00+00:00"
DEADLINE = (NOW + timedelta(hours=1)).isoformat()
GIB = 1024**3


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(Path(path).read_bytes())


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_cli():
    """Load this experiment's run.py, never another experiment's ``run`` module."""
    name = "fixed_terminal_eval_v1_cli"
    spec = importlib.util.spec_from_file_location(name, EXP / "run.py")
    if spec is None or spec.loader is None:
        raise ImportError("fixed-terminal-eval-v1 run.py")
    module = importlib.util.module_from_spec(spec)
    path_before = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path_before
    return module


def _protocol_values() -> dict:
    return {
        "ot_iterations": 10,
        "ot_tolerance": 0.1,
        "query_descriptors": 4,
        "relation_dim": 8,
        "kernel_size": 3,
        "kernel_padding": 1,
        "feature_hw": 4,
        "prototype_grid": 2,
        "num_organs": 4,
        "transport_backend": "cpu64",
        "svd_backend": "cpu64",
        "validation_window": 2,
    }


def _choices() -> dict:
    return {
        "centroid_count_space": "input-mask",
        "centroid_init": "uniform-spatial-masked",
        "crr_linear_init": "torch-default",
        "crr_softmax": "spatial-per-pair",
        "graph_softmax": "nodes",
        "head_init": "torch-default",
        "kernel_init": "torch-default",
        "lifecycle": "ssl-to-gt",
        "mask_projection": "nearest",
        "memory_selection": "random-without-replacement",
        "normalizer": "squared-score-energy",
        "svd_convention": "native",
        "svd_gradient": "live",
        "transport": "standard-sinkhorn",
        "transport_gradient": "unrolled",
    }


def _attention() -> dict:
    return {
        "activation": "softmax",
        "dim": -1,
        "eq3": "sigmoid",
        "eq4": "sigmoid",
        "scope": "only-eq5-activation",
        "stage": "eq5-joint",
        "temperature": 1.0,
    }


def _fixture(tmp_path: Path) -> dict:
    source_root = tmp_path / "repo"
    experiment_root = tmp_path / "experiment"
    on_dir = source_root / "on"
    off_dir = source_root / "off"
    eval_dir = source_root / "eval"
    source_root.mkdir(parents=True, exist_ok=True)
    experiment_root.mkdir(parents=True, exist_ok=True)
    _write_bytes(source_root / "sources" / "source.py", b"source = 1\n")

    eval_manifest = _write_eval_manifest(eval_dir)
    train_manifest = {
        "sha256": _sha_bytes(b"training-manifest"),
        "canonical_sha256": _sha_bytes(b"training-manifest-canonical"),
        "archive_hashes_sha256": _sha_bytes(b"training-archive-mapping"),
        "order_sha256": _sha_bytes(b"training-order"),
        "count": 10,
    }
    teacher = {
        "path": str((source_root / "teacher.pt").resolve()),
        "sha256": _sha_bytes(b"teacher"),
        "state_key": "upstream_model",
    }
    coco = {
        "path": str((source_root / "coco.pth").resolve()),
        "sha256": _sha_bytes(b"coco"),
    }
    initialization = {
        "probe_author_state_sha256": _sha_bytes(b"probe-author"),
        "probe_pcm_head_sha256": _sha_bytes(b"probe-pcm"),
        "enforce_at_execution": True,
    }
    attention = _attention()
    pcm_impl = {
        "class": "JointSoftmaxPaperPCM",
        "superclass": "equation_pmcr.pcm.PaperPCM",
        "module": "experiments/joint-softmax-v1/joint_softmax_pcm.py",
        "sha256": _sha_bytes(b"pcm-source"),
        "attention_mode": attention,
        "added_parameters": 0,
        "added_buffers": 0,
        "global_monkeypatch": False,
    }
    projector_impl = {
        "callable": "occupancy_mask_projector",
        "installed_name": "occupancy_8x8_maxpool_stride8",
        "algorithm": "8x8-max-pool-occupancy",
        "mode": "always-on",
        "module": "experiments/joint-softmax-occupancy-v1/occupancy_projector.py",
        "sha256": _sha_bytes(b"projector-source"),
        "contract": {"schema": "synthetic-projector-contract", "kernel_size": 8},
    }
    projector_installation = {
        "factory_choice_key": "mask_projection",
        "factory_choice_value": "nearest",
        "factory_placeholder_only": True,
        "nearest_executed_label_forbidden": True,
        "global_monkeypatch": False,
        "added_parameters": 0,
        "added_buffers": 0,
    }
    optimizer = {
        "name": "SGD",
        "learning_rate": 0.001,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "author_parameter_names": ["author.weight", "author.bias"],
        "author_parameter_count": 2,
    }
    scheduler = {"name": "StepLR", "step_size": 1000, "gamma": 0.95}
    loss = {"lambda": 0.1, "segmentation": "CE", "off_total": "segmentation only"}
    inner_protocol = {
        "execution_protocol": _protocol_values(),
        **_protocol_values(),
    }
    common_protocol = {
        "protocol": dict(inner_protocol),
        "optimizer": optimizer,
        "scheduler": scheduler,
        "batch_size": 1,
        "augmentation": False,
        "crr": False,
        "dice": False,
        "loss": loss,
        "pcm": {"off": False, "on": True},
    }
    on_source = _sha_bytes(b"on-source")
    on_protocol = _sha_bytes(b"on-protocol")
    on_plan = _sha_bytes(b"on-plan")
    off_source = _sha_bytes(b"off-source")
    off_protocol = _sha_bytes(b"off-protocol")
    off_plan = _sha_bytes(b"off-plan")
    episode_bindings = _sha_bytes(b"episode-bindings")
    initial_state = {
        "author_state_sha256": initialization["probe_author_state_sha256"],
        "buffer_sha256": _sha_bytes(b"initial-buffers"),
    }

    def make_recipe(arm: str) -> dict:
        is_on = arm == "on"
        recipe = {
            "arm": arm,
            "pcm_enabled": is_on,
            "crr_enabled": False,
            "dice_enabled": False,
            "augmentation": False,
            "steps": 1000,
            "seed": 1234,
            "plan_sha256": on_plan if is_on else off_plan,
            "source_sha256": on_source if is_on else off_source,
            "protocol_sha256": on_protocol if is_on else off_protocol,
            "retry": "none",
            "resume": "none",
            "automatic_comparison": False,
            "heldout_data": False,
            "evaluation_started": False,
            "choices": _choices(),
            "protocol": dict(common_protocol),
            "optimizer": dict(optimizer),
            "scheduler": dict(scheduler),
            "initial_state": dict(initial_state),
            "initialization": dict(initialization),
            "teacher": {**teacher, "state_sha256": initialization["probe_author_state_sha256"]},
            "manifest": dict(train_manifest),
            "episode_bindings_sha256": episode_bindings,
            "precision_policy": {"name": "PrecisionPolicy"} if is_on else None,
        }
        if is_on:
            recipe["pcm_adaptation"] = {
                "attention_mode": dict(attention),
                "source_sha256": pcm_impl["sha256"],
                "module": pcm_impl["module"],
                "class": pcm_impl["class"],
                "superclass": pcm_impl["superclass"],
            }
            recipe["projector_adaptation"] = {
                "executed_projector": dict(projector_impl),
            }
            recipe["projector_installation"] = dict(projector_installation)
        else:
            recipe["preflight"] = {
                "optimizer_updates": 0,
                "bank_updates": 0,
                "restores_model_bn_rng_grads": True,
                "separately_selectable": True,
            }
        return recipe

    on_recipe = _write_json(on_dir / "recipe.json", make_recipe("on"))
    off_recipe = _write_json(off_dir / "recipe.json", make_recipe("off"))

    on_checkpoint = _write_bytes(on_dir / "checkpoints" / "step-1000.pt", b"on-checkpoint-bytes")
    on_checkpoint_sha = _sha_file(on_checkpoint)
    off_checkpoint = _write_bytes(off_dir / "checkpoints" / "step-1000.pt", b"off-checkpoint-bytes")
    off_checkpoint_sha = _sha_file(off_checkpoint)

    on_sidecar_payload = {
        "schema": "pmcr-paired-gt-checkpoint-sidecar-v1",
        "arm": "on",
        "pcm_enabled": True,
        "step": 1000,
        "checkpoint_path": str(on_checkpoint.resolve()),
        "checkpoint_sha256": on_checkpoint_sha,
        "readback_sha256": on_checkpoint_sha,
        "seed": 1234,
        "source_sha256": on_source,
        "protocol_sha256": on_protocol,
        "recipe_sha256": plan.canonical_sha256(make_recipe("on")),
        "manifest_sha256": train_manifest["sha256"],
        "manifest_canonical_sha256": train_manifest["canonical_sha256"],
        "teacher_sha256": teacher["sha256"],
        "model_state_sha256": _sha_bytes(b"on-model"),
        "author_state_sha256": _sha_bytes(b"on-author"),
        "pcm_state_sha256": _sha_bytes(b"on-pcm"),
        "pcm_head_sha256": _sha_bytes(b"on-pcm-head"),
        "parameter_sha256": _sha_bytes(b"on-parameters"),
        "buffer_sha256": _sha_bytes(b"on-buffers"),
        "state_unchanged_while_serializing": True,
        "saved_payload_verified": True,
        "rng_digest": _sha_bytes(b"on-rng"),
        "counts": {"steps_completed": 1000, "optimizer_steps": 1000, "bank_updates": 0},
        "resume_supported": False,
        "evaluation_started": False,
    }
    on_sidecar = _write_json(on_dir / "checkpoints" / "step-1000.json", on_sidecar_payload)
    on_summary = _write_json(
        on_dir / "summary.json",
        {
            "status": "completed",
            "arm": "on",
            "pcm_enabled": True,
            "steps_requested": 1000,
            "steps_completed": 1000,
            "optimizer_steps": 1000,
            "episodes_loaded": 1000,
            "forwards": 1000,
            "losses": 1000,
            "backwards": 1000,
            "checkpoints_saved": 8,
            "bank_updates": 0,
            "heldout_data": False,
            "evaluation_started": False,
            "seed": 1234,
            "device": "xpu",
            "source_sha256": on_source,
            "protocol_sha256": on_protocol,
        },
    )
    on_input = _write_json(
        on_dir / "input-integrity.json",
        {
            "plan_sha256": on_plan,
            "source_sha256": on_source,
            "protocol_sha256": on_protocol,
            "archives_verified": 1000,
        },
    )
    on_source_integrity = _write_json(
        on_dir / "source-integrity.json",
        {
            "sources_unchanged": True,
            "upstream_unchanged": True,
            "legacy_v3_unchanged": True,
            "pcm_source_unchanged": True,
            "projector_source_unchanged": True,
            "ancestor_sources_unchanged": True,
            "protected_inputs_unchanged": True,
        },
    )
    on_safety = _write_json(
        on_dir / "execution-safety.json",
        {
            "max_bytes": plan.MAX_BYTES,
            "metrics": {"max_memory_allocated": 100, "max_memory_reserved": 200},
        },
    )
    on_run_record = _write_json(
        on_dir / "run-record.json",
        {
            "schema": "pmcr-joint-softmax-occupancy-run-v1",
            "status": "completed",
            "arm": "on",
            "steps": 1000,
            "seed": 1234,
            "metadata_verified": True,
            "retry_performed": False,
            "resume_supported": False,
            "auto_restart": False,
            "automatic_comparison": False,
            "heldout_data": False,
            "evaluation_started": False,
            "plan_sha256": on_plan,
            "source_sha256": on_source,
            "protocol_sha256": on_protocol,
            "out": str(on_dir.resolve()),
            "finished_utc": FINISHED,
            "checkpoints": list(plan.CHECKPOINT_STEPS),
            "checkpoint_verification": [
                {
                    "step": step,
                    "checkpoint_sha256": on_checkpoint_sha if step == 1000 else _sha_bytes(f"cp-{step}".encode()),
                    "sidecar_sha256": _sha_file(on_sidecar) if step == 1000 else _sha_bytes(f"sc-{step}".encode()),
                }
                for step in plan.CHECKPOINT_STEPS
            ],
            "initial_state": dict(initial_state),
        },
    )

    off_sidecar_payload = {
        "schema": "pmcr-paired-gt-checkpoint-sidecar-v1",
        "arm": "off",
        "pcm_enabled": False,
        "step": 1000,
        "checkpoint_path": str(off_checkpoint.resolve()),
        "checkpoint_sha256": off_checkpoint_sha,
        "readback_sha256": off_checkpoint_sha,
        "seed": 1234,
        "source_sha256": off_source,
        "protocol_sha256": off_protocol,
        "recipe_sha256": plan.canonical_sha256(make_recipe("off")),
        "manifest_sha256": train_manifest["sha256"],
        "manifest_canonical_sha256": train_manifest["canonical_sha256"],
        "teacher_sha256": teacher["sha256"],
        "model_state_sha256": _sha_bytes(b"off-model"),
        "author_state_sha256": _sha_bytes(b"off-author"),
        "pcm_state_sha256": None,
        "pcm_head_sha256": None,
        "parameter_sha256": _sha_bytes(b"off-parameters"),
        "buffer_sha256": _sha_bytes(b"off-buffers"),
        "state_unchanged_while_serializing": True,
        "saved_payload_verified": True,
        "rng_digest": _sha_bytes(b"off-rng"),
        "counts": {"steps_completed": 1000, "optimizer_steps": 1000, "bank_updates": 0},
        "resume_supported": False,
        "evaluation_started": False,
    }
    off_sidecar = _write_json(off_dir / "checkpoints" / "step-1000.json", off_sidecar_payload)
    off_summary = _write_json(
        off_dir / "summary.json",
        {
            "schema": "pmcr-paired-gt-arm-summary-v1",
            "status": "completed",
            "arm": "off",
            "pcm_enabled": False,
            "steps_requested": 1000,
            "steps_completed": 1000,
            "optimizer_steps": 1000,
            "bank_updates": 0,
            "checkpoints_saved": 8,
            "checkpoints": [f"step-{step:04d}.pt" for step in plan.CHECKPOINT_STEPS],
            "heldout_data": False,
            "evaluation_started": False,
            "resume_supported": False,
            "seed": 1234,
            "device": "xpu",
            "source_sha256": off_source,
            "protocol_sha256": off_protocol,
        },
    )
    off_input = _write_json(
        off_dir / "input-integrity.json",
        {
            "plan_sha256": off_plan,
            "source_sha256": off_source,
            "protocol_sha256": off_protocol,
            "archives_verified": 1000,
        },
    )
    off_source_integrity = _write_json(
        off_dir / "source-integrity.json",
        {"sources_unchanged": True, "upstream_unchanged": True},
    )
    off_safety = _write_json(
        off_dir / "execution-safety.json",
        {
            "max_bytes": plan.MAX_BYTES,
            "metrics": {"max_memory_allocated": 100, "max_memory_reserved": 200},
        },
    )

    static_artifacts = {
        str(eval_manifest["path"].resolve()): eval_manifest["sha256"],
        # The on terminal bytes are deliberately not static; they are resolved
        # only by the gate after operator-attested process termination.
        str(off_summary.resolve()): _sha_file(off_summary),
        str(off_recipe.resolve()): _sha_file(off_recipe),
        str(off_input.resolve()): _sha_file(off_input),
        str(off_source_integrity.resolve()): _sha_file(off_source_integrity),
        str(off_safety.resolve()): _sha_file(off_safety),
        str(off_checkpoint.resolve()): off_checkpoint_sha,
        str(off_sidecar.resolve()): _sha_file(off_sidecar),
    }
    # The on checkpoint is deliberately not static: its bytes are resolved at
    # the gate after terminal completion.
    on = {
        "experiment": "joint-softmax-occupancy-v1",
        "run_dir": str(on_dir.resolve()),
        "run_record": str(on_run_record.resolve()),
        "recipe": str(on_recipe.resolve()),
        "summary": str(on_summary.resolve()),
        "source_integrity": str(on_source_integrity.resolve()),
        "input_integrity": str(on_input.resolve()),
        "execution_safety": str(on_safety.resolve()),
        "checkpoint": str(on_checkpoint.resolve()),
        "sidecar": str(on_sidecar.resolve()),
        "checkpoint_step": 1000,
        "checkpoint_steps": list(plan.CHECKPOINT_STEPS),
        "format": plan.CHECKPOINT_FORMAT,
        "content_identity": "resolved_at_gate",
        "required_run_record_plan_sha256": on_plan,
        "required_source_sha256": on_source,
        "required_protocol_sha256": on_protocol,
        "required_status": "completed",
        "required_arm": "on",
        "required_pcm_enabled": True,
        "forbidden_artifacts": [
            "failure.json",
            "runner-failure.json",
            "failed-state.pt",
            "failed-state.json",
            "timeout-sentinel.json",
        ],
    }
    off = {
        "experiment": "paired-gt-v1",
        "run_dir": str(off_dir.resolve()),
        "summary": str(off_summary.resolve()),
        "recipe": str(off_recipe.resolve()),
        "input_integrity": str(off_input.resolve()),
        "source_integrity": str(off_source_integrity.resolve()),
        "execution_safety": str(off_safety.resolve()),
        "checkpoint": str(off_checkpoint.resolve()),
        "sidecar": str(off_sidecar.resolve()),
        "checkpoint_step": 1000,
        "checkpoint_steps": list(plan.CHECKPOINT_STEPS),
        "format": plan.CHECKPOINT_FORMAT,
        "summary_sha256": _sha_file(off_summary),
        "recipe_sha256": _sha_file(off_recipe),
        "input_integrity_sha256": _sha_file(off_input),
        "source_integrity_sha256": _sha_file(off_source_integrity),
        "execution_safety_sha256": _sha_file(off_safety),
        "checkpoint_sha256": off_checkpoint_sha,
        "sidecar_sha256": _sha_file(off_sidecar),
        "plan_sha256": off_plan,
        "source_sha256": off_source,
        "protocol_sha256": off_protocol,
        "record_kind": "historical-summary-plus-sidecar-no-run-record",
        "forbidden_artifacts": [
            "failure.json",
            "runner-failure.json",
            "failed-state.pt",
            "failed-state.json",
            "timeout-sentinel.json",
        ],
    }
    outputs = {
        "on": {
            "dir": str((experiment_root / "runs" / "eval-on-v1").resolve()),
            "gate": str((experiment_root / "runs" / "eval-on-v1" / "gate.json").resolve()),
            "attempt": str((experiment_root / "runs" / "eval-on-v1" / "attempt.json").resolve()),
            "result": str((experiment_root / "runs" / "eval-on-v1" / "result.json").resolve()),
            "safety": str((experiment_root / "runs" / "eval-on-v1" / "safety.json").resolve()),
            "failure": str((experiment_root / "runs" / "eval-on-v1" / "failure.json").resolve()),
        },
        "off": {
            "dir": str((experiment_root / "runs" / "eval-off-v1").resolve()),
            "gate": str((experiment_root / "runs" / "eval-off-v1" / "gate.json").resolve()),
            "attempt": str((experiment_root / "runs" / "eval-off-v1" / "attempt.json").resolve()),
            "result": str((experiment_root / "runs" / "eval-off-v1" / "result.json").resolve()),
            "safety": str((experiment_root / "runs" / "eval-off-v1" / "safety.json").resolve()),
            "failure": str((experiment_root / "runs" / "eval-off-v1" / "failure.json").resolve()),
        },
        "pair": {
            "dir": str((experiment_root / "runs" / "pair-v1").resolve()),
            "result": str((experiment_root / "runs" / "pair-v1" / "paired-result.json").resolve()),
        },
    }
    plan_doc = {
        "schema": plan.PLAN_SCHEMA,
        "experiment": "fixed-terminal-eval-v1",
        "status": "source-bound-endpoint-locked",
        "freeze_authority": "main",
        "design": {
            "kind": "synthetic-test-plan",
            "preregistration": False,
            "untouched_or_pristine": False,
            "heldout_previously_exposed": True,
            "development_set": True,
            "independent_generalization": False,
            "automatic_selection": False,
            "success_threshold": None,
            "causal_claim": False,
            "trigger": "terminal success only",
        },
        "estimand": {
            "name": "paired-terminal-on-minus-off-p3-volume-dice",
            "contrast": "on_minus_off",
            "endpoint_step": 1000,
            "metric": "P3 volume Dice",
            "unit": "patient",
            "patients": ["1", "2", "3", "5"],
            "patient_count": 4,
            "aggregate": "arithmetic_mean_of_paired_patient_differences",
            "slice_weights": "none",
            "independent_subjects": 4,
            "success_threshold": None,
            "confidence_interval": None,
            "p_value": None,
            "causal_claim": False,
        },
        "source_root": str(source_root.resolve()),
        "experiment_root": str(experiment_root.resolve()),
        "sources": {
            "sources/source.py": _sha_file(source_root / "sources" / "source.py"),
        },
        "static_artifacts": static_artifacts,
        "runtime": {
            "required_interpreter": plan.REQUIRED_INTERPRETER,
            "required_prefix": str(Path(plan.REQUIRED_INTERPRETER).parent.parent.resolve()),
            "python_version": plan.REQUIRED_PYTHON,
            "python_implementation": "cpython",
            "required_torch_version": plan.REQUIRED_TORCH,
            "device": "xpu",
            "no_cpu_fallback": True,
            "enforced_before_output": True,
        },
        "safety": {
            "max_bytes": plan.MAX_BYTES,
            "checks": ["max_memory_allocated", "max_memory_reserved"],
            "scope": "synthetic",
            "deadline_required": True,
            "deadline_timezone": "UTC",
            "deadline_default": None,
            "retry": "none",
            "resume": False,
            "auto_restart": False,
            "method_fallback": "none",
            "checkpoint_selection": False,
            "threshold_selection": False,
            "output_reuse": False,
            "exclusive_output": True,
        },
        "evaluation": {
            "manifest": str(eval_manifest["path"].resolve()),
            "manifest_sha256": eval_manifest["sha256"],
            "manifest_canonical_sha256": eval_manifest["canonical_sha256"],
            "archive_mapping_sha256": eval_manifest["mapping_sha256"],
            "episode_count": 4,
            "patient_count": 4,
            "query_patients": ["1", "2", "3", "5"],
            "support_id": "8",
            "novel_class": 2,
            "protocol": plan.EVAL_PROTOCOL,
            "evaluator": "equation_pmcr.runner.evaluate_episodes",
            "model_forward_kwargs": {"isval": True, "val_wsize": 2},
            "forward_kwargs_source": "existing evaluator control",
            "class_id_source": "manifest metadata",
            "target_usage": "metrics_only_after_prediction",
            "target_passed_to_model": False,
            "labels_passed_to_calibration": False,
            "augmentation": False,
            "test_time_augmentation": False,
            "prediction_contract": "argmax",
            "volume_accumulation": "summed TP/FP/FN per patient",
            "slice_level_independence_claim": False,
        },
        "ancestors": {
            "occupancy": {
                "manifest": dict(train_manifest),
                "plan_sha256": on_plan,
                "source_sha256": on_source,
                "protocol_sha256": on_protocol,
                "choices": _choices(),
                "protocol_values": _protocol_values(),
                "attention_adaptation": attention,
                "pcm_implementation": pcm_impl,
                "projector_implementation": projector_impl,
                "projector_installation": projector_installation,
                "teacher": teacher,
                "coco": coco,
                "initialization": initialization,
                "seed": 1234,
                "steps": 1000,
                "checkpoint_steps": list(plan.CHECKPOINT_STEPS),
            },
            "legacy_off": {
                "plan_sha256": off_plan,
                "protocol_sha256": off_protocol,
                "frozen_plan_v3_plan_sha256": off_plan,
                "frozen_plan_v3_protocol_sha256": off_protocol,
            },
        },
        "model_construction": {
            "choices": _choices(),
            "protocol_values": _protocol_values(),
            "attention_adaptation": attention,
            "pcm_implementation": pcm_impl,
            "projector_implementation": projector_impl,
            "projector_installation": projector_installation,
            "teacher": teacher,
            "coco": coco,
            "initialization": initialization,
            "seed": 1234,
            "steps": 1000,
            "checkpoint_steps": list(plan.CHECKPOINT_STEPS),
            "on_architecture_only_for_restore": True,
            "off_architecture_only_for_restore": True,
        },
        "on": on,
        "off": off,
        "attestation": {
            "path": str((experiment_root / "terminal-attestation.json").resolve()),
            "schema": plan.ATTESTATION_SCHEMA,
            "required_process_termination": {
                "process_exited": True,
                "exit_code": 0,
                "no_training_process_running": True,
            },
            "required_scope": "terminal-on-and-historical-off",
            "policy": "explicit operator attestation",
        },
        "comparator_equivalence": {
            "policy": "fail_closed_no_paired_claim",
            "required_matches": ["synthetic"],
            "expected_intervention_differences": ["pcm_enabled"],
        },
        "outputs": outputs,
        "attestation_path": str((experiment_root / "terminal-attestation.json").resolve()),
        "limitations": ["synthetic test fixture"],
    }
    plan_doc["plan_sha256"] = plan.plan_sha256(plan_doc)
    attestation = _attestation(plan_doc)
    _write_json(Path(plan_doc["attestation_path"]), attestation)
    return {
        "root": source_root,
        "experiment_root": experiment_root,
        "plan": plan_doc,
        "on_dir": on_dir,
        "off_dir": off_dir,
        "eval_dir": eval_dir,
        "eval_manifest_path": eval_manifest["path"],
    }


def _write_eval_manifest(eval_dir: Path) -> dict:
    eval_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, patient in enumerate(("1", "2", "3", "5")):
        support = np.zeros((3, 3, 4, 4), dtype=np.float32)
        support[:, :, 1, 1] = 1.0
        query = np.zeros((1, 3, 4, 4), dtype=np.float32)
        mask = np.zeros((3, 4, 4), dtype=np.uint8)
        mask[:, 1, 1] = 1
        target = np.zeros((1, 4, 4), dtype=np.int64)
        target[0, 1, 1] = 1
        path = eval_dir / f"{index:04d}_{patient}.npz"
        np.savez(path, support=support, query=query, mask=mask, target=target)
        raw = path.read_bytes()
        records.append(
            {
                "index": index,
                "path": path.name,
                "sha256": _sha_bytes(raw),
                "bytes": len(raw),
                "support_patient": "8",
                "query_patient": patient,
                "class_id": 2,
                "support_z": [0, 1, 2],
                "query_slice": 0,
                "query_part": 0,
                "query_z_min": 0,
                "query_z_max": 0,
                "roi_inclusive": [0, 0],
                "target_positive_pixels": 1,
            }
        )
    manifest = {
        "schema": "pmcr-evaluation-episodes-v1",
        "protocol": plan.EVAL_PROTOCOL,
        "novel_class": 2,
        "input_size": 256,
        "z_margin": 0,
        "num_organs": 4,
        "count": len(records),
        "split": {
            "fold": 0,
            "train_ids": [str(value) for value in range(10, 25)],
            "query_ids": ["1", "2", "3", "5"],
            "support_id": "8",
            "train_classes": [1, 3, 4],
            "novel_classes": [2],
            "num_organs": 4,
        },
        "episodes": records,
        "records": records,
    }
    path = _write_json(eval_dir / "manifest.json", manifest)
    raw = path.read_bytes()
    return {
        "path": path,
        "sha256": _sha_bytes(raw),
        "canonical_sha256": plan.canonical_sha256(manifest),
        "mapping_sha256": plan.canonical_sha256(records),
    }


def _attestation(plan_doc: dict) -> dict:
    on_hashes = {
        "run_record_sha256": _sha_file(Path(plan_doc["on"]["run_record"])),
        "recipe_sha256": _sha_file(Path(plan_doc["on"]["recipe"])),
        "summary_sha256": _sha_file(Path(plan_doc["on"]["summary"])),
        "source_integrity_sha256": _sha_file(Path(plan_doc["on"]["source_integrity"])),
        "input_integrity_sha256": _sha_file(Path(plan_doc["on"]["input_integrity"])),
        "execution_safety_sha256": _sha_file(Path(plan_doc["on"]["execution_safety"])),
        "checkpoint_sha256": _sha_file(Path(plan_doc["on"]["checkpoint"])),
        "sidecar_sha256": _sha_file(Path(plan_doc["on"]["sidecar"])),
    }
    off_hashes = {
        "summary_sha256": _sha_file(Path(plan_doc["off"]["summary"])),
        "recipe_sha256": _sha_file(Path(plan_doc["off"]["recipe"])),
        "input_integrity_sha256": _sha_file(Path(plan_doc["off"]["input_integrity"])),
        "source_integrity_sha256": _sha_file(Path(plan_doc["off"]["source_integrity"])),
        "execution_safety_sha256": _sha_file(Path(plan_doc["off"]["execution_safety"])),
        "checkpoint_sha256": _sha_file(Path(plan_doc["off"]["checkpoint"])),
        "sidecar_sha256": _sha_file(Path(plan_doc["off"]["sidecar"])),
        "historical_terminal": True,
    }
    return {
        "schema": plan.ATTESTATION_SCHEMA,
        "experiment": "fixed-terminal-eval-v1",
        "scope": "terminal-on-and-historical-off",
        "operator": "synthetic-test-operator",
        "attested_utc": ATTESTED,
        "training_process": {
            "process_exited": True,
            "exit_code": 0,
            "no_training_process_running": True,
        },
        "on": on_hashes,
        "off": off_hashes,
        "policy": {
            "one_evaluation_per_arm": True,
            "retries": 0,
            "resume": False,
            "method_fallback": False,
            "checkpoint_selection": False,
            "threshold_selection": False,
        },
        "notes": "synthetic",
    }


class FakeXPU:
    def __init__(self, available=True, count=1):
        self._available = available
        self._count = count

    def is_available(self):
        return self._available

    def device_count(self):
        return self._count


class FakeTorch:
    def __init__(self, version=plan.REQUIRED_TORCH, available=True):
        self.__version__ = version
        self.xpu = FakeXPU(available=available)


class FakeAllocator:
    def __init__(self, payload):
        self.payload = payload

    def stats(self):
        return dict(self.payload)


class FakeGuard:
    def __init__(self, deadline, *, max_bytes):
        self.max_bytes = max_bytes
        self.checks = 0
        self.last_metrics = {
            "memory_allocated": 10,
            "memory_reserved": 20,
            "max_memory_allocated": 30,
            "max_memory_reserved": 40,
        }
        self.last_stage = None
        self.last_step = None

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        return dict(self.last_metrics)


class TinyEvalModel(torch.nn.Module):
    def __init__(self, pcm_enabled=False, call_pcm=False, mutate_rng=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.pcm = TinyPCM() if pcm_enabled else None
        self.crr = None
        self.call_pcm = call_pcm
        self.mutate_rng = mutate_rng
        self.last_call = None

    def forward(self, support, query, mask, *, class_id, isval, val_wsize):
        self.last_call = {
            "class_id": class_id,
            "isval": isval,
            "val_wsize": val_wsize,
        }
        if self.call_pcm and self.pcm is not None:
            self.pcm(query)
        if self.mutate_rng:
            torch.rand(1, device=query.device)
        return {"logits": torch.zeros((1, 2, query.shape[-2], query.shape[-1]), device=query.device)}


class TinyPCM(torch.nn.Module):
    def forward(self, x):
        return x.sum()


class TinyCheckpointModel(torch.nn.Module):
    def __init__(self, pcm_enabled=False):
        super().__init__()
        self.author = torch.nn.Linear(2, 2)
        self.pcm = torch.nn.Linear(2, 2) if pcm_enabled else None

    def export_upstream_state(self):
        return self.author.state_dict()


def _payload(plan_doc: dict, arm: str, model: TinyCheckpointModel, recipe: dict) -> tuple[dict, dict]:
    model_state = model.state_dict()
    upstream = model.export_upstream_state()
    pcm = model.pcm.state_dict() if model.pcm is not None else None
    verification = {
        "model_state_sha256": loader.state_dict_sha256(model_state),
        "author_state_sha256": loader.state_dict_sha256(upstream),
        "pcm_state_sha256": loader.state_dict_sha256(pcm) if pcm is not None else None,
        "pcm_head_sha256": loader.named_parameter_state_sha256(model.pcm),
        "parameter_sha256": loader.state_dict_sha256(
            {name: value for name, value in model.named_parameters()}
        ),
        "buffer_sha256": loader.state_dict_sha256(
            {name: value for name, value in model.named_buffers()}
        ),
        "state_before_sha256": loader.state_dict_sha256(model_state),
        "state_after_sha256": loader.state_dict_sha256(model_state),
        "state_unchanged_while_serializing": True,
    }
    config = {
        "arm": arm,
        "pcm_enabled": arm == "on",
        "seed": 1234,
        "steps": 1000,
        "device": "xpu",
        "plan_sha256": plan_doc[arm].get("required_run_record_plan_sha256")
        or plan_doc[arm]["plan_sha256"],
    }
    payload = {
        "format": plan.CHECKPOINT_FORMAT,
        "arm": arm,
        "pcm_enabled": arm == "on",
        "step": 1000,
        "next_episode_index": 1000,
        "next_episode_path": None,
        "next_episode_sha256": None,
        "seed": 1234,
        "config": config,
        "recipe": recipe,
        "recipe_sha256": plan.canonical_sha256(recipe),
        "manifest": {
            "sha256": plan_doc["ancestors"]["occupancy"]["manifest"]["sha256"],
            "canonical_sha256": plan_doc["ancestors"]["occupancy"]["manifest"]["canonical_sha256"],
        },
        "teacher": {"sha256": plan_doc["model_construction"]["teacher"]["sha256"]},
        "coco": {"sha256": plan_doc["model_construction"]["coco"]["sha256"]},
        "source_sha256": plan_doc[arm].get("required_source_sha256")
        or plan_doc[arm]["source_sha256"],
        "protocol_sha256": plan_doc[arm].get("required_protocol_sha256")
        or plan_doc[arm]["protocol_sha256"],
        "model": model_state,
        "upstream_model": upstream,
        "pcm_model": pcm,
        "optimizer": {},
        "scheduler": {},
        "rng": {},
        "rng_digest": _sha_bytes(b"rng"),
        "counts": {
            "steps_completed": 1000,
            "optimizer_steps": 1000,
            "forwards": 1000,
            "losses": 1000,
            "backwards": 1000,
            "bank_updates": 0,
        },
        "state_verification": verification,
        "resume_supported": False,
        "evaluation_started": False,
    }
    sidecar = {
        **verification,
        "checkpoint_sha256": _sha_bytes(b"placeholder"),
        "recipe_sha256": payload["recipe_sha256"],
    }
    return payload, sidecar


LIVE_PROJECTOR_SHA256 = _sha_file(plan.OCCUPANCY_PROJECTOR)


def _live_projector_plan(fixture: dict) -> dict:
    """Bind a synthetic plan's projector source hash to the live module."""
    doc = json.loads(json.dumps(fixture["plan"]))
    for block in (doc["model_construction"], doc["ancestors"]["occupancy"]):
        block["projector_implementation"]["sha256"] = LIVE_PROJECTOR_SHA256
    doc["plan_sha256"] = plan.plan_sha256(doc)
    return doc


def _synthetic_paper_pcm():
    """Build the real ``PaperPCM`` with deterministic state for the factory."""
    from equation_pmcr import pcm as pcm_module
    from equation_pmcr import transport

    def outer_product(cost, row, col, mu):
        del cost, mu
        return row[:, None] * col[None, :]

    pcm = pcm_module.PaperPCM(
        channels=4,
        prototypes=2,
        heads=2,
        mu=0.1,
        normalizer=pcm_module.softmax_dot_mean,
        head_initializer=pcm_module.torch_default_head_initializer,
        svd_fn=pcm_module.native_svd,
        transport_solver=outer_product,
        transport_for_loss=transport.transport_identity,
    )
    with torch.no_grad():
        for parameter in pcm.parameters():
            parameter.fill_(0.5)
    return pcm


class SyntheticProductionBridge(torch.nn.Module):
    """Stand-in for the real ``EncoderEquationBridge`` PCM/projector bindings."""

    def __init__(self, pcm):
        super().__init__()
        from equation_pmcr.model import nearest_mask_projector

        if pcm is not None:
            self.pcm = pcm
        self.crr = None
        self.mask_projector = nearest_mask_projector
        self.mask_projector_name = nearest_mask_projector.__name__

    @property
    def compatibility(self):
        return {
            "mask_projector": self.mask_projector_name,
            "mask_projector_mode": (
                "nearest" if self.mask_projector_name == "nearest" else "custom"
            ),
        }


class SyntheticProductionModel(torch.nn.Module):
    """Tiny CPU model exposing the real factory/PCM/projector surface."""

    def __init__(self, pcm=None):
        super().__init__()
        self.bridge = SyntheticProductionBridge(pcm)
        self.compatibility = {
            "mask_projector": "nearest_mask_projector",
            "mask_projector_mode": "custom",
        }
        self.author = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.register_buffer("episodes_seen", torch.zeros(1))
        self.crr = None
        self.forward_calls = 0

    @property
    def encoder_bridge(self):
        return self.bridge

    @property
    def pcm(self):
        return getattr(self.bridge, "pcm", None)

    def export_upstream_state(self):
        return {"author": self.author}

    def forward(self, support, query, mask, *, isval, val_wsize):
        del support, mask, isval, val_wsize
        self.forward_calls += 1
        return {
            "logits": torch.zeros(
                (1, 2, query.shape[-2], query.shape[-1]), device=query.device
            )
        }


def _recording_factory(calls):
    """Fake ``equation_pmcr.factory.build_model`` recording the real call."""

    def build_model(choices, protocol, **kwargs):
        calls.append(
            {"choices": choices, "protocol": protocol, "kwargs": dict(kwargs)}
        )
        pcm = _synthetic_paper_pcm() if kwargs.get("pcm_enabled") else None
        return SyntheticProductionModel(pcm)

    return build_model


def _write_production_payload(doc: dict, model) -> tuple[dict, dict]:
    """Save a synthetic payload and sidecar on the plan's on-arm paths."""
    recipe = _read_json(Path(doc["on"]["recipe"]))
    payload, sidecar = _payload(doc, "on", model, recipe)
    checkpoint = Path(doc["on"]["checkpoint"])
    torch.save(payload, checkpoint)
    sidecar["checkpoint_sha256"] = _sha_file(checkpoint)
    sidecar["recipe_sha256"] = payload["recipe_sha256"]
    _write_json(Path(doc["on"]["sidecar"]), sidecar)
    return payload, sidecar


class FakeXpuRuntime:
    """Evaluation-only ``torch.xpu`` stand-in; never reaches a device."""

    def __init__(self):
        self.states = [torch.get_rng_state().clone()]

    def is_available(self):
        return True

    def device_count(self):
        return 1

    def reset_peak_memory_stats(self):
        return None

    def get_rng_state_all(self):
        return [state.clone() for state in self.states]

    def set_rng_state_all(self, states):
        self.states = [state.clone() for state in states]


class PlanTests(unittest.TestCase):
    def test_plan_verification_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = fixture["plan"]
            verified = plan.verify_plan_document(doc)
            self.assertEqual(verified["plan_sha256"], doc["plan_sha256"])

            # Source tamper.
            source = fixture["root"] / "sources" / "source.py"
            source.write_text("source = 2\n", encoding="utf-8")
            with self.assertRaises(plan.PlanError):
                plan.verify_plan_document(doc)

    def test_static_and_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            manifest = fixture["eval_manifest_path"]
            manifest.write_bytes(manifest.read_bytes() + b"\n")
            with self.assertRaises(plan.PlanError):
                plan.verify_plan_document(fixture["plan"])

    def test_design_tamper_after_rehash(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = json.loads(json.dumps(fixture["plan"]))
            doc["estimand"]["success_threshold"] = 0.5
            doc["plan_sha256"] = plan.plan_sha256(doc)
            with self.assertRaises(plan.PlanError):
                plan.verify_plan_document(doc)

    def test_ancestor_and_endpoint_tamper_after_rehash(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            for mutate in (
                lambda doc: doc["model_construction"]["choices"].update({"normalizer": "l1-dot-mean"}),
                lambda doc: doc["on"].update({"required_source_sha256": _sha_bytes(b"other-source")}),
                lambda doc: doc["off"].update({"protocol_sha256": _sha_bytes(b"other-protocol")}),
            ):
                with self.subTest(mutate=mutate):
                    doc = json.loads(json.dumps(fixture["plan"]))
                    mutate(doc)
                    doc["plan_sha256"] = plan.plan_sha256(doc)
                    with self.assertRaises(plan.PlanError):
                        plan.verify_plan_document(doc)

    def test_write_plan_exclusive_and_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            target = Path(fixture["experiment_root"]) / "frozen-plan.json"
            plan.write_plan_exclusive(target, fixture["plan"], experiment_root=fixture["experiment_root"])
            with self.assertRaises(FileExistsError):
                plan.write_plan_exclusive(target, fixture["plan"], experiment_root=fixture["experiment_root"])
            outside = Path(temp) / "outside.json"
            with self.assertRaises(plan.PlanError):
                plan.write_plan_exclusive(outside, fixture["plan"], experiment_root=fixture["experiment_root"])


class GateTests(unittest.TestCase):
    def test_gate_accepts_complete_terminal(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            report = gate.run_gate(
                fixture["plan"],
                attestation_path=fixture["plan"]["attestation_path"],
                require_runtime=False,
                now=NOW,
                verify_archives=True,
            )
            self.assertTrue(report["ready_for_evaluation"])
            self.assertEqual(report["on"]["record_kind"], "completed-run-record")
            self.assertEqual(report["off"]["record_kind"], "historical-summary-recipe-integrity-sidecar")
            self.assertEqual(report["equivalence"]["status"], "matched")

    def test_real_completed_occupancy_gate_uses_actual_output_directory(self):
        document = plan.build_plan()
        self.assertEqual(
            Path(document["on"]["run_dir"]).resolve(),
            (plan.OCCUPANCY_DIR / "runs" / "on").resolve(),
        )
        for key in gate.ON_FILE_KEYS:
            self.assertTrue(Path(document["on"][key]).is_file(), key)

        on_hashes = {
            f"{key}_sha256": _sha_file(Path(document["on"][key]))
            for key in gate.ON_FILE_KEYS
        }
        off_hashes = {
            f"{key}_sha256": _sha_file(Path(document["off"][key]))
            for key in gate.OFF_FILE_KEYS
        }
        off_hashes["historical_terminal"] = True
        finished = datetime.fromisoformat(
            _read_json(Path(document["on"]["run_record"]))["finished_utc"]
        )
        attested = finished + timedelta(minutes=1)
        attestation = {
            "attested_utc": attested.isoformat(),
            "document": {"on": on_hashes, "off": off_hashes},
        }
        on = gate.verify_on_terminal(document, attestation, now=attested)
        off = gate.verify_off_terminal(document, attestation)
        equivalence = gate.verify_equivalence(document, on, off)
        self.assertEqual(on["record_kind"], "completed-run-record")
        self.assertEqual(off["record_kind"], "historical-summary-recipe-integrity-sidecar")
        self.assertEqual(equivalence["status"], "matched")

    def test_gate_rejects_non_exited_attestation(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            attestation = _attestation(fixture["plan"])
            attestation["training_process"]["process_exited"] = False
            path = Path(fixture["plan"]["attestation_path"])
            _write_json(path, attestation)
            with self.assertRaises(gate.AttestationError):
                gate.run_gate(fixture["plan"], require_runtime=False, now=NOW)

    def test_gate_rejects_failed_incomplete_wrong_plan_or_checkpoint(self):
        mutations = [
            ("run-record", lambda value: value.update({"status": "failed"}), gate.TerminalError),
            (
                "summary",
                lambda value: value.update({"steps_completed": 999}),
                gate.TerminalError,
            ),
            (
                "run-record-plan",
                lambda value: value.update({"plan_sha256": _sha_bytes(b"wrong-plan")}),
                gate.TerminalError,
            ),
            (
                "sidecar-step",
                lambda value: value.update({"step": 999}),
                gate.TerminalError,
            ),
        ]
        for label, mutate, expected in mutations:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp:
                fixture = _fixture(Path(temp))
                target = (
                    Path(fixture["plan"]["on"]["run_record"])
                    if label in ("run-record", "run-record-plan")
                    else Path(fixture["plan"]["on"]["summary"])
                    if label == "summary"
                    else Path(fixture["plan"]["on"]["sidecar"])
                )
                value = _read_json(target)
                mutate(value)
                _write_json(target, value)
                _write_json(Path(fixture["plan"]["attestation_path"]), _attestation(fixture["plan"]))
                with self.assertRaises(expected):
                    gate.run_gate(fixture["plan"], require_runtime=False, now=NOW)

    def test_gate_rejects_wrong_checkpoint_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            checkpoint = Path(fixture["plan"]["on"]["checkpoint"])
            checkpoint.write_bytes(checkpoint.read_bytes() + b"x")
            _write_json(Path(fixture["plan"]["attestation_path"]), _attestation(fixture["plan"]))
            with self.assertRaises(gate.TerminalError):
                gate.run_gate(fixture["plan"], require_runtime=False, now=NOW)

    def test_gate_rejects_forbidden_failure_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            _write_json(Path(fixture["plan"]["on"]["run_dir"]) / "failure.json", {"status": "failed"})
            _write_json(Path(fixture["plan"]["attestation_path"]), _attestation(fixture["plan"]))
            with self.assertRaises(gate.TerminalError):
                gate.run_gate(fixture["plan"], require_runtime=False, now=NOW)

    def test_compare_required_rejects_missing_or_null_values(self):
        observed = {}
        for label, on_value, off_value in (
            ("both-missing", None, None),
            ("on-missing", None, _sha_bytes(b"present")),
            ("off-missing", _sha_bytes(b"present"), None),
            ("both-present-mismatched", _sha_bytes(b"on"), _sha_bytes(b"off")),
        ):
            with self.subTest(label=label), self.assertRaises(gate.EquivalenceError):
                gate._compare_required(label, on_value, off_value, observed)
        self.assertEqual(observed, {})

    def test_equivalence_matching_and_mismatching_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            attestation = gate.verify_attestation(
                fixture["plan"], now=NOW
            )
            on = gate.verify_on_terminal(fixture["plan"], attestation, now=NOW)
            off = gate.verify_off_terminal(fixture["plan"], attestation)
            matched = gate.verify_equivalence(fixture["plan"], on, off)
            self.assertEqual(matched["status"], "matched")

            for field, mutate in (
                ("teacher", lambda recipe: recipe["teacher"].update({"state_sha256": _sha_bytes(b"wrong-teacher")})),
                ("stream", lambda recipe: recipe.update({"episode_bindings_sha256": _sha_bytes(b"wrong-stream")})),
                (
                    "protocol",
                    lambda recipe: recipe["protocol"]["protocol"].update({"ot_iterations": 99}),
                ),
            ):
                with self.subTest(field=field):
                    on_copy = json.loads(json.dumps(on))
                    off_copy = json.loads(json.dumps(off))
                    mutate(off_copy["recipe"])
                    with self.assertRaises(gate.EquivalenceError):
                        gate.verify_equivalence(fixture["plan"], on_copy, off_copy)

    def test_runtime_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            runtime = fixture["plan"]["runtime"]
            result = gate.check_runtime(
                fixture["plan"],
                executable=runtime["required_interpreter"],
                prefix=runtime["required_prefix"],
                python_version=plan.REQUIRED_PYTHON,
                implementation="cpython",
                torch_module=FakeTorch(),
                xpu_available=True,
            )
            self.assertEqual(result["torch_version"], plan.REQUIRED_TORCH)
            with self.assertRaises(gate.RuntimeGateError):
                gate.check_runtime(
                    fixture["plan"],
                    executable="/usr/bin/python3",
                    prefix=runtime["required_prefix"],
                    python_version=plan.REQUIRED_PYTHON,
                    implementation="cpython",
                    torch_module=FakeTorch(),
                )
            with self.assertRaises(gate.RuntimeGateError):
                gate.check_runtime(
                    fixture["plan"],
                    executable=runtime["required_interpreter"],
                    prefix=runtime["required_prefix"],
                    python_version=plan.REQUIRED_PYTHON,
                    implementation="cpython",
                    torch_module=FakeTorch(version="2.0.0"),
                )
            with self.assertRaises(gate.RuntimeGateError):
                gate.check_runtime(
                    fixture["plan"],
                    executable=runtime["required_interpreter"],
                    prefix=runtime["required_prefix"],
                    python_version=plan.REQUIRED_PYTHON,
                    implementation="cpython",
                    torch_module=FakeTorch(available=False),
                )

    def test_memory_guard_and_missing_stats(self):
        from equation_pmcr.safety import (
            BudgetExceededError,
            ExecutionGuard,
            MemoryStatsError,
        )

        future = NOW + timedelta(hours=1)
        guard = ExecutionGuard(
            future,
            max_bytes=plan.MAX_BYTES,
            allocator=FakeAllocator(
                {
                    "memory_allocated": 0,
                    "memory_reserved": 0,
                    "max_memory_allocated": plan.MAX_BYTES + 1,
                    "max_memory_reserved": 0,
                }
            ),
            clock=lambda: NOW,
        )
        with self.assertRaises(BudgetExceededError):
            guard("test", 0)
        missing = ExecutionGuard(
            future,
            max_bytes=plan.MAX_BYTES,
            allocator=FakeAllocator({"memory_allocated": 0}),
            clock=lambda: NOW,
        )
        with self.assertRaises(MemoryStatsError):
            missing("test", 0)

    def test_inputs_changed_after_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            before = gate.snapshot_inputs(fixture["plan"])
            archive = Path(fixture["eval_manifest_path"]).parent / "0000_1.npz"
            archive.write_bytes(archive.read_bytes() + b"x")
            with self.assertRaises(gate.InputGateError):
                gate.verify_inputs_unchanged(fixture["plan"], before)


class LoaderTests(unittest.TestCase):
    def _sidecar(self, payload, checkpoint_path, verification):
        sidecar = {
            **verification,
            "checkpoint_sha256": _sha_file(checkpoint_path),
            "recipe_sha256": payload["recipe_sha256"],
        }
        return sidecar

    def test_strict_on_roundtrip_and_key_rejections(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = fixture["plan"]
            on_recipe = _read_json(Path(doc["on"]["recipe"]))
            model = TinyCheckpointModel(pcm_enabled=True)
            payload, sidecar = _payload(doc, "on", model, on_recipe)
            checkpoint_path = Path(doc["on"]["checkpoint"])
            torch.save(payload, checkpoint_path)
            sidecar["checkpoint_sha256"] = _sha_file(checkpoint_path)
            sidecar["recipe_sha256"] = payload["recipe_sha256"]
            restored, record = loader.restore_arm(
                doc,
                "on",
                payload,
                sidecar=sidecar,
                model=model,
                allow_cpu=True,
                device="cpu",
            )
            self.assertTrue(record["state_keys_exact"])
            self.assertTrue(record["pcm_state_loaded"])
            self.assertEqual(loader.pcm_state_sha256(restored), payload["state_verification"]["pcm_state_sha256"])

            for mutation in ("missing", "extra", "format", "step", "arm"):
                with self.subTest(mutation=mutation):
                    bad = copy.deepcopy(payload)
                    if mutation == "missing":
                        bad["model"].pop(next(iter(bad["model"])))
                    elif mutation == "extra":
                        bad["extra"] = 1
                    elif mutation == "format":
                        bad["format"] = "other"
                    elif mutation == "step":
                        bad["step"] = 999
                    else:
                        bad["arm"] = "off"
                    with self.assertRaises(loader.CheckpointIntegrityError):
                        loader.validate_payload(bad, doc, "on", sidecar=sidecar)

    def test_load_payload_weights_only_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = fixture["plan"]
            on_recipe = _read_json(Path(doc["on"]["recipe"]))
            payload, _ = _payload(doc, "on", TinyCheckpointModel(pcm_enabled=True), on_recipe)
            checkpoint_path = Path(doc["on"]["checkpoint"])
            torch.save(payload, checkpoint_path)
            calls = {}

            def fake_load(path, **kwargs):
                calls["kwargs"] = dict(kwargs)
                return payload

            loaded = loader.load_payload(doc, "on", torch_load=fake_load)
            self.assertEqual(loaded["step"], 1000)
            self.assertIs(calls["kwargs"].get("weights_only"), True)

            def unsupported(path, **kwargs):
                raise TypeError("weights_only unsupported")

            with self.assertRaises(loader.CheckpointFormatError):
                loader.load_payload(doc, "on", torch_load=unsupported)

    def test_off_roundtrip_requires_no_pcm(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = fixture["plan"]
            off_recipe = _read_json(Path(doc["off"]["recipe"]))
            model = TinyCheckpointModel(pcm_enabled=False)
            payload, sidecar = _payload(doc, "off", model, off_recipe)
            checkpoint_path = Path(doc["off"]["checkpoint"])
            torch.save(payload, checkpoint_path)
            sidecar["checkpoint_sha256"] = _sha_file(checkpoint_path)
            sidecar["recipe_sha256"] = payload["recipe_sha256"]
            restored, record = loader.restore_arm(
                doc,
                "off",
                payload,
                sidecar=sidecar,
                model=model,
                allow_cpu=True,
                device="cpu",
            )
            self.assertIsNone(restored.pcm)
            self.assertFalse(record["pcm_constructed"])


class ProductionConstructionTests(unittest.TestCase):
    def test_on_construction_keeps_live_module_out_of_metadata(self):
        from equation_pmcr import factory

        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = _live_projector_plan(fixture)
            construction = doc["model_construction"]
            calls = []
            with mock.patch.object(
                factory, "build_model", side_effect=_recording_factory(calls)
            ):
                model, record = loader.build_model_for_arm(doc, "on")
                off_model, off_record = loader.build_model_for_arm(doc, "off")

            self.assertEqual(len(calls), 2)
            on_call = calls[0]["kwargs"]
            self.assertIs(on_call["pcm_enabled"], True)
            self.assertIs(on_call["crr_enabled"], False)
            self.assertIs(on_call["architecture_only_for_restore"], True)
            self.assertEqual(on_call["stage"], "gt")
            self.assertEqual(on_call["initialization_seed"], construction["seed"])
            self.assertEqual(on_call["coco_weights"], construction["coco"]["path"])
            self.assertEqual(on_call["teacher"], construction["teacher"]["path"])
            self.assertEqual(
                on_call["teacher_state_key"], construction["teacher"]["state_key"]
            )

            self.assertEqual(
                type(model.pcm).__name__, construction["pcm_implementation"]["class"]
            )
            self.assertIs(model.encoder_bridge.pcm, model.pcm)
            self.assertEqual(
                dict(model.pcm.ATTENTION_MODE), construction["attention_adaptation"]
            )
            self.assertEqual(
                model.encoder_bridge.mask_projector_name,
                construction["projector_implementation"]["installed_name"],
            )
            self.assertFalse(
                isinstance(model.encoder_bridge.mask_projector, torch.nn.Module)
            )
            self.assertEqual(
                loader.pcm_state_sha256(model),
                loader.state_dict_sha256(_synthetic_paper_pcm().state_dict()),
            )

            swap = record["swap"]
            self.assertNotIn("pcm", swap)
            self.assertIs(swap["pcm_bound_to_model"], True)
            self.assertIs(swap["pcm_serialized"], False)
            self.assertEqual(
                swap["adapted_class"], construction["pcm_implementation"]["class"]
            )
            self.assertEqual(swap["attention_mode"], construction["attention_adaptation"])

            # The real replacement helper keeps its own live-module record while
            # the loader record keeps every provenance field except that module.
            helper = loader._load_module("_fte_joint_softmax_pcm", plan.JOINT_SOFTMAX_PCM)
            probe = SyntheticProductionModel(_synthetic_paper_pcm())
            helper_record = helper.replace_paper_pcm(
                probe, initialization_seed=construction["seed"]
            )
            self.assertIs(helper_record["pcm"], probe.pcm)
            self.assertIs(probe.encoder_bridge.pcm, probe.pcm)
            self.assertEqual(
                set(swap),
                (set(helper_record) - {"pcm"})
                | {"pcm_bound_to_model", "pcm_serialized"},
            )

            projector = record["projector"]
            self.assertEqual(
                projector["installed_name"],
                construction["projector_implementation"]["installed_name"],
            )
            self.assertEqual(
                projector["source_sha256"], LIVE_PROJECTOR_SHA256
            )
            self.assertIs(projector["verification"]["callable_identity_exact"], True)
            text = json.dumps(record, allow_nan=False)
            self.assertEqual(json.loads(text), record)
            self.assertIn(construction["pcm_implementation"]["class"], text)
            self.assertIn("pmcr-occupancy-projector-installation-v1", text)
            self.assertIn("occupancy_8x8_maxpool_stride8", text)

            self.assertEqual(
                off_record, {"arm": "off", "swap": None, "projector": None}
            )
            self.assertIs(calls[1]["kwargs"]["pcm_enabled"], False)
            self.assertIsNone(off_model.pcm)
            self.assertIsNone(off_model.crr)
            self.assertEqual(json.loads(json.dumps(off_record, allow_nan=False)), off_record)


class EvaluationTests(unittest.TestCase):
    def test_unchanged_evaluator_gets_no_target_and_patient_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            model = TinyEvalModel()
            checkpoint_sha = _sha_file(Path(fixture["plan"]["on"]["checkpoint"]))
            result = evaluation.evaluate_model(
                model,
                fixture["plan"],
                "on",
                device="cpu",
                checkpoint_sha256=checkpoint_sha,
            )
            self.assertEqual(len(result["metrics"]["patients"]), 4)
            self.assertEqual(result["metrics"]["patient_count"], 4)
            self.assertFalse(result["metrics"]["slice_weighted_aggregate"])
            self.assertEqual(model.last_call["isval"], True)
            self.assertEqual(model.last_call["val_wsize"], 2)
            self.assertEqual(model.last_call["class_id"], 2)
            self.assertEqual(result["evaluation"]["target_passed_to_model"], False)
            self.assertEqual(result["evaluation"]["labels_passed_to_calibration"], False)
            self.assertNotIn("target", model.last_call)
            self.assertEqual(result["restoration"]["pcm_invoked"], 0)

            def keys(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        yield key
                        yield from keys(item)
                elif isinstance(value, list):
                    for item in value:
                        yield from keys(item)

            forbidden = {"target", "prediction", "predictions", "logits", "support", "query", "mask"}
            self.assertFalse(forbidden & set(keys(result)))

    def test_pcm_invocation_and_rng_mutation_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            checkpoint_sha = _sha_file(Path(fixture["plan"]["on"]["checkpoint"]))
            pcm_model = TinyEvalModel(pcm_enabled=True, call_pcm=True)
            with self.assertRaises(evaluation.EvaluationContractError):
                evaluation.evaluate_model(
                    pcm_model,
                    fixture["plan"],
                    "on",
                    device="cpu",
                    checkpoint_sha256=checkpoint_sha,
                )
            rng_model = TinyEvalModel(mutate_rng=True)
            with self.assertRaises(evaluation.EvaluationContractError):
                evaluation.evaluate_model(
                    rng_model,
                    fixture["plan"],
                    "on",
                    device="cpu",
                    checkpoint_sha256=checkpoint_sha,
                )

    def test_on_arm_restores_and_writes_serializable_one_shot_result(self):
        from equation_pmcr import factory

        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = _live_projector_plan(fixture)
            builds = []
            calls = {"payload": 0, "restore": 0, "evaluate": 0}
            restored = {}

            def ready_gate(*args, **kwargs):
                return {
                    "schema": "test-gate",
                    "plan_sha256": doc["plan_sha256"],
                    "ready_for_evaluation": True,
                    "equivalence": {"status": "matched"},
                    "on": {"record_kind": "run-record"},
                    "off": {"record_kind": "summary"},
                }

            def fake_load(plan_doc, arm):
                calls["payload"] += 1
                return payload

            def restore_fn(plan_doc, arm, payload_arg, sidecar):
                calls["restore"] += 1
                model, record = loader.restore_arm(
                    plan_doc,
                    arm,
                    payload_arg,
                    sidecar=sidecar,
                    device="cpu",
                    allow_cpu=True,
                )
                restored["model"] = model
                return model, record

            def fake_evaluate(
                model,
                manifest,
                *,
                device,
                protocol,
                checkpoint,
                checkpoint_metadata,
                expected_state_sha256,
                model_kwargs,
            ):
                del checkpoint
                calls["evaluate"] += 1
                self.assertTrue(Path(manifest).is_file())
                model.eval()
                cases = []
                for index, patient in enumerate(doc["evaluation"]["query_patients"]):
                    support = torch.zeros(4, 2, 2)
                    query = torch.zeros(4, 2, 2)
                    mask = torch.ones(2, 2, dtype=torch.bool)
                    model(support, query, mask, **model_kwargs)
                    self.assertEqual(model.forward_calls, index + 1)
                    cases.append(
                        {
                            "patient_id": patient,
                            "class_id": doc["evaluation"]["novel_class"],
                            "tp": 1,
                            "fp": 0,
                            "fn": 1,
                            "dice": 0.5,
                            "slices": [index],
                            "query_parts": [0],
                        }
                    )
                return {
                    "protocol": protocol,
                    "device": device,
                    "model_forward_kwargs": dict(model_kwargs),
                    "episodes": len(cases),
                    "frozen_state_sha256": expected_state_sha256,
                    "checkpoint_sha256": checkpoint_metadata["checkpoint_sha256"],
                    "split": {"support_id": doc["evaluation"]["support_id"]},
                    "volume_dice": 0.5,
                    "mean_organ_dice": 0.5,
                    "pooled_organ_dice": {"all": 0.5},
                    "tp": len(cases),
                    "fp": 0,
                    "fn": len(cases),
                    "cases": cases,
                }

            def perform(plan_doc, arm, *, output_dir, gate_report, deadline, guard):
                return evaluation.perform_arm(
                    plan_doc,
                    arm,
                    output_dir=output_dir,
                    gate_report=gate_report,
                    deadline=deadline,
                    guard=guard,
                    load_payload_fn=fake_load,
                    restore_fn=restore_fn,
                    evaluate_fn=fake_evaluate,
                )

            with mock.patch.object(
                factory, "build_model", side_effect=_recording_factory(builds)
            ):
                reference, _ = loader.build_model_for_arm(doc, "on")
                payload, _ = _write_production_payload(doc, reference)
                with mock.patch.object(torch, "xpu", FakeXpuRuntime()):
                    code, result = evaluation.execute_arm(
                        doc,
                        "on",
                        deadline_utc=DEADLINE,
                        now=NOW,
                        gate_fn=ready_gate,
                        perform_fn=perform,
                        guard_factory=FakeGuard,
                    )

            episodes = len(doc["evaluation"]["query_patients"])
            self.assertEqual(code, 0)
            self.assertEqual(calls, {"payload": 1, "restore": 1, "evaluate": 1})
            self.assertEqual(len(builds), 2)
            self.assertIsNot(restored["model"], reference)
            self.assertEqual(restored["model"].forward_calls, episodes)

            output = Path(doc["outputs"]["on"]["dir"])
            self.assertFalse((output / "failure.json").exists())
            self.assertTrue((output / "result.json").is_file())
            written = _read_json(output / "result.json")
            self.assertEqual(written, json.loads(json.dumps(result, allow_nan=False)))
            self.assertEqual(written["status"], "completed")
            self.assertEqual(written["evaluation"]["episodes"], episodes)
            self.assertEqual(len(written["metrics"]["patients"]), episodes)
            self.assertIs(written["restoration"]["pcm_constructed"], True)
            self.assertEqual(written["restoration"]["pcm_invoked"], 0)
            swap = written["restoration"]["construction"]["swap"]
            self.assertNotIn("pcm", swap)
            self.assertIs(swap["pcm_bound_to_model"], True)
            self.assertIs(swap["pcm_serialized"], False)
            self.assertEqual(
                swap["adapted_class"],
                doc["model_construction"]["pcm_implementation"]["class"],
            )
            projector = written["restoration"]["construction"]["projector"]
            self.assertIs(projector["verification"]["callable_identity_exact"], True)
            self.assertTrue((output / "attempt.json").is_file())
            attempt = _read_json(output / "attempt.json")
            self.assertIs(attempt["policy"]["one_evaluation_per_arm"], True)
            self.assertEqual(attempt["policy"]["retries"], 0)
            self.assertIs(written["safety"]["retry_performed"], False)

    def test_execute_arm_fails_before_output_and_never_retries(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            output = Path(fixture["plan"]["outputs"]["on"]["dir"])
            calls = {"gate": 0, "perform": 0}

            def bad_gate(*args, **kwargs):
                calls["gate"] += 1
                raise gate.GateError("synthetic gate failure")

            with self.assertRaises(gate.GateError):
                evaluation.execute_arm(
                    fixture["plan"],
                    "on",
                    deadline_utc=DEADLINE,
                    now=NOW,
                    gate_fn=bad_gate,
                )
            self.assertFalse(output.exists())
            self.assertEqual(calls["gate"], 1)

            def ready_gate(*args, **kwargs):
                calls["gate"] += 1
                return {
                    "schema": "test-gate",
                    "plan_sha256": fixture["plan"]["plan_sha256"],
                    "ready_for_evaluation": True,
                    "equivalence": {"status": "matched"},
                    "on": {"record_kind": "run-record"},
                    "off": {"record_kind": "summary"},
                }

            def failing_perform(*args, **kwargs):
                calls["perform"] += 1
                raise RuntimeError("synthetic perform failure")

            code, _ = evaluation.execute_arm(
                fixture["plan"],
                "on",
                deadline_utc=DEADLINE,
                now=NOW,
                gate_fn=ready_gate,
                perform_fn=failing_perform,
                guard_factory=FakeGuard,
            )
            self.assertEqual(code, 1)
            self.assertEqual(calls["perform"], 1)
            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "result.json").exists())
            self.assertEqual(_read_json(output / "failure.json")["retry_performed"], False)

    def test_execute_arm_success_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            output = Path(fixture["plan"]["outputs"]["on"]["dir"])
            calls = {"gate": 0, "perform": 0}

            def ready_gate(*args, **kwargs):
                calls["gate"] += 1
                return {
                    "schema": "test-gate",
                    "plan_sha256": fixture["plan"]["plan_sha256"],
                    "ready_for_evaluation": True,
                    "equivalence": {"status": "matched"},
                    "on": {"record_kind": "run-record"},
                    "off": {"record_kind": "summary"},
                }

            def perform(*args, **kwargs):
                calls["perform"] += 1
                return {
                    "schema": plan.ARM_RESULT_SCHEMA,
                    "arm": "on",
                    "status": "completed",
                    "plan_sha256": fixture["plan"]["plan_sha256"],
                }

            code, _ = evaluation.execute_arm(
                fixture["plan"],
                "on",
                deadline_utc=DEADLINE,
                now=NOW,
                gate_fn=ready_gate,
                perform_fn=perform,
                guard_factory=FakeGuard,
            )
            self.assertEqual(code, 0)
            self.assertTrue((output / "gate.json").is_file())
            self.assertTrue((output / "attempt.json").is_file())
            self.assertTrue((output / "result.json").is_file())
            self.assertTrue((output / "safety.json").is_file())
            with self.assertRaises(FileExistsError):
                evaluation.execute_arm(
                    fixture["plan"],
                    "on",
                    deadline_utc=DEADLINE,
                    now=NOW,
                    gate_fn=ready_gate,
                    perform_fn=perform,
                    guard_factory=FakeGuard,
                )
            self.assertEqual(calls["perform"], 1)


class AggregateTests(unittest.TestCase):
    def _arm_result(self, plan_doc, arm, dice_by_patient):
        return {
            "schema": plan.ARM_RESULT_SCHEMA,
            "status": "completed",
            "arm": arm,
            "plan_sha256": plan_doc["plan_sha256"],
            "estimand": plan_doc["estimand"],
            "checkpoint": {
                "path": plan_doc[arm]["checkpoint"],
                "sha256": _sha_file(Path(plan_doc[arm]["checkpoint"])),
                "step": 1000,
            },
            "evaluation": {
                "manifest_sha256": plan_doc["evaluation"]["manifest_sha256"],
                "archive_mapping_sha256": plan_doc["evaluation"]["archive_mapping_sha256"],
                "protocol": plan.EVAL_PROTOCOL,
                "model_forward_kwargs": plan_doc["evaluation"]["model_forward_kwargs"],
                "novel_class": 2,
                "support_id": "8",
                "query_patients": ["1", "2", "3", "5"],
                "episodes": 4,
                "patient_cases": 4,
                "target_usage": "metrics_only_after_prediction",
                "target_passed_to_model": False,
                "labels_passed_to_calibration": False,
                "augmentation": False,
                "test_time_augmentation": False,
            },
            "restoration": {"bank_updates": 0, "pcm_invoked": 0},
            "state_checks": {
                "rng_unchanged": True,
                "model_state_before_sha256": "a" * 64,
                "model_state_after_sha256": "a" * 64,
                "crr_bank_updates": 0,
            },
            "input_integrity": {"unchanged": True},
            "safety": {"retry_performed": False, "resume_supported": False},
            "metrics": {
                "slice_count": 55,
                "patients": [
                    {
                        "patient_id": patient,
                        "class_id": 2,
                        "dice": dice_by_patient[patient],
                        "tp": 1,
                        "fp": 0,
                        "fn": 0,
                    }
                    for patient in ("1", "2", "3", "5")
                ],
            },
        }

    def test_paired_patient_aggregation_not_slice_weighted(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = fixture["plan"]
            on = self._arm_result(doc, "on", {"1": 0.8, "2": 0.6, "3": 0.4, "5": 0.2})
            off = self._arm_result(doc, "off", {"1": 0.7, "2": 0.6, "3": 0.3, "5": 0.1})
            _write_json(Path(doc["outputs"]["on"]["result"]), on)
            _write_json(Path(doc["outputs"]["off"]["result"]), off)
            payload = aggregate.build_pair(doc)
            self.assertEqual(payload["patient_count"], 4)
            self.assertEqual(payload["slice_counts"]["independent_subjects"], 4)
            self.assertFalse(payload["aggregate"]["slice_weighted"])
            self.assertIsNone(payload["aggregate"]["success_threshold"])
            self.assertFalse(payload["interpretation"]["causal_claim"])
            self.assertAlmostEqual(payload["aggregate"]["mean_on_minus_off"], 0.075)
            for actual, expected in zip(
                [item["on_minus_off"] for item in payload["patients"]],
                [0.1, 0.0, 0.1, 0.1],
            ):
                self.assertAlmostEqual(actual, expected)
            path, written = aggregate.write_pair(doc)
            self.assertTrue(path.is_file())
            self.assertEqual(written["aggregate"]["mean_on_minus_off"], payload["aggregate"]["mean_on_minus_off"])
            with self.assertRaises(FileExistsError):
                aggregate.write_pair(doc)

    def test_pair_rejects_missing_patient(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            doc = fixture["plan"]
            on = self._arm_result(doc, "on", {"1": 0.8, "2": 0.6, "3": 0.4, "5": 0.2})
            off = self._arm_result(doc, "off", {"1": 0.7, "2": 0.6, "3": 0.3, "5": 0.1})
            on["metrics"]["patients"].pop()
            _write_json(Path(doc["outputs"]["on"]["result"]), on)
            _write_json(Path(doc["outputs"]["off"]["result"]), off)
            with self.assertRaises(aggregate.PairError):
                aggregate.build_pair(doc)


class CliTests(unittest.TestCase):
    def test_dispatch_plan_verify_preview_and_execute_requires_deadline(self):
        cli = _load_cli()
        self.assertEqual(Path(cli.__file__).resolve(), (EXP / "run.py").resolve())

        with tempfile.TemporaryDirectory() as temp:
            fixture = _fixture(Path(temp))
            plan_path = Path(fixture["experiment_root"]) / "frozen-plan.json"
            _write_json(plan_path, fixture["plan"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli.main(["verify", "--plan", str(plan_path)]),
                    0,
                )
                self.assertEqual(
                    cli.main(["evaluate", "--plan", str(plan_path), "--arm", "on"]),
                    0,
                )
                self.assertFalse(Path(fixture["plan"]["outputs"]["on"]["dir"]).exists())
                self.assertEqual(
                    cli.main(
                        [
                            "evaluate",
                            "--plan",
                            str(plan_path),
                            "--arm",
                            "on",
                            "--execute",
                        ]
                    ),
                    2,
                )
                self.assertFalse(Path(fixture["plan"]["outputs"]["on"]["dir"]).exists())
            with mock.patch.object(plan, "build_plan", return_value=fixture["plan"]), mock.patch.object(
                plan, "write_plan_exclusive", return_value=plan_path
            ) as writer:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        cli.main(["plan", "--out", str(plan_path)]),
                        0,
                    )
                self.assertTrue(writer.called)
            with mock.patch.object(
                gate,
                "run_gate",
                return_value={"schema": "gate", "ready_for_evaluation": True},
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["check", "--plan", str(plan_path)]), 0)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["pair", "--plan", str(plan_path)]), 2)
            self.assertFalse(Path(fixture["plan"]["outputs"]["pair"]["result"]).exists())


if __name__ == "__main__":
    unittest.main()
