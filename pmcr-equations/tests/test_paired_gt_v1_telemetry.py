"""CPU-only synthetic tests for paired-gt-v1 offline trajectory telemetry.

No real encoder, checkpoint, episode array, weight file, XPU allocation or
held-out artifact is used.  Checkpoints/episodes are tiny temporary fixtures.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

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


telemetry = _load("test_paired_gt_telemetry_plan", "telemetry.py")
telemetry_execute = _load(
    "test_paired_gt_telemetry_execute", "telemetry_execute.py"
)
training = telemetry_execute.training


# --------------------------------------------------------------------------- #
# Tiny synthetic model                                                        #
# --------------------------------------------------------------------------- #


class TinyPCM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.row_logits = nn.Parameter(torch.tensor([0.1, -0.2]))
        self.col_logits = nn.Parameter(torch.tensor([0.3, 0.4]))

    def forward(self, support, query, mask):
        row = torch.softmax(self.row_logits, dim=0)
        col = torch.softmax(self.col_logits, dim=0)
        outer = row[:, None] * col[None, :]
        transport = outer + 0.01 * torch.sigmoid(self.head)
        mb = torch.tanh(self.head) + 1.0
        reference = torch.ones_like(mb)
        loss_be = ((mb * transport - reference) ** 2).sum()
        return {
            "mb": mb,
            "reference": reference,
            "transport": transport,
            "loss_be": loss_be,
            "diagnostics": {
                "rank": 2,
                "singular_values": torch.tensor([3.0, 1.0]),
                "row_marginal": row,
                "col_marginal": col,
                "transport_loss": transport,
                "transport_for_loss_name": "transport_identity",
                "normalizer_name": "squared-score-energy",
                "svd_fn_name": "live_cpu64_native_svd",
            },
        }


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(3, 4)
        self.bn = nn.BatchNorm2d(3)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        value = self.bn(x).mean(dim=(2, 3))
        return self.dropout(self.backbone(value))


class TinyBridge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TinyEncoder()
        self.pcm = TinyPCM()


class TinyAuthor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TinyBridge()
        self.cls_unit = nn.Linear(4, 2)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.few_shot_seg = TinyAuthor()
        self.config = {"align": False}

    @property
    def encoder_bridge(self):
        return self.few_shot_seg.encoder

    @property
    def pcm(self):
        return self.few_shot_seg.encoder.pcm

    def export_upstream_state(self):
        state = {}
        for key, value in self.encoder_bridge.encoder.state_dict().items():
            state[f"encoder.{key}"] = value
        for key, value in self.few_shot_seg.cls_unit.state_dict().items():
            state[f"cls_unit.{key}"] = value
        return state

    def forward(self, support, query, mask, class_id=None):
        support_features = self.encoder_bridge.encoder(support)
        query_features = self.encoder_bridge.encoder(query)
        combined = support_features + query_features
        class_logits = self.few_shot_seg.cls_unit(combined)
        logits = class_logits[..., None, None] + 0.1 * support.mean(
            dim=1, keepdim=True
        )
        pcm_output = None
        loss_be = logits.new_zeros(())
        if self.training:
            pcm_output = self.pcm(support[0], query[0], mask[0])
            loss_be = pcm_output["loss_be"]
        return {
            "logits": logits,
            "loss_be": loss_be,
            "pcm": pcm_output,
            "features": {
                "support": support_features,
                "query": query_features,
                "latent_mask": mask,
            },
        }


class SpyTinyModel(TinyModel):
    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    def forward(self, support, query, mask, class_id=None):
        self.calls.append(
            {
                "training": bool(self.training),
                "support": support,
                "query": query,
                "mask": mask,
                "class_id": class_id,
            }
        )
        return super().forward(support, query, mask, class_id=class_id)


class CpuTorchProxy:
    xpu = None

    def __getattr__(self, name):
        return getattr(torch, name)


class BrokenRngProxy(CpuTorchProxy):
    def set_rng_state(self, state):
        return None


class RaisingRngProxy(CpuTorchProxy):
    def set_rng_state(self, state):
        raise RuntimeError("synthetic RNG restore failure")


# --------------------------------------------------------------------------- #
# Synthetic plan/checkpoint fixtures                                          #
# --------------------------------------------------------------------------- #


def _hex(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


_SYNTHETIC_STREAM_BINDINGS: dict[str, list[dict]] = {}


def _synthetic_stream(plan) -> list[dict]:
    try:
        return copy.deepcopy(_SYNTHETIC_STREAM_BINDINGS[plan["plan_sha256"]])
    except KeyError as error:
        raise AssertionError("synthetic stream bindings were not captured") from error


def make_synthetic_plan(tmp: Path):
    sources = {"synthetic-source.py": _hex("synthetic-source")}
    coco = {"path": str(tmp / "coco.pth"), "sha256": _hex("coco")}
    teacher = {
        "path": str(tmp / "teacher.pt"),
        "sha256": _hex("teacher"),
        "state_key": "upstream_model",
    }
    protocol = {
        "arms": ["off", "on"],
        "loss": {
            "lambda": telemetry.paired_plan_module.CALIBRATION_COEFFICIENT,
            "segmentation": "Eq.15",
        },
        "protocol": dict(telemetry.paired_plan_module.PROTOCOL),
        "optimizer": {
            "name": "SGD",
            "learning_rate": 0.001,
            "momentum": 0.9,
            "weight_decay": 0.0005,
        },
        "scheduler": {"name": "StepLR", "step_size": 1000, "gamma": 0.95},
    }
    choices = dict(telemetry.paired_plan_module.CHOICES_ON)
    probe_model = TinyModel()
    probe_author_sha = training.author_state_sha256(probe_model)
    probe_head_sha = training.pcm_head_sha256(probe_model)
    calibration = {
        "candidate_id": _hex("probe-candidate"),
        "candidate_author_state_sha256": probe_author_sha,
        "candidate_pcm_head_sha256": probe_head_sha,
        "coefficient": telemetry.paired_plan_module.CALIBRATION_COEFFICIENT,
    }
    paired = {
        "schema": "pmcr-paired-gt-plan-v1",
        "experiment": "paired-gt-v1",
        "status": "plan-only",
        "steps": telemetry.STEPS,
        "seed": telemetry.SEED,
        "checkpoint_steps": list(telemetry.TIMELINE),
        "initialization": {
            "seed": telemetry.SEED,
            "author_role": "author",
            "pcm_role": "pcm",
            "component_rng": "SHA256(seed:role)",
            "initial_pcm_head": "factory role/seed",
            "probe_candidate_id": calibration["candidate_id"],
            "probe_author_state_sha256": probe_author_sha,
            "probe_pcm_head_sha256": probe_head_sha,
            "enforce_at_execution": True,
            "preflight_trusted_alone": False,
        },
        "calibration": calibration,
        "choices_on": choices,
        "protocol": protocol,
        "sources": sources,
        "teacher": teacher,
        "coco": coco,
        "manifest": {
            "path": str(tmp / "episodes" / "manifest.json"),
            "sha256": _hex("manifest"),
            "canonical_sha256": _hex("manifest-canonical"),
            "count": 1000,
        },
    }
    paired["protocol_sha256"] = telemetry.canonical_sha256(protocol)
    paired["source_sha256"] = telemetry.canonical_sha256(sources)
    paired["plan_sha256"] = telemetry.plan_sha256(paired)

    classes = {0: 4, 1: 4, 2: 1, 4: 1, 7: 3, 8: 3}
    patients = {
        0: ("21", "32"),
        1: ("13", "21"),
        2: ("19", "21"),
        4: ("13", "32"),
        7: ("10", "37"),
        8: ("38", "19"),
    }
    records = []
    bindings = []
    manifest_records = []
    for index in range(1000):
        rel = f"{index:04d}.npz"
        record = {
            "index": index,
            "path": rel,
            "sha256": _hex(f"episode-{index}"),
            "bytes": 1000 + index,
            "class_id": 1,
            "support_patient": "10",
            "query_patient": "13",
            "support_augment_seed": index,
            "query_augment_seed": index + 1,
            "support_z": 1,
            "query_z": 2,
            "stage": "gt",
        }
        manifest_records.append(record)
    for index in telemetry.EPISODE_INDICES:
        rel = f"{index:04d}.npz"
        path = str(tmp / "episodes" / rel)
        record = {
            "index": index,
            "path": rel,
            "sha256": _hex(f"episode-{index}"),
            "bytes": 1000 + index,
            "class_id": classes[index],
            "support_patient": patients[index][0],
            "query_patient": patients[index][1],
            "support_augment_seed": index + 10,
            "query_augment_seed": index + 20,
            "support_z": index + 1,
            "query_z": index + 2,
            "stage": "gt",
        }
        manifest_records[index] = record
        probe_record = {**record, "path": path}
        records.append(probe_record)
        bindings.append(
            {
                **record,
                "path": rel,
                "resolved_path": path,
            }
        )
    manifest = {
        "episodes": [f"{index:04d}.npz" for index in range(1000)],
        "episode_records": manifest_records,
        "split": {
            "fold": 0,
            "novel_classes": [2],
            "query_ids": ["1", "2", "3", "5"],
            "support_id": "8",
            "train_classes": [1, 3, 4],
            "train_ids": [
                "10",
                "13",
                "15",
                "19",
                "20",
                "21",
                "22",
                "31",
                "32",
                "33",
                "34",
                "36",
                "37",
                "38",
                "39",
            ],
        },
    }
    stream_bindings = telemetry.paired_plan_module.bind_episode_records(
        manifest, steps=1000, manifest_dir=tmp / "episodes"
    )
    bindings = [stream_bindings[index] for index in telemetry.EPISODE_INDICES]
    paired["manifest"]["archive_hashes_sha256"] = (
        telemetry.paired_plan_module.archive_mapping_digest(stream_bindings)
    )
    paired["manifest"]["order_sha256"] = (
        telemetry.paired_plan_module.episode_order_digest(stream_bindings)
    )
    paired["plan_sha256"] = telemetry.plan_sha256(paired)
    probe = {
        "schema": "pmcr-pcm-ambiguity-plan-v1",
        "sources": sources,
        "source_sha256": telemetry.canonical_sha256(sources),
        "frozen": {
            "episode_indices": list(telemetry.EPISODE_INDICES),
            "episode_metadata_sha256": telemetry.canonical_sha256(records),
            "episodes": records,
            "seed": telemetry.SEED,
            "device": "xpu",
            "scoring": False,
            "held_arrays_accessed": False,
            "evaluation_manifest_accessed": False,
            "manifest": {"sha256": paired["manifest"]["sha256"]},
            "coco": {"sha256": paired["coco"]["sha256"]},
        },
    }
    probe["plan_sha256"] = telemetry.plan_sha256(probe)
    plan = telemetry.build_plan_document(
        paired_plan=paired,
        paired_plan_path=tmp / "paired-plan.json",
        paired_plan_file_sha256=_hex("paired-plan-file"),
        probe_plan=probe,
        probe_plan_path=tmp / "probe-plan.json",
        probe_plan_file_sha256=_hex("probe-plan-file"),
        manifest=manifest,
        manifest_sha256=paired["manifest"]["sha256"],
        manifest_canonical_sha256=paired["manifest"]["canonical_sha256"],
        episode_bindings=bindings,
        sources=sources,
        off_run=tmp / "off",
        on_run=tmp / "on",
        stream_episode_bindings=stream_bindings,
    )
    _SYNTHETIC_STREAM_BINDINGS[plan["plan_sha256"]] = copy.deepcopy(stream_bindings)
    return plan, manifest, bindings, paired, probe


def _state_sha(state):
    return training.state_dict_sha256(state)


def make_checkpoint_payload(
    plan,
    model,
    arm,
    step,
    *,
    pcm_override=None,
    author_override=None,
    teacher_state_sha256=None,
):
    model = copy.deepcopy(model)
    stream = _synthetic_stream(plan)
    if pcm_override is not None:
        model.pcm.load_state_dict(pcm_override, strict=True)
    if author_override is not None:
        model.load_state_dict(
            telemetry_execute.author_to_model_state(author_override), strict=False
        )
    upstream = model.export_upstream_state()
    if arm == "off":
        model_state = telemetry_execute.author_to_model_state(upstream)
        pcm_model = None
    else:
        model_state = copy.deepcopy(model.state_dict())
        pcm_model = copy.deepcopy(model.pcm.state_dict())
    recipe = {
        "experiment": "paired-gt-v1",
        "plan_sha256": plan["paired_plan"]["plan_sha256"],
        "choices": plan["choices_on"],
        "protocol": plan["paired_plan"]["training_protocol"],
        "calibration": {"coefficient": plan["protocol"]["lambda_coefficient"]},
        "teacher": plan["teacher"],
        "teacher_state_sha256": teacher_state_sha256 or _hex("teacher-state"),
        "coco": plan["coco"],
        "manifest": plan["paired_plan"]["manifest"],
        "initialization": plan["initialization"],
        "preflight": {},
        "limitations": [],
        "arm": arm,
        "pcm_enabled": arm == "on",
        "crr_enabled": False,
        "dice_enabled": False,
        "augmentation": False,
        "steps": telemetry.STEPS,
        "seed": telemetry.SEED,
        "device": "xpu",
        "environment": {"python": "test", "numpy": "test", "torch": "test"},
        "optimizer": {},
        "scheduler": {},
        "initial_state": {
            "author_state_sha256": _state_sha(upstream),
            "pcm_head_sha256": training.pcm_head_sha256(model),
            "probe_author_state_sha256": plan["initialization"][
                "probe_author_state_sha256"
            ],
            "probe_pcm_head_sha256": plan["initialization"][
                "probe_pcm_head_sha256"
            ],
            "probe_author_match": True,
            "probe_pcm_head_match": arm == "on",
        },
        "source_sha256": plan["paired_plan"]["source_sha256"],
        "protocol_sha256": plan["paired_plan"]["protocol_sha256"],
        "episode_bindings": [dict(item) for item in stream],
        "episode_bindings_sha256": telemetry.canonical_sha256(stream),
    }
    counts = {
        "steps_completed": step,
        "optimizer_steps": step,
        "episodes_loaded": step,
        "forwards": step,
        "losses": step,
        "backwards": step,
        "bank_updates": 0,
        "checkpoints_saved": 1,
        "guard_checks": 1,
    }
    state_verification = {
        "model_state_sha256": _state_sha(model_state),
        "author_state_sha256": _state_sha(upstream),
        "pcm_state_sha256": _state_sha(pcm_model) if pcm_model is not None else None,
        "pcm_head_sha256": (
            training.pcm_head_sha256(model) if pcm_model is not None else None
        ),
        "parameter_sha256": _hex(f"parameters-{arm}-{step}"),
        "buffer_sha256": _hex(f"buffers-{arm}-{step}"),
        "state_before_sha256": _hex("before"),
        "state_after_sha256": _hex("before"),
        "state_unchanged_while_serializing": True,
        "saved_payload_verified": False,
    }
    next_binding = stream[step] if step < len(stream) else None
    payload = {
        "format": telemetry.CHECKPOINT_FORMAT,
        "arm": arm,
        "pcm_enabled": arm == "on",
        "step": step,
        "next_episode_index": step,
        "next_episode_path": (
            None if next_binding is None else str(next_binding["path"])
        ),
        "next_episode_sha256": (
            None if next_binding is None else str(next_binding["sha256"])
        ),
        "seed": telemetry.SEED,
        "config": {
            "arm": arm,
            "pcm_enabled": arm == "on",
            "crr_enabled": False,
            "dice_enabled": False,
            "augmentation": False,
            "device": "xpu",
            "batch_size": 1,
            "optimizer": plan["paired_plan"]["training_protocol"]["optimizer"],
            "scheduler": plan["paired_plan"]["training_protocol"]["scheduler"],
            "steps": telemetry.STEPS,
            "seed": telemetry.SEED,
        },
        "recipe": recipe,
        "recipe_sha256": telemetry.canonical_sha256(recipe),
        "manifest": dict(plan["paired_plan"]["manifest"]),
        "teacher": dict(plan["teacher"]),
        "coco": dict(plan["coco"]),
        "source_sha256": plan["paired_plan"]["source_sha256"],
        "protocol_sha256": plan["paired_plan"]["protocol_sha256"],
        "model": model_state,
        "upstream_model": upstream,
        "pcm_model": pcm_model,
        "optimizer": {"param_groups": [], "state": {}},
        "scheduler": {"last_epoch": step},
        "rng": {"python": [], "numpy": {}, "torch": None, "torch_xpu": None},
        "rng_digest": _hex(f"rng-{arm}-{step}"),
        "counts": counts,
        "state_verification": state_verification,
        "resume_supported": False,
        "evaluation_started": False,
    }
    return payload


def write_checkpoint(
    plan,
    model,
    arm,
    step,
    *,
    pcm_override=None,
    author_override=None,
    teacher_state_sha256=None,
):
    checkpoint, sidecar_path = telemetry_execute.checkpoint_paths(plan, arm, step)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    payload = make_checkpoint_payload(
        plan,
        model,
        arm,
        step,
        pcm_override=pcm_override,
        author_override=author_override,
        teacher_state_sha256=teacher_state_sha256,
    )
    torch.save(payload, checkpoint)
    checkpoint_sha = telemetry.sha256_file(checkpoint)
    verification = payload["state_verification"]
    sidecar = {
        "schema": telemetry.SIDECAR_SCHEMA,
        "arm": arm,
        "pcm_enabled": arm == "on",
        "step": step,
        "next_episode_index": payload["next_episode_index"],
        "next_episode_path": payload["next_episode_path"],
        "next_episode_sha256": payload["next_episode_sha256"],
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "readback_sha256": checkpoint_sha,
        "seed": telemetry.SEED,
        "source_sha256": plan["paired_plan"]["source_sha256"],
        "protocol_sha256": plan["paired_plan"]["protocol_sha256"],
        "recipe_sha256": payload["recipe_sha256"],
        "manifest_sha256": plan["manifest"]["sha256"],
        "manifest_canonical_sha256": plan["manifest"]["canonical_sha256"],
        "teacher_sha256": plan["teacher"]["sha256"],
        "model_state_sha256": verification["model_state_sha256"],
        "author_state_sha256": verification["author_state_sha256"],
        "pcm_state_sha256": verification["pcm_state_sha256"],
        "pcm_head_sha256": verification["pcm_head_sha256"],
        "parameter_sha256": verification["parameter_sha256"],
        "buffer_sha256": verification["buffer_sha256"],
        "state_unchanged_while_serializing": True,
        "saved_payload_verified": True,
        "rng_digest": payload["rng_digest"],
        "rng_streams": {
            "python": True,
            "numpy": True,
            "torch_cpu": True,
            "torch_xpu": False,
        },
        "counts": dict(payload["counts"]),
        "resume_supported": False,
        "evaluation_started": False,
    }
    telemetry.write_json_exclusive(sidecar_path, sidecar)
    return payload, sidecar


# --------------------------------------------------------------------------- #
# Execution fixtures                                                          #
# --------------------------------------------------------------------------- #


class NullGuard:
    def __init__(self):
        self.checks = 0
        self.last_stage = None
        self.last_step = None
        self.last_metrics = {
            "memory_allocated": 0,
            "memory_reserved": 0,
            "max_memory_allocated": 1024,
            "max_memory_reserved": 2048,
        }

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = str(stage)
        self.last_step = int(step)
        return self.last_metrics


class FailingGuard(NullGuard):
    def __call__(self, stage, step):
        raise training.MemoryStatsError("allocator statistics unavailable")


class MainGuard(NullGuard):
    def __init__(self, *args, **kwargs):
        del args, kwargs
        super().__init__()
        self.remaining = 60.0
        self.wall_deadline_utc = mock.Mock()
        self.wall_deadline_utc.isoformat.return_value = "2027-01-01T00:00:00+00:00"

    def seconds_remaining(self):
        return self.remaining


def synthetic_episode():
    support = torch.arange(1 * 3 * 2 * 2, dtype=torch.float32).reshape(1, 3, 2, 2) / 10
    query = support + 0.1
    mask = torch.zeros(1, 2, 2, dtype=torch.bool)
    mask[0, 0, 0] = True
    target = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
    return {
        "support": support,
        "query": query,
        "mask": mask,
        "target": target,
    }


def episode_loader(binding, device):
    del binding, device
    return synthetic_episode()


def run_synthetic_timeline(
    plan,
    tmp,
    *,
    steps=(0, 20, 50),
    model=None,
    guard=None,
    rng_torch_mod=None,
    output=None,
):
    base = copy.deepcopy(model or TinyModel())
    teacher_state = _hex("teacher-state")
    for step in steps:
        for arm in ("off", "on"):
            write_checkpoint(
                plan,
                base,
                arm,
                step,
                teacher_state_sha256=teacher_state,
            )
    out = Path(output or (tmp / "out"))
    return telemetry_execute.execute_timeline(
        plan,
        output=out,
        guard=guard or NullGuard(),
        model_factory=lambda: copy.deepcopy(base),
        checkpoint_reader=lambda arm, step: telemetry_execute.load_checkpoint_files(
            plan,
            arm,
            step,
            expected_teacher_state_sha256=teacher_state,
        ),
        episode_loader=episode_loader,
        device="cpu",
        require_xpu=False,
        rng_torch_mod=rng_torch_mod or CpuTorchProxy(),
        source_check=None,
        model_metadata={},
    )


def _case(plan, step, arm, index, adapted, dice, status="completed"):
    classes = {0: 4, 1: 4, 2: 1, 4: 1, 7: 3, 8: 3}
    return {
        "schema": telemetry.CASE_SCHEMA,
        "status": status,
        "arm": arm,
        "step": step,
        "episode_index": index,
        "checkpoint": {
            "status": "loaded",
            "step": step,
            "arm": arm,
            "checkpoint_sha256": _hex(f"checkpoint-{step}-{arm}"),
            "source_sha256": plan["paired_plan"]["source_sha256"],
            "protocol_sha256": plan["paired_plan"]["protocol_sha256"],
            "manifest_sha256": plan["manifest"]["sha256"],
            "manifest_canonical_sha256": plan["manifest"]["canonical_sha256"],
            "teacher_sha256": plan["teacher"]["sha256"],
            "coco_sha256": plan["coco"]["sha256"],
            "seed": plan["paired_plan"]["seed"],
            "recipe_sha256": _hex(f"recipe-{step}-{arm}"),
        },
        "episode": {
            "index": index,
            "sha256": _hex(f"episode-{index}"),
            "class_id": classes[index],
        },
        "agreement": {
            "status": "completed" if adapted is not None else "unsupported",
            "adapted": adapted,
            "raw_eq9": {"available": adapted is not None, "value": adapted},
            "gradients": {
                "adapted_norm": {"available": True, "value": 1.0},
                "raw_norm": {"available": True, "value": 1.0},
                "segmentation_norm": {"available": True, "value": 1.0},
                "cosine_adapted_vs_segmentation": {"available": True, "value": 0.5},
                "cosine_raw_vs_adapted": {"available": True, "value": 0.5},
                "cosine_raw_vs_segmentation": {"available": True, "value": 0.5},
            },
        },
        "segmentation": {
            "status": "completed" if dice is not None else "unsupported",
            "ce": 0.5 if dice is not None else None,
            "dice": dice,
        },
    }


def _status(loaded=True):
    return {
        "status": "loaded" if loaded else "missing",
        "pcm_state_sha256": _hex("pcm"),
    }


def _complete_cases(plan, step, agreement_delta, dice_delta):
    # off values are fixed; on values implement the requested mean delta.
    off_agreement = 1.0
    off_dice = 0.5
    cases = []
    for index in telemetry.EPISODE_INDICES:
        cases.append(
            _case(plan, step, "off", index, off_agreement, off_dice)
        )
        cases.append(
            _case(
                plan,
                step,
                "on",
                index,
                off_agreement + agreement_delta,
                off_dice + dice_delta,
            )
        )
    return cases


# --------------------------------------------------------------------------- #
# Tests                                                                       #
# --------------------------------------------------------------------------- #


class PlanAndProtocolTests(unittest.TestCase):
    def test_plan_only_import_does_not_load_torch_or_numpy(self):
        code = (
            "import importlib.util,sys\n"
            f"spec=importlib.util.spec_from_file_location('tp',r'{EXP / 'telemetry.py'}')\n"
            "m=importlib.util.module_from_spec(spec);sys.modules['tp']=m\n"
            "spec.loader.exec_module(m)\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
            "assert 'numpy' not in sys.modules, 'numpy imported'\n"
            "print('ok')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("ok", completed.stdout)

    def test_synthetic_plan_hash_protocol_and_episode_metadata(self):
        with tempfile.TemporaryDirectory() as raw:
            plan, _manifest, bindings, _paired, _probe = make_synthetic_plan(
                Path(raw)
            )
        telemetry.validate_plan_document(plan)
        self.assertEqual(plan["plan_sha256"], telemetry.plan_sha256(plan))
        self.assertEqual(
            plan["source_sha256"], telemetry.canonical_sha256(plan["sources"])
        )
        self.assertEqual(
            plan["protocol_sha256"], telemetry.canonical_sha256(plan["protocol"])
        )
        self.assertEqual(
            plan["episode_metadata_sha256"], telemetry.canonical_sha256(plan["episodes"])
        )
        self.assertEqual(plan["timeline"], list(telemetry.TIMELINE))
        self.assertEqual(plan["episode_indices"], list(telemetry.EPISODE_INDICES))
        self.assertEqual(len(bindings), 6)
        self.assertEqual(
            [item["index"] for item in plan["episodes"]],
            list(telemetry.EPISODE_INDICES),
        )

    def test_plan_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            plan, _, _, _, _ = make_synthetic_plan(Path(raw))
        for mutation in (
            lambda item: item.__setitem__("plan_sha256", "0" * 64),
            lambda item: item.__setitem__("timeline", [0, 1]),
            lambda item: item.__setitem__("episode_indices", [0]),
            lambda item: item["protocol"].__setitem__("seed", 1),
            lambda item: item["sources"].__setitem__("synthetic-source.py", "0" * 64),
        ):
            tampered = copy.deepcopy(plan)
            mutation(tampered)
            with self.assertRaises(telemetry.ProvenanceError):
                telemetry.validate_plan_document(tampered)

    def test_plan_without_probe_head_binding_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, manifest, bindings, paired, probe = make_synthetic_plan(root)
            missing = copy.deepcopy(paired)
            missing["initialization"].pop("probe_pcm_head_sha256")
            missing["plan_sha256"] = telemetry.plan_sha256(missing)
            with self.assertRaises(telemetry.ProvenanceError):
                telemetry.build_plan_document(
                    paired_plan=missing,
                    paired_plan_path=root / "paired-plan.json",
                    paired_plan_file_sha256=plan["paired_plan"]["file_sha256"],
                    probe_plan=probe,
                    probe_plan_path=root / "probe-plan.json",
                    probe_plan_file_sha256=plan["probe_plan"]["file_sha256"],
                    manifest=manifest,
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    episode_bindings=bindings,
                    sources=plan["sources"],
                    off_run=root / "off",
                    on_run=root / "on",
                    stream_episode_bindings=_synthetic_stream(plan),
                )

    def test_complete_stream_must_match_manifest_not_just_measured_episodes(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, manifest, bindings, paired, probe = make_synthetic_plan(root)
            kwargs = {
                "paired_plan": paired,
                "paired_plan_path": root / "paired-plan.json",
                "paired_plan_file_sha256": plan["paired_plan"]["file_sha256"],
                "probe_plan": probe,
                "probe_plan_path": root / "probe-plan.json",
                "probe_plan_file_sha256": plan["probe_plan"]["file_sha256"],
                "manifest": manifest,
                "manifest_sha256": plan["manifest"]["sha256"],
                "manifest_canonical_sha256": plan["manifest"]["canonical_sha256"],
                "episode_bindings": bindings,
                "sources": plan["sources"],
                "off_run": root / "off",
                "on_run": root / "on",
            }
            tampered_stream = _synthetic_stream(plan)
            tampered_stream[3]["support_patient"] = "38"
            tampered_stream[4]["support_augment_seed"] = 999999
            with self.assertRaisesRegex(
                telemetry.ProvenanceError, "supplied complete episode stream"
            ):
                telemetry.build_plan_document(
                    **kwargs, stream_episode_bindings=tampered_stream
                )

            reordered = copy.deepcopy(manifest)
            reordered["episodes"][3], reordered["episodes"][4] = (
                reordered["episodes"][4],
                reordered["episodes"][3],
            )
            with self.assertRaisesRegex(
                telemetry.ProvenanceError, "cannot be bound"
            ):
                telemetry.build_plan_document(
                    **{**kwargs, "manifest": reordered},
                    stream_episode_bindings=_synthetic_stream(plan),
                )

    def test_live_input_rebuild_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as raw:
            plan, manifest, bindings, paired, probe = make_synthetic_plan(Path(raw))
        live = {
            "paired_plan": paired,
            "paired_plan_file_sha256": plan["paired_plan"]["file_sha256"],
            "probe_plan": probe,
            "probe_plan_file_sha256": plan["probe_plan"]["file_sha256"],
            "manifest": manifest,
            "manifest_sha256": plan["manifest"]["sha256"],
            "manifest_canonical_sha256": plan["manifest"]["canonical_sha256"],
            "episode_bindings": bindings,
            "live_sources": plan["sources"],
            "stream_episode_bindings": _synthetic_stream(plan),
        }
        telemetry.validate_live_inputs(plan, **live)
        tampered = copy.deepcopy(live)
        tampered["live_sources"] = {"different.py": _hex("different")}
        with self.assertRaises(telemetry.ProvenanceError):
            telemetry.validate_live_inputs(plan, **tampered)
        tampered = copy.deepcopy(live)
        tampered["manifest_sha256"] = "0" * 64
        with self.assertRaises(telemetry.ProvenanceError):
            telemetry.validate_live_inputs(plan, **tampered)
        tampered = copy.deepcopy(live)
        tampered["episode_bindings"] = list(reversed(bindings))
        with self.assertRaises(telemetry.ProvenanceError):
            telemetry.validate_live_inputs(plan, **tampered)

    def test_source_hashes_include_telemetry_sources(self):
        self.assertIn("experiments/paired-gt-v1/telemetry.py", telemetry.SOURCE_FILES)
        self.assertIn(
            "experiments/paired-gt-v1/telemetry_execute.py",
            telemetry.SOURCE_FILES,
        )
        hashes = telemetry.source_hashes()
        self.assertEqual(
            hashes["experiments/paired-gt-v1/telemetry.py"],
            telemetry.sha256_file(EXP / "telemetry.py"),
        )

    def test_episode_stream_seed_is_fixed_and_arm_independent(self):
        first = telemetry.episode_stream_seed(telemetry.SEED, 4)
        second = telemetry.episode_stream_seed(telemetry.SEED, 4)
        other = telemetry.episode_stream_seed(telemetry.SEED, 7)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_sha256_file_detects_change(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "value.txt"
            path.write_text("one", encoding="utf-8")
            first = telemetry.sha256_file(path)
            path.write_text("two", encoding="utf-8")
            self.assertNotEqual(first, telemetry.sha256_file(path))


class CheckpointLoadingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plan, _, _, _, _ = make_synthetic_plan(self.root)
        self.model = TinyModel()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, arm, step, **kwargs):
        return write_checkpoint(self.plan, self.model, arm, step, **kwargs)

    def test_strict_off_and_on_load(self):
        teacher_state = _hex("teacher-state")
        _off_payload, _ = self._write("off", 0, teacher_state_sha256=teacher_state)
        _on_payload, _ = self._write("on", 0, teacher_state_sha256=teacher_state)
        off = telemetry_execute.load_checkpoint_files(
            self.plan, "off", 0, expected_teacher_state_sha256=teacher_state
        )
        on = telemetry_execute.load_checkpoint_files(
            self.plan, "on", 0, expected_teacher_state_sha256=teacher_state
        )
        self.assertEqual(off["status"], "loaded")
        self.assertEqual(on["status"], "loaded")
        self.assertIsNone(off["payload"]["pcm_model"])
        self.assertIsNotNone(on["payload"]["pcm_model"])

        stage = copy.deepcopy(self.model)
        frozen = telemetry_execute.initial_pcm_state(stage)
        off_loaded = telemetry_execute.load_off_state(stage, off["payload"], frozen)
        self.assertEqual(
            off_loaded["author_state_sha256"], off["record"]["author_state_sha256"]
        )
        self.assertEqual(
            off_loaded["pcm_state_sha256"], _state_sha(frozen)
        )
        on_loaded = telemetry_execute.load_on_state(stage, on["payload"])
        self.assertEqual(
            on_loaded["author_state_sha256"], on["record"]["author_state_sha256"]
        )
        self.assertEqual(
            on_loaded["pcm_state_sha256"], on["record"]["pcm_state_sha256"]
        )

    def test_off_head_is_frozen_initial_not_checkpoint_learned(self):
        learned = copy.deepcopy(self.model.pcm.state_dict())
        for value in learned.values():
            if torch.is_floating_point(value):
                value.add_(0.25)
        self._write("on", 20, pcm_override=learned)
        on = telemetry_execute.load_checkpoint_files(self.plan, "on", 20)
        off_payload, _ = self._write("off", 20)
        stage = copy.deepcopy(self.model)
        frozen = telemetry_execute.initial_pcm_state(stage)
        telemetry_execute.load_off_state(stage, off_payload, frozen)
        self.assertEqual(training.pcm_state_sha256(stage), _state_sha(frozen))
        self.assertNotEqual(
            training.pcm_state_sha256(stage), on["record"]["pcm_state_sha256"]
        )
        telemetry_execute.load_on_state(stage, on["payload"])
        self.assertEqual(
            training.pcm_state_sha256(stage), on["record"]["pcm_state_sha256"]
        )

    def test_missing_checkpoint_is_unobserved_not_fatal(self):
        result = telemetry_execute.load_checkpoint_files(self.plan, "off", 20)
        self.assertEqual(result["status"], "missing")
        self.assertIn("absent", result["reason"])
        checkpoint, _ = telemetry_execute.checkpoint_paths(self.plan, "on", 20)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({}, checkpoint)
        result = telemetry_execute.load_checkpoint_files(self.plan, "on", 20)
        self.assertEqual(result["status"], "missing")
        self.assertIn("incomplete", result["reason"])

    def test_binding_mismatches_fail_closed(self):
        teacher_state = _hex("teacher-state")
        payload, sidecar = self._write("off", 0, teacher_state_sha256=teacher_state)
        checkpoint_sha = telemetry.sha256_file(
            telemetry_execute.checkpoint_paths(self.plan, "off", 0)[0]
        )
        sidecar_sha = telemetry.sha256_file(
            telemetry_execute.checkpoint_paths(self.plan, "off", 0)[1]
        )
        base = {
            "plan": self.plan,
            "arm": "off",
            "step": 0,
            "checkpoint_sha256": checkpoint_sha,
            "sidecar_sha256": sidecar_sha,
            "checkpoint_path": telemetry_execute.checkpoint_paths(self.plan, "off", 0)[0],
            "sidecar_path": telemetry_execute.checkpoint_paths(self.plan, "off", 0)[1],
            "expected_teacher_state_sha256": teacher_state,
        }
        telemetry_execute.validate_checkpoint_binding(payload, sidecar, **base)

        mutations = [
            ("arm", "on"),
            ("step", 20),
            ("source_sha256", "0" * 64),
            ("protocol_sha256", "0" * 64),
        ]
        for key, value in mutations:
            changed = copy.deepcopy(payload)
            changed[key] = value
            with self.assertRaises(telemetry_execute.TelemetryFatal):
                telemetry_execute.validate_checkpoint_binding(changed, sidecar, **base)

        changed = copy.deepcopy(payload)
        changed["recipe"]["plan_sha256"] = "0" * 64
        changed["recipe_sha256"] = telemetry.canonical_sha256(changed["recipe"])
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(changed, sidecar, **base)

        changed = copy.deepcopy(payload)
        changed["manifest"]["sha256"] = "0" * 64
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(changed, sidecar, **base)

        changed = copy.deepcopy(sidecar)
        changed["saved_payload_verified"] = False
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(payload, changed, **base)

        changed = copy.deepcopy(sidecar)
        changed["recipe_sha256"] = "0" * 64
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(payload, changed, **base)

        changed = copy.deepcopy(payload)
        changed["state_verification"]["model_state_sha256"] = "0" * 64
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(changed, sidecar, **base)

    def test_on_requires_pcm_and_off_rejects_pcm(self):
        on_payload, on_sidecar = self._write("on", 20)
        checkpoint, sidecar_path = telemetry_execute.checkpoint_paths(self.plan, "on", 20)
        base = {
            "plan": self.plan,
            "arm": "on",
            "step": 20,
            "checkpoint_sha256": telemetry.sha256_file(checkpoint),
            "sidecar_sha256": telemetry.sha256_file(sidecar_path),
            "checkpoint_path": checkpoint,
            "sidecar_path": sidecar_path,
        }
        changed = copy.deepcopy(on_payload)
        changed["pcm_model"] = None
        changed["state_verification"]["pcm_state_sha256"] = None
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(changed, on_sidecar, **base)

        off_payload, off_sidecar = self._write("off", 20)
        checkpoint, sidecar_path = telemetry_execute.checkpoint_paths(self.plan, "off", 20)
        off_base = {
            **base,
            "arm": "off",
            "checkpoint_sha256": telemetry.sha256_file(checkpoint),
            "sidecar_sha256": telemetry.sha256_file(sidecar_path),
            "checkpoint_path": checkpoint,
            "sidecar_path": sidecar_path,
        }
        changed = copy.deepcopy(off_payload)
        changed["pcm_model"] = {"unexpected": torch.zeros(1)}
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.validate_checkpoint_binding(changed, off_sidecar, **off_base)

    def test_tampered_checkpoint_file_fails_closed(self):
        teacher_state = _hex("teacher-state")
        self._write("off", 0, teacher_state_sha256=teacher_state)
        checkpoint, _ = telemetry_execute.checkpoint_paths(self.plan, "off", 0)
        with checkpoint.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaises(telemetry_execute.TelemetryFatal):
            telemetry_execute.load_checkpoint_files(
                self.plan, "off", 0, expected_teacher_state_sha256=teacher_state
            )

    def test_recipe_stream_and_next_episode_bindings_are_enforced(self):
        teacher_state = _hex("teacher-state")
        payload, sidecar = self._write("on", 20, teacher_state_sha256=teacher_state)
        checkpoint, sidecar_path = telemetry_execute.checkpoint_paths(
            self.plan, "on", 20
        )
        base = {
            "plan": self.plan,
            "arm": "on",
            "step": 20,
            "checkpoint_sha256": telemetry.sha256_file(checkpoint),
            "sidecar_sha256": telemetry.sha256_file(sidecar_path),
            "checkpoint_path": checkpoint,
            "sidecar_path": sidecar_path,
            "expected_teacher_state_sha256": teacher_state,
        }
        telemetry_execute.validate_checkpoint_binding(payload, sidecar, **base)

        changed = copy.deepcopy(payload)
        changed["next_episode_path"] = "9999.npz"
        with self.assertRaisesRegex(
            telemetry_execute.TelemetryFatal, "next episode path"
        ):
            telemetry_execute.validate_checkpoint_binding(changed, sidecar, **base)

        changed = copy.deepcopy(payload)
        changed["recipe"]["episode_bindings"][0]["sha256"] = "0" * 64
        changed["recipe"]["episode_bindings_sha256"] = telemetry.canonical_sha256(
            changed["recipe"]["episode_bindings"]
        )
        changed["recipe_sha256"] = telemetry.canonical_sha256(changed["recipe"])
        changed_sidecar = copy.deepcopy(sidecar)
        changed_sidecar["recipe_sha256"] = changed["recipe_sha256"]
        with self.assertRaisesRegex(
            telemetry_execute.TelemetryFatal, "episode bindings"
        ):
            telemetry_execute.validate_checkpoint_binding(
                changed, changed_sidecar, **base
            )

    def test_missing_step0_pcm_head_binding_fails_closed(self):
        teacher_state = _hex("teacher-state")
        payload, sidecar = self._write("on", 0, teacher_state_sha256=teacher_state)
        checkpoint, sidecar_path = telemetry_execute.checkpoint_paths(
            self.plan, "on", 0
        )
        base = {
            "plan": self.plan,
            "arm": "on",
            "step": 0,
            "checkpoint_sha256": telemetry.sha256_file(checkpoint),
            "sidecar_sha256": telemetry.sha256_file(sidecar_path),
            "checkpoint_path": checkpoint,
            "sidecar_path": sidecar_path,
            "expected_teacher_state_sha256": teacher_state,
        }
        missing = copy.deepcopy(payload)
        missing["state_verification"].pop("pcm_head_sha256")
        missing_sidecar = copy.deepcopy(sidecar)
        missing_sidecar.pop("pcm_head_sha256")
        with self.assertRaisesRegex(
            telemetry_execute.TelemetryFatal, "PCM head"
        ):
            telemetry_execute.validate_checkpoint_binding(
                missing, missing_sidecar, **base
            )

        mismatched = copy.deepcopy(payload)
        mismatched["state_verification"]["pcm_head_sha256"] = _hex("wrong-head")
        mismatched_sidecar = copy.deepcopy(sidecar)
        mismatched_sidecar["pcm_head_sha256"] = _hex("wrong-head")
        with self.assertRaisesRegex(
            telemetry_execute.TelemetryFatal, "step-0 PCM head"
        ):
            telemetry_execute.validate_checkpoint_binding(
                mismatched, mismatched_sidecar, **base
            )


class CaseAndStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plan, _, _, _, _ = make_synthetic_plan(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_modes_rng_bn_grads_and_state_restored(self):
        model = TinyModel()
        model.train()
        # Seed a pre-existing gradient to prove it is preserved.
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter) * 0.5
        base_state = training.clone_state(model.state_dict())
        base_hash = training.state_dict_sha256(base_state)
        base_modes = telemetry_execute.snapshot_modes(model)
        base_grads = training.snapshot_grads(model)
        rng_proxy = CpuTorchProxy()
        rng_before = training.rng_snapshot("cpu", torch_mod=rng_proxy)
        episode = {**synthetic_episode(), "index": 0, "class_id": 4}
        before_state = training.full_state_sha256(model)
        case = telemetry_execute.run_case(
            model,
            episode,
            arm="on",
            step=0,
            plan=self.plan,
            base_state=base_state,
            base_state_sha256=base_hash,
            base_modes=base_modes,
            base_grads=base_grads,
            checkpoint_record={"status": "loaded", "pcm_state_sha256": _hex("pcm")},
            guard=NullGuard(),
            device="cpu",
            rng_torch_mod=rng_proxy,
            require_xpu=False,
        )
        self.assertEqual(case["status"], "completed")
        self.assertEqual(training.full_state_sha256(model), before_state)
        self.assertTrue(telemetry_execute.modes_equal(model, base_modes))
        self.assertTrue(training.grads_equal(model, base_grads))
        self.assertTrue(training.rng_equal(rng_before, training.rng_snapshot("cpu", torch_mod=rng_proxy), torch_mod=rng_proxy))
        self.assertTrue(case["state_restoration"]["agreement"]["full_state_restored"])
        self.assertTrue(case["state_restoration"]["segmentation"]["rng_restored"])

    def test_eval_starts_from_eval_mode_and_target_is_not_a_model_input(self):
        model = SpyTinyModel()
        base_state = training.clone_state(model.state_dict())
        base_hash = training.state_dict_sha256(base_state)
        base_modes = telemetry_execute.snapshot_modes(model)
        base_grads = training.snapshot_grads(model)
        episode = {**synthetic_episode(), "index": 0, "class_id": 4}
        case = telemetry_execute.run_case(
            model,
            episode,
            arm="off",
            step=0,
            plan=self.plan,
            base_state=base_state,
            base_state_sha256=base_hash,
            base_modes=base_modes,
            base_grads=base_grads,
            checkpoint_record={"status": "loaded", "pcm_state_sha256": _hex("pcm")},
            guard=NullGuard(),
            device="cpu",
            rng_torch_mod=CpuTorchProxy(),
            require_xpu=False,
        )
        self.assertEqual(case["status"], "completed")
        self.assertEqual(len(model.calls), 2)
        self.assertTrue(model.calls[0]["training"])
        self.assertFalse(model.calls[1]["training"])
        self.assertIsNone(model.calls[0]["class_id"])
        self.assertIsNone(model.calls[1]["class_id"])
        target = episode["target"]
        for call in model.calls:
            for value in (call["support"], call["query"], call["mask"], call["class_id"]):
                self.assertIsNot(value, target)
        self.assertTrue(case["segmentation"]["labels_used_after_logits"])
        self.assertTrue(case["segmentation"]["target_never_model_input"])
        self.assertFalse(case["label_exposure"]["class_id_passed_to_model"])
        self.assertFalse(case["label_exposure"]["target_passed_to_model"])
        self.assertTrue(case["label_exposure"]["support_mask_is_only_label_input"])
        self.assertEqual(case["agreement"]["mode"], "train")
        self.assertEqual(case["segmentation"]["mode"], "eval")

    def test_forward_failure_still_restores_state(self):
        class FailingModel(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                # Update BN state before failing.
                _ = self.few_shot_seg.encoder.encoder(support)
                raise ValueError("synthetic author incompatibility")

        model = FailingModel()
        base_state = training.clone_state(model.state_dict())
        base_hash = training.state_dict_sha256(base_state)
        base_modes = telemetry_execute.snapshot_modes(model)
        base_grads = training.snapshot_grads(model)
        before = training.full_state_sha256(model)
        case = telemetry_execute.run_case(
            model,
            {**synthetic_episode(), "index": 0, "class_id": 4},
            arm="off",
            step=0,
            plan=self.plan,
            base_state=base_state,
            base_state_sha256=base_hash,
            base_modes=base_modes,
            base_grads=base_grads,
            checkpoint_record={"status": "loaded"},
            guard=NullGuard(),
            device="cpu",
            rng_torch_mod=CpuTorchProxy(),
            require_xpu=False,
        )
        self.assertEqual(case["status"], "unsupported")
        self.assertEqual(training.full_state_sha256(model), before)
        self.assertIn("synthetic author incompatibility", case["agreement"]["error"]["message"])

    def test_state_restore_failure_is_fatal(self):
        model = TinyModel()
        base_state = training.clone_state(model.state_dict())
        base_hash = training.state_dict_sha256(base_state)
        base_modes = telemetry_execute.snapshot_modes(model)
        base_grads = training.snapshot_grads(model)
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.run_case(
                model,
                {**synthetic_episode(), "index": 0, "class_id": 4},
                arm="off",
                step=0,
                plan=self.plan,
                base_state=base_state,
                base_state_sha256=base_hash,
                base_modes=base_modes,
                base_grads=base_grads,
                checkpoint_record={"status": "loaded"},
                guard=NullGuard(),
                device="cpu",
                rng_torch_mod=BrokenRngProxy(),
                require_xpu=False,
            )
        self.assertEqual(caught.exception.classification, "state")


class FatalClassificationTests(unittest.TestCase):
    def test_typed_oom_without_message_is_resource_but_unrelated_runtime_is_not(self):
        typed = torch.OutOfMemoryError("synthetic")
        self.assertTrue(telemetry_execute._is_fatal_error(typed))
        self.assertEqual(
            telemetry_execute._failure_classification(typed), "resource"
        )
        self.assertTrue(
            telemetry_execute._is_fatal_error(RuntimeError("XPU out of memory"))
        )
        self.assertFalse(
            telemetry_execute._is_fatal_error(
                RuntimeError("synthetic author incompatibility")
            )
        )

    def test_rank_metric_re_raises_fatal_oom_but_keeps_other_diagnostics(self):
        matrix = torch.ones(2, 2)
        with (
            mock.patch.object(
                telemetry_execute.torch.linalg,
                "svdvals",
                side_effect=torch.OutOfMemoryError("synthetic"),
            ),
            self.assertRaises(torch.OutOfMemoryError),
        ):
            telemetry_execute._rank_metric(matrix, "synthetic")
        with mock.patch.object(
            telemetry_execute.torch.linalg,
            "svdvals",
            side_effect=RuntimeError("synthetic rank failure"),
        ):
            result = telemetry_execute._rank_metric(matrix, "synthetic")
        self.assertFalse(result["available"])
        self.assertIn("synthetic rank failure", result["reason"])

    def test_gradient_diagnostic_oom_is_fatal_before_eval(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, _, _, _, _ = make_synthetic_plan(root)
            model = SpyTinyModel()
            base_state = training.clone_state(model.state_dict())
            base_hash = training.state_dict_sha256(base_state)
            base_modes = telemetry_execute.snapshot_modes(model)
            base_grads = training.snapshot_grads(model)
            with (
                mock.patch.object(
                    telemetry_execute.torch.autograd,
                    "grad",
                    side_effect=torch.OutOfMemoryError("synthetic"),
                ),
                self.assertRaises(torch.OutOfMemoryError),
            ):
                telemetry_execute.run_case(
                    model,
                    {**synthetic_episode(), "index": 0, "class_id": 4},
                    arm="on",
                    step=0,
                    plan=plan,
                    base_state=base_state,
                    base_state_sha256=base_hash,
                    base_modes=base_modes,
                    base_grads=base_grads,
                    checkpoint_record={
                        "status": "loaded",
                        "pcm_state_sha256": _hex("pcm"),
                    },
                    guard=NullGuard(),
                    device="cpu",
                    rng_torch_mod=CpuTorchProxy(),
                    require_xpu=False,
                )
            self.assertEqual(len(model.calls), 1)
            self.assertTrue(model.calls[0]["training"])
            self.assertTrue(telemetry_execute.modes_equal(model, base_modes))
            self.assertTrue(training.grads_equal(model, base_grads))


class EpisodeLoaderTests(unittest.TestCase):
    def _write_archive(self, tmp: Path, *, target=None, mask=None):
        path = tmp / "0000.npz"
        support = np.zeros((1, 3, 2, 2), dtype=np.float32)
        query = np.ones((1, 3, 2, 2), dtype=np.float32)
        if mask is None:
            mask = np.array([[[1, 0], [0, 0]]], dtype=np.uint8)
        if target is None:
            target = np.array([[[0, 1], [0, 0]]], dtype=np.int64)
        np.savez(
            path,
            support=support,
            query=query,
            mask=mask,
            target=target,
            class_id=np.array(4, dtype=np.int64),
            support_patient=np.array("21"),
            query_patient=np.array("32"),
        )
        digest = telemetry.sha256_file(path)
        binding = {
            "index": 0,
            "path": "0000.npz",
            "resolved_path": str(path),
            "sha256": digest,
            "bytes": path.stat().st_size,
            "class_id": 4,
            "support_patient": "21",
            "query_patient": "32",
            "stage": "gt",
        }
        return binding

    def test_production_loader_shapes_and_target(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            binding = self._write_archive(root)
            loaded = telemetry_execute.production_episode_loader(binding, "cpu")
        self.assertEqual(tuple(loaded["support"].shape), (1, 3, 2, 2))
        self.assertEqual(tuple(loaded["query"].shape), (1, 3, 2, 2))
        self.assertEqual(tuple(loaded["mask"].shape), (1, 2, 2))
        self.assertEqual(tuple(loaded["target"].shape), (1, 2, 2))
        self.assertEqual(loaded["mask"].dtype, torch.bool)
        self.assertTrue(loaded["target"].dtype in (torch.int64, torch.int32))
        self.assertEqual(loaded["class_id"], 4)

    def test_production_loader_rejects_bad_mask_or_target(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            binding = self._write_archive(
                root, mask=np.zeros((1, 1, 2), dtype=np.uint8)
            )
            with self.assertRaises(ValueError):
                telemetry_execute.production_episode_loader(binding, "cpu")
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            binding = self._write_archive(
                root, target=np.full((1, 2, 2), 2, dtype=np.int64)
            )
            with self.assertRaises(ValueError):
                telemetry_execute.production_episode_loader(binding, "cpu")

    def test_segmentation_dice_conventions(self):
        # Class-1 logits are highest: full foreground prediction.
        logits = torch.tensor([[[[0.0]], [[2.0]]]])
        target_fg = torch.tensor([[[1]]], dtype=torch.long)
        result = telemetry_execute._segmentation_metrics(logits, target_fg)
        self.assertAlmostEqual(result["dice"], 1.0)
        self.assertEqual(result["dice_denominator"], 2)

        target_empty = torch.tensor([[[0]]], dtype=torch.long)
        result = telemetry_execute._segmentation_metrics(logits, target_empty)
        self.assertAlmostEqual(result["dice"], 0.0)

        # Class-0 logits are highest and the target is empty: both-empty.
        background = torch.tensor([[[[2.0]], [[0.0]]]])
        result = telemetry_execute._segmentation_metrics(background, target_empty)
        self.assertAlmostEqual(result["dice"], 1.0)
        self.assertEqual(result["dice_denominator"], 0)
        self.assertTrue(math.isfinite(result["ce"]))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plan, _, _, _, _ = make_synthetic_plan(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _timeline(self, rows):
        return {
            step: {"off": _status(step in rows), "on": _status(step in rows)}
            for step in telemetry.TIMELINE
        }

    def test_hypothesis_sign_pattern_and_no_selection(self):
        cases = []
        cases += _complete_cases(self.plan, 20, -0.2, 0.0)
        cases += _complete_cases(self.plan, 50, -0.1, 0.0)
        cases += _complete_cases(self.plan, 100, 0.3, 0.2)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({20, 50, 100}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        report = summary["hypothesis_report"]
        self.assertTrue(report["criterion_met"])
        self.assertTrue(report["criterion"])
        self.assertTrue(report["evaluated"])
        self.assertEqual(report["evaluability"], "partial")
        self.assertIsNotNone(report["partial_caveat"])
        self.assertFalse(report["undecidable"])
        self.assertEqual(
            report["matched_windows"][0]["consecutive_steps"], [20, 50]
        )
        self.assertEqual(
            report["matched_windows"][0]["adjacent_planned_steps"], [20, 50]
        )
        self.assertEqual(
            report["matched_windows"][0]["later_positive_dice_steps"], [100]
        )
        self.assertTrue(summary["no_auto_selection"]["selection"] is False)
        text = json.dumps(summary)
        self.assertNotIn("selected_checkpoint", text)
        self.assertNotIn("best_checkpoint", text)
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["degeneracy_diagnostics"]["unobserved_steps"], [0, 200, 400, 700, 1000])

    def test_no_hypothetical_false_positive(self):
        cases = _complete_cases(self.plan, 20, -0.2, 0.0) + _complete_cases(self.plan, 100, -0.1, 0.0)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({20, 100}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        report = summary["hypothesis_report"]
        self.assertIsNone(report["criterion_met"])
        self.assertIsNone(report["criterion"])
        self.assertFalse(report["evaluated"])
        self.assertTrue(report["undecidable"])
        self.assertIn(50, report["absent_checkpoint_steps"])

        cases = _complete_cases(self.plan, 20, -0.2, 0.0) + _complete_cases(self.plan, 50, -0.1, 0.0)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({20, 50}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        report = summary["hypothesis_report"]
        self.assertIsNone(report["criterion_met"])
        self.assertFalse(report["evaluated"])
        self.assertTrue(report["undecidable"])

        cases = _complete_cases(self.plan, 20, -0.2, 0.0)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({20}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        report = summary["hypothesis_report"]
        self.assertIsNone(report["criterion_met"])
        self.assertFalse(report["evaluated"])
        self.assertTrue(report["undecidable"])

    def test_complete_negative_timeline_is_false(self):
        cases = []
        for step in telemetry.TIMELINE:
            cases += _complete_cases(self.plan, step, -0.1, 0.0)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline(set(telemetry.TIMELINE)),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        report = summary["hypothesis_report"]
        self.assertFalse(report["criterion_met"])
        self.assertIs(report["criterion"], False)
        self.assertTrue(report["evaluated"])
        self.assertEqual(report["evaluability"], "complete")
        self.assertFalse(report["undecidable"])
        self.assertEqual(summary["status"], "completed")

    def test_mixed_checkpoint_or_episode_binding_is_rejected_before_aggregation(self):
        cases = _complete_cases(self.plan, 20, -0.2, 0.0)
        cases[0]["checkpoint"]["checkpoint_sha256"] = _hex("different-checkpoint")
        with self.assertRaises(telemetry.ProvenanceError):
            telemetry.summarize_timeline(
                self.plan,
                checkpoint_status=self._timeline({20}),
                cases=cases,
                initial_pcm_sha256=_hex("pcm"),
            )
        cases = _complete_cases(self.plan, 20, -0.2, 0.0)
        cases[1]["episode"]["sha256"] = _hex("different-episode")
        with self.assertRaises(telemetry.ProvenanceError):
            telemetry.summarize_timeline(
                self.plan,
                checkpoint_status=self._timeline({20}),
                cases=cases,
                initial_pcm_sha256=_hex("pcm"),
            )

    def test_incomplete_rows_do_not_produce_means(self):
        cases = _complete_cases(self.plan, 20, -0.2, 0.0) + _complete_cases(self.plan, 50, -0.1, 0.0)
        cases = [item for item in cases if not (item["step"] == 50 and item["arm"] == "on" and item["episode_index"] == 4)]
        cases += _complete_cases(self.plan, 100, 0.3, 0.2)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({20, 50, 100}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        row = next(item for item in summary["timeline_rows"] if item["step"] == 50)
        self.assertEqual(row["status"], "incomplete")
        self.assertFalse(row["aggregate"]["complete"])
        self.assertIsNone(row["aggregate"]["agreement_delta_on_minus_off"])
        report = summary["hypothesis_report"]
        self.assertIsNone(report["criterion_met"])
        self.assertFalse(report["evaluated"])
        self.assertTrue(report["undecidable"])
        self.assertEqual(report["evaluability"], "partial")

    def test_absent_checkpoint_versus_no_case_data(self):
        cases = _complete_cases(self.plan, 0, -0.1, 0.0)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({0, 20}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        present_without_data = next(
            item for item in summary["timeline_rows"] if item["step"] == 20
        )
        self.assertEqual(present_without_data["checkpoint_state"], "present")
        self.assertEqual(present_without_data["data_state"], "no_data")
        self.assertIn(20, summary["degeneracy_diagnostics"]["no_data_steps"])
        missing = next(
            item for item in summary["timeline_rows"] if item["step"] == 50
        )
        self.assertEqual(missing["checkpoint_state"], "absent")
        self.assertEqual(missing["data_state"], "absent")
        self.assertIn(50, summary["degeneracy_diagnostics"]["absent_checkpoint_steps"])

    def test_missing_checkpoint_is_unobserved_and_creates_no_case(self):
        cases = _complete_cases(self.plan, 0, -0.1, 0.0)
        summary = telemetry.summarize_timeline(
            self.plan,
            checkpoint_status=self._timeline({0}),
            cases=cases,
            initial_pcm_sha256=_hex("pcm"),
        )
        row = next(item for item in summary["timeline_rows"] if item["step"] == 20)
        self.assertEqual(row["status"], "unobserved")
        self.assertEqual(row["episodes"], [])
        self.assertIn("off", row["missing_arms"])
        self.assertIn("on", row["missing_arms"])


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plan, _, _, _, _ = make_synthetic_plan(self.root)
        self.model = TinyModel()

    def tearDown(self):
        self.tmp.cleanup()

    def test_execute_writes_cases_summary_and_no_aggregate_for_missing_steps(self):
        summary = run_synthetic_timeline(
            self.plan, self.root, steps=(0, 20, 50), model=self.model
        )
        self.assertEqual(summary["status"], "partial")
        observed = summary["execution"]["checkpoints_observed"]
        self.assertEqual(observed, [0, 20, 50])
        self.assertEqual(
            summary["execution"]["checkpoints_unobserved"],
            [100, 200, 400, 700, 1000],
        )
        self.assertGreater(len(summary["timeline_rows"]), 0)
        out = self.root / "out"
        self.assertTrue((out / "summary.json").is_file())
        self.assertTrue((out / "input-integrity.json").is_file())
        self.assertTrue((out / "source-integrity.json").is_file())
        self.assertTrue((out / "execution-safety.json").is_file())
        self.assertTrue((out / "cases" / "step-0000" / "off-episode-0000.json").is_file())
        self.assertTrue((out / "cases" / "step-0050" / "on-episode-0008.json").is_file())
        row = next(item for item in summary["timeline_rows"] if item["step"] == 100)
        self.assertEqual(row["status"], "unobserved")
        self.assertEqual(row["episodes"], [])
        self.assertFalse(summary["no_auto_selection"]["ranking"])

    def test_existing_output_is_never_overwritten(self):
        (self.root / "out").mkdir()
        with self.assertRaises(FileExistsError):
            run_synthetic_timeline(self.plan, self.root, steps=(0,), model=self.model)

    def test_second_run_is_refused(self):
        run_synthetic_timeline(self.plan, self.root, steps=(0,), model=self.model)
        with self.assertRaises(FileExistsError):
            run_synthetic_timeline(self.plan, self.root, steps=(0,), model=self.model)

    def test_missing_one_arm_does_not_run_or_fabricate(self):
        teacher_state = _hex("teacher-state")
        write_checkpoint(
            self.plan,
            self.model,
            "off",
            0,
            teacher_state_sha256=teacher_state,
        )
        out = self.root / "out"
        summary = telemetry_execute.execute_timeline(
            self.plan,
            output=out,
            guard=NullGuard(),
            model_factory=lambda: copy.deepcopy(self.model),
            checkpoint_reader=lambda arm, step: telemetry_execute.load_checkpoint_files(
                self.plan, arm, step, expected_teacher_state_sha256=teacher_state
            ),
            episode_loader=episode_loader,
            device="cpu",
            require_xpu=False,
            rng_torch_mod=CpuTorchProxy(),
            source_check=None,
        )
        self.assertEqual(summary["timeline_rows"][0]["status"], "unobserved")
        self.assertEqual(summary["timeline_rows"][0]["episodes"], [])
        self.assertEqual(summary["execution"]["cases_written"], 0)
        self.assertFalse((out / "cases").exists())

    def test_memory_failure_writes_failure_record(self):
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=self.root / "out",
                guard=FailingGuard(),
                model_factory=lambda: copy.deepcopy(self.model),
                checkpoint_reader=lambda arm, step: {
                    "status": "missing",
                    "arm": arm,
                    "step": step,
                },
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=CpuTorchProxy(),
                source_check=None,
            )
        self.assertEqual(caught.exception.classification, "guard")
        failure = json.loads((self.root / "out" / "failure.json").read_text())
        self.assertEqual(failure["classification"], "guard")
        self.assertFalse(failure["retry_performed"])
        self.assertFalse(failure["resume_supported"])

    def test_provenance_failure_stops_and_writes_failure_record(self):
        teacher_state = _hex("teacher-state")
        for step in (0, 20):
            for arm in ("off", "on"):
                write_checkpoint(
                    self.plan,
                    self.model,
                    arm,
                    step,
                    teacher_state_sha256=teacher_state,
                )
        # Corrupt only the step-20 on-arm sidecar.
        _, sidecar_path = telemetry_execute.checkpoint_paths(self.plan, "on", 20)
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["saved_payload_verified"] = False
        telemetry.write_json_exclusive(
            self.root / "tampered-sidecar.json", sidecar
        )
        sidecar_path.write_text(
            json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        out = self.root / "out"
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=out,
                guard=NullGuard(),
                model_factory=lambda: copy.deepcopy(self.model),
                checkpoint_reader=lambda arm, step: telemetry_execute.load_checkpoint_files(
                    self.plan, arm, step, expected_teacher_state_sha256=teacher_state
                ),
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=CpuTorchProxy(),
                source_check=None,
            )
        self.assertEqual(caught.exception.classification, "provenance")
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["status"], "failed")
        self.assertTrue((out / "cases" / "step-0000" / "off-episode-0000.json").is_file())
        self.assertFalse(
            (out / "cases" / "step-0020" / "off-episode-0000.json").exists()
        )

    def test_state_restore_failure_is_fatal_during_execution(self):
        teacher_state = _hex("teacher-state")
        write_checkpoint(
            self.plan,
            self.model,
            "off",
            0,
            teacher_state_sha256=teacher_state,
        )
        write_checkpoint(
            self.plan,
            self.model,
            "on",
            0,
            teacher_state_sha256=teacher_state,
        )
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=self.root / "out",
                guard=NullGuard(),
                model_factory=lambda: copy.deepcopy(self.model),
                checkpoint_reader=lambda arm, step: telemetry_execute.load_checkpoint_files(
                    self.plan, arm, step, expected_teacher_state_sha256=teacher_state
                ),
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=BrokenRngProxy(),
                source_check=None,
            )
        self.assertEqual(caught.exception.classification, "state")
        failure = json.loads((self.root / "out" / "failure.json").read_text())
        self.assertEqual(failure["classification"], "state")


    def test_oom_is_fatal_and_does_not_run_eval_or_later_episodes(self):
        teacher_state = _hex("teacher-state")
        for step in (0, 20):
            for arm in ("off", "on"):
                write_checkpoint(
                    self.plan,
                    self.model,
                    arm,
                    step,
                    teacher_state_sha256=teacher_state,
                )
        calls = []
        base_model = copy.deepcopy(self.model)

        class OomModel(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                calls.append(bool(self.training))
                raise RuntimeError("XPU out of memory: synthetic")

        def model_factory():
            model = OomModel()
            model.load_state_dict(base_model.state_dict(), strict=True)
            return model

        out = self.root / "out-oom"
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=out,
                guard=NullGuard(),
                model_factory=model_factory,
                checkpoint_reader=lambda arm, step: telemetry_execute.load_checkpoint_files(
                    self.plan, arm, step, expected_teacher_state_sha256=teacher_state
                ),
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=CpuTorchProxy(),
                source_check=None,
            )
        self.assertEqual(caught.exception.classification, "resource")
        self.assertEqual(calls, [True])
        self.assertFalse((out / "cases").exists())
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["classification"], "resource")
        self.assertFalse(failure["retry_performed"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["hypothesis_report"]["criterion"])
        self.assertEqual(
            summary["hypothesis_report"]["evaluability"], "insufficient"
        )

    def test_model_build_failure_writes_failure_without_fake_cases(self):
        out = self.root / "out-build-failure"
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=out,
                guard=NullGuard(),
                model_factory=lambda: (_ for _ in ()).throw(
                    RuntimeError("synthetic model build failure")
                ),
                checkpoint_reader=lambda arm, step: {
                    "status": "missing",
                    "arm": arm,
                    "step": step,
                },
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=CpuTorchProxy(),
                source_check=None,
            )
        self.assertEqual(caught.exception.classification, "implementation")
        self.assertFalse((out / "cases").exists())
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["classification"], "implementation")
        self.assertEqual(failure["cases_completed"], 0)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["hypothesis_report"]["criterion_met"])
        self.assertFalse(summary["hypothesis_report"]["evaluated"])


    def test_source_integrity_failure_publishes_failed_artifacts(self):
        calls = {"count": 0}

        def source_check():
            calls["count"] += 1
            if calls["count"] >= 3:
                raise RuntimeError("synthetic source integrity failure")
            return True

        out = self.root / "out-source-failure"
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=out,
                guard=NullGuard(),
                model_factory=lambda: copy.deepcopy(self.model),
                checkpoint_reader=lambda arm, step: {
                    "status": "missing",
                    "arm": arm,
                    "step": step,
                },
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=CpuTorchProxy(),
                source_check=source_check,
            )
        self.assertEqual(caught.exception.classification, "provenance")
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["error"]["type"], "RuntimeError")
        self.assertIn("synthetic source integrity failure", failure["error"]["message"])
        source = json.loads((out / "source-integrity.json").read_text())
        self.assertFalse(source["sources_unchanged"])
        self.assertTrue((out / "execution-safety.json").is_file())
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")

    def test_process_rng_restore_failure_is_fatal_and_recorded(self):
        out = self.root / "out-process-rng-failure"
        with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
            telemetry_execute.execute_timeline(
                self.plan,
                output=out,
                guard=NullGuard(),
                model_factory=lambda: copy.deepcopy(self.model),
                checkpoint_reader=lambda arm, step: {
                    "status": "missing",
                    "arm": arm,
                    "step": step,
                },
                episode_loader=episode_loader,
                device="cpu",
                require_xpu=False,
                rng_torch_mod=RaisingRngProxy(),
                source_check=None,
            )
        self.assertEqual(caught.exception.classification, "state")
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["classification"], "state")
        self.assertFalse(failure["process_rng_restore"]["restored"])
        self.assertEqual(
            failure["process_rng_restore"]["error"]["type"],
            "RuntimeError",
        )
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")


class ProductionBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plan, _, _, _, _ = make_synthetic_plan(self.root)
        (self.root / "off").mkdir()
        (self.root / "on").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_torch(self):
        fake = mock.Mock()
        fake.xpu.is_available.return_value = True
        fake.xpu.reset_peak_memory_stats = mock.Mock()
        return fake

    def test_main_returns_zero_only_for_completed(self):
        for status, expected in (
            ("completed", 0),
            ("partial", 1),
            ("failed", 1),
        ):
            output = self.root / f"out-{status}"
            with (
                mock.patch.object(telemetry_execute, "torch", self._fake_torch()),
                mock.patch.object(
                    telemetry_execute.training, "ExecutionGuard", MainGuard
                ),
                mock.patch.object(
                    telemetry_execute,
                    "execute_timeline",
                    return_value={"status": status},
                ) as run,
            ):
                code = telemetry_execute.main_execute(
                    self.plan,
                    output=output,
                    deadline_utc="2027-01-01T00:00:00+00:00",
                )
            self.assertEqual(code, expected)
            self.assertFalse(output.exists())
            run.assert_called_once()

    def test_main_expired_deadline_and_existing_output_create_no_artifacts(self):
        output = self.root / "out-expired"
        guard = MainGuard()
        guard.remaining = -1.0
        with (
            mock.patch.object(telemetry_execute, "torch", self._fake_torch()),
            mock.patch.object(
                telemetry_execute.training,
                "ExecutionGuard",
                side_effect=lambda *args, **kwargs: guard,
            ),
            mock.patch.object(telemetry_execute, "execute_timeline") as run,
            self.assertRaises(training.DeadlineExceededError),
        ):
            telemetry_execute.main_execute(
                self.plan,
                output=output,
                deadline_utc="2027-01-01T00:00:00+00:00",
            )
        self.assertFalse(output.exists())
        run.assert_not_called()

        output.mkdir()
        with (
            mock.patch.object(telemetry_execute, "torch", self._fake_torch()),
            mock.patch.object(
                telemetry_execute.training, "ExecutionGuard", MainGuard
            ),
            mock.patch.object(telemetry_execute, "execute_timeline") as run,
            self.assertRaises(FileExistsError),
        ):
            telemetry_execute.main_execute(
                self.plan,
                output=output,
                deadline_utc="2027-01-01T00:00:00+00:00",
            )
        self.assertEqual(list(output.iterdir()), [])
        run.assert_not_called()

    def _run_main_failure(
        self,
        *,
        name,
        build_side_effect=None,
        initial_side_effect=None,
        rng_side_effect=None,
    ):
        output = self.root / name
        model = TinyModel()
        build_patch = mock.patch.object(
            telemetry_execute,
            "build_production_model",
            side_effect=build_side_effect,
        ) if build_side_effect is not None else mock.patch.object(
            telemetry_execute,
            "build_production_model",
            return_value=(
                model,
                {
                    "precision_policy": {"name": "synth"},
                    "probe_initial_state": {"probe_author_match": True},
                },
                "a" * 64,
            ),
        )
        patches = [
            mock.patch.object(telemetry_execute, "torch", self._fake_torch()),
            mock.patch.object(
                telemetry_execute.training, "ExecutionGuard", MainGuard
            ),
            mock.patch.object(
                telemetry_execute,
                "_production_source_check",
                return_value=lambda: True,
            ),
            build_patch,
        ]
        if initial_side_effect is not None:
            patches.append(
                mock.patch.object(
                    telemetry_execute,
                    "initial_pcm_state",
                    side_effect=initial_side_effect,
                )
            )
        if rng_side_effect is not None:
            patches.append(
                mock.patch.object(
                    telemetry_execute.training,
                    "rng_snapshot",
                    side_effect=rng_side_effect,
                )
            )
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            with self.assertRaises(telemetry_execute.TelemetryFatal) as caught:
                telemetry_execute.main_execute(
                    self.plan,
                    output=output,
                    deadline_utc="2027-01-01T00:00:00+00:00",
                )
        self.assertFalse((output / "cases").exists())
        failure = json.loads((output / "failure.json").read_text())
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(failure["cases_completed"], 0)
        return caught.exception, failure

    def test_main_build_head_and_rng_failures_write_failure_records(self):
        caught, failure = self._run_main_failure(
            name="out-build",
            build_side_effect=training.ProbeInitialStateError(
                "synthetic missing probe head"
            ),
        )
        self.assertEqual(caught.classification, "provenance")
        self.assertEqual(failure["error"]["type"], "ProbeInitialStateError")
        self.assertEqual(failure["classification"], "provenance")

        caught, failure = self._run_main_failure(
            name="out-head",
            initial_side_effect=telemetry_execute.StateRestoreError(
                "synthetic head failure"
            ),
        )
        self.assertEqual(caught.classification, "state")
        self.assertEqual(failure["error"]["type"], "StateRestoreError")
        self.assertEqual(failure["classification"], "state")

        caught, failure = self._run_main_failure(
            name="out-rng",
            rng_side_effect=training.MemoryStatsError("synthetic RNG failure"),
        )
        self.assertEqual(caught.classification, "guard")
        self.assertEqual(failure["error"]["type"], "MemoryStatsError")
        self.assertEqual(failure["classification"], "guard")

    def test_build_production_model_verifies_probe_before_xpu_transfer(self):
        model = TinyModel()
        events = []
        model.to = mock.Mock(side_effect=lambda device: events.append(("to", device)))

        def verify(target, plan_doc, *, pcm_enabled):
            events.append(("verify", target, plan_doc, pcm_enabled))
            return {"probe_author_match": True}

        with (
            mock.patch.object(training, "build_model", return_value=model),
            mock.patch.object(
                training,
                "install_precision_policy",
                return_value={"name": "PrecisionPolicy"},
            ),
            mock.patch.object(training, "teacher_state_sha256", return_value="a" * 64),
            mock.patch.object(training, "author_state_sha256", return_value="a" * 64),
            mock.patch.object(
                training, "verify_probe_initial_state", side_effect=verify
            ) as verify_mock,
        ):
            result = telemetry_execute.build_production_model(self.plan)
        verify_mock.assert_called_once_with(
            model, self.plan["paired_plan"], pcm_enabled=True
        )
        self.assertEqual(events[0][0], "verify")
        self.assertEqual(events[1], ("to", "xpu"))
        self.assertEqual(result[2], "a" * 64)
        self.assertEqual(result[1]["probe_initial_state"], {"probe_author_match": True})

    def test_build_production_model_does_not_transfer_when_probe_check_fails(self):
        model = TinyModel()
        model.to = mock.Mock()
        with (
            mock.patch.object(training, "build_model", return_value=model),
            mock.patch.object(
                training,
                "install_precision_policy",
                return_value={"name": "PrecisionPolicy"},
            ),
            mock.patch.object(training, "teacher_state_sha256", return_value="a" * 64),
            mock.patch.object(training, "author_state_sha256", return_value="a" * 64),
            mock.patch.object(
                training,
                "verify_probe_initial_state",
                side_effect=training.ProbeInitialStateError(
                    "synthetic missing probe head"
                ),
            ),
            self.assertRaises(training.ProbeInitialStateError),
        ):
            telemetry_execute.build_production_model(self.plan)
        model.to.assert_not_called()


class CliPlanOnlyTests(unittest.TestCase):
    def test_execute_preview_requires_execute_without_importing_torch(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, _, _, _, _ = make_synthetic_plan(root)
            plan_path = root / "telemetry-plan.json"
            telemetry.write_json_exclusive(plan_path, plan)
            code = (
                "import importlib.util,sys\n"
                f"spec=importlib.util.spec_from_file_location('tp',r'{EXP / 'telemetry.py'}')\n"
                "m=importlib.util.module_from_spec(spec);sys.modules['tp']=m\n"
                "spec.loader.exec_module(m)\n"
                f"rc=m.main(['execute','--telemetry-plan',r'{plan_path}','--out',r'{root / 'out'}'])\n"
                "assert rc==0, rc\n"
                "assert 'torch' not in sys.modules, 'torch imported'\n"
                "assert 'numpy' not in sys.modules, 'numpy imported'\n"
                "print('ok')\n"
            )
            completed = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('"no_execution_performed": true', completed.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
