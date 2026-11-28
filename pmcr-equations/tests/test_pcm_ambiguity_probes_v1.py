"""Focused CPU-only tests for the PCM ambiguity probe plan and one probe path.

No real XPU, model weights, clinical arrays, evaluation manifest or scoring is
used.  Fake models are tiny CPU modules; execution tests inject a fake guard,
builder and episode loader.  The plan-path test runs in a subprocess and proves
that importing it does not import Torch.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import io
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "plan.py"
EXECUTE_PATH = ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "execute.py"
RUN_PATH = ROOT / "experiments" / "pcm-ambiguity-probes-v1" / "run.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


plan = _load("pcm_ambiguity_plan_test_v1", PLAN_PATH)
execute = _load("pcm_ambiguity_execute_test_v1", EXECUTE_PATH)
precision = execute.precision


class FakeGuard:
    max_bytes = plan.MAX_BYTES

    def __init__(self):
        self.checks = 0
        self.last_metrics = {
            "memory_allocated": 1,
            "memory_reserved": 2,
            "max_memory_allocated": 3,
            "max_memory_reserved": 4,
        }
        self.last_stage = None
        self.last_step = None

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        return self.last_metrics


class SilentGuard(FakeGuard):
    def __init__(self):
        super().__init__()
        self.last_metrics = None


class RestoreErrorGuard(FakeGuard):
    """Fail only on the post-restoration sample; earlier checks succeed."""

    def __call__(self, stage, step):
        if stage == "after_restore":
            from equation_pmcr.safety import MemoryStatsError

            raise MemoryStatsError("allocator statistics became unavailable")
        return super().__call__(stage, step)


class TinyPCM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 2)
        self.missing_singular = False

    def forward(self, z):
        h = self.proj(z)
        mb = h.transpose(0, 1) @ h
        reference = 0.5 * mb + 0.1
        loss_be = (mb - reference).square().sum()
        transport = torch.tensor(
            [[0.35, 0.25], [0.25, 0.15]], dtype=mb.dtype, device=mb.device
        )
        row = torch.tensor([0.6, 0.4], dtype=mb.dtype, device=mb.device)
        diagnostics = {
            "rank": 2,
            "requested_prototypes": 16,
            "transport_loss": transport,
            "row_marginal": row,
            "col_marginal": row,
            "normalizer_name": "fake",
            "svd_fn_name": "fake",
            "transport_solver_name": "fake",
            "transport_for_loss_name": "fake",
            "mu": 0.1,
        }
        if not self.missing_singular:
            diagnostics["singular_values"] = torch.tensor(
                [3.0, 2.0, 1.0], dtype=mb.dtype, device=mb.device
            )
        return {
            "loss_be": loss_be,
            "mb": mb,
            "reference": reference,
            "transport": transport,
            "diagnostics": diagnostics,
        }


class TinyProbeModel(torch.nn.Module):
    """CPU synthetic stand-in for the real PMCR model surface used by probes."""

    def __init__(self, mode="ok", missing_singular=False):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 1),
            torch.nn.BatchNorm2d(4),
        )
        self.classifier = torch.nn.Linear(4, 2)
        self.pcm = TinyPCM()
        self.pcm.missing_singular = missing_singular
        self.mode = mode
        self.restore_fail = mode == "raise_oom_restore"
        self.restore_oom = mode == "raise_oom_on_restore"
        self.has_crr = False
        self.equation_recipe = {}

    def load_state_dict(self, *args, **kwargs):
        if self.restore_oom:
            raise RuntimeError("CUDA out of memory: synthetic restore")
        if self.restore_fail:
            raise RuntimeError("synthetic state restore failure")
        return super().load_state_dict(*args, **kwargs)

    def encoder_parameters(self):
        return list(self.encoder.parameters())

    def export_upstream_state(self):
        state = {f"encoder.{k}": v for k, v in self.encoder.state_dict().items()}
        state.update({f"cls_unit.{k}": v for k, v in self.classifier.state_dict().items()})
        return state

    def forward(self, support, query, mask, class_id=None):
        support_features = self.encoder(support)
        query_features = self.encoder(query)
        # Consume CPU RNG so the probe's restoration is observable.
        torch.rand(1)
        np.random.rand()
        if self.mode == "raise_nonfinite_raw":
            raise ValueError("pcm loss must be finite and floating")
        if self.mode == "raise_l1_invalid":
            raise ValueError("l1-dot-mean rejects negative mean scores")
        if self.mode == "raise_solver":
            raise RuntimeError("Sinkhorn did not converge within the explicit iteration budget")
        if self.mode == "raise_cast_back":
            raise RuntimeError(
                "Explicit CPU64 transport cast-back failed marginal tolerance"
            )
        if self.mode == "raise_zero_marginal":
            # Mirrors the recorded preflight failure message from the adapter.
            raise precision.PrecisionPolicyInputError("row must be strictly positive")
        if self.mode == "raise_zero_marginal_adapter":
            row = torch.zeros(16, dtype=torch.float32)
            row[0] = 1.0
            self.pcm.transport_solver(
                torch.zeros((16, 8), dtype=torch.float32),
                row,
                torch.full((8,), 1.0 / 8.0, dtype=torch.float32),
                0.2,
            )
        if self.mode == "raise_row_sum_boundary":
            raise ValueError("row must sum to 1, got 1.0000000116860974")
        if self.mode == "raise_normalizer_sum":
            raise ValueError("softmax-dot-mean must sum to 1, got 1.5")
        if self.mode == "raise_solver_nonfinite":
            raise ValueError("Sinkhorn produced a non-finite transport plan")
        if self.mode == "raise_oom_restore":
            raise RuntimeError("CUDA out of memory: synthetic test")
        if self.mode == "raise_unsupported":
            raise NotImplementedError("capability not implemented")
        if self.mode == "raise_other":
            raise ValueError("unexpected contract problem")
        z = support_features.mean(dim=(2, 3))
        pcm = self.pcm(z)
        if self.mode == "zero_gradient":
            pcm["loss_be"] = pcm["loss_be"] * 0.0
        if self.mode == "nan_gradient":
            pcm["loss_be"] = torch.sqrt(pcm["loss_be"] - pcm["loss_be"].detach())
        pooled = support_features.mean(dim=(2, 3))
        logits = self.classifier(pooled).view(1, 2, 1, 1)
        logits = logits.expand(1, 2, support.shape[-2], support.shape[-1])
        return {
            "logits": logits,
            "loss_be": pcm["loss_be"],
            "pcm": pcm,
            "features": {
                "support": support_features,
                "query": query_features,
                "refined_query": query_features,
            },
        }


def make_episode(record=None):
    record = dict(record or {
        "index": 0,
        "sha256": "0" * 64,
        "class_id": 4,
        "support_patient": "21",
        "query_patient": "32",
    })
    target = torch.zeros(1, 8, 8, dtype=torch.long)
    target[:, :, :4] = 1
    return {
        **record,
        "support": torch.rand(1, 3, 8, 8),
        "query": torch.rand(1, 3, 8, 8),
        "mask": torch.ones(1, 8, 8, dtype=torch.bool),
        "target": target,
    }


def candidate(loss, normalizer="softmax-dot-mean", head_init="torch-default",
              transport_gradient="unrolled"):
    for item in plan.build_candidates():
        if (
            item["loss"] == loss
            and item["choices"]["normalizer"] == normalizer
            and item["choices"]["head_init"] == head_init
            and item["choices"]["transport_gradient"] == transport_gradient
        ):
            return item
    raise AssertionError("candidate not found")


def float32_drift_vector(length, *, direction, steps):
    """A unit-mass float32 vector with a small, explicit rounding drift."""
    vector = torch.full((length,), 1.0 / length, dtype=torch.float32)
    index = 1 if direction > 0 else 0
    value = vector[index]
    target = torch.tensor(
        float("inf") if direction > 0 else float("-inf"), dtype=torch.float32
    )
    for _ in range(steps):
        value = torch.nextafter(value, target)
    vector[index] = value
    return vector


def drifted_marginals():
    row = float32_drift_vector(3, direction=1, steps=4)
    col = float32_drift_vector(3, direction=-1, steps=4)
    return row, col


def drifting_normalizer(row, col):
    calls = {"count": 0}

    def normalizer(raw):
        vector = row if calls["count"] % 2 == 0 else col
        calls["count"] += 1
        return vector.to(dtype=raw.dtype, device=raw.device)

    return normalizer


def factory_cpu64_solver():
    from equation_pmcr.factory import cpu64_transport_wrapper
    from equation_pmcr.transport import log_sinkhorn

    solver = partial(
        log_sinkhorn,
        max_iter=plan.PROTOCOL["ot_iterations"],
        tol=plan.PROTOCOL["ot_tolerance"],
    )
    return cpu64_transport_wrapper(solver, plan.PROTOCOL["ot_tolerance"])


def paper_pcm(transport_for_loss, row=None, col=None):
    from equation_pmcr.pcm import PaperPCM, torch_default_head_initializer

    if row is None or col is None:
        row, col = drifted_marginals()
    return PaperPCM(
        channels=4,
        prototypes=3,
        heads=1,
        mu=plan.MU,
        normalizer=drifting_normalizer(row, col),
        head_initializer=torch_default_head_initializer,
        svd_fn=torch.linalg.svd,
        transport_solver=factory_cpu64_solver(),
        transport_for_loss=transport_for_loss,
    )


def paper_features(seed=11):
    generator = torch.Generator().manual_seed(seed)
    support = (torch.randn(4, 3, 2, dtype=torch.float32, generator=generator) * 0.5)
    query = (torch.randn(4, 2, 3, dtype=torch.float32, generator=generator) * 0.5)
    mask = torch.zeros(3, 2, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 0] = True
    mask[2, 1] = True
    return support, query, mask


def paper_images(seed=11):
    generator = torch.Generator().manual_seed(seed)
    support = (torch.randn(3, 3, 2, dtype=torch.float32, generator=generator) * 0.5)
    query = (torch.randn(3, 2, 3, dtype=torch.float32, generator=generator) * 0.5)
    mask = torch.zeros(3, 2, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 0] = True
    mask[2, 1] = True
    return support, query, mask


class PaperProbeModel(torch.nn.Module):
    """CPU probe wrapper using the actual PaperPCM and transport hooks."""

    def __init__(self, transport_gradient):
        super().__init__()
        from equation_pmcr.transport import (
            transport_fixed_detach,
            transport_identity,
        )

        loss_transport = (
            transport_identity if transport_gradient == "unrolled"
            else transport_fixed_detach
        )
        self.encoder = torch.nn.Conv2d(3, 4, 1)
        self.pcm = paper_pcm(loss_transport)
        self.has_crr = False
        self.equation_recipe = {}

    def encoder_parameters(self):
        return list(self.encoder.parameters())

    def export_upstream_state(self):
        return {f"encoder.{k}": v for k, v in self.encoder.state_dict().items()}

    def forward(self, support, query, mask, class_id=None):
        support_features = self.encoder(support)[0]
        query_features = self.encoder(query)[0]
        pcm = self.pcm(support_features, query_features, mask[0])
        base = support_features.mean(dim=0)
        logits = torch.stack((-base, base), dim=0).unsqueeze(0) * 0.001
        return {
            "logits": logits,
            "loss_be": pcm["loss_be"],
            "pcm": pcm,
            "features": {
                "support": support_features.unsqueeze(0),
                "query": query_features.unsqueeze(0),
                "refined_query": query_features.unsqueeze(0),
            },
        }


def paper_episode(record=None):
    record = dict(record or {
        "index": 0,
        "sha256": "0" * 64,
        "class_id": 4,
        "support_patient": "21",
        "query_patient": "32",
    })
    support, query, mask = paper_images()
    target = torch.zeros(1, 3, 2, dtype=torch.long)
    target[:, :, :1] = 1
    return {
        **record,
        "support": support.unsqueeze(0),
        "query": query.unsqueeze(0),
        "mask": mask.unsqueeze(0),
        "target": target,
    }


class AnalyticGradientProbeModel(torch.nn.Module):
    """CPU graph whose encoder-gradient directions are known in closed form.

    ``weight[0]`` reaches the Eq.15 segmentation loss (through the logits) and
    the raw PCM term; ``weight[1]`` reaches only the adapted L1-normalized
    operands.  Both PCM gradients are therefore constant directions, so every
    segmentation/PCM cosine in the probe row has a value derivable without
    calling ``execute.py``.
    """

    def __init__(self, raw_sign=1.0, *, zero_pcm_gradient=False,
                 zero_segmentation=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.5, 0.25], dtype=torch.float32))
        self.raw_sign = float(raw_sign)
        self.zero_pcm_gradient = zero_pcm_gradient
        self.zero_segmentation = zero_segmentation
        self.has_crr = False
        self.equation_recipe = {}

    def encoder_parameters(self):
        return [self.weight]

    def forward(self, support, query, mask, class_id=None):
        first, second = self.weight[0], self.weight[1]
        scale = 0.0 if self.zero_segmentation else 1.0
        logits = torch.stack((-scale * first, scale * first)).reshape(1, 2, 1, 1)
        sign = 0.0 if self.zero_pcm_gradient else self.raw_sign
        loss_be = 1.0 + sign * first
        one = torch.ones((), dtype=second.dtype, device=second.device)
        matched = torch.diag(torch.stack((second, one)))
        reference = torch.eye(2, dtype=second.dtype, device=second.device)
        marginal = torch.tensor([0.6, 0.4], dtype=second.dtype, device=second.device)
        diagnostics = {
            "rank": 2,
            "requested_prototypes": 2,
            "transport_loss": torch.ones_like(reference),
            "row_marginal": marginal,
            "col_marginal": marginal,
            "normalizer_name": "analytic",
            "svd_fn_name": "analytic",
            "transport_solver_name": "analytic",
            "transport_for_loss_name": "analytic",
            "mu": 0.1,
            "singular_values": torch.tensor([2.0, 1.0], dtype=second.dtype),
        }
        features = torch.ones(1, 4, 1, 1, dtype=second.dtype)
        return {
            "logits": logits,
            "loss_be": loss_be,
            "pcm": {
                "loss_be": loss_be,
                "mb": matched,
                "reference": reference,
                "transport": torch.tensor(
                    [[0.36, 0.24], [0.24, 0.16]], dtype=second.dtype
                ),
                "diagnostics": diagnostics,
            },
            "features": {
                "support": features,
                "query": features,
                "refined_query": features,
            },
        }


def analytic_episode():
    """One single-pixel episode matching the analytic probe graph."""
    return {
        "index": 0,
        "sha256": "0" * 64,
        "class_id": 4,
        "support_patient": "21",
        "query_patient": "32",
        "support": torch.zeros(1, 3, 1, 1),
        "query": torch.zeros(1, 3, 1, 1),
        "mask": torch.ones(1, 1, 1, dtype=torch.bool),
        "target": torch.zeros(1, 1, 1, dtype=torch.long),
    }


def analytic_adapted_gradient(value=0.25):
    """Closed-form dL/dw of the adapted loss on the analytic operands.

    ``matched = diag(w, 1)`` times a constant unit ``transport_loss``, against
    ``reference = I``, gives ``L(w) = (w/(1+w) - 1/2)^2 + (1/(1+w) - 1/2)^2``
    for ``w >= 0`` because both absolute-L1 masses are ``1 + w`` and ``2``.
    This computes the derivative directly, without autograd.
    """
    matched = value / (1.0 + value)
    remainder = 1.0 / (1.0 + value)
    shift = 1.0 / (1.0 + value) ** 2
    return 2.0 * (matched - 0.5) * shift + 2.0 * (remainder - 0.5) * (-shift)


def synthetic_manifest(base_dir, *, mutate=None):
    records = []
    for index in range(max(plan.EPISODE_INDICES) + 1):
        frozen = next((r for r in plan.FROZEN_EPISODES if r["index"] == index), plan.FROZEN_EPISODES[0])
        record = dict(frozen)
        record["index"] = index
        record["path"] = f"{index:04d}.npz"
        if index not in plan.EPISODE_INDICES:
            record["sha256"] = hashlib.sha256(f"placeholder-{index}".encode()).hexdigest()
        records.append(record)
    if mutate is not None:
        mutate(records)
    return {
        "schema": "pmcr-staged-training-episodes-v1",
        "stage": "gt",
        "num_organs": 4,
        "repeat_episodes": False,
        "split": dict(plan.FROZEN_SPLIT),
        "episode_records": records,
        "episodes": [record["path"] for record in records],
    }


def write_manifest(directory, document):
    path = Path(directory) / "manifest.json"
    raw = (json.dumps(document, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


class PlanTests(unittest.TestCase):
    def test_96_unique_candidates_and_fixed_axes(self):
        candidates = plan.build_candidates()
        self.assertEqual(len(candidates), 96)
        self.assertEqual(len({c["candidate_id"] for c in candidates}), 96)
        self.assertEqual({c["loss"] for c in candidates}, set(plan.LOSSES))
        for item in candidates:
            self.assertEqual(item["choices"]["transport"], "standard-sinkhorn")
            self.assertIs(item["crr_enabled"], False)
            self.assertIs(item["dice_enabled"], False)
            self.assertIs(item["pcm_enabled"], True)
            self.assertEqual(item["loss_is_paper_eq9"], item["loss"] == "raw-eq9")

    def test_plan_import_does_not_import_torch(self):
        script = (
            "import sys; "
            f"sys.path.insert(0, {str(PLAN_PATH.parent)!r}); "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import plan; "
            "assert 'torch' not in sys.modules, 'plan imported torch'; "
            "assert len(plan.build_candidates()) == 96; "
            "print('ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)

    def test_manifest_selection_is_six_training_only(self):
        with tempfile.TemporaryDirectory() as directory:
            document = synthetic_manifest(directory)
            selected = plan.validate_manifest_document(document, directory)
            self.assertEqual([r["index"] for r in selected["episodes"]], [0, 1, 2, 4, 7, 8])
            self.assertEqual([r["class_id"] for r in selected["episodes"]], [4, 4, 1, 1, 3, 3])
            for record in selected["episodes"]:
                self.assertIn(record["class_id"], plan.TRAIN_CLASSES)
                self.assertIn(record["support_patient"], plan.TRAIN_IDS)
                self.assertIn(record["query_patient"], plan.TRAIN_IDS)
                self.assertNotIn(record["class_id"], plan.NOVEL_CLASSES)

            held = synthetic_manifest(directory, mutate=lambda records: records[0].update({"class_id": 2}))
            with self.assertRaises(ValueError):
                plan.validate_manifest_document(held, directory)
            patient = synthetic_manifest(directory, mutate=lambda records: records[0].update({"support_patient": "1"}))
            with self.assertRaises(ValueError):
                plan.validate_manifest_document(patient, directory)

    def test_plan_hash_and_plan_file_no_clobber(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, digest = write_manifest(
                directory, synthetic_manifest(directory)
            )
            payload = plan.build_plan(
                manifest_path=manifest,
                expected_manifest_sha256=digest,
                sources={"fake.py": "hash"},
                upstream_audit={"commit": "fake"},
            )
            self.assertEqual(payload["candidate_count"], 96)
            self.assertEqual(payload["plan_sha256"], plan.plan_sha256(payload))
            changed = dict(payload)
            changed["candidate_count"] = 95
            self.assertNotEqual(payload["plan_sha256"], plan.plan_sha256(changed))
            path = Path(directory) / "plan.json"
            plan.write_plan(payload, path)
            with self.assertRaises(FileExistsError):
                plan.write_plan(payload, path)

    def test_real_build_plan_shape_binds_six_episodes_and_576_probes(self):
        payload = plan.build_plan()
        self.assertNotIn("episodes", payload)
        self.assertEqual(payload["candidate_count"], plan.EXPECTED_CANDIDATES)
        episodes = payload["frozen"]["episodes"]
        self.assertEqual(len(episodes), plan.EXPECTED_EPISODES)
        self.assertEqual([record["index"] for record in episodes], list(plan.EPISODE_INDICES))
        self.assertEqual(payload["feasibility"]["planned_probes"], plan.EXPECTED_PROBES)
        self.assertEqual(payload["feasibility"]["planned_probes"], 576)
        self.assertIs(payload["random_stream_policy"]["per_probe_seeds"], False)
        self.assertEqual(
            payload["random_stream_policy"]["design"],
            "controlled-common-random-numbers",
        )
        candidates, verified_episodes = plan.validate_plan_contract(
            payload, require_frozen_manifest=True
        )
        self.assertEqual(len(candidates), 96)
        self.assertEqual(len(verified_episodes), 6)

    def test_plan_binds_precision_policy_source_and_caveat(self):
        payload = plan.build_plan()
        policy = payload["transport_policy"]["solver_policy"]
        self.assertEqual(policy, plan.PRECISION_POLICY)
        self.assertEqual(policy["name"], "PrecisionPolicy")
        self.assertEqual(
            policy["solver_function"],
            "equation_pmcr.transport.log_sinkhorn",
        )
        self.assertIs(policy["injected_solver_allowed"], False)
        self.assertIs(policy["normalization"], False)
        self.assertIs(policy["marginal_adjustment"], False)
        self.assertIs(policy["exact_coupling"], False)
        self.assertEqual(policy["fallback"], "none")
        self.assertIn("float32 row and column sums may differ", policy["mathematical_caveat"])
        self.assertEqual(policy["ot_iterations"], 10000)
        self.assertEqual(policy["ot_tolerance"], 0.001)
        self.assertEqual(plan.MAX_BYTES, 4 * 1024**3)
        self.assertIn("retry", payload["numeric_policy"])
        self.assertEqual(payload["numeric_policy"]["retry"], "none; no resume")

        key = str(plan.PRECISION_POLICY_PATH.relative_to(plan.ROOT))
        self.assertIn(key, payload["sources"])
        self.assertEqual(
            payload["source_sha256"],
            plan.source_sha256(payload["sources"]),
        )

        tampered = json.loads(json.dumps(payload))
        tampered["sources"][key] = "0" * 64
        tampered["source_sha256"] = plan.source_sha256(tampered["sources"])
        tampered["plan_sha256"] = plan.plan_sha256(tampered)
        with self.assertRaises(ValueError):
            plan.verify_plan(tampered, tampered["plan_sha256"])

    def test_verify_plan_rejects_embedded_body_and_approved_hash_tamper(self):
        payload = plan.build_plan()
        approved = payload["plan_sha256"]
        self.assertEqual(plan.verify_plan(payload, approved), approved)

        embedded = json.loads(json.dumps(payload))
        embedded["plan_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            plan.verify_plan(embedded, approved)

        body = json.loads(json.dumps(payload))
        body["candidate_count"] = 95
        with self.assertRaises(ValueError):
            plan.verify_plan(body, approved)

        rehashed = json.loads(json.dumps(body))
        rehashed["plan_sha256"] = plan.plan_sha256(rehashed)
        with self.assertRaises(ValueError):
            plan.verify_plan(rehashed, approved)

    def test_plan_contract_rejects_top_level_empty_and_non_six_episodes(self):
        payload = plan.build_plan()
        top_level = json.loads(json.dumps(payload))
        top_level["episodes"] = top_level["frozen"]["episodes"]
        with self.assertRaises(ValueError):
            plan.validate_plan_contract(top_level, require_frozen_manifest=False)

        empty = json.loads(json.dumps(payload))
        empty["frozen"]["episodes"] = []
        empty["frozen"]["episode_metadata_sha256"] = hashlib.sha256(
            plan.canonical_json([]).encode()
        ).hexdigest()
        with self.assertRaises(ValueError):
            plan.validate_plan_contract(empty, require_frozen_manifest=False)

        five = json.loads(json.dumps(payload))
        five["frozen"]["episodes"] = five["frozen"]["episodes"][:5]
        five["frozen"]["episode_metadata_sha256"] = hashlib.sha256(
            plan.canonical_json(five["frozen"]["episodes"]).encode()
        ).hexdigest()
        with self.assertRaises(ValueError):
            plan.validate_plan_contract(five, require_frozen_manifest=False)

    def test_signed_svd_gauge_and_dtype(self):
        from equation_pmcr import pcm as pcm_equations
        from equation_pmcr.factory import cpu64_svd_wrapper

        matrix = torch.tensor(
            [[1.0, 2.0, 0.5], [0.5, -1.0, 3.0], [2.0, 1.5, -0.25], [-1.0, 0.25, 2.0]],
            dtype=torch.float64,
        )
        native_u, native_s, native_vh = pcm_equations.native_svd(matrix)
        canonical_u, canonical_s, canonical_vh = pcm_equations.canonical_paired_svd(matrix)
        torch.testing.assert_close(canonical_u @ torch.diag(canonical_s) @ canonical_vh, matrix)
        torch.testing.assert_close(canonical_u @ torch.diag(canonical_s) @ canonical_vh,
                                   native_u @ torch.diag(native_s) @ native_vh)
        pivot = canonical_u[canonical_u.abs().argmax(dim=0), torch.arange(canonical_u.shape[1])]
        self.assertTrue(bool((pivot >= 0).all()))
        native_pivot = native_u[native_u.abs().argmax(dim=0), torch.arange(native_u.shape[1])]
        signs = torch.where(native_pivot < 0, -1.0, 1.0)
        torch.testing.assert_close(canonical_u, native_u * signs.unsqueeze(0))
        torch.testing.assert_close(canonical_vh, native_vh * signs.unsqueeze(1))

        wrapped = cpu64_svd_wrapper(pcm_equations.native_svd)
        u, s, vh = wrapped(matrix.to(torch.float32))
        self.assertEqual(u.dtype, torch.float32)
        self.assertEqual(s.dtype, torch.float32)
        self.assertEqual(vh.dtype, torch.float32)
        torch.testing.assert_close(
            u @ torch.diag(s) @ vh, matrix.to(torch.float32), atol=1e-5, rtol=1e-5
        )


class PrecisionIntegrationTests(unittest.TestCase):
    def test_factory_cpu64_wrapper_rejects_same_valid_float32_drift(self):
        from equation_pmcr.transport import log_sinkhorn

        row, col = drifted_marginals()
        cost = torch.zeros((3, 3), dtype=torch.float32)
        row_drift = row.double().sum().item() - 1.0
        col_drift = col.double().sum().item() - 1.0
        self.assertGreater(row_drift, 0.0)
        self.assertLess(col_drift, 0.0)
        self.assertLess(abs(row_drift), 1e-6)
        self.assertLess(abs(col_drift), 1e-6)

        with self.assertRaisesRegex(ValueError, "sum to 1"):
            factory_cpu64_solver()(cost, row, col, plan.MU)

        policy = precision.PrecisionPolicy(
            tolerance=plan.PROTOCOL["ot_tolerance"],
            max_iter=plan.PROTOCOL["ot_iterations"],
        )
        returned = policy(cost, row, col, plan.MU)
        metrics = policy.last_metrics
        self.assertEqual(returned.dtype, torch.float32)
        self.assertTrue(metrics["accepted"])
        self.assertEqual(metrics["original_row_sum"], row.double().sum().item())
        self.assertEqual(metrics["original_col_sum"], col.double().sum().item())
        self.assertAlmostEqual(
            metrics["total_mass_difference"], row_drift - col_drift, places=15
        )
        self.assertEqual(metrics["original_to_work_adjustment_l1"], 0.0)
        self.assertLessEqual(metrics["max_castback_l1"], plan.PROTOCOL["ot_tolerance"])
        self.assertFalse(metrics["exact_coupling"])
        self.assertEqual(metrics["fallback"], "none")
        self.assertEqual(precision.SCOPE, metrics["scope"])

    def test_actual_paperpcm_gradient_survives_unrolled_and_fixed_plan(self):
        from equation_pmcr.transport import transport_fixed_detach, transport_identity

        row, col = drifted_marginals()
        expected_row_sum = row.double().sum().item()
        expected_col_sum = col.double().sum().item()
        for gradient, loss_transport in (
            ("unrolled", transport_identity),
            ("fixed-plan", transport_fixed_detach),
        ):
            with self.subTest(gradient=gradient):
                item = candidate("raw-eq9", transport_gradient=gradient)
                model = PaperProbeModel(gradient)
                self.assertIs(model.pcm.transport_for_loss, loss_transport)
                policy = execute.install_precision_policy(
                    model, item, protocol=plan.protocol_object()
                )
                self.assertIs(model.pcm.transport_solver, policy)
                support, query, mask = paper_features()
                support.requires_grad_()
                query.requires_grad_()
                output = model.pcm(support, query, mask)
                check = execute._check_pcm_transport_grad(model, output, item)
                self.assertIsNotNone(check)
                self.assertTrue(check["raw_plan_requires_grad"])
                self.assertTrue(check["cost_requires_grad"])
                self.assertEqual(check["loss_side_matches_raw_values"], True)
                if gradient == "unrolled":
                    self.assertTrue(check["loss_side_requires_grad"])
                else:
                    self.assertFalse(check["loss_side_requires_grad"])
                    self.assertTrue(check["fixed_plan_detaches_only_at_loss_side"])
                output["loss_be"].backward()
                self.assertIsNotNone(support.grad)
                self.assertIsNotNone(query.grad)
                self.assertTrue(torch.isfinite(support.grad).all())
                self.assertTrue(torch.isfinite(query.grad).all())
                self.assertGreater(float(support.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(query.grad.abs().sum().item()), 0.0)
                metrics = policy.last_metrics
                self.assertTrue(metrics["accepted"])
                self.assertEqual(metrics["original_row_sum"], expected_row_sum)
                self.assertEqual(metrics["original_col_sum"], expected_col_sum)
                self.assertEqual(metrics["original_to_work_adjustment_l1"], 0.0)
                self.assertFalse(metrics["exact_coupling"])
                self.assertEqual(metrics["fallback"], "none")

    def test_probe_row_records_policy_masses_no_adjustment_and_grad_status(self):
        item = candidate("raw-eq9", transport_gradient="fixed-plan")
        model = PaperProbeModel("fixed-plan")
        execute.install_precision_policy(model, item, protocol=plan.protocol_object())
        row, col = drifted_marginals()
        expected_row_sum = row.double().sum().item()
        expected_col_sum = col.double().sum().item()

        result = execute.probe_episode(
            model, paper_episode(), item, guard=FakeGuard(), sequence=101,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["completed"])
        solver = result["metrics"]["transport_solver_policy"]
        self.assertTrue(solver["installed"])
        self.assertEqual(solver["name"], "PrecisionPolicy")
        self.assertEqual(solver["actual_class"], "_GradCheckedPrecisionPolicy")
        self.assertEqual(solver["solver"], "log_sinkhorn")
        self.assertEqual(
            solver["expected_solver"], "equation_pmcr.transport.log_sinkhorn"
        )
        self.assertEqual(solver["ot_iterations"], 10000)
        self.assertEqual(solver["ot_tolerance"], 0.001)
        self.assertIs(solver["normalization"], False)
        self.assertIs(solver["marginal_adjustment"], False)
        self.assertIs(solver["clipping"], False)
        self.assertIs(solver["renormalization"], False)
        self.assertIs(solver["exact_coupling"], False)
        self.assertEqual(solver["fallback"], "none")
        self.assertIn("float32 row and column sums may differ", solver["mathematical_caveat"])
        self.assertTrue(solver["installation"]["factory_recipe_unchanged"])
        self.assertTrue(solver["installation"]["factory_capability_checks_preserved"])
        self.assertIs(solver["installation"]["injected_solver_allowed"], False)

        metrics = solver["adapter_metrics"]
        self.assertTrue(metrics["accepted"])
        self.assertEqual(metrics["original_row_sum"], expected_row_sum)
        self.assertEqual(metrics["original_col_sum"], expected_col_sum)
        self.assertAlmostEqual(
            metrics["total_mass_difference"], expected_row_sum - expected_col_sum,
            places=15,
        )
        self.assertGreater(metrics["absolute_mass_difference"], 1e-8)
        self.assertLess(metrics["absolute_mass_difference"], 1e-6)
        self.assertEqual(metrics["original_to_work_row_l1"], 0.0)
        self.assertEqual(metrics["original_to_work_col_l1"], 0.0)
        self.assertEqual(metrics["original_to_work_adjustment_l1"], 0.0)
        self.assertGreaterEqual(
            metrics["max_castback_l1"], metrics["max_l1_lower_bound"]
        )
        self.assertLessEqual(metrics["max_castback_l1"], plan.PROTOCOL["ot_tolerance"])
        self.assertFalse(metrics["exact_coupling"])
        self.assertEqual(metrics["fallback"], "none")
        self.assertIn("numerical-interface-completion", metrics["scope"])

        self.assertEqual(
            result["metrics"]["marginals"]["row"]["mass"], expected_row_sum
        )
        self.assertEqual(
            result["metrics"]["marginals"]["col"]["mass"], expected_col_sum
        )
        grad = solver["grad_check"]
        self.assertTrue(grad["raw_plan_requires_grad"])
        self.assertFalse(grad["loss_side_requires_grad"])
        self.assertTrue(grad["fixed_plan_detaches_only_at_loss_side"])
        self.assertEqual(grad["transport_gradient"], "fixed-plan")
        self.assertEqual(result["metrics"]["transport_plan"]["dtype"], "torch.float32")
        self.assertTrue(result["state"]["state_restored"])
        self.assertTrue(result["state"]["rng_restored"])
        self.assertTrue(result["state"]["parameter_unchanged"])
        self.assertEqual(result["state"]["optimizer_updates"], 0)
        self.assertEqual(result["state"]["bank_updates"], 0)

    def test_install_after_actual_factory_build_preserves_recipe(self):
        from torch import nn
        from torch.nn import functional as F

        from equation_pmcr.factory import ExecutionProtocol, build_model
        from equation_pmcr.transport import (
            log_sinkhorn,
            transport_fixed_detach,
        )
        from equation_pmcr.upstream import _upstream_baseline

        class TinyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 256, 3, padding=1, bias=False)

            def forward(self, x, low_level=False):
                return F.adaptive_avg_pool2d(self.conv(x).relu(), (8, 8))

        protocol = ExecutionProtocol(
            ot_iterations=plan.PROTOCOL["ot_iterations"],
            ot_tolerance=plan.PROTOCOL["ot_tolerance"],
            query_descriptors=4,
            relation_dim=16,
            kernel_size=3,
            kernel_padding=1,
            feature_hw=8,
            prototype_grid=2,
            transport_backend=plan.PROTOCOL["transport_backend"],
            svd_backend=plan.PROTOCOL["svd_backend"],
        )
        item = candidate("raw-eq9", transport_gradient="fixed-plan")

        def build():
            author = _upstream_baseline(
                align=False, coco_init=False, encoder_factory=TinyEncoder,
                proto_grid_size=2, feature_hw=8,
            )
            return build_model(
                item["choices"], protocol, pcm_enabled=True, crr_enabled=False,
                stage="gt", test_author=author, architecture_only_for_restore=True,
            )

        model = build()
        self.assertEqual(model.pcm.transport_solver.__name__, "live_cpu64_transport")
        self.assertIs(model.pcm.transport_for_loss, transport_fixed_detach)
        recipe_before = json.loads(json.dumps(model.equation_recipe))
        policy = execute.install_precision_policy(model, item, protocol=protocol)
        self.assertIs(model.pcm.transport_solver, policy)
        self.assertIsInstance(policy, precision.PrecisionPolicy)
        self.assertIs(policy.solver_function, log_sinkhorn)
        self.assertEqual(
            policy.solver_settings,
            {"max_iter": 10000, "tol": 0.001},
        )
        self.assertIs(model.pcm.transport_for_loss, transport_fixed_detach)
        self.assertEqual(json.loads(json.dumps(model.equation_recipe)), recipe_before)
        installation = policy.installation
        self.assertTrue(installation["installed_after_factory_build"])
        self.assertEqual(installation["factory_solver_replaced"], "live_cpu64_transport")
        self.assertEqual(
            installation["factory_transport_for_loss"], "transport_fixed_detach"
        )
        self.assertTrue(installation["factory_capability_checks_preserved"])
        self.assertTrue(installation["factory_recipe_unchanged"])
        self.assertTrue(installation["numeric_policy_modified"])
        self.assertIs(installation["injected_solver_allowed"], False)
        self.assertNotIn(
            "solver", inspect.signature(execute.install_precision_policy).parameters
        )
        self.assertFalse(hasattr(precision, "last_metrics"))

        other = build()
        self.assertIsNot(other.pcm.transport_solver, policy)
        self.assertEqual(other.pcm.transport_solver.__name__, "live_cpu64_transport")
        rejected = json.loads(json.dumps(item))
        rejected["choices"]["transport"] = "printed-positive"
        with self.assertRaises(execute.FatalProbeError) as raised:
            execute.install_precision_policy(other, rejected, protocol=protocol)
        self.assertEqual(raised.exception.status, "provenance")
        self.assertEqual(other.pcm.transport_solver.__name__, "live_cpu64_transport")

    def test_policy_failure_is_solver_cap_with_honest_adapter_metrics(self):
        item = candidate("raw-eq9", transport_gradient="unrolled")
        model = PaperProbeModel("unrolled")
        model.pcm.transport_solver = precision.PrecisionPolicy(
            tolerance=1e-12,
            max_iter=plan.PROTOCOL["ot_iterations"],
        )
        result = execute.probe_episode(
            model, paper_episode(), item, guard=FakeGuard(), sequence=102,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(result["status"], "solver_cap")
        self.assertFalse(result["completed"])
        self.assertEqual(result["failure"]["subtype"], "solver_iteration_or_cast")
        # An explicit iteration-cap exhaustion is solver-cap evidence; it is
        # still distinct from invalid-marginal or non-finite equation evidence.
        self.assertTrue(result["failure"]["is_equation_evidence"])
        solver = result["failure"]["solver_policy"]
        self.assertTrue(solver["installed"])
        self.assertFalse(solver["adapter_metrics"]["accepted"])
        self.assertIsNotNone(solver["adapter_metrics"]["original_row_sum"])
        self.assertEqual(
            solver["adapter_metrics"]["original_to_work_adjustment_l1"], 0.0
        )
        self.assertEqual(solver["fallback"], "none")
        self.assertTrue(result["state"]["state_restored"])
        self.assertTrue(result["state"]["rng_restored"])


class ProbeTests(unittest.TestCase):
    def setUp(self):
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)

    def test_probe_completes_restores_state_and_does_not_apply_gradients(self):
        model = TinyProbeModel()
        item = candidate("raw-eq9")
        episode = make_episode()
        rng_before = execute.rng_snapshot(torch_mod=torch, device_type="cpu")
        params_before = execute.parameter_sha256(model)
        row = execute.probe_episode(
            model, episode, item, guard=FakeGuard(), sequence=1,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "completed")
        self.assertTrue(row["completed"])
        self.assertEqual(row["metrics"]["loss"]["label"], item["loss_label"])
        self.assertTrue(row["metrics"]["loss"]["is_paper_eq9"])
        self.assertTrue(row["metrics"]["loss"]["raw_eq9"]["available"])
        self.assertTrue(row["metrics"]["loss"]["l1_normalized_adaptation"]["available"])
        self.assertTrue(row["metrics"]["gradient"]["raw_eq9"]["available"])
        self.assertTrue(row["metrics"]["gradient"]["l1_normalized_adaptation"]["available"])
        self.assertTrue(row["metrics"]["gradient"]["segmentation_eq15"]["available"])
        self.assertFalse(row["metrics"]["ranks"]["attention"]["available"])
        self.assertTrue(row["metrics"]["ranks"]["prototype_mb"]["available"])
        self.assertTrue(row["metrics"]["ranks"]["feature_support"]["available"])
        self.assertEqual(row["metrics"]["dtypes"]["support"], "torch.float32")
        self.assertEqual(row["metrics"]["dtypes"]["transport"], "torch.float32")
        self.assertTrue(row["state"]["parameter_unchanged"])
        self.assertTrue(row["state"]["state_restored"])
        self.assertTrue(row["state"]["rng_restored"])
        self.assertTrue(row["state"]["gradients_untouched"])
        self.assertGreater(row["state"]["changed_state_entries_before_restore"], 0)
        self.assertTrue(row["state"]["changed_buffers_before_restore"])
        self.assertEqual(row["state"]["optimizer_updates"], 0)
        self.assertEqual(row["state"]["bank_updates"], 0)
        self.assertEqual(execute.parameter_sha256(model), params_before)
        self.assertTrue(execute.rng_equal(rng_before, torch_mod=torch, device_type="cpu"))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_adapted_raw_eq9_overflow_is_wrapper_limitation(self):
        model = TinyProbeModel(mode="raise_nonfinite_raw")
        item = candidate("l1-normalized-adaptation")
        episode = make_episode()
        rng_before = execute.rng_snapshot(torch_mod=torch, device_type="cpu")
        row = execute.probe_episode(
            model, episode, item, guard=FakeGuard(), sequence=2,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "nonfinite")
        self.assertFalse(row["completed"])
        self.assertTrue(row["failure"]["raw_eq9_overflow"])
        self.assertFalse(row["failure"]["adapted_objective_reached"])
        self.assertFalse(row["failure"]["is_equation_evidence"])
        self.assertTrue(row["failure"]["wrapper_limitation"])
        self.assertIn("wrapper limitation", row["failure"]["classification_note"])
        self.assertTrue(row["state"]["state_restored"])
        self.assertTrue(row["state"]["rng_restored"])
        self.assertTrue(execute.rng_equal(rng_before, torch_mod=torch, device_type="cpu"))

    def test_raw_eq9_overflow_on_raw_candidate_is_a_numeric_failure(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="raise_nonfinite_raw"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=2,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "nonfinite")
        self.assertTrue(row["failure"]["raw_eq9_overflow"])
        self.assertTrue(row["failure"]["is_equation_evidence"])
        self.assertNotIn("classification_note", row["failure"])
        self.assertFalse(row["completed"])

    def test_undefined_gradient_is_null_with_reason_not_nonfinite(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="zero_gradient"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=2,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "completed")
        self.assertTrue(row["completed"])
        raw = row["metrics"]["gradient"]["raw_eq9"]
        self.assertFalse(raw["available"])
        self.assertIsNone(raw["value"])
        self.assertEqual(raw["undefined_kind"], "below_floor")
        self.assertIn("below the explicit floor", raw["reason"])
        cosine = row["metrics"]["gradient"]["cosine_raw_vs_adapted"]
        self.assertFalse(cosine["available"])
        self.assertIsNone(cosine["value"])
        self.assertIn("raw gradient norm:", cosine["reason"])

    def test_truly_nonfinite_gradient_is_recorded_separately(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="nan_gradient"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=2,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "nonfinite")
        self.assertEqual(row["failure"]["subtype"], "gradient_nonfinite")
        self.assertTrue(row["failure"]["is_equation_evidence"])
        self.assertIn("non-finite", row["failure"]["message"])
        self.assertIn("genuinely non-finite", row["failure"]["details"]["classification"])
        self.assertFalse(row["completed"])

    def test_equation_failures_are_distinct_and_implementation_is_fatal(self):
        cases = (
            ("raise_l1_invalid", "invalid_marginal"),
            ("raise_solver", "solver_cap"),
            ("raise_unsupported", "unsupported"),
        )
        for mode, expected in cases:
            with self.subTest(mode=mode):
                row = execute.probe_episode(
                    TinyProbeModel(mode=mode), make_episode(), candidate("raw-eq9"),
                    guard=FakeGuard(), sequence=3, torch_mod=torch, device_type="cpu",
                )
                self.assertEqual(row["status"], expected)
                self.assertTrue(row["failure"]["is_equation_evidence"])
                self.assertFalse(row["failure"]["fatal"])

        model = TinyProbeModel(mode="raise_other")
        episode = make_episode()
        rng_before = execute.rng_snapshot(torch_mod=torch, device_type="cpu")
        params_before = execute.parameter_sha256(model)
        with self.assertRaises(execute.FatalProbeError) as raised:
            execute.probe_episode(
                model, episode, candidate("raw-eq9"),
                guard=FakeGuard(), sequence=4, torch_mod=torch, device_type="cpu",
            )
        self.assertEqual(raised.exception.status, "implementation")
        self.assertTrue(raised.exception.row["failure"]["fatal"])
        self.assertEqual(execute.parameter_sha256(model), params_before)
        self.assertTrue(execute.rng_equal(rng_before, torch_mod=torch, device_type="cpu"))

    def test_cpu64_cast_back_failure_is_solver_numerical_not_equation_evidence(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="raise_cast_back"), make_episode(), candidate("raw-eq9"),
            guard=FakeGuard(), sequence=6, torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "solver_cap")
        self.assertNotEqual(row["status"], "invalid_marginal")
        self.assertEqual(row["failure"]["subtype"], "cpu64_cast_back")
        self.assertFalse(row["failure"]["is_equation_evidence"])
        self.assertIn("solver numerical/cast failure", row["failure"]["classification_note"])
        self.assertFalse(row["completed"])

    def test_cpu64_row_sum_precision_is_solver_interface_not_marginal_evidence(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="raise_row_sum_boundary"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=6,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "solver_cap")
        self.assertNotEqual(row["status"], "invalid_marginal")
        self.assertEqual(row["failure"]["subtype"], "cpu64_marginal_precision")
        self.assertFalse(row["failure"]["is_equation_evidence"])
        self.assertIn(
            "solver/interface precision failure",
            row["failure"]["classification_note"],
        )
        self.assertFalse(row["completed"])

    def test_solver_zero_marginal_is_solver_domain_not_equation_evidence(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="raise_zero_marginal"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=6,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "unsupported")
        self.assertNotEqual(row["status"], "invalid_marginal")
        self.assertEqual(row["failure"]["subtype"], "solver_zero_marginal")
        self.assertFalse(row["failure"]["is_equation_evidence"])
        self.assertFalse(row["failure"]["fatal"])
        self.assertFalse(row["completed"])
        self.assertIn(
            "solver domain/numerical limitation",
            row["failure"]["classification_note"],
        )
        details = row["failure"]["details"]
        self.assertEqual(details["rejected_marginal"], "row")
        self.assertIn("no floor, clip", details["repair"])
        self.assertIn("retry", details["repair"])
        self.assertIn("Eq.7 accepts", details["not_evidence_of"])

    def test_installed_adapter_zero_marginal_reports_both_marginal_stats(self):
        model = TinyProbeModel(mode="raise_zero_marginal_adapter")
        model.pcm.transport_solver = precision.PrecisionPolicy(tolerance=1e-3)
        row = execute.probe_episode(
            model, make_episode(), candidate("raw-eq9"), guard=FakeGuard(),
            sequence=6, torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["failure"]["subtype"], "solver_zero_marginal")
        self.assertFalse(row["failure"]["is_equation_evidence"])
        self.assertEqual(row["failure"]["details"]["rejected_marginal"], "row")
        solver = row["failure"]["solver_policy"]
        self.assertTrue(solver["installed"])
        self.assertEqual(solver["fallback"], "none")
        metrics = solver["adapter_metrics"]
        self.assertFalse(metrics["accepted"])
        self.assertEqual(metrics["fallback"], "none")
        stats = metrics["marginal_diagnostics"]
        self.assertEqual(stats["row"]["dtype"], "torch.float32")
        self.assertIs(stats["row"]["finite"], True)
        self.assertEqual(stats["row"]["min"], 0.0)
        self.assertEqual(stats["row"]["count_exactly_zero"], 15)
        self.assertEqual(stats["row"]["count_negative"], 0)
        self.assertEqual(stats["row"]["total"], 1.0)
        self.assertTrue(stats["col"]["available"])
        self.assertEqual(stats["col"]["count_exactly_zero"], 0)
        json.dumps(row["failure"], allow_nan=False)
        self.assertTrue(row["state"]["state_restored"])
        self.assertTrue(row["state"]["rng_restored"])

    def test_negative_and_non_domain_marginal_rejections_stay_invalid_marginal(self):
        negative = precision.PrecisionPolicyInputError(
            "row must be non-negative", code="negative_marginal", marginal="row"
        )
        negative_failure = execute.classify_exception(negative, "forward")
        self.assertEqual(negative_failure.status, "invalid_marginal")
        self.assertEqual(negative_failure.subtype, "unit_mass_contract")
        self.assertTrue(negative_failure.is_equation_evidence)
        self.assertFalse(negative_failure.fatal)

        named_negative = ValueError("l1-dot-mean rejects negative mean scores")
        named_failure = execute.classify_exception(named_negative, "forward")
        self.assertEqual(named_failure.status, "invalid_marginal")
        self.assertTrue(named_failure.is_equation_evidence)

        normalizer_sum = execute.precision.PrecisionPolicyInputError(
            "row must sum to 1 within its torch.float32 provenance allowance, got 1.5",
            code="marginal_sum",
            marginal="row",
        )
        sum_failure = execute.classify_exception(normalizer_sum, "forward")
        self.assertEqual(sum_failure.status, "invalid_marginal")
        self.assertTrue(sum_failure.is_equation_evidence)

    def test_named_normalizer_sum_failure_remains_invalid_marginal_evidence(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="raise_normalizer_sum"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=6,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "invalid_marginal")
        self.assertTrue(row["failure"]["is_equation_evidence"])
        self.assertNotIn("classification_note", row["failure"])

    def test_solver_generated_nonfinite_plan_is_not_equation_evidence(self):
        row = execute.probe_episode(
            TinyProbeModel(mode="raise_solver_nonfinite"), make_episode(),
            candidate("raw-eq9"), guard=FakeGuard(), sequence=6,
            torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "nonfinite")
        self.assertEqual(row["failure"]["subtype"], "solver_nonfinite_plan")
        self.assertFalse(row["failure"]["is_equation_evidence"])
        self.assertIn("solver numerical failure", row["failure"]["classification_note"])
        self.assertFalse(row["completed"])

    def test_guard_telemetry_is_attached_honestly_after_restoration(self):
        row = execute.probe_episode(
            TinyProbeModel(), make_episode(), candidate("raw-eq9"),
            guard=FakeGuard(), sequence=7, torch_mod=torch, device_type="cpu",
        )
        telemetry = row["guard"]
        self.assertTrue(telemetry["available"])
        self.assertEqual(telemetry["sampled_stage"], "after_restore")
        self.assertEqual(telemetry["max_allocated"], 3)
        self.assertEqual(telemetry["max_reserved"], 4)
        self.assertFalse(telemetry["per_episode_peak"])
        self.assertIn("running process peak", telemetry["peak_scope"])

        silent = execute.probe_episode(
            TinyProbeModel(), make_episode(), candidate("raw-eq9"),
            guard=SilentGuard(), sequence=8, torch_mod=torch, device_type="cpu",
        )
        self.assertFalse(silent["guard"]["available"])
        self.assertIsNone(silent["guard"]["max_allocated"])
        self.assertIsNone(silent["guard"]["max_reserved"])
        self.assertIn("no allocator statistics", silent["guard"]["reason"])
        self.assertTrue(silent["completed"])

    def test_guard_error_after_restoration_fails_stop_with_resource_status(self):
        with self.assertRaises(execute.FatalProbeError) as raised:
            execute.probe_episode(
                TinyProbeModel(), make_episode(), candidate("raw-eq9"),
                guard=RestoreErrorGuard(), sequence=9,
                torch_mod=torch, device_type="cpu",
            )
        self.assertEqual(raised.exception.status, "resource")
        row = raised.exception.row
        self.assertEqual(row["status"], "resource")
        self.assertFalse(row["completed"])
        self.assertFalse(row["guard"]["available"])
        self.assertEqual(row["guard"]["error"]["status"], "resource")
        failure = row["failure"]
        self.assertEqual(failure["status"], "resource")
        self.assertEqual(failure["phase"], "guard")
        self.assertEqual(failure["exception_type"], "MemoryStatsError")
        self.assertFalse(failure["is_equation_evidence"])

    def test_oom_during_restoration_keeps_resource_and_actual_type(self):
        with self.assertRaises(execute.FatalProbeError) as raised:
            execute.probe_episode(
                TinyProbeModel(mode="raise_oom_on_restore"), make_episode(),
                candidate("raw-eq9"), guard=FakeGuard(), sequence=10,
                torch_mod=torch, device_type="cpu",
            )
        self.assertEqual(raised.exception.status, "resource")
        row = raised.exception.row
        self.assertEqual(row["status"], "resource")
        self.assertFalse(row["completed"])
        failure = row["failure"]
        self.assertEqual(failure["status"], "resource")
        self.assertEqual(failure["phase"], "restore")
        self.assertEqual(failure["subtype"], "state_restore")
        self.assertEqual(failure["exception_type"], "RuntimeError")
        self.assertTrue(failure["fatal"])
        self.assertFalse(failure["is_equation_evidence"])
        errors = failure["details"]["errors"]
        self.assertEqual(errors[0]["label"], "state restore")
        self.assertEqual(errors[0]["status"], "resource")
        self.assertEqual(errors[0]["exception_type"], "RuntimeError")
        self.assertTrue(row["guard"]["available"])

    def test_missing_optional_metric_is_reported_unavailable(self):
        row = execute.probe_episode(
            TinyProbeModel(missing_singular=True), make_episode(), candidate("raw-eq9"),
            guard=FakeGuard(), sequence=5, torch_mod=torch, device_type="cpu",
        )
        self.assertEqual(row["status"], "completed")
        self.assertFalse(row["metrics"]["ranks"]["svd_singular"]["available"])
        self.assertIsNone(row["metrics"]["ranks"]["svd_singular"]["value"])


class GradientCosineMetricTests(unittest.TestCase):
    """Closed-form checks of the norm/cosine helpers behind the probe row."""

    parameter = torch.zeros(2, dtype=torch.float32)

    def _norm(self, gradient):
        return execute._gradient_metric(
            (gradient,), (self.parameter,), plan.MIN_DEFINED_NORM
        )

    def _cosine(self, first, second, first_norm, second_norm, **labels):
        return execute._gradient_cosine(
            (first,), (second,), first_norm, second_norm,
            plan.MIN_DEFINED_NORM, **labels,
        )

    def test_positive_negative_and_orthogonal_cosines_are_exact(self):
        cases = (
            ("positive", [2.0, 0.0], [1.0, 0.0], 1.0),
            ("negative", [2.0, 0.0], [-1.5, 0.0], -1.0),
            ("orthogonal", [1.0, 0.0], [0.0, 3.0], 0.0),
            ("positive-scaled", [3.0, 4.0], [6.0, 8.0], 1.0),
            ("negative-scaled", [3.0, 4.0], [-7.5, -10.0], -1.0),
        )
        for name, first_values, second_values, expected in cases:
            with self.subTest(case=name):
                first = torch.tensor(first_values)
                second = torch.tensor(second_values)
                first_norm = self._norm(first)
                second_norm = self._norm(second)
                self.assertTrue(first_norm["available"])
                self.assertTrue(second_norm["available"])
                self.assertAlmostEqual(
                    first_norm["value"], float(first.double().norm()), places=15
                )
                self.assertAlmostEqual(
                    second_norm["value"], float(second.double().norm()), places=15
                )
                cosine = self._cosine(first, second, first_norm, second_norm)
                self.assertTrue(cosine["available"])
                self.assertAlmostEqual(cosine["value"], expected, places=15)
                self.assertAlmostEqual(
                    cosine["dot"],
                    float((first.double() * second.double()).sum()),
                    places=15,
                )

    def test_zero_no_path_and_nonfinite_gradients_stay_undefined(self):
        zero = torch.zeros(2)
        one = torch.ones(2)
        zero_norm = self._norm(zero)
        one_norm = self._norm(one)
        self.assertFalse(zero_norm["available"])
        self.assertEqual(zero_norm["undefined_kind"], "below_floor")
        self.assertIn("below the explicit floor", zero_norm["reason"])
        self.assertTrue(one_norm["available"])

        no_path = execute._gradient_metric(
            (None,), (self.parameter,), plan.MIN_DEFINED_NORM
        )
        self.assertFalse(no_path["available"])
        self.assertEqual(no_path["undefined_kind"], "no_path")
        self.assertIn("no path", no_path["reason"])
        nonfinite_norm = self._norm(torch.tensor([float("nan"), 0.0]))
        self.assertFalse(nonfinite_norm["available"])
        self.assertEqual(nonfinite_norm["undefined_kind"], "nonfinite")

        # Default labels stay the ones the existing raw-vs-adapted row uses.
        default = self._cosine(zero, one, zero_norm, one_norm)
        self.assertFalse(default["available"])
        self.assertIsNone(default["value"])
        self.assertIn("raw gradient norm:", default["reason"])

        labelled = self._cosine(
            zero, one, zero_norm, one_norm,
            first_label="segmentation", second_label="raw",
        )
        self.assertFalse(labelled["available"])
        self.assertIn("segmentation gradient norm:", labelled["reason"])
        self.assertNotIn("raw gradient norm:", labelled["reason"])

        second_undefined = self._cosine(
            one, zero, one_norm, zero_norm,
            first_label="segmentation", second_label="adapted",
        )
        self.assertIn("adapted gradient norm:", second_undefined["reason"])

        no_path_cosine = self._cosine(None, one, no_path, one_norm)
        self.assertFalse(no_path_cosine["available"])
        self.assertEqual(no_path_cosine["undefined_kind"], "undefined")
        self.assertIn("raw gradient norm:", no_path_cosine["reason"])

        nonfinite = self._cosine(
            torch.tensor([float("nan"), 0.0]), one, one_norm, one_norm
        )
        self.assertFalse(nonfinite["available"])
        self.assertEqual(nonfinite["undefined_kind"], "nonfinite")
        self.assertIn("non-finite", nonfinite["reason"])


class AnalyticGradientProbeTests(unittest.TestCase):
    """Probe the analytic CPU graph and compare with closed-form cosines."""

    def setUp(self):
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)

    def _probe(self, loss, sequence=201, **model_kwargs):
        return execute.probe_episode(
            AnalyticGradientProbeModel(**model_kwargs), analytic_episode(),
            candidate(loss), guard=FakeGuard(), sequence=sequence,
            torch_mod=torch, device_type="cpu",
        )

    def test_graph_cosines_match_closed_form_directions(self):
        sigmoid_one = 1.0 / (1.0 + math.exp(-1.0))
        adapted_gradient = abs(analytic_adapted_gradient())
        for sign, expected in ((1.0, 1.0), (-1.0, -1.0)):
            with self.subTest(raw_sign=sign):
                row = self._probe("raw-eq9", raw_sign=sign)
                self.assertEqual(row["status"], "completed")
                self.assertTrue(row["completed"])
                gradient = row["metrics"]["gradient"]
                self.assertAlmostEqual(
                    gradient["segmentation_eq15"]["value"], sigmoid_one, places=6
                )
                self.assertEqual(gradient["raw_eq9"]["value"], 1.0)
                self.assertAlmostEqual(
                    gradient["l1_normalized_adaptation"]["value"],
                    adapted_gradient, places=6,
                )
                cosine_seg_raw = gradient["cosine_segmentation_vs_raw"]
                self.assertTrue(cosine_seg_raw["available"])
                self.assertAlmostEqual(cosine_seg_raw["value"], expected, places=12)
                # weight[0] drives segmentation/raw only and weight[1] drives the
                # adapted operands only, so both cross cosines are exactly zero.
                self.assertEqual(
                    gradient["cosine_segmentation_vs_adapted"]["value"], 0.0
                )
                self.assertEqual(gradient["cosine_raw_vs_adapted"]["value"], 0.0)
                self.assertEqual(gradient["selected_pcm_gradient"], "raw Eq.9")
                self.assertAlmostEqual(
                    gradient["cosine_segmentation_vs_selected"]["value"],
                    expected, places=12,
                )
                self.assertTrue(row["state"]["parameter_unchanged"])
                self.assertTrue(row["state"]["rng_restored"])
                self.assertEqual(row["state"]["optimizer_updates"], 0)

    def test_selected_cosine_follows_the_candidate_loss(self):
        raw_row = self._probe("raw-eq9")
        adapted_row = self._probe("l1-normalized-adaptation", sequence=202)
        raw_gradient = raw_row["metrics"]["gradient"]
        adapted_gradient = adapted_row["metrics"]["gradient"]
        for gradient in (raw_gradient, adapted_gradient):
            self.assertAlmostEqual(
                gradient["cosine_segmentation_vs_raw"]["value"], 1.0, places=12
            )
            self.assertEqual(
                gradient["cosine_segmentation_vs_adapted"]["value"], 0.0
            )
            self.assertIn("cosine_segmentation_vs_raw", gradient["scope"])
            self.assertIn("cosine_segmentation_vs_adapted", gradient["scope"])
            self.assertIn("cosine_segmentation_vs_selected", gradient["scope"])
            self.assertIn("cosine_raw_vs_adapted", gradient["scope"])
        self.assertEqual(raw_gradient["selected_pcm_gradient"], "raw Eq.9")
        self.assertEqual(
            adapted_gradient["selected_pcm_gradient"], "adapted L1-normalized"
        )
        self.assertEqual(
            raw_gradient["cosine_segmentation_vs_selected"],
            raw_gradient["cosine_segmentation_vs_raw"],
        )
        self.assertEqual(
            adapted_gradient["cosine_segmentation_vs_selected"],
            adapted_gradient["cosine_segmentation_vs_adapted"],
        )
        self.assertNotEqual(
            raw_gradient["cosine_segmentation_vs_selected"]["value"],
            adapted_gradient["cosine_segmentation_vs_selected"]["value"],
        )

    def test_zero_raw_gradient_keeps_raw_cosines_undefined_with_reason(self):
        row = self._probe("raw-eq9", zero_pcm_gradient=True)
        self.assertEqual(row["status"], "completed")
        gradient = row["metrics"]["gradient"]
        self.assertEqual(gradient["raw_eq9"]["undefined_kind"], "below_floor")
        for key in (
            "cosine_segmentation_vs_raw",
            "cosine_segmentation_vs_selected",
            "cosine_raw_vs_adapted",
        ):
            metric = gradient[key]
            self.assertFalse(metric["available"], key)
            self.assertIsNone(metric["value"], key)
            self.assertIn("raw gradient norm:", metric["reason"], key)
        self.assertTrue(gradient["cosine_segmentation_vs_adapted"]["available"])
        self.assertEqual(gradient["cosine_segmentation_vs_adapted"]["value"], 0.0)

    def test_selected_cosine_uses_adapted_when_only_raw_is_undefined(self):
        row = self._probe("l1-normalized-adaptation", zero_pcm_gradient=True)
        self.assertEqual(row["status"], "completed")
        gradient = row["metrics"]["gradient"]
        self.assertFalse(gradient["cosine_segmentation_vs_raw"]["available"])
        self.assertTrue(gradient["cosine_segmentation_vs_adapted"]["available"])
        self.assertEqual(gradient["selected_pcm_gradient"], "adapted L1-normalized")
        self.assertTrue(gradient["cosine_segmentation_vs_selected"]["available"])
        self.assertEqual(
            gradient["cosine_segmentation_vs_selected"],
            gradient["cosine_segmentation_vs_adapted"],
        )

    def test_zero_segmentation_gradient_keeps_every_cosine_undefined(self):
        for loss in ("raw-eq9", "l1-normalized-adaptation"):
            with self.subTest(loss=loss):
                row = self._probe(loss, zero_segmentation=True)
                self.assertEqual(row["status"], "completed")
                gradient = row["metrics"]["gradient"]
                self.assertEqual(
                    gradient["segmentation_eq15"]["undefined_kind"], "below_floor"
                )
                self.assertTrue(gradient["raw_eq9"]["available"])
                self.assertTrue(
                    gradient["l1_normalized_adaptation"]["available"]
                )
                for key in (
                    "cosine_segmentation_vs_raw",
                    "cosine_segmentation_vs_adapted",
                    "cosine_segmentation_vs_selected",
                ):
                    metric = gradient[key]
                    self.assertFalse(metric["available"], key)
                    self.assertIsNone(metric["value"], key)
                    self.assertIn("segmentation gradient norm:", metric["reason"], key)


class ExecutionTests(unittest.TestCase):
    def _builder(self, modes):
        calls = []

        def builder(**kwargs):
            calls.append(kwargs)
            mode = modes[len(calls) - 1] if len(calls) <= len(modes) else "ok"
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(11)
                model = TinyProbeModel(mode=mode, missing_singular=False)
            model.equation_recipe = {
                "choices": kwargs["choices"],
                "pcm_enabled": True,
                "crr_enabled": False,
            }
            return model

        return builder, calls

    def _plan_doc(self, count=2):
        candidates = plan.build_candidates()[:count]
        episodes = [
            {
                **next(r for r in plan.FROZEN_EPISODES if r["index"] == index),
                "path": f"/synthetic/{index:04d}.npz",
            }
            for index in plan.EPISODE_INDICES
        ]
        document = {
            "schema": plan.SCHEMA_PLAN,
            "source_sha256": "synthetic-source",
            "protocol": plan.PROTOCOL,
            "candidates": candidates,
            "candidate_count": len(candidates),
            "frozen": {
                "seed": plan.SEED,
                "episodes": episodes,
                "episode_metadata_sha256": hashlib.sha256(
                    plan.canonical_json(episodes).encode()
                ).hexdigest(),
            },
        }
        document["plan_sha256"] = plan.plan_sha256(document)
        return document

    def _run(self, builder, counts, modes):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            summary = execute.execute_plan(
                self._plan_doc(counts), out,
                guard=FakeGuard(),
                build_model_fn=builder,
                episode_loader=lambda record, **kwargs: make_episode(record),
                source_check=lambda: {"ok": True, "hashes": {"fake": "hash"}},
                xpu_require=lambda: None,
                device="cpu",
                _allow_mock_inputs=True,
            )
            files = {
                "probes": (out / "probes.jsonl").is_file(),
                "summary": (out / "summary.json").is_file(),
                "failure": (out / "failure.json").is_file(),
            }
            rows = [
                json.loads(line) for line in (out / "probes.jsonl").read_text().splitlines()
            ] if files["probes"] else []
            return summary, files, rows

    def test_execute_continues_past_invalid_marginal_and_crr_is_off(self):
        builder, calls = self._builder(["raise_l1_invalid", "ok"])
        summary, files, rows = self._run(builder, 2, ["raise_l1_invalid", "ok"])
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["episodes_planned"], 12)
        self.assertEqual(summary["episodes_per_candidate"], 6)
        self.assertEqual(summary["episodes_attempted"], 12)
        self.assertEqual(summary["episodes_completed"], 6)
        self.assertEqual(summary["episodes_not_attempted"], 0)
        self.assertEqual(summary["episodes_attempted_noncompleted"], 6)
        self.assertEqual(summary["status_counts"].get("invalid_marginal"), 6)
        self.assertEqual(summary["status_counts"].get("completed"), 6)
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIs(call["crr_enabled"], False)
            self.assertIs(call["pcm_enabled"], True)
            self.assertEqual(call["teacher_state_key"], "upstream_model")
            self.assertEqual(call["initialization_seed"], plan.SEED)
        self.assertTrue(files["probes"])
        self.assertTrue(files["summary"])
        self.assertFalse(files["failure"])
        self.assertEqual(len(rows), 12)
        self.assertEqual({row["candidate_loss"] for row in rows},
                         {"raw-eq9", "l1-normalized-adaptation"})
        completed = next(row for row in rows if row["status"] == "completed")
        self.assertEqual(completed["metrics"]["loss"]["label"], plan.LOSS_LABELS["l1-normalized-adaptation"])
        self.assertFalse(completed["metrics"]["loss"]["is_paper_eq9"])
        self.assertEqual(rows[0]["candidate_author_state_sha256"], rows[-1]["candidate_author_state_sha256"])

    def test_execute_stops_after_fatal_implementation_error_and_binds_hashes(self):
        builder, calls = self._builder(["raise_other", "ok"])
        summary, files, rows = self._run(builder, 2, ["raise_other", "ok"])
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["fatal"]["status"], "implementation")
        self.assertEqual(summary["episodes_planned"], 12)
        self.assertEqual(summary["episodes_attempted"], 1)
        self.assertEqual(summary["episodes_not_attempted"], 11)
        self.assertEqual(summary["candidates_started"], 1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(files["failure"])
        self.assertEqual(len(rows), 1)
        self.assertIsNotNone(rows[0]["candidate_author_state_sha256"])
        self.assertIsNotNone(rows[0]["candidate_pcm_head_sha256"])

    def test_oom_plus_restore_failure_preserves_both_and_stays_resource(self):
        builder, calls = self._builder(["raise_oom_restore", "ok"])
        summary, files, rows = self._run(builder, 2, ["raise_oom_restore", "ok"])
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["fatal"]["status"], "resource")
        self.assertEqual(summary["episodes_attempted"], 1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(files["failure"])
        self.assertEqual(len(rows), 1)
        failure = rows[0]["failure"]
        self.assertEqual(failure["status"], "resource")
        self.assertEqual(failure["primary_failure"]["status"], "resource")
        self.assertEqual(failure["restoration_failure"]["phase"], "restore")
        self.assertEqual(summary["fatal"]["details"]["primary_failure"]["status"], "resource")
        self.assertIn("restoration_failure", summary["fatal"]["details"])
        self.assertIsNotNone(rows[0]["candidate_author_state_sha256"])
        self.assertIsNotNone(rows[0]["candidate_pcm_head_sha256"])

    def test_all_noncompleted_probes_yield_failed_summary(self):
        builder, calls = self._builder(["raise_l1_invalid", "raise_l1_invalid"])
        summary, files, rows = self._run(
            builder, 2, ["raise_l1_invalid", "raise_l1_invalid"]
        )
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["episodes_attempted"], 12)
        self.assertEqual(summary["episodes_completed"], 0)
        self.assertEqual(summary["status_counts"].get("invalid_marginal"), 12)
        self.assertIsNone(summary["fatal"])
        self.assertFalse(files["failure"])
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(calls), 2)

    def test_zero_marginal_probes_are_non_fatal_and_not_retried(self):
        builder, calls = self._builder(["raise_zero_marginal", "raise_zero_marginal"])
        summary, files, rows = self._run(
            builder, 2, ["raise_zero_marginal", "raise_zero_marginal"]
        )
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["fatal"])
        self.assertFalse(files["failure"])
        # Exactly one attempt per planned probe: no retry, no hidden repair.
        self.assertEqual(summary["episodes_attempted"], 12)
        self.assertEqual(summary["episodes_completed"], 0)
        self.assertEqual(summary["status_counts"].get("unsupported"), 12)
        self.assertNotIn("invalid_marginal", summary["status_counts"])
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(calls), 2)
        for row in rows:
            self.assertEqual(row["failure"]["subtype"], "solver_zero_marginal")
            self.assertFalse(row["failure"]["is_equation_evidence"])
            self.assertIsNone(row["metrics"])

    def test_all_completed_probes_yield_completed_summary(self):
        builder, calls = self._builder(["ok"])
        summary, files, rows = self._run(builder, 2, ["ok"])
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["episodes_attempted"], 12)
        self.assertEqual(summary["episodes_completed"], 12)
        self.assertEqual(summary["episodes_attempted_noncompleted"], 0)
        self.assertFalse(files["failure"])
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(calls), 2)

    def test_execute_plan_installs_policy_on_actual_paperpcm_rows(self):
        def builder(**kwargs):
            model = PaperProbeModel(kwargs["choices"]["transport_gradient"])
            model.equation_recipe = {
                "choices": kwargs["choices"],
                "pcm_enabled": True,
                "crr_enabled": False,
            }
            return model

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "paper"
            summary = execute.execute_plan(
                self._plan_doc(1), out,
                guard=FakeGuard(),
                build_model_fn=builder,
                episode_loader=lambda record, **kwargs: paper_episode(record),
                source_check=lambda: {"ok": True, "hashes": {"fake": "hash"}},
                xpu_require=lambda: None,
                device="cpu",
                _allow_mock_inputs=True,
            )
            rows = [
                json.loads(line)
                for line in (out / "probes.jsonl").read_text().splitlines()
            ]
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["episodes_completed"], 6)
        self.assertEqual(len(rows), 6)
        expected_row, expected_col = drifted_marginals()
        for row in rows:
            self.assertEqual(row["status"], "completed")
            solver = row["metrics"]["transport_solver_policy"]
            self.assertTrue(solver["installed"])
            self.assertEqual(solver["name"], "PrecisionPolicy")
            self.assertTrue(solver["adapter_metrics"]["accepted"])
            self.assertEqual(
                solver["adapter_metrics"]["original_row_sum"],
                expected_row.double().sum().item(),
            )
            self.assertEqual(
                solver["adapter_metrics"]["original_col_sum"],
                expected_col.double().sum().item(),
            )
            self.assertEqual(
                solver["adapter_metrics"]["original_to_work_adjustment_l1"], 0.0
            )
            self.assertFalse(solver["adapter_metrics"]["exact_coupling"])
            self.assertTrue(solver["grad_check"]["raw_plan_requires_grad"])
            self.assertTrue(solver["installation"]["factory_recipe_unchanged"])
        self.assertEqual(
            summary["transport_solver_policy"]["name"], "PrecisionPolicy"
        )
        self.assertEqual(
            summary["transport_solver_policy"]["solver_function"],
            "equation_pmcr.transport.log_sinkhorn",
        )

    def test_guard_error_after_restoration_aborts_execution(self):
        builder, calls = self._builder(["ok"])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            summary = execute.execute_plan(
                self._plan_doc(1), out,
                guard=RestoreErrorGuard(),
                build_model_fn=builder,
                episode_loader=lambda record, **kwargs: make_episode(record),
                source_check=lambda: {"ok": True, "hashes": {"fake": "hash"}},
                xpu_require=lambda: None,
                device="cpu",
                _allow_mock_inputs=True,
            )
            rows = [
                json.loads(line)
                for line in (out / "probes.jsonl").read_text().splitlines()
            ]
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["fatal"]["status"], "resource")
        self.assertEqual(summary["episodes_attempted"], 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "resource")
        self.assertFalse(rows[0]["guard"]["available"])
        self.assertEqual(rows[0]["guard"]["error"]["status"], "resource")

    def test_build_failure_retains_actual_exception_type(self):
        from equation_pmcr.safety import MemoryStatsError

        def builder(**kwargs):
            try:
                raise MemoryStatsError("allocator statistics unavailable")
            except MemoryStatsError as error:
                raise execute.FatalProbeError(
                    "guard failed during model build", status="resource", phase="guard"
                ) from error

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            summary = execute.execute_plan(
                self._plan_doc(1), out,
                guard=FakeGuard(),
                build_model_fn=builder,
                source_check=lambda: {"ok": True, "hashes": {"fake": "hash"}},
                xpu_require=lambda: None,
                device="cpu",
                _allow_mock_inputs=True,
            )
            self.assertFalse((out / "probes.jsonl").read_text())
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["fatal"]["status"], "resource")
        failure = summary["build_failures"][0]["failure"]
        self.assertEqual(failure["status"], "resource")
        self.assertEqual(failure["exception_type"], "MemoryStatsError")
        self.assertIn("MemoryStatsError", failure["details"]["cause"])

    def test_non_mock_execution_requires_guard_verified_hash_and_protocol(self):
        document = self._plan_doc()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            no_guard = base / "no-guard"
            with self.assertRaises(ValueError) as raised:
                execute.execute_plan(
                    document, no_guard, guard=None,
                    verified_plan_sha256=document["plan_sha256"],
                    xpu_require=lambda: None, device="cpu",
                )
            self.assertIn("guard", str(raised.exception))
            self.assertFalse(no_guard.exists())

            no_hash = base / "no-hash"
            with self.assertRaises(ValueError) as raised:
                execute.execute_plan(
                    document, no_hash, guard=FakeGuard(),
                    xpu_require=lambda: None, device="cpu",
                )
            self.assertIn("verified plan SHA-256", str(raised.exception))
            self.assertFalse(no_hash.exists())

            wrong_protocol = json.loads(json.dumps(document))
            wrong_protocol["protocol"] = dict(plan.PROTOCOL, ot_iterations=999)
            wrong_protocol["plan_sha256"] = plan.plan_sha256(wrong_protocol)
            bad_protocol = base / "bad-protocol"
            with self.assertRaises(ValueError) as raised:
                execute.execute_plan(
                    wrong_protocol, bad_protocol, guard=FakeGuard(),
                    verified_plan_sha256=wrong_protocol["plan_sha256"],
                    xpu_require=lambda: None, device="cpu",
                )
            self.assertIn("protocol", str(raised.exception))
            self.assertFalse(bad_protocol.exists())

    def test_execute_rejects_unflagged_injection_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            document = self._plan_doc()
            out = Path(directory) / "injected"
            with self.assertRaises(ValueError):
                execute.execute_plan(
                    document, out, guard=FakeGuard(),
                    candidates=document["candidates"][:1],
                    build_model_fn=lambda **kwargs: None,
                    xpu_require=lambda: None, device="cpu",
                )
            self.assertFalse(out.exists())

    def test_execute_rejects_empty_and_top_level_episodes_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            document = self._plan_doc()
            document["frozen"]["episodes"] = []
            document["frozen"]["episode_metadata_sha256"] = hashlib.sha256(
                plan.canonical_json([]).encode()
            ).hexdigest()
            document["plan_sha256"] = plan.plan_sha256(document)
            out = Path(directory) / "empty"
            with self.assertRaises(ValueError):
                execute.execute_plan(
                    document, out, guard=FakeGuard(),
                    build_model_fn=lambda **kwargs: None,
                    xpu_require=lambda: None, device="cpu", _allow_mock_inputs=True,
                )
            self.assertFalse(out.exists())

            top_level = self._plan_doc()
            top_level["episodes"] = top_level["frozen"]["episodes"]
            top_level["plan_sha256"] = plan.plan_sha256(top_level)
            out = Path(directory) / "top-level"
            with self.assertRaises(ValueError):
                execute.execute_plan(
                    top_level, out, guard=FakeGuard(),
                    build_model_fn=lambda **kwargs: None,
                    xpu_require=lambda: None, device="cpu", _allow_mock_inputs=True,
                )
            self.assertFalse(out.exists())

    def test_summary_uses_frozen_episodes_for_real_plan_576(self):
        payload = plan.build_plan()
        state = {
            "candidates_started": 96,
            "candidates_completed": 96,
            "episodes_attempted": 576,
            "episodes_completed": 576,
            "episodes_not_attempted": 0,
            "status_counts": {"completed": 576},
            "candidate_statuses": [],
            "build_failures": [],
        }
        summary = execute._summary(
            plan_doc=payload, out=Path("/synthetic/out"), state=state,
            started="synthetic", started_monotonic=execute.time.monotonic(),
            guard=FakeGuard(), fatal=None, source_before={"hashes": {}},
            source_after={"hashes": {}}, candidates=payload["candidates"],
            episodes=payload["frozen"]["episodes"],
            verified_plan_sha256=payload["plan_sha256"],
        )
        self.assertEqual(summary["episodes_per_candidate"], 6)
        self.assertEqual(summary["episodes_planned"], 576)
        self.assertEqual(summary["episodes_not_attempted"], 0)
        self.assertEqual(summary["plan_sha256"], payload["plan_sha256"])

    def test_root_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "already"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                execute.create_output_root(existing)

    def test_cli_exit_code_is_nonzero_for_every_noncompleted_status(self):
        run = _load("pcm_ambiguity_run_test_v1", RUN_PATH)
        original = execute.execute_from_files
        original_execute_module = sys.modules.get("execute")
        try:
            sys.modules["execute"] = execute
            for status, expected in (
                ("completed", 0),
                ("partial", 1),
                ("failed", 1),
                ("aborted", 1),
            ):
                with self.subTest(status=status):
                    execute.execute_from_files = lambda *args, _status=status, **kwargs: {
                        "status": _status,
                        "output": "/synthetic/out",
                        "episodes_attempted": 1,
                        "episodes_completed": 1 if _status == "completed" else 0,
                        "episodes_not_attempted": 0,
                        "fatal": None if _status != "aborted" else {"status": "resource"},
                    }
                    with redirect_stdout(io.StringIO()):
                        code = run.main([
                            "--execute", "--plan", "plan.json",
                            "--plan-sha256", "0" * 64, "--out", "/synthetic/out",
                            "--deadline", "2030-01-01T00:00:00+00:00",
                        ])
                    self.assertEqual(code, expected)
        finally:
            execute.execute_from_files = original
            if original_execute_module is None:
                sys.modules.pop("execute", None)
            else:
                sys.modules["execute"] = original_execute_module


if __name__ == "__main__":
    unittest.main()
