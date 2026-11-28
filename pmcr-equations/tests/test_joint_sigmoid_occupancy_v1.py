"""Focused CPU-only tests for joint-sigmoid-occupancy-v1.

These tests use tiny synthetic models, a synthetic 256x256 episode, synthetic
plans and a fake guard.  They do not freeze a real plan, load a real teacher or
COCO checkpoint, read episode arrays from the experiment stream, deserialize any
old checkpoint, touch XPU or launch real training/evaluation.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from equation_pmcr import pcm as base_pcm
from equation_pmcr import transport
from equation_pmcr.model import (
    EncoderEquationBridge,
    nearest_mask_projector,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "joint-sigmoid-occupancy-v1"
PREDECESSOR = ROOT / "experiments" / "joint-softmax-occupancy-v1"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sig_plan = _load("test_sigmoid_occupancy_plan", EXP / "plan.py")
sig_runner = _load("test_sigmoid_occupancy_runner", EXP / "runner.py")
sig_run = _load("test_sigmoid_occupancy_run", EXP / "run.py")
occupancy_adapter = _load(
    "test_sigmoid_occupancy_adapter", PREDECESSOR / "occupancy_adapter.py"
)
joint_pcm = _load(
    "test_sigmoid_joint_pcm",
    ROOT / "experiments" / "joint-softmax-v1" / "joint_softmax_pcm.py",
)
legacy_training = sig_runner.legacy_training
legacy_plan = sig_plan.legacy_plan
PaperPCM = sig_runner.PaperPCM
JointSoftmaxPaperPCM = joint_pcm.JointSoftmaxPaperPCM
equation_5_attention = sig_runner.equation_5_attention


def _pcm_sha() -> str:
    return hashlib.sha256((ROOT / "equation_pmcr" / "pcm.py").read_bytes()).hexdigest()


def _projector_sha() -> str:
    return hashlib.sha256(
        (PREDECESSOR / "occupancy_projector.py").read_bytes()
    ).hexdigest()


def _outer_solver(cost, row, col, mu):
    return row[:, None] * col[None, :]


def live_cpu64_transport(cost, row, col, mu):
    return _outer_solver(cost, row, col, mu)


live_cpu64_transport.__name__ = "live_cpu64_transport"


def live_cpu64_native_svd(matrix, *, full_matrices=False):
    return base_pcm.native_svd(matrix, full_matrices=full_matrices)


live_cpu64_native_svd.__name__ = "live_cpu64_native_svd"


def _pcm_kwargs(**overrides):
    kwargs = {
        "channels": 256,
        "prototypes": 16,
        "heads": 1,
        "mu": 0.1,
        "normalizer": base_pcm.squared_score_energy,
        "head_initializer": base_pcm.torch_default_head_initializer,
        "svd_fn": live_cpu64_native_svd,
        "transport_solver": live_cpu64_transport,
        "transport_for_loss": transport.transport_identity,
    }
    kwargs.update(overrides)
    return kwargs


def _paper_pcm(**overrides):
    return PaperPCM(**_pcm_kwargs(**overrides))


@contextmanager
def _no_xpu():
    """Tripwire XPU allocation/RNG APIs off during CPU synthetic tests."""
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
# Eq.5 sigmoid and class identity                                             #
# --------------------------------------------------------------------------- #


class ActivationIdentityTests(unittest.TestCase):
    def _features(self):
        generator = torch.Generator().manual_seed(7)
        tokens = torch.randn(4, 4, generator=generator)
        return tokens

    def test_equation_5_attention_is_elementwise_sigmoid(self):
        tokens = self._features()
        q_linear = nn.Linear(4, 4, bias=False)
        k_linear = nn.Linear(4, 4, bias=False)
        v_linear = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            q_linear.weight.copy_(torch.eye(4) * 0.3)
            k_linear.weight.copy_(torch.eye(4) * 0.2)
            v_linear.weight.copy_(torch.eye(4) * 0.5)
        actual = equation_5_attention(
            tokens,
            q_proj=q_linear,
            k_proj=k_linear,
            v_proj=v_linear,
            heads=1,
        )
        q = tokens * 0.3
        k = tokens * 0.2
        v = tokens * 0.5
        scores = q @ k.T / 2.0
        expected = torch.sigmoid(scores) @ v
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        helper = base_pcm._sigmoid_attention(
            tokens,
            tokens,
            q_proj=q_linear,
            k_proj=k_linear,
            v_proj=v_linear,
            heads=1,
        )
        self.assertTrue(torch.allclose(helper, expected, atol=1e-6))
        softmax_expected = torch.softmax(scores, dim=-1) @ v
        self.assertFalse(torch.allclose(actual, softmax_expected, atol=1e-4))

    def test_pcm_ast_uses_eq5_sigmoid_helpers(self):
        import ast

        source = (ROOT / "equation_pmcr" / "pcm.py").read_text(encoding="utf-8")
        tree = ast.parse(source)

        def node_named(name, parent=None):
            scope = tree.body if parent is None else parent.body
            matches = [
                node
                for node in scope
                if isinstance(
                    node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                )
                and node.name == name
            ]
            if len(matches) != 1:
                raise AssertionError(f"expected one {name}, got {len(matches)}")
            return matches[0]

        def call_names(node):
            names = set()
            attributes = set()
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                func = child.func
                if isinstance(func, ast.Name):
                    names.add(func.id)
                elif isinstance(func, ast.Attribute):
                    owner = func.value
                    if isinstance(owner, ast.Name):
                        attributes.add(f"{owner.id}.{func.attr}")
                    else:
                        attributes.add(func.attr)
            return names, attributes

        paper = node_named("PaperPCM")
        forward = node_named("forward", parent=paper)
        forward_names, forward_attrs = call_names(forward)
        self.assertIn("equation_5_attention", forward_names)
        self.assertNotIn("softmax", forward_names)
        self.assertNotIn("torch.softmax", forward_attrs)

        eq5 = node_named("equation_5_attention")
        eq5_names, eq5_attrs = call_names(eq5)
        self.assertIn("_sigmoid_attention", eq5_names)
        self.assertNotIn("softmax", eq5_names)
        self.assertNotIn("torch.softmax", eq5_attrs)

        sigmoid_helper = node_named("_sigmoid_attention")
        _, helper_attrs = call_names(sigmoid_helper)
        self.assertIn("torch.sigmoid", helper_attrs)
        self.assertNotIn("torch.softmax", helper_attrs)

    def test_paper_pcm_forward_calls_sigmoid_eq5_once(self):
        pcm = _paper_pcm()
        support = torch.randn(256, 4, 4, generator=torch.Generator().manual_seed(1))
        query = torch.randn(256, 4, 4, generator=torch.Generator().manual_seed(2))
        mask = torch.zeros(4, 4, dtype=torch.bool)
        mask[0, 0] = True
        calls = []
        original = base_pcm.equation_5_attention

        def spy(*args, **kwargs):
            calls.append(original)
            return original(*args, **kwargs)

        with unittest.mock.patch.object(base_pcm, "equation_5_attention", spy):
            output = pcm(support, query, mask)
        self.assertEqual(len(calls), 1)
        self.assertIn("equation_5_attention", inspect.getsource(PaperPCM.forward))
        self.assertNotIn("softmax", inspect.getsource(PaperPCM.forward))
        self.assertIn("loss_be", output)

    def test_paper_and_joint_softmax_are_state_identical_but_outputs_differ(self):
        seed = 1234
        paper = base_pcm.PaperPCM(**_pcm_kwargs())
        soft = joint_pcm.JointSoftmaxPaperPCM(**_pcm_kwargs())
        soft.load_state_dict(paper.state_dict(), strict=True)
        self.assertEqual(tuple(paper.state_dict()), tuple(soft.state_dict()))
        for name, value in paper.state_dict().items():
            self.assertTrue(torch.equal(value, soft.state_dict()[name]), name)
        paper_head = legacy_training.state_dict_sha256(
            {name: value for name, value in paper.named_parameters()}
        )
        soft_head = legacy_training.state_dict_sha256(
            {name: value for name, value in soft.named_parameters()}
        )
        self.assertEqual(paper_head, soft_head)
        support = torch.randn(256, 4, 4, generator=torch.Generator().manual_seed(3))
        query = torch.randn(256, 4, 4, generator=torch.Generator().manual_seed(4))
        mask = torch.zeros(4, 4, dtype=torch.bool)
        mask[0, 0] = True
        paper_loss = paper(support, query, mask)["loss_be"]
        soft_loss = soft(support, query, mask)["loss_be"]
        self.assertFalse(torch.allclose(paper_loss, soft_loss))
        self.assertEqual(type(paper).__name__, "PaperPCM")
        self.assertIs(type(paper).forward, PaperPCM.forward)
        self.assertIsNot(type(soft).forward, PaperPCM.forward)


# --------------------------------------------------------------------------- #
# Tiny model and occupancy installation                                       #
# --------------------------------------------------------------------------- #


class _TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 3, kernel_size=1, bias=False)

    def forward(self, x, low_level=False):
        if low_level:
            raise AssertionError("the author path uses low_level=False")
        return F.adaptive_avg_pool2d(self.projection(x), (32, 32))


class _TinyBridge(EncoderEquationBridge):
    def __init__(self, pcm):
        super().__init__(
            _TinyEncoder(),
            pcm=pcm,
            crr=None,
            mask_projector=nearest_mask_projector,
            num_classes=1,
            ssl=False,
        )


class _TinyModel(nn.Module):
    def __init__(self, pcm):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.project = nn.Conv2d(3, 256, kernel_size=1, bias=False)
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = _TinyBridge(pcm)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.compatibility = dict(self.encoder_bridge.compatibility)
        self.crr = None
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
            "project.weight": self.project.weight,
            "logit_scale": self.logit_scale,
            "cls_unit.weight": self.few_shot_seg.cls_unit.weight,
        }

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        latent = self.mask_projector(mask, (32, 32))
        self.last_latent_mask = latent.detach().clone()
        support_small = F.adaptive_avg_pool2d(
            support[0].unsqueeze(0), (8, 8)
        )
        query_small = F.adaptive_avg_pool2d(query[0].unsqueeze(0), (8, 8))
        support_features = F.adaptive_avg_pool2d(
            self.project(support_small), (32, 32)
        )[0]
        query_features = F.adaptive_avg_pool2d(
            self.project(query_small), (32, 32)
        )[0]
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


class PrecisionPolicy:
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, cost, row, col, mu):
        return self.inner(cost, row, col, mu)


def _fake_install_policy(model, _protocol_values, _choices):
    pcm = model.pcm
    pcm.transport_solver = PrecisionPolicy(pcm.transport_solver)
    return {
        "name": "PrecisionPolicy",
        "factory_solver_replaced": "live_cpu64_transport",
        "solver": "log_sinkhorn",
        "ot_iterations": 10000,
        "ot_tolerance": 0.001,
        "transport_for_loss": "transport_identity",
        "fallback": "none",
    }


class OccupancyInstallTests(unittest.TestCase):
    def test_install_and_effective_bridge_projection(self):
        model = _TinyModel(None)
        state_before = tuple(model.state_dict())
        record = occupancy_adapter.install_occupancy_projector(
            model, expected_source_sha256=_projector_sha()
        )
        self.assertIs(
            model.encoder_bridge.mask_projector,
            occupancy_adapter.occupancy_mask_projector,
        )
        self.assertEqual(
            model.encoder_bridge.mask_projector_name,
            occupancy_adapter.PROJECTOR_NAME,
        )
        self.assertEqual(tuple(model.state_dict()), state_before)
        self.assertEqual(record["source_sha256"], _projector_sha())
        self.assertEqual(record["installed_name"], occupancy_adapter.PROJECTOR_NAME)
        self.assertFalse(record["global_monkeypatch"])
        self.assertEqual(record["added_parameters"], 0)
        self.assertEqual(record["added_buffers"], 0)
        self.assertTrue(record["verification"]["callable_identity_exact"])
        bridge = model.encoder_bridge
        mask = torch.zeros(1, 256, 256, dtype=torch.bool)
        mask[0, 3, 5] = True
        bridge.begin_episode(mask)
        try:
            bridge(torch.zeros(2, 3, 256, 256))
            result = bridge.pop_result()
        finally:
            bridge.end_episode()
        expected = occupancy_adapter.occupancy_mask_projector(mask, (32, 32))
        self.assertTrue(torch.equal(result["latent_mask"], expected))
        nearest = nearest_mask_projector(mask, (32, 32))
        self.assertFalse(bool(nearest.any()))
        self.assertTrue(bool(result["latent_mask"][0, 0, 0]))

    def test_runtime_identity_accepts_paperpcm_and_rejects_softmax(self):
        model = _TinyModel(_paper_pcm())
        occupancy_adapter.install_occupancy_projector(
            model, expected_source_sha256=_projector_sha()
        )
        plan = {
            "attention_adaptation": dict(sig_plan.ATTENTION_MODE),
            "pcm_implementation": sig_plan.pcm_source_contract(),
        }
        record = sig_runner._pcm_runtime_identity(
            model,
            plan,
            phase="test",
            expected_solver_name="live_cpu64_transport",
        )
        self.assertTrue(record["class_is_exact_paperpcm"])
        self.assertEqual(record["forward_qualname"], "PaperPCM.forward")
        self.assertEqual(record["eq5_activation"], "sigmoid")
        self.assertFalse(record["state_hash_can_distinguish_architecture"])
        soft = joint_pcm.JointSoftmaxPaperPCM(**_pcm_kwargs())
        soft.load_state_dict(model.pcm.state_dict(), strict=True)
        model.few_shot_seg.encoder.pcm = soft
        with self.assertRaises(TypeError):
            sig_runner._pcm_runtime_identity(
                model,
                plan,
                phase="test",
                expected_solver_name="live_cpu64_transport",
            )


# --------------------------------------------------------------------------- #
# Synthetic one-step execution                                                #
# --------------------------------------------------------------------------- #


class _FakeGuard:
    def __init__(self, deadline_utc, max_bytes):
        self.deadline_utc = deadline_utc
        self.max_bytes = max_bytes
        self.checks = 0
        self.last_stage = None
        self.last_step = None
        self.last_metrics = {
            "memory_allocated": 0,
            "memory_reserved": 0,
            "max_memory_allocated": 0,
            "max_memory_reserved": 0,
        }

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step

    def seconds_remaining(self):
        return 1_000_000.0


def _write_episode(directory: Path) -> dict:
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


def _synthetic_plan(model, binding: dict) -> dict:
    sources = sig_plan.source_hashes()
    pcm = sig_plan.pcm_source_contract()
    projector = sig_plan.projector_implementation(sources)
    protocol = {
        "protocol": dict(legacy_plan.PROTOCOL),
        "optimizer": {
            "learning_rate": 0.001,
            "momentum": 0.9,
            "weight_decay": 0.0005,
        },
        "scheduler": {"step_size": 1000, "gamma": 0.95},
    }
    manifest = {
        "path": "/synthetic/manifest.json",
        "sha256": "d" * 64,
        "canonical_sha256": "e" * 64,
        "count": 1,
        "stage": "gt",
        "split": {"support": 1, "query": 1},
        "archive_hashes_sha256": "f" * 64,
        "order_sha256": "0" * 64,
        "episode_records": [dict(binding)],
        "order": [binding["path"]],
        "first": dict(binding),
    }
    ancestors = {"synthetic": "ancestors"}
    plan = {
        "schema": sig_plan.SCHEMA,
        "experiment": sig_plan.EXPERIMENT,
        "question": "synthetic",
        "design": {
            "arm": "on",
            "pcm_enabled": True,
            "pcm_class_swap": "none",
            "pcm_class": sig_plan.PCM_CLASS,
            "eq5_activation": "sigmoid",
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
            "controlled_single_variable_intent": "synthetic",
            "causal_isolation_claimed": False,
        },
        "arm": {
            "name": "on",
            "pcm_enabled": True,
            "crr_enabled": False,
            "dice_enabled": False,
        },
        "fresh_run": {
            "is_fresh": True,
            "shares_optimizer_updates_with_previous_arms": False,
            "reuses_previous_checkpoints": False,
            "resume_supported": False,
            "retry_performed": False,
            "auto_restart": False,
            "max_optimizer_updates": 1,
            "new_optimizer_updates": 1,
        },
        "steps": 1,
        "seed": 1234,
        "checkpoint_steps": [0, 1],
        "attention_adaptation": dict(sig_plan.ATTENTION_MODE),
        "pcm_implementation": pcm,
        "projector_implementation": projector,
        "projector_installation": sig_plan.projector_installation(),
        "choices_on": dict(legacy_plan.CHOICES_ON),
        "protocol": protocol,
        "protocol_sha256": "c" * 64,
        "calibration": {"coefficient": sig_plan.COEFFICIENT},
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
        "manifest": manifest,
        "episode_stream": {"count": 1},
        "ancestors": ancestors,
        "legacy": {"frozen_plan_v3": {"path": "/synthetic/frozen-v3.json", "sha256": "5" * 64}},
        "initialization": {
            "seed": 1234,
            "author_role": "author",
            "pcm_role": "pcm",
            "component_rng": "SHA256(seed:role), isolated CPU parameter construction",
            "probe_candidate_id": legacy_plan.CANDIDATE_ID,
            "probe_author_state_sha256": legacy_training.author_state_sha256(model),
            "probe_pcm_head_sha256": legacy_training.pcm_head_sha256(model),
            "enforce_at_execution": True,
            "preflight_trusted_alone": False,
            "no_preflight": True,
            "pcm_state_equivalent_to_superclass": True,
            "state_hash_can_distinguish_architecture": False,
            "projector_adds_no_parameters_or_buffers": True,
            "source_binding_required": True,
        },
        "safety": {"max_bytes": 4 * 1024**3},
        "failure_policy": {},
        "measurement": {},
        "comparator": {
            "automatic_comparison": False,
            "historical_pcm_off": {},
            "failed_predecessor": {},
            "completed_predecessor": {},
        },
        "disclosures": {
            "adaptive_exploration": True,
            "pmcr_inspired_not_paper_reproduction": True,
            "earlier_development_updates": {},
            "prior_failures": [],
            "prior_completions": [],
            "prior_heldout_findings": "not reused",
            "causal_or_generalization_claim": False,
            "success_attributed_to_activation": False,
            "activation_isolated": False,
            "success_claim": "none",
        },
        "no_preflight": True,
        "heldout_data": False,
        "evaluation_started": False,
        "runtime": sig_plan.runtime_record(),
        "sources": sources,
        "source_sha256": sig_plan.source_manifest_sha256(sources),
        "upstream": {},
        "execution": {},
        "limitations": ["synthetic"],
    }
    plan["plan_sha256"] = sig_plan.plan_sha256(plan)
    return plan


class RunnerSyntheticTests(unittest.TestCase):
    def test_one_step_synthetic_run_records_exact_architecture(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            binding = _write_episode(root)
            model = _TinyModel(_paper_pcm())
            plan = _synthetic_plan(model, binding)
            output = root / "run"
            guard = _FakeGuard("2099-01-01T00:00:00+00:00", plan["safety"]["max_bytes"])
            source_integrity = {
                "sources_unchanged": True,
                "upstream_unchanged": True,
                "legacy_v3_unchanged": True,
                "pcm_source_unchanged": True,
                "projector_source_unchanged": True,
                "adapter_source_unchanged": True,
                "ancestor_sources_unchanged": True,
                "protected_inputs_unchanged": True,
            }
            with (
                unittest.mock.patch.object(
                    sig_runner, "_prepare_execution", return_value=(guard, [binding], {})
                ),
                unittest.mock.patch.object(
                    sig_runner, "_source_integrity", return_value=source_integrity
                ),
                unittest.mock.patch.object(
                    sig_runner.plan_mod,
                    "source_hashes",
                    return_value=plan["sources"],
                ),
                unittest.mock.patch.object(
                    sig_runner.plan_mod,
                    "ancestor_binding",
                    return_value=plan["ancestors"],
                ),
                _no_xpu(),
            ):
                record = sig_runner.execute_arm(
                    plan,
                    output,
                    deadline_utc="2099-01-01T00:00:00+00:00",
                    manifest_sha256=plan["manifest"]["sha256"],
                    manifest_canonical_sha256=plan["manifest"]["canonical_sha256"],
                    steps=1,
                    seed=1234,
                    build_model_fn=lambda *_a, **_k: model,
                    install_policy_fn=_fake_install_policy,
                    verify_teacher_fn=lambda *_a: legacy_training.author_state_sha256(
                        model
                    ),
                    verify_probe_fn=lambda *_a, **_k: {"synthetic": True},
                    _test_cpu_synthetic=True,
                    verify_plan=False,
                )
            self.assertEqual(record["status"], "completed")
            self.assertTrue(record["metadata_verified"])
            self.assertEqual(model.forward_calls, 1)
            self.assertEqual(record["pcm_implementation"]["class"], sig_plan.PCM_CLASS)
            self.assertEqual(record["pcm_identity_after"]["eq5_activation"], "sigmoid")
            self.assertTrue(
                record["pcm_identity_after"]["class_is_exact_paperpcm"]
            )
            self.assertEqual(record["pcm_identity_after"]["swap"], "none")
            self.assertEqual(
                record["projector_implementation"]["installed_name"],
                occupancy_adapter.PROJECTOR_NAME,
            )
            self.assertFalse((output / "failure.json").exists())
            self.assertFalse((output / "telemetry.jsonl").exists())
            recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(
                recipe["pcm_identity"]["eq5_activation"], "sigmoid"
            )
            self.assertEqual(
                recipe["pcm_identity"]["state_hash_can_distinguish_architecture"],
                False,
            )
            self.assertEqual(recipe["telemetry"]["status"], "not-instrumented")
            self.assertEqual(
                recipe["pcm_identity"]["initial_pcm_head_sha256"],
                plan["initialization"]["probe_pcm_head_sha256"],
            )
            self.assertEqual(
                recipe["pcm_identity"]["runtime_after_policy"]["transport_solver_class"],
                "PrecisionPolicy",
            )
            sidecar = json.loads(
                (output / "checkpoints" / "step-0000.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                sidecar["pcm_head_sha256"],
                plan["initialization"]["probe_pcm_head_sha256"],
            )
            self.assertEqual(
                sidecar["author_state_sha256"],
                plan["initialization"]["probe_author_state_sha256"],
            )

    def test_cpu_seam_requires_unverified_plan_and_no_output(self):
        output = EXP / "should-not-exist-synthetic-output"
        with self.assertRaises(sig_runner.PrevalidationError):
            sig_runner.execute_arm(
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

    def test_output_outside_experiment_rejected(self):
        with self.assertRaises(sig_runner.PrevalidationError):
            sig_runner._experiment_output_path("/tmp/sigmoid-outside")

    def test_xpu_guard_has_no_cpu_fallback(self):
        with (
            unittest.mock.patch.object(torch.xpu, "is_available", return_value=False),
            self.assertRaises(RuntimeError),
        ):
            sig_runner._require_xpu()


# --------------------------------------------------------------------------- #
# Plan/CLI surface                                                            #
# --------------------------------------------------------------------------- #


class PlanSurfaceTests(unittest.TestCase):
    def test_plan_document_labels_non_causal_scope(self):
        plan = sig_plan.build_plan.__doc__
        self.assertIn("without importing Torch", plan)
        self.assertEqual(sig_plan.ATTENTION_MODE["activation"], "sigmoid")
        self.assertEqual(sig_plan.ATTENTION_MODE["dim"], None)
        self.assertEqual(sig_plan.PCM_CLASS, "equation_pmcr.pcm.PaperPCM")
        self.assertEqual(sig_plan.PCM_EQ5_FUNCTION, "equation_pmcr.pcm.equation_5_attention")

    def test_pcm_source_contract_is_exact_and_torch_free(self):
        contract = sig_plan.pcm_source_contract()
        self.assertEqual(contract["sha256"], _pcm_sha())
        self.assertEqual(contract["swap"], "none")
        self.assertFalse(contract["state_hash_can_distinguish_architecture"])
        self.assertEqual(contract["forward_source"]["lineno"], 596)
        self.assertEqual(contract["eq5_source"]["lineno"], 385)
        self.assertFalse(contract["subclass"])
        permissive = dict(contract)
        permissive["sha256"] = "0" * 64
        with self.assertRaises(sig_plan.ProvenanceError):
            sig_plan.verify_pcm_source_binding({"pcm_implementation": permissive})

    def test_cli_preview_allocates_nothing(self):
        with tempfile.TemporaryDirectory(dir=EXP) as tmp:
            root = Path(tmp)
            out = root / "preview-run"
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({"plan_sha256": "a"}), encoding="utf-8")
            plan_doc = {
                "plan_sha256": "a" * 64,
                "source_sha256": "b" * 64,
                "protocol_sha256": "c" * 64,
                "attention_adaptation": dict(sig_plan.ATTENTION_MODE),
                "pcm_implementation": {"class": sig_plan.PCM_CLASS},
                "design": {"pcm_class_swap": "none", "eq5_activation": "sigmoid"},
                "projector_implementation": {},
                "projector_installation": {},
                "ancestors": {},
                "fresh_run": {"is_fresh": True},
                "arm": {"name": "on"},
                "manifest": {"sha256": "d" * 64, "canonical_sha256": "e" * 64},
                "seed": 1234,
                "steps": 1000,
                "checkpoint_steps": [0, 1000],
                "measurement": {"telemetry": {"status": "not-instrumented"}},
            }
            plan_path.write_text(json.dumps(plan_doc), encoding="utf-8")

            class _FakePlanModule:
                @staticmethod
                def verify_plan_document(*_args, **_kwargs):
                    return {}

            with unittest.mock.patch.object(
                sig_run, "_plan_module", return_value=_FakePlanModule()
            ):
                code = sig_run.main(
                    [
                        "arm",
                        "--plan",
                        str(plan_path),
                        "--out",
                        str(out),
                        "--manifest-sha256",
                        "d" * 64,
                        "--manifest-canonical-sha256",
                        "e" * 64,
                        "--seed",
                        "1234",
                        "--steps",
                        "1000",
                        "--deadline-utc",
                        "2099-01-01T00:00:00+00:00",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
