"""CPU-only regressions for the paper-PCM dynamics runner.

The real runner is mocked down to tiny CPU tensors.  These tests pin the failure
modes that a successful training exit would otherwise hide: detached features,
a missing CRR memory update, an optimizer step after a non-finite gradient, and a
lambda=0 arm that accidentally keeps PCM in the graph.
"""
from __future__ import annotations

import unittest
from typing import cast
from unittest import mock

import torch
from torch import nn

from pmcr import paper_pcm_dynamics as dynamics
from pmcr import simple_repro as simple


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


class _FakeCRR:
    def __init__(self, events):
        self.events = events
        self.calls = []

    def update_memory(self, bank, centroids):
        self.events.append("memory")
        self.calls.append((bank, centroids.detach().clone()))


class _FakeModel(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.encoder = nn.Parameter(torch.tensor(1.0))
        self.pcm = nn.Linear(1, 1, bias=False)
        self.crr = _FakeCRR(events)
        self.use_crr = True


class _FakePCM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.bad = nn.Parameter(torch.tensor(1.0))
        self.bad_gradient = False
        self.nan_loss = False
        self.grad_modes = []
        self.input_grad_state = []

    def forward(self, support, query, mask):
        self.grad_modes.append(torch.is_grad_enabled())
        self.input_grad_state.append((support.requires_grad, query.requires_grad))
        if self.nan_loss:
            loss = self.bad.new_tensor(float("nan"))
        elif self.bad_gradient:
            # Finite value, non-finite gradient at bad=1.
            loss = torch.sqrt((self.bad - self.bad.detach()).square())
        else:
            loss = (support.sum() + query.sum()) * self.bad
        diagnostics = {
            "mb_std": 0.1, "mb_mean": 0.5, "w_star_mass": 1.0,
            "reference_mass": 1.0, "log_floor_active": False,
            "attention_support": {"weight_std_across_prototypes": 0.1,
                                  "logit_std": 0.1},
            "attention_joint": {"weight_std_across_prototypes": 0.1},
        }
        return {"loss_be": loss,
                "diagnostics": {"shots": [diagnostics], "config": {}}}


def run_mocked(lambda_be, *, bad_gradient=False, supervised_scales_encoder=True,
               transport_convention="legacy_positive_cost", events=None,
               nan_loss=False):
    events = [] if events is None else events
    model = _FakeModel(events)
    created = {}
    support = torch.ones(1, 1, 2, 2)
    query = torch.ones(1, 1, 2, 2)
    mask = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    target = torch.zeros(2, 2)

    def pcm_factory(config):
        pcm = _FakePCM(config)
        pcm.bad_gradient = bad_gradient
        pcm.nan_loss = nan_loss
        created["pcm"] = pcm
        return pcm

    def logits_of(active_model, images, masks, query_image, bank):
        features = images * active_model.encoder
        query_features = query_image * active_model.encoder
        return {"support_features": features, "query_features": query_features,
                "centroids": torch.ones(1, 1)}

    def supervised(outputs, target_tensor, arm, lambda_value):
        segmentation = (model.encoder.square() if supervised_scales_encoder
                        else torch.zeros(()))
        return {"segmentation": segmentation, "dice": torch.zeros(())}

    original_step = torch.optim.SGD.step

    def recording_step(optimizer, closure=None):
        events.append("step")
        return original_step(optimizer, closure)

    with mock.patch.object(dynamics, "PaperPCM", new=pcm_factory), \
            mock.patch.object(dynamics, "sha256", return_value="0" * 64), \
            mock.patch.object(dynamics, "TrainOnlyVolumes",
                              new=lambda volumes, fold: volumes), \
            mock.patch.object(dynamics, "_sabs_augmenter", new=lambda: None), \
            mock.patch.object(dynamics, "require_finite_training_state",
                              new=lambda model, optimizer: events.append("finite")), \
            mock.patch.object(simple, "patient_split",
                              return_value={"train_ids": ("1",), "query_ids": (),
                                            "support_id": "1"}), \
            mock.patch.object(simple, "_dataset_manifest_sha256",
                              return_value=None), \
            mock.patch.object(simple, "seed_all", new=lambda seed: seed), \
            mock.patch.object(simple, "build_model",
                              return_value=(model, {"kind": "fake"})), \
            mock.patch.object(simple, "ground_truth_stream",
                              new=lambda *args, **kwargs: iter([{"class": 1}])), \
            mock.patch.object(simple, "prefetch",
                              new=lambda iterator, depth=2: iterator), \
            mock.patch.object(simple, "_episode_tensors",
                              new=lambda episode, device: (support, mask, query,
                                                           target)), \
            mock.patch.object(simple, "_logits_of", new=logits_of), \
            mock.patch.object(simple, "supervised_loss", new=supervised), \
            mock.patch.object(torch.optim.SGD, "step", recording_step):
        result = dynamics.run_arm(
            lambda_be, volumes=mock.Mock(patient_ids=("1", "2")), processed="unused",
            ssl_init="unused.pt", fold=0, novel_class=2, setting=1, seed=1,
            steps=1, device="cpu", log_every=1,
            transport_convention=transport_convention)
    return result, model, created["pcm"], events


class DynamicsRunnerTests(CPUOnlyTests):
    def test_positive_lambda_reaches_encoder_and_crr_memory_updates_after_step(self):
        result, model, pcm, events = run_mocked(0.5, supervised_scales_encoder=False)
        self.assertEqual(pcm.input_grad_state, [(True, True)])
        self.assertFalse(any(p.requires_grad for p in model.pcm.parameters()))
        gradient = cast(torch.Tensor, model.encoder.grad)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        self.assertEqual(len(model.crr.calls), 1)
        self.assertIn("step", events)
        self.assertIn("memory", events)
        self.assertLess(events.index("step"), events.index("memory"))
        self.assertNotEqual(float(model.encoder.detach()), 1.0)
        self.assertTrue(result["trace"][0]["pcm_in_loss"])

    def test_nonfinite_external_pcm_gradient_stops_before_optimizer_step(self):
        events = []
        with self.assertRaisesRegex(RuntimeError, "paper_pcm.bad"):
            run_mocked(0.5, bad_gradient=True, events=events)
        # The gradient check aborts before any step, memory update, or post-step
        # finite-state check can run.
        self.assertFalse(any(event in events for event in ("step", "memory", "finite")))

    def test_lambda_zero_nonfinite_loss_be_fails_before_step_and_memory(self):
        events = []
        with self.assertRaisesRegex(RuntimeError, r"loss_be.*step 1"):
            run_mocked(0.0, nan_loss=True, events=events)
        self.assertFalse(any(event in events for event in ("step", "memory", "finite")))

    def test_lambda_zero_keeps_external_pcm_out_of_the_graph_and_unchanged(self):
        result, model, pcm, events = run_mocked(
            0.0, bad_gradient=True, transport_convention="standard_convex")
        self.assertEqual(pcm.grad_modes, [False])
        self.assertEqual(float(pcm.bad.detach()), 1.0)
        self.assertNotEqual(float(model.encoder.detach()), 1.0)
        self.assertIn("step", events)
        self.assertEqual(pcm.config.transport_convention, "standard_convex")
        self.assertFalse(result["trace"][0]["pcm_in_loss"])
        self.assertTrue(result["lambda_zero_supervised_only"])
        self.assertFalse(result["fixed_feature_control"])


if __name__ == "__main__":
    unittest.main()
