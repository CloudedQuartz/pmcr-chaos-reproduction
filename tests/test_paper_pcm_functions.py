"""CPU regressions for PaperPCM initialization and Eq. 8 gradient hooks."""
from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import torch
from torch import nn

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    fixed_transport_plan,
    identity_transport,
    noop_head_initializer,
    softmax_cosine_mean,
    squared_frobenius_sum,
)

ROLES = (
    "w_s_q", "w_s_k", "w_s_v",
    "w_q_q", "w_q_k", "w_q_v",
    "w_b_q", "w_b_k", "w_b_v",
)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


def _config(**overrides):
    values = {
        "channels": 8,
        "prototypes": 4,
        "heads": 1,
        "marginal": softmax_cosine_mean,
        "similarity": cosine_similarity,
        "reduction": squared_frobenius_sum,
        "iterations": 300,
        "tolerance": 1e-3,
    }
    values.update(overrides)
    return PaperPCMConfig(**values)


def _inputs():
    generator = torch.Generator().manual_seed(91)
    # Nonnegative features keep cosine Mb (and Eq. 6 cost 1 - Mb) in [0, 1].
    support = torch.rand(1, 8, 4, 4, generator=generator) + 0.5
    query = torch.rand(1, 8, 4, 4, generator=generator) + 0.5
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[:, :2, :2] = True
    return support, query, mask


def _capture(pcm):
    captured: dict[str, Any] = {"similarities": []}
    original_sinkhorn = pcm._sinkhorn
    original_similarity = pcm.config.similarity

    def capture_sinkhorn(cost, row, col):
        transport = original_sinkhorn(cost, row, col)
        captured["cost"] = cost
        captured["transport"] = transport
        return transport

    def capture_similarity(left, right):
        value = original_similarity(left, right)
        captured["similarities"].append(value)  # type: ignore[union-attr]
        return value

    pcm._sinkhorn = capture_sinkhorn
    object.__setattr__(pcm.config, "similarity", capture_similarity)
    return captured


class InitializationTests(CPUOnlyTests):
    def test_default_weights_and_cpu_rng_state_are_bit_exact(self):
        saved = torch.get_rng_state()
        try:
            config = _config()
            torch.manual_seed(123)
            control = [nn.Linear(8, 8, bias=False) for _ in ROLES]
            control_state = torch.get_rng_state()
            torch.manual_seed(123)
            pcm = PaperPCM(config)
            actual_state = torch.get_rng_state()
            self.assertTrue(torch.equal(control_state, actual_state))
            for role, expected in zip(ROLES, control, strict=True):
                self.assertTrue(torch.equal(getattr(pcm, role).weight, expected.weight))
            self.assertIs(pcm.config.head_initializer, noop_head_initializer)
            weights = [getattr(pcm, role).weight for role in ROLES]
            self.assertEqual(len({id(weight) for weight in weights}), len(ROLES))
            self.assertEqual(len({weight.data_ptr() for weight in weights}), len(ROLES))
        finally:
            torch.set_rng_state(saved)

    def test_named_initializer_runs_once_per_role_without_rng_draw(self):
        calls = []

        def halve(layer, role):
            calls.append((layer, role))
            layer.weight.div_(2.0)

        saved = torch.get_rng_state()
        try:
            config = _config(head_initializer=halve)
            torch.manual_seed(321)
            pcm = PaperPCM(config)
            actual_state = torch.get_rng_state()
            torch.manual_seed(321)
            control = [nn.Linear(8, 8, bias=False) for _ in ROLES]
            self.assertTrue(torch.equal(torch.get_rng_state(), actual_state))
            self.assertEqual([role for _, role in calls], list(ROLES))
            self.assertTrue(all(isinstance(layer, nn.Linear) for layer, _ in calls))
            for (_, role), expected in zip(calls, control, strict=True):
                self.assertTrue(torch.equal(getattr(pcm, role).weight,
                                            expected.weight / 2.0))
        finally:
            torch.set_rng_state(saved)

    def test_forward_metadata_records_actual_initializer(self):
        def named_noop(layer, role):
            return None

        support, query, mask = _inputs()
        out = PaperPCM(_config(head_initializer=named_noop))(support, query, mask)
        metadata = out["diagnostics"]["config"]
        self.assertEqual(metadata["head_initializer"], "named_noop")
        self.assertTrue(metadata["head_initializer_nondefault"])
        self.assertEqual(metadata["transport_for_loss"], "identity_transport")
        self.assertEqual(out["diagnostics"]["shots"][0]["transport_for_loss"],
                         "identity_transport")

    def test_shared_storage_initializer_is_rejected(self):
        saved = []

        def shares_storage(layer, role):
            if saved:
                layer.weight.data = saved[0].data
            else:
                saved.append(layer.weight)

        with self.assertRaisesRegex(ValueError, "independent weight storages"):
            PaperPCM(_config(head_initializer=shares_storage))

    def test_bad_initializer_contracts_are_rejected(self):
        def adds_bias(layer, role):
            layer.bias = nn.Parameter(torch.zeros(8))

        def replaces_weight(layer, role):
            layer.weight = nn.Parameter(torch.zeros_like(layer.weight))

        def wrong_shape(layer, role):
            layer.weight.data = torch.zeros(3, 3)

        def freezes(layer, role):
            layer.weight.requires_grad_(False)

        cases = (
            (adds_bias, "bias-free"),
            (replaces_weight, "replace or share"),
            (wrong_shape, "shape"),
            (freezes, "trainable"),
        )
        for callback, message in cases:
            with self.subTest(callback=callback.__name__), \
                    self.assertRaisesRegex(ValueError, message):
                PaperPCM(_config(head_initializer=callback))
        with self.assertRaisesRegex(ValueError, "head_initializer must be callable"):
            PaperPCMConfig(head_initializer=None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "transport_for_loss must be callable"):
            PaperPCMConfig(transport_for_loss=None)  # type: ignore[arg-type]


class SvdSignConventionTests(CPUOnlyTests):
    def test_sigmoid_attention_is_not_odd_in_the_prototype(self):
        pcm = PaperPCM(PaperPCMConfig(channels=2, prototypes=1))
        maps = (pcm.w_s_q, pcm.w_s_k, pcm.w_s_v)
        with torch.no_grad():
            for projection in maps:
                nn.init.eye_(projection.weight)
        prototype = torch.tensor([[1.0, 2.0]])
        context = torch.tensor([[2.0, 1.0], [1.0, -1.0], [-0.5, 3.0]])
        positive, _ = pcm._attend(prototype, context, *maps)
        negative, _ = pcm._attend(-prototype, context, *maps)
        torch.testing.assert_close(positive + negative, context.sum(dim=0, keepdim=True))
        self.assertFalse(torch.allclose(negative, -positive))


class TransportGradientHookTests(CPUOnlyTests):
    def test_fixed_plan_preserves_solved_transport_and_loss(self):
        support, query, mask = _inputs()
        identity = PaperPCM(_config(mu=1.0, transport_for_loss=identity_transport))
        fixed = PaperPCM(_config(mu=1.0, transport_for_loss=fixed_transport_plan))
        fixed.load_state_dict(identity.state_dict())
        identity_capture = _capture(identity)
        fixed_capture = _capture(fixed)
        identity_loss = identity(support, query, mask)["loss_be"]
        fixed_loss = fixed(support, query, mask)["loss_be"]
        self.assertTrue(torch.equal(identity_capture["transport"],
                                    fixed_capture["transport"]))
        self.assertTrue(torch.equal(identity_loss, fixed_loss))

    def test_fixed_plan_keeps_raw_squared_sum_Mb_gradient(self):
        support, query, mask = _inputs()
        pcm = PaperPCM(_config(
            mu=1.0, transport_for_loss=fixed_transport_plan,
            reduction=squared_frobenius_sum, normalize_operands=False,
        ))
        captured = _capture(pcm)
        loss = pcm(support, query, mask)["loss_be"]
        mb = captured["similarities"][0]
        reference = captured["similarities"][1]
        transport = captured["transport"].detach()
        actual = torch.autograd.grad(loss, mb)[0]
        expected = 2.0 * (mb.detach() * transport - reference.detach()) * transport
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertGreater(float(actual.abs().sum()), 0.0)

    def test_unrolled_cost_gradient_stays_connected_and_fixed_plan_cuts_it(self):
        support, query, mask = _inputs()
        unrolled = PaperPCM(_config(mu=1.0))
        unrolled_capture = _capture(unrolled)
        unrolled_loss = unrolled(support, query, mask)["loss_be"]
        cost_grad, transport_grad = torch.autograd.grad(
            unrolled_loss,
            (unrolled_capture["cost"], unrolled_capture["transport"]),
        )
        self.assertGreater(float(cost_grad.abs().sum()), 0.0)
        self.assertGreater(float(transport_grad.abs().sum()), 0.0)

        fixed = PaperPCM(_config(mu=1.0, transport_for_loss=fixed_transport_plan))
        fixed.load_state_dict(unrolled.state_dict())
        fixed_capture = _capture(fixed)
        fixed_loss = fixed(support, query, mask)["loss_be"]
        fixed_cost_grad = torch.autograd.grad(
            fixed_loss, fixed_capture["cost"], allow_unused=True)[0]
        self.assertIsNone(fixed_cost_grad)


if __name__ == "__main__":
    unittest.main()
