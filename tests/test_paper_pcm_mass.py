"""CPU-only tests for the Eq. 7 marginal mass and Eq. 9 operand normalisation.

Both knobs are labelled departures that default to the literal reading, so the
default path must stay bit-identical while the departures are explicit, validated
and visible in diagnostics.
"""
from __future__ import annotations

import unittest
from unittest import mock

import torch

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    softmax_cosine_mean,
    squared_frobenius_sum,
)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


def fixtures(prototypes=4, channels=8, size=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    support = torch.randn(1, channels, size, size, generator=generator)
    query = torch.randn(1, channels, size, size, generator=generator)
    mask = torch.zeros(1, size, size, dtype=torch.bool)
    mask[0, 2:6, 2:6] = True
    return support, query, mask


def build(marginal=softmax_cosine_mean, marginal_mass=1.0, normalize_operands=False):
    config = PaperPCMConfig(channels=8, prototypes=4, heads=1,
                            similarity=cosine_similarity, marginal=marginal,
                            reduction=squared_frobenius_sum,
                            marginal_mass=marginal_mass,
                            normalize_operands=normalize_operands)
    return PaperPCM(config)


class MarginalMassTests(CPUOnlyTests):
    def test_literal_default_keeps_unit_mass(self):
        support, query, mask = fixtures()
        output = build()(support, query, mask)
        diagnostics = output["diagnostics"]["shots"][0]
        self.assertAlmostEqual(diagnostics["transport_sum"], 1.0, places=4)
        self.assertAlmostEqual(diagnostics["marginal_mass"], 1.0)
        self.assertFalse(diagnostics["normalize_operands"])

    def test_mass_matched_coupling_carries_the_requested_mass(self):
        support, query, mask = fixtures()
        output = build(marginal_mass=4.0)(support, query, mask)
        diagnostics = output["diagnostics"]["shots"][0]
        self.assertAlmostEqual(diagnostics["transport_sum"], 4.0, places=3)
        # W* = Mb ⊙ T*, so its mass is the transport mass times a weighted mean of
        # Mb and must sit inside the observed Mb range.
        self.assertGreaterEqual(diagnostics["w_star_mass"], diagnostics["mb_min"] * 4.0)
        self.assertLessEqual(diagnostics["w_star_mass"], diagnostics["mb_max"] * 4.0)
        self.assertEqual(diagnostics["marginal_mass"], 4.0)

    def test_transport_convention_validation(self):
        with self.assertRaisesRegex(ValueError, "transport_convention"):
            PaperPCMConfig(transport_convention="guess")

    def test_legacy_and_standard_sinkhorn_signs_have_expected_preference(self):
        cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        marginal = torch.tensor([0.5, 0.5])
        legacy = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, transport_convention="legacy_positive_cost"))
        standard = PaperPCM(PaperPCMConfig(
            channels=2, prototypes=1, transport_convention="standard_convex"))
        t_legacy = legacy._sinkhorn(cost, marginal, marginal)
        t_standard = standard._sinkhorn(cost, marginal, marginal)
        legacy_offdiag = float(t_legacy[0, 1] + t_legacy[1, 0])
        standard_diag = float(t_standard[0, 0] + t_standard[1, 1])
        self.assertAlmostEqual(legacy_offdiag, 0.999955, places=6)
        self.assertAlmostEqual(standard_diag, 0.999955, places=6)
        self.assertGreater(float(t_legacy[0, 1]), float(t_legacy[0, 0]))
        self.assertGreater(float(t_standard[0, 0]), float(t_standard[0, 1]))
        torch.testing.assert_close(t_legacy.sum(0), marginal, atol=1e-4, rtol=0)
        torch.testing.assert_close(t_legacy.sum(1), marginal, atol=1e-4, rtol=0)
        torch.testing.assert_close(t_standard.sum(0), marginal, atol=1e-4, rtol=0)
        torch.testing.assert_close(t_standard.sum(1), marginal, atol=1e-4, rtol=0)

    def test_sinkhorn_rejects_marginals_that_do_not_match_the_configured_mass(self):
        model = build(marginal_mass=4.0)
        cost = torch.rand(4, 4, generator=torch.Generator().manual_seed(0))
        unit = torch.full((4,), 1.0 / 4)
        with self.assertRaises(ValueError):
            model._sinkhorn(cost, unit, unit)


class OperandNormalisationTests(CPUOnlyTests):
    def test_kernel_floor_guard_is_recorded_when_inactive(self):
        support, query, mask = fixtures()
        diagnostics = build()(support, query, mask)["diagnostics"]["shots"][0]
        self.assertEqual(diagnostics["log_floor"], -80.0)
        self.assertFalse(diagnostics["log_floor_active"])
        self.assertEqual(diagnostics["transport_convention"], "legacy_positive_cost")

    def test_normalised_operands_change_the_objective(self):
        support, query, mask = fixtures()
        literal = build()(support, query, mask)["loss_be"]
        normalised = build(normalize_operands=True)(support, query, mask)["loss_be"]
        self.assertFalse(torch.equal(literal, normalised))
        self.assertTrue(torch.isfinite(normalised).all())

    def test_normalised_diagnostics_record_both_masses(self):
        support, query, mask = fixtures()
        diagnostics = build(normalize_operands=True)(support, query, mask)[
            "diagnostics"]["shots"][0]
        self.assertTrue(diagnostics["normalize_operands"])
        self.assertNotEqual(diagnostics["reference_mass"], 0.0)
        self.assertNotEqual(diagnostics["w_star_mass"], 0.0)


if __name__ == "__main__":
    unittest.main()
