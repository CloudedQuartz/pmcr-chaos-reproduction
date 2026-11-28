import json
import unittest
from pathlib import Path

import torch
from torch import nn

from equation_pmcr import crr
from equation_pmcr.factory import (
    cpu64_svd_wrapper,
    fixed_svd_bases_wrapper,
    isolated_initialize,
)
from equation_pmcr.pcm import native_svd


class EquationContractTests(unittest.TestCase):
    def test_crr_equations_match_direct_matrix_formulas(self):
        torch.manual_seed(19)
        bag = torch.randn(3, 5, dtype=torch.float64)
        w1, w2 = torch.randn(2, 3, dtype=torch.float64), torch.randn(2, 3, dtype=torch.float64)
        wg = torch.randn(3, 3, dtype=torch.float64)
        edge = crr.equation_12(bag, w1, w2)
        torch.testing.assert_close(edge, (w1 @ bag).T @ (w2 @ bag))
        hook = crr.make_crr_softmax_hook(eq13='nodes', eq14='spatial_per_pair')
        refined, gate = crr.equation_13(bag, edge, wg, softmax_axis_hook=hook)
        expected = torch.softmax((edge @ bag.T @ wg).T, dim=-1)
        torch.testing.assert_close(gate, expected)
        torch.testing.assert_close(refined, bag + expected * bag)
        m1, m2 = torch.randn(3, 3, 3), torch.randn(3, 3, 3)
        kernel = torch.randn(3, 3, 3, 3)
        attention, result = crr.equation_14(m1, m2, kernel, softmax_axis_hook=hook)
        logits = m1[:, None] + m2[None, :]
        expected_attention = logits.flatten(2).softmax(-1).reshape_as(logits)
        torch.testing.assert_close(attention, expected_attention)
        torch.testing.assert_close(attention.sum((-1, -2)), torch.ones(3, 3))
        torch.testing.assert_close(result, expected_attention * kernel)

    def test_parameter_roles_are_independent_of_ablation_order(self):
        first = isolated_initialize(nn.Linear, 1234, 'crr', 5, 3)
        isolated_initialize(nn.Linear, 1234, 'pcm', 9, 8)
        second = isolated_initialize(nn.Linear, 1234, 'crr', 5, 3)
        torch.testing.assert_close(first.weight, second.weight, rtol=0, atol=0)
        self.assertFalse(torch.equal(first.weight, isolated_initialize(nn.Linear, 1234, 'other', 5, 3).weight))

    def test_cpu64_svd_is_live_and_fixed_basis_policy_is_explicit(self):
        torch.manual_seed(15)
        matrix = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
        u, s, vh = cpu64_svd_wrapper(native_svd)(matrix, full_matrices=False)
        torch.testing.assert_close((u * s) @ vh, matrix)
        s.sum().backward()
        self.assertTrue(torch.isfinite(matrix.grad).all())
        detached = fixed_svd_bases_wrapper(native_svd)(matrix, full_matrices=False)
        self.assertTrue(all(not item.requires_grad for item in detached))

    def test_crr_unreported_linear_initializer_is_a_real_hook(self):
        seen = []
        def fill(weight, fan_in):
            seen.append((tuple(weight.shape), fan_in))
            with torch.no_grad():
                weight.fill_(.01)
        module = crr.CRR(4, num_classes=4, num_query_descriptors=2,
                         relation_dim=3, query_spatial_size=(8, 8), kernel_size=3,
                         centroid_initializer='uniform_spatial_masked',
                         softmax_axis_hook=crr.make_crr_softmax_hook(eq13='nodes', eq14='spatial_per_pair'),
                         base_kernel_init='dirac', linear_initializer=fill)
        self.assertEqual(len(seen), 7)
        self.assertTrue(torch.equal(module.Wg, torch.full_like(module.Wg, .01)))

    def test_variable_bag_projection_is_swappable(self):
        calls = []
        def tail_projection(bag, weights):
            calls.append(bag.shape[1])
            return bag @ weights[-bag.shape[1]:]
        module = crr.CRR(4, num_classes=4, num_query_descriptors=2,
                         relation_dim=3, query_spatial_size=(8, 8), kernel_size=3,
                         centroid_initializer='uniform_spatial_masked',
                         softmax_axis_hook=crr.make_crr_softmax_hook(eq13='nodes', eq14='spatial_per_pair'),
                         base_kernel_init='dirac', node_projection=tail_projection).double()
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[:4, :4] = True
        result = module(torch.randn(4, 8, 8, dtype=torch.float64) * .01,
                        torch.randn(4, 8, 8, dtype=torch.float64) * .01,
                        mask, class_id=4, foreground_area=160)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result['refined_query'].shape, (4, 8, 8))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
