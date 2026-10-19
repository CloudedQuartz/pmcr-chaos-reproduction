"""CPU-only controls for exact-node capture and residual-VJP adjudication."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pmcr.reproduction import diagnose_be as be
from pmcr.reproduction.pcm import RealPCM

spec = importlib.util.spec_from_file_location('v2_residual_diagnostics', Path(__file__).with_name('diagnostics.py'))
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
adjudicate = module.residual_vjp_adjudication
capture = module.capture_exact_be_nodes
PASSED = {'checks': {'gradient_additivity': {'ok': True}}}


class ResidualVJPTests(unittest.TestCase):
    def fixture(self):
        generator = torch.Generator().manual_seed(62)
        z = torch.randn(5, 7, generator=generator, dtype=torch.float64, requires_grad=True)
        b = torch.randn(7, 4, generator=generator, dtype=torch.float64)
        d = torch.randn(7, 4, generator=generator, dtype=torch.float64)
        a, r = z @ b, z @ d
        native = 0.5 * (a-r).square().sum()
        return z, a, r, native

    def test_live_reference_vjp_no_mutation(self):
        z, a, r, native = self.fixture()
        before = z.detach().clone(), z._version
        result = adjudicate(a, r, native, [('encoder.z', z)], PASSED)
        self.assertEqual(result['status'], 'verified_no_rejection')
        self.assertTrue(result['node_connectivity']['exact_residual_cotangents'])
        self.assertEqual(result['groups']['all']['absolute_error'], 0)
        self.assertIsNone(z.grad)
        self.assertTrue(torch.equal(before[0], z))
        self.assertEqual(before[1], z._version)
        self.assertEqual((module.ADD_ATOL, module.ADD_RTOL), (be._ADD_ATOL, be._ADD_RTOL))

    def test_actual_float32_expansion_rejection_is_not_silently_waived(self):
        rng = np.random.default_rng(12345)
        z = torch.tensor(rng.standard_normal((16, 32)), dtype=torch.float32, requires_grad=True)
        b = torch.tensor(rng.standard_normal((32, 16)), dtype=torch.float32)
        a = z @ b
        r = (a.detach() + torch.tensor(rng.standard_normal((16, 16)), dtype=torch.float32)*1e-5).requires_grad_()
        native = 0.5 * (a-r).square().sum()
        components = {'coupled': 0.5*a.square().sum(), 'cross': -(a*r).sum(), 'reference': 0.5*r.square().sum()}
        with self.assertRaises(be.DecompositionAdditivityError) as raised:
            be.decomposition_summary(components, native, {'foreground': z.sum(), 'background': -z.sum()},
                                     [('encoder.z', z)])
        rejected = raised.exception
        self.assertIn('gradient_additivity', rejected.failures)
        result = adjudicate(a, r, native, [('encoder.z', z)], rejected)
        self.assertEqual(result['status'], 'not_adjudicated')
        self.assertEqual(result['failures'], ['expanded_rejection_is_not_only_gradient_additivity'])
        self.assertIn('scalar_additivity', rejected.failures)
        self.assertIsNone(z.grad)

    def test_constant_row_analogue_isolates_gradient_only_rejection(self):
        rng = np.random.default_rng(12345)
        z = torch.tensor(rng.standard_normal((16, 32)), dtype=torch.float32, requires_grad=True)
        b = torch.tensor(rng.standard_normal((32, 16)), dtype=torch.float32)
        a0 = z @ b
        r0 = (a0.detach() + torch.tensor(rng.standard_normal((16, 16)), dtype=torch.float32)*1e-5).requires_grad_()
        base_native = .5*(a0-r0).square().sum()
        base_components = {'coupled': .5*a0.square().sum(), 'cross': -(a0*r0).sum(), 'reference': .5*r0.square().sum()}
        base_gradient = torch.autograd.grad(base_native, z, retain_graph=True)[0]
        expanded_gradient = torch.stack([torch.autograd.grad(value, z, retain_graph=True)[0]
                                         for value in (base_components['coupled'], base_components['cross'])]).sum(0)
        base_error = (base_gradient-expanded_gradient).double().norm()
        # Constant row deliberately isolates branch coverage, not model repair.
        a = torch.cat((a0, torch.zeros(1, 16)), dim=0)
        r = torch.cat((r0, torch.full((1, 16), 128.)), dim=0)
        native = .5*(a-r).square().sum()
        self.assertEqual(float(native.detach()-base_native.detach()), 131072.)
        self.assertTrue(torch.equal(base_gradient, torch.autograd.grad(native, z, retain_graph=True)[0]))
        components = {'coupled': .5*a.square().sum(), 'cross': -(a*r).sum(), 'reference': .5*r.square().sum()}
        expanded_augmented = torch.stack([torch.autograd.grad(value, z, retain_graph=True)[0]
                                          for value in (components['coupled'], components['cross'])]).sum(0)
        self.assertTrue(torch.equal(expanded_gradient, expanded_augmented))
        self.assertTrue(torch.equal(base_error, (base_gradient-expanded_augmented).double().norm()))
        with self.assertRaises(be.DecompositionAdditivityError) as raised:
            be.decomposition_summary(components, native, {'foreground': z.sum(), 'background': -z.sum()},
                                     [('encoder.z', z)])
        self.assertEqual(raised.exception.failures, ('gradient_additivity',))
        result = adjudicate(a, r, native, [('encoder.z', z)], raised.exception)
        self.assertEqual(result['status'], 'adjudicated_expanded_backward_discrepancy')
        self.assertTrue(result['expanded_report']['rejection_preserved'])
        self.assertEqual(result['groups']['all']['absolute_error'], 0.)
        self.assertIsNone(z.grad)

    def test_detached_reference_is_rejected_despite_equal_forward(self):
        z, a, r, _ = self.fixture()
        native = 0.5*(a-r.detach()).square().sum()
        result = adjudicate(a, r, native, [('encoder.z', z)], PASSED)
        self.assertEqual(result['status'], 'not_adjudicated')
        self.assertEqual(result['failures'], ['exact_objective_node_cotangents'])
        self.assertEqual(result['node_connectivity']['native_none'], [False, True])

    def test_equal_forward_wrong_derivative_is_rejected(self):
        z, a, r, native = self.fixture()
        changed = native + 0.01 * (a.sum()-a.sum().detach())
        self.assertTrue(torch.equal(native.detach(), changed.detach()))
        result = adjudicate(a, r, changed, [('encoder.z', z)], PASSED)
        self.assertEqual(result['failures'], ['exact_objective_node_cotangents'])

    def test_different_forward_is_rejected(self):
        z, a, r, native = self.fixture()
        result = adjudicate(a, r, native+1, [('encoder.z', z)], PASSED)
        self.assertEqual(result['failures'], ['forward_identity'])

    def test_connectivity_masks_cannot_silently_be_zero_filled(self):
        z, a, r, native = self.fixture()
        extra = torch.tensor(3., dtype=z.dtype, requires_grad=True)
        result = adjudicate(a, r, native+0*extra, [('encoder.z', z), ('pcm.extra', extra)], PASSED)
        self.assertEqual(result['failures'], ['parameter_connectivity_mismatch'])

    def test_non_gradient_rejection_cannot_be_adjudicated(self):
        z, a, r, native = self.fixture()
        result = adjudicate(a, r, native, [('encoder.z', z)], {'checks': {'scalar_additivity': {'ok': False}}})
        self.assertEqual(result['failures'], ['expanded_rejection_is_not_only_gradient_additivity'])

    def test_tensor_and_nonfinite_expanded_reports_rejected(self):
        z, a, r, native = self.fixture()
        for report in ({'tensor': a}, {'bad': float('nan')}):
            with self.assertRaises(ValueError):
                adjudicate(a, r, native, [('encoder.z', z)], report)

    def test_duplicate_parameter_and_all_scope_override_rejected(self):
        z, a, r, native = self.fixture()
        with self.assertRaises(ValueError):
            adjudicate(a, r, native, [('encoder.z', z), ('other', z)], PASSED)
        with self.assertRaises(ValueError):
            adjudicate(a, r, native, [('encoder.z', z)], PASSED, groups={'all': []})

    def test_actual_pcm_exact_nodes_and_profiler_restore(self):
        # Protect global RNG even though constructor initialization uses it.
        rng_state = torch.get_rng_state()
        old_profiler = sys.getprofile()
        self.assertIsNone(old_profiler)
        try:
            torch.manual_seed(16)
            pcm = RealPCM(channels=4, prototypes=2, numerics='raw_cosine_marginals')
            support = torch.randn(1, 4, 2, 3, requires_grad=True)
            query = torch.randn(1, 4, 2, 3, requires_grad=True)
            mask = torch.ones(1, 2, 3)
            with capture(pcm) as nodes:
                output = pcm(support, query, mask)
            self.assertIs(sys.getprofile(), old_profiler)
            self.assertTrue(nodes['profiler_restored'])
            self.assertEqual(nodes['calls'], 1)
            self.assertTrue(nodes['return_loss_identity_verified'])
            named = [('encoder.support', support), ('encoder.query', query)]
            named += [('pcm.'+name, parameter) for name, parameter in pcm.named_parameters()]
            result = adjudicate(nodes['weighted'], nodes['reference'], .5*output['loss_be'], named, PASSED)
            self.assertEqual(result['status'], 'verified_no_rejection')
            self.assertTrue(result['node_connectivity']['exact_residual_cotangents'])
            self.assertTrue(all(parameter.grad is None for _, parameter in named))
        finally:
            torch.set_rng_state(rng_state)
            sys.setprofile(old_profiler)

    def test_existing_profiler_not_overwritten(self):
        class Dummy:
            def _forward_shot(self):
                pass
        old = sys.getprofile()
        profiler = lambda *args: None
        try:
            sys.setprofile(profiler)
            with self.assertRaises(RuntimeError):
                with capture(Dummy()):
                    pass
            self.assertIs(sys.getprofile(), profiler)
        finally:
            sys.setprofile(old)


if __name__ == '__main__':
    unittest.main()
