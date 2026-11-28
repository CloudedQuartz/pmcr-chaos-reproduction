"""CPU-only checks for the opt-in live CPU64 SVD arithmetic."""
from __future__ import annotations

import torch

from pmcr.reproduction.paper_pcm import cpu64_svd, gpu_svd
from tests.test_paper_pcm_log import CPUOnlyTests


def matrix(dtype=torch.float64):
    generator = torch.Generator(device="cpu").manual_seed(127)
    return torch.randn(6, 4, generator=generator, dtype=dtype)


def objective(u, vh):
    a = torch.arange(u.numel(), dtype=u.dtype).reshape_as(u).sin()
    b = torch.arange(vh.numel(), dtype=vh.dtype).reshape_as(vh).cos()
    return (u * a).sum() + (vh * b).sum()


class CPU64SvdTests(CPUOnlyTests):
    def test_shapes_dtype_device_and_orthonormality(self):
        for dtype in (torch.float32, torch.float64):
            a = matrix(dtype)
            u, vh = cpu64_svd(a, 2)
            self.assertEqual(u.shape, (6, 2))
            self.assertEqual(vh.shape, (2, 4))
            self.assertEqual(u.dtype, dtype)
            self.assertEqual(vh.dtype, dtype)
            self.assertEqual(u.device, a.device)
            self.assertEqual(vh.device, a.device)
            torch.testing.assert_close(u.T @ u, torch.eye(2, dtype=dtype))
            torch.testing.assert_close(vh @ vh.T, torch.eye(2, dtype=dtype))

    def test_keep_is_minimum_without_rank_filtering(self):
        a = torch.arange(15, dtype=torch.float32).reshape(3, 5)
        u, vh = cpu64_svd(a, 16)
        self.assertEqual(u.shape, (3, 3))
        self.assertEqual(vh.shape, (3, 5))

    def test_double_forward_and_vjp_match_native_double_reference(self):
        a = matrix().requires_grad_()
        reference = a.detach().clone().requires_grad_()
        u, vh = cpu64_svd(a, 2)
        ru, rvh = gpu_svd(reference, 2)
        self.assertTrue(torch.equal(u, ru))
        self.assertTrue(torch.equal(vh, rvh))
        gradient, = torch.autograd.grad(objective(u, vh), a)
        expected, = torch.autograd.grad(objective(ru, rvh), reference)
        self.assertTrue(torch.equal(gradient, expected))
        self.assertTrue(bool(torch.isfinite(gradient).all()))

    def test_gradcheck_leading_separated_bases(self):
        a = matrix().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(
            lambda value: cpu64_svd(value, 2), (a,), eps=1e-6, atol=1e-5, rtol=1e-4))

    def test_float32_input_has_live_finite_nonzero_gradient(self):
        a = matrix(torch.float32).requires_grad_()
        u, vh = cpu64_svd(a, 2)
        gradient, = torch.autograd.grad(objective(u, vh), a)
        self.assertTrue(u.requires_grad)
        self.assertTrue(vh.requires_grad)
        self.assertEqual(gradient.dtype, a.dtype)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.norm()), 0.0)

    def test_rounded_low_rank_affinity_keeps_live_leading_basis_gradient(self):
        generator = torch.Generator(device="cpu").manual_seed(81)
        left = torch.randn(40, 8, generator=generator)
        right = torch.randn(8, 20, generator=generator)
        a = (left @ right).requires_grad_()
        u, vh = cpu64_svd(a, 4)
        gradient, = torch.autograd.grad(objective(u, vh), a)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertEqual(u.shape, (40, 4))
        self.assertEqual(vh.shape, (4, 20))

    def test_nonfloating_and_complex_inputs_are_rejected(self):
        for dtype in (torch.int64, torch.complex64):
            with self.assertRaises(TypeError):
                cpu64_svd(torch.ones(4, 3, dtype=dtype), 2)

    def test_neither_svd_helper_draws_rng(self):
        a = matrix()
        before = torch.get_rng_state().clone()
        gpu_svd(a, 2)
        cpu64_svd(a, 2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
