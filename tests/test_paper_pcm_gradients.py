"""CPU gradient regressions for the end-to-end PaperPCM path."""
from __future__ import annotations

import unittest
from typing import cast
from unittest import mock

import torch
from torch import nn

from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cosine_similarity,
    dot_similarity,
    softmax_cosine_mean,
)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


def make_inputs():
    torch.manual_seed(91)
    # Full-rank, spectrally separated pixel affinities for the ordinary
    # differentiable-SVD gradient path.
    support = torch.randn(1, 8, 4, 4)
    query = torch.randn(1, 8, 4, 4) + 0.17
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[:, :2, :2] = True
    return support, query, mask


def make_rank_deficient_inputs():
    vector = torch.arange(1.0, 9.0).reshape(1, 8, 1, 1)
    support = vector.expand(1, 8, 4, 4).clone()
    query = (vector.roll(1, dims=1) + 0.13).expand(1, 8, 4, 4).clone()
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[:, :2, :2] = True
    return support, query, mask


def make_spectral_inputs(dtype):
    """Deterministic orthogonal structure: S=4 retained, distinct singular values."""
    generator = torch.Generator().manual_seed(7)
    q_left, _ = torch.linalg.qr(torch.randn(16, 4, generator=generator, dtype=torch.float64))
    q_right, _ = torch.linalg.qr(torch.randn(8, 4, generator=generator, dtype=torch.float64))
    sigma = torch.tensor([4.0, 1.0, 0.25, 0.05], dtype=torch.float64)
    affinity = (q_left * sigma) @ q_right.transpose(0, 1)   # HlWl x Ni, rank S
    support = torch.zeros(8, 16, dtype=torch.float64)   # F^s: I_8 on foreground
    support[:, :8] = torch.eye(8, dtype=torch.float64)
    support = support.reshape(1, 8, 4, 4)
    query = affinity.transpose(0, 1).reshape(1, 8, 4, 4)              # F^q = A^T
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[:, :2, :] = True                                  # Ni = 8 < 16 pixels
    return support.to(dtype), query.to(dtype), mask


def zero_head_weights(layer: nn.Linear, role: str) -> None:
    """Silence Eqs. 3-5 so Mb is exactly zero and Eq. 9 is the reference alone."""
    layer.weight.zero_()


def uniform_marginal(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Unit-mass constant marginal: stable Sinkhorn, no clamp, feature free."""
    return torch.full((prototypes.shape[0],), 1.0 / prototypes.shape[0],
                      dtype=prototypes.dtype, device=prototypes.device)


def make_pcm(**kwargs):
    return PaperPCM(PaperPCMConfig(
        channels=8, prototypes=4, heads=1, similarity=cosine_similarity,
        marginal=softmax_cosine_mean, iterations=300, tolerance=1e-3, **kwargs,
    )).cpu()


class PaperPCMGradientTests(CPUOnlyTests):
    def test_rank_deficient_repeated_spectrum_records_svd_backward_failure(self):
        support, query, mask = make_rank_deficient_inputs()
        support.requires_grad_()
        query.requires_grad_()
        make_pcm()(support, query, mask)["loss_be"].backward()
        # Evidence of the current torch.linalg.svd backward limitation for repeated
        # singular values; do not conceal it with detached bases or rank filtering.
        support_grad = cast(torch.Tensor, support.grad)
        query_grad = cast(torch.Tensor, query.grad)
        nonfinite = (not bool(torch.isfinite(support_grad).all())
                     or not bool(torch.isfinite(query_grad).all()))
        self.assertTrue(nonfinite)

    def test_support_and_query_receive_finite_gradients(self):
        support, query, mask = make_inputs()
        support.requires_grad_()
        query.requires_grad_()
        loss = make_pcm()(support, query, mask)["loss_be"]
        loss.backward()
        self.assertLess(int(mask.sum()), support.shape[1])  # Ni=4 < C=8, full rank
        for value in (support.grad, query.grad):
            assert value is not None
            self.assertTrue(bool(torch.isfinite(value).all()))
            self.assertGreater(float(value.abs().sum()), 0.0)

    def test_lambda_only_loss_reaches_tiny_encoder_and_lambda_zero_does_not(self):
        support, query, mask = make_inputs()
        encoder = nn.Conv2d(8, 8, 1, bias=False)
        pcm = make_pcm()
        encoded_s = encoder(support[0])
        encoded_q = encoder(query[0])
        loss = pcm(encoded_s[None], encoded_q[None], mask)["loss_be"]
        (0.25 * loss).backward()
        grad_norm = sum(float(p.grad.abs().sum()) for p in encoder.parameters()
                        if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                            for p in encoder.parameters()))

        encoder.zero_grad(set_to_none=True)
        encoded_s = encoder(support[0])
        encoded_q = encoder(query[0])
        zero_loss = 0.0 * pcm(encoded_s[None], encoded_q[None], mask)["loss_be"]
        zero_loss.backward()
        self.assertTrue(all(p.grad is None or torch.equal(p.grad, torch.zeros_like(p.grad))
                            for p in encoder.parameters()))

    def test_live_operand_normalization_has_live_denominator_gradient(self):
        support, query, mask = make_inputs()
        support.requires_grad_()
        query.requires_grad_()
        seen = {}

        def reduction(difference):
            seen["difference"] = difference
            return difference.square().sum()

        pcm = PaperPCM(PaperPCMConfig(
            channels=8, prototypes=4, heads=1, similarity=cosine_similarity,
            marginal=softmax_cosine_mean, normalize_operands=True,
            reduction=reduction, iterations=300, tolerance=1e-3,
        )).cpu()
        captured = {"similarities": [], "transports": []}
        original_similarity = pcm.config.similarity
        def capture_similarity(left, right):
            result = original_similarity(left, right)
            captured["similarities"].append(result)
            return result
        object.__setattr__(pcm.config, "similarity", capture_similarity)
        original_sinkhorn = pcm._sinkhorn
        def capture_sinkhorn(cost, row, col):
            transport = original_sinkhorn(cost, row, col)
            captured["transports"].append(transport)
            return transport
        pcm._sinkhorn = capture_sinkhorn
        loss = pcm(support, query, mask)["loss_be"]
        mb, reference = captured["similarities"]
        transport = captured["transports"][0]
        w_star = mb * transport
        manual = (w_star / w_star.abs().sum() -
                  reference / reference.abs().sum()).square().sum()
        tensors = (support, query, *pcm.parameters())
        actual_grad = torch.autograd.grad(loss, tensors, retain_graph=True, allow_unused=True)
        manual_grad = torch.autograd.grad(manual, tensors, allow_unused=True)
        torch.testing.assert_close(loss, manual, atol=1e-7, rtol=1e-6)
        for actual, expected in zip(actual_grad, manual_grad, strict=True):
            if actual is None or expected is None:
                self.assertIs(actual, expected)
            else:
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertTrue(bool(torch.isfinite(seen["difference"]).all()))

    def test_reference_branch_gradient_matches_spectral_energy(self):
        # CPU-only evidence; it is not an XPU oracle for encoder gradients.
        for dtype, rtol, atol in ((torch.float64, 1e-9, 1e-9),
                                  (torch.float32, 1e-4, 1e-4)):
            with self.subTest(dtype=str(dtype)):
                support, query, mask = make_spectral_inputs(dtype)
                captured = []

                def similarity(left, right, bucket=captured):
                    result = dot_similarity(left, right)   # literal Eq. 9 product
                    bucket.append(result)
                    return result

                pcm = PaperPCM(PaperPCMConfig(
                    channels=8, prototypes=4, heads=1, similarity=similarity,
                    marginal=uniform_marginal, iterations=300, tolerance=1e-3,
                    head_initializer=zero_head_weights, log_floor=None,
                )).to(dtype)
                support.requires_grad_()
                query.requires_grad_()
                out = pcm(support, query, mask)
                mb, reference = captured              # Mb (Eq. 8), then W^r (Eq. 9)
                self.assertEqual(int((mb != 0).sum()), 0)   # Mb == 0 exactly
                self.assertEqual(
                    sum(1 for p in pcm.parameters() if p.requires_grad), 9)
                foreground = pcm._foreground_index(
                    mask[0], (int(support.shape[2]), int(support.shape[3])))
                f_s = support.detach()[0].reshape(8, -1)[:, foreground]
                f_q = query.detach()[0].reshape(8, -1)
                affinity = f_q.transpose(0, 1) @ f_s   # the product Eq. 1 decomposes
                u, sigma, vh = torch.linalg.svd(affinity, full_matrices=False)
                keep = pcm.config.prototypes
                g_a = (u[:, :keep] * sigma[:keep]) @ vh[:keep]
                oracle_support = torch.zeros(8, support.shape[2] * support.shape[3],
                                             dtype=dtype)
                oracle_support[:, foreground] = f_q @ g_a
                oracle_query = (f_s @ g_a.transpose(0, 1)).reshape_as(query)
                energy = 0.5 * sigma[:keep].pow(2).sum()
                with torch.no_grad():
                    torch.testing.assert_close(reference, torch.diag(sigma[:keep]),
                                               rtol=rtol, atol=atol)
                    torch.testing.assert_close(torch.as_tensor(out["loss_be"]),
                                               2.0 * energy, rtol=rtol, atol=atol)
                (0.5 * out["loss_be"]).backward()
                torch.testing.assert_close(support.grad,
                                           oracle_support.reshape_as(support.detach()),
                                           rtol=rtol, atol=atol)
                torch.testing.assert_close(query.grad, oracle_query, rtol=rtol, atol=atol)

    def test_zero_operand_names_operand_and_masses(self):
        support, query, mask = make_inputs()
        # Force the learned-side similarity to zero, leaving the reference nonzero.
        pcm = make_pcm(normalize_operands=True)
        pcm._sinkhorn = lambda cost, row, col: torch.zeros_like(cost)
        with self.assertRaisesRegex(RuntimeError, r"W_star.*W_star=0"):
            pcm(support, query, mask)


if __name__ == "__main__":
    unittest.main()
