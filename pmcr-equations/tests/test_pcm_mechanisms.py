"""Deterministic CPU64 controls; none measures medical segmentation accuracy."""

import math
import unittest

import torch

from equation_pmcr.pcm import equation_3_attention, equation_9
from equation_pmcr.transport import log_sinkhorn


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def sigmoid_sum(tokens, context, qk, value):
    return equation_3_attention(tokens, context, q_proj=qk, k_proj=qk, v_proj=value)


def plan(similarity, row, col, mu):
    return log_sinkhorn(1 - similarity, row, col, mu, max_iter=5000, tol=1e-11)


class ClusterAuxiliaryGeometryTests(unittest.TestCase):
    def test_correct_center_compactness_cannot_fix_hard_background_tie(self):
        # Prespecified unit centers isolate the loss geometry from clustering.
        # The same direction occurs among both classes in this support pair.
        foreground = tensor([[1, 0], [-1, 0]])
        background = tensor([[1, 0], [0, 1]])
        raw_query = tensor([1, 0]).requires_grad_()
        query = torch.nn.functional.normalize(raw_query, dim=0)
        fg_score = (foreground @ query).max()
        bg_score = (background @ query).max()
        compactness = 1 - fg_score
        margin = (0.2 + bg_score - fg_score).relu()
        compact_grad, = torch.autograd.grad(compactness, raw_query, retain_graph=True)
        margin_grad, = torch.autograd.grad(margin, raw_query)
        self.assertEqual(float(compactness.detach()), 0)
        self.assertAlmostEqual(float(margin.detach()), 0.2)
        torch.testing.assert_close(compact_grad, torch.zeros_like(raw_query))
        # The positive loss is unresolvable while the winning centers coincide
        # and only the query is moved; pressure is not necessarily a gradient.
        torch.testing.assert_close(margin_grad, torch.zeros_like(raw_query))

    def test_distinct_hard_negative_gives_margin_gradient_at_exact_positive_center(self):
        positive = tensor([1, 0])
        negative = tensor([0.9, math.sqrt(0.19)])
        raw_query = positive.clone().requires_grad_()
        query = torch.nn.functional.normalize(raw_query, dim=0)
        margin = (0.2 + query @ negative - query @ positive).relu()
        grad, = torch.autograd.grad(margin, raw_query)
        torch.testing.assert_close(grad, tensor([0, math.sqrt(0.19)]))
        moved = torch.nn.functional.normalize(raw_query.detach() - 0.01 * grad, dim=0)
        self.assertGreater(float(moved @ (positive - negative)), 0.1)
        self.assertLess(float(moved @ positive), 1)


class PCMMechanismTests(unittest.TestCase):
    def test_spectral_truncation_recovers_two_modes_under_orthogonal_noise(self):
        # Columns 0 and 2 are fixed class exemplars, not selected after SVD.
        modes = tensor([[1, 0], [1, 0], [0, 1], [0, 1]])
        signal = modes @ modes.T
        left = tensor([1, -1, 0, 0]) / math.sqrt(2)
        right = tensor([-1, 1, 1, -1]) / 2
        affinity = signal + 1.8 * torch.outer(left, right)
        u, sigma, vh = torch.linalg.svd(affinity)
        reconstructed = (u[:, :2] * sigma[:2]) @ vh[:2]
        labels = torch.tensor([0, 0, 1, 1])
        self.assertEqual(int((affinity[:, [0, 2]].argmax(1) == labels).sum()), 3)
        torch.testing.assert_close(reconstructed, signal)
        torch.testing.assert_close(reconstructed[:, [0, 2]].argmax(1), labels)

    def test_unit_background_pixels_dominate_leading_direction(self):
        support = tensor([[1, 0, 0], [0, 1, 0]])
        background = tensor([0.2, 0, math.sqrt(0.96)]).repeat(100, 1)
        query = torch.cat((support, background))
        affinity = query @ support.T
        u, sigma, vh = torch.linalg.svd(affinity, full_matrices=False)
        torch.testing.assert_close(sigma, tensor([math.sqrt(5), 1]))
        self.assertAlmostEqual(float(u[2:, 0].square().sum()), 0.8)
        rank_one = (u[:, :1] * sigma[:1]) @ vh[:1]
        torch.testing.assert_close(rank_one[1], tensor([0, 0]))

    def test_sigmoid_attention_can_retrieve_signed_context_or_erase_identity(self):
        prototypes = tensor([[1, 5], [-1, 5]])
        context = tensor([[1, 0], [-1, 0]])
        identity = torch.nn.Identity()
        refined = sigmoid_sum(prototypes, context, identity, identity)
        torch.testing.assert_close(refined, tensor([[1, 0], [-1, 0]]) * math.tanh(1 / math.sqrt(8)))
        self.assertEqual(int(torch.linalg.matrix_rank(refined)), 1)
        # A nonzero common output is not evidence of retained token identity.
        context = tensor([[1, 0], [0, 1]])
        constant = sigmoid_sum(prototypes, context, torch.zeros_like, identity)
        torch.testing.assert_close(constant, tensor([[0.5, 0.5], [0.5, 0.5]]))

    def test_balanced_transport_resolves_collision_but_forces_subtype_mismatch(self):
        scores = tensor([[0.9, 0.8], [0.8, 0.3]])
        uniform = tensor([0.5, 0.5])
        matched = plan(scores, uniform, uniform, 0.1)
        self.assertEqual(scores.argmax(1).tolist(), [0, 0])
        self.assertGreater(float(matched[0, 1] + matched[1, 0]), 0.85)
        row, col = tensor([0.8, 0.2]), tensor([0.2, 0.8])
        forced = plan(torch.eye(2, dtype=torch.float64), row, col, 0.1)
        torch.testing.assert_close(forced.sum(1), row, atol=1e-11, rtol=0)
        torch.testing.assert_close(forced.sum(0), col, atol=1e-11, rtol=0)
        self.assertGreaterEqual(float(forced[0, 1] + forced[1, 0]), 0.6 - 1e-11)

    def test_live_solver_and_reference_gradient_agrees_with_finite_difference(self):
        support = tensor([[1, 0], [0, 1]])
        query = tensor([[1.5, 0.2], [0.1, 0.7], [0.4, 0.1]])
        direction = tensor([[0.3, 0.1], [0, 0.1], [0.1, 0]])
        marginal = tensor([0.5, 0.5])

        def loss(x, *, detach_reference=False, detach_plan=False):
            pixels = query + x * direction
            u, sigma, vh = torch.linalg.svd(pixels @ support.T, full_matrices=False)
            p_s, p_q = vh @ support, u.T @ pixels
            reference = p_s @ p_q.T
            torch.testing.assert_close(reference, torch.diag(sigma))
            # Explicit toy substitute for attention, so the derivative check
            # isolates SVD and OT; the repository forward has its own test.
            mb = (p_s + 0.2) @ (p_q + 0.2).T
            transport = plan(mb, marginal, marginal, 0.4)
            return equation_9(mb * (transport.detach() if detach_plan else transport),
                              reference.detach() if detach_reference else reference)

        x = tensor(0.0).requires_grad_()
        live, = torch.autograd.grad(loss(x), x)
        detached_ref, = torch.autograd.grad(loss(x, detach_reference=True), x)
        detached_plan, = torch.autograd.grad(loss(x, detach_plan=True), x)
        with torch.no_grad():
            h = 1e-5
            finite_difference = (loss(x + h) - loss(x - h)) / (2 * h)
        torch.testing.assert_close(live, finite_difference, rtol=1e-6, atol=1e-8)
        self.assertGreater(float((live - detached_ref).abs()), 1e-3)
        self.assertGreater(float((live - detached_plan).abs()), 1e-3)

    def test_rank_one_attention_toy_can_reverse_joint_preference(self):
        def losses(x, scale):
            support = scale * tensor([[1, 0]])
            query = scale * torch.stack((torch.stack((x, 1 - x)), tensor([0, 1])))
            u, _, vh = torch.linalg.svd(query @ support.T, full_matrices=False)
            ps, pq = vh @ support, u.T @ query
            collapse_values = tensor([[1, 0], [1, 0]])
            att_s = sigmoid_sum(ps, support, torch.zeros_like, lambda z: z @ collapse_values)
            att_q = sigmoid_sum(pq, query, torch.zeros_like, lambda z: z @ collapse_values)
            joint = torch.cat((att_s, att_q))
            output = sigmoid_sum(joint, joint, torch.zeros_like,
                                 lambda z: z * (math.sqrt(0.3) / 0.75))
            mb = output[:1] @ output[1:].T  # A unit-mass one-cell coupling is 1.
            aux = equation_9(mb, ps @ pq.T)
            # Binary cosine logits with fixed scale 20; the BG pixel is unchanged.
            scores = 20 * torch.nn.functional.normalize(query, dim=1)
            labels = torch.tensor([0, 1])
            ce = torch.nn.functional.cross_entropy(scores, labels) / 2
            dice = 1 - scores.softmax(1)[torch.arange(2), labels].mean()
            return ce + dice, aux

        x = tensor(0.6).requires_grad_()
        lower, higher = losses(tensor(0.3), 10), losses(x, 10)
        self.assertLess(float(higher[0].detach()), float(lower[0]))
        self.assertAlmostEqual(float(higher[0].detach()), float(losses(x, 1)[0].detach()))
        self.assertAlmostEqual(float(higher[1].detach()), 900.0)
        self.assertGreater(float((higher[0] + 0.5 * higher[1]).detach()), float(lower[0]))
        grad, = torch.autograd.grad(higher[1], x)
        self.assertAlmostEqual(float(grad), 6000.0)
