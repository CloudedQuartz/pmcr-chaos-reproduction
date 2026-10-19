"""Tests for pmcr.transport.log_sinkhorn and pmcr.pcm.

Stdlib ``unittest`` + pure torch; run from the repository root with::

    python -m unittest discover -s tests -p test_pcm.py
"""

import math
import unittest

import torch

from pmcr.pcm import PrototypeCorrelationMatching, _normalize_cosine
from pmcr.transport import log_sinkhorn

SEED = 0


def _episode(num_supports=2, channels=8, height=5, width=5, fg_rows=2, fg_cols=3):
    """Build a deterministic (support, query, mask) episode at feature resolution."""
    torch.manual_seed(SEED)
    support = torch.randn(num_supports, channels, height, width)
    query = torch.randn(1, channels, height, width)
    masks = torch.zeros(num_supports, height, width)
    masks[:, :fg_rows, :fg_cols] = 1.0
    return support, query, masks


def _marginal(length, seed=0, logits=None):
    generator = torch.Generator().manual_seed(seed)
    if logits is None:
        logits = torch.rand(length, generator=generator) * 2.0
    return torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=0)


def _expected_attention(prototypes, context, q_lin, k_lin, v_lin, heads, head_dim,
                        activation="sigmoid"):
    """Reference Eqs. 3/4/5 attention computed independently of the module.

    Weights are elementwise sigmoid (never softmax); the attended output is the
    context mean, scaled by the exact context-token count.
    """
    num_tokens, num_context = prototypes.shape[0], context.shape[0]
    query = q_lin(prototypes).reshape(num_tokens, heads, head_dim).transpose(0, 1)
    key = k_lin(context).reshape(num_context, heads, head_dim).transpose(0, 1)
    value = v_lin(context).reshape(num_context, heads, head_dim).transpose(0, 1)
    logits = (query @ key.transpose(-1, -2)) / math.sqrt(head_dim)
    if activation == "sigmoid":
        weights = torch.sigmoid(logits)
    else:
        weights = torch.softmax(logits, dim=-1)
    attended = (weights @ value) / num_context
    return (
        attended.transpose(0, 1).reshape(num_tokens, q_lin.out_features),
        logits,
    )


class LogSinkhornTests(unittest.TestCase):
    def test_solution_matches_marginals(self):
        torch.manual_seed(1)
        cost = torch.rand(6, 5)
        row = _marginal(6, seed=2)
        col = _marginal(5, seed=3)
        plan = log_sinkhorn(cost, row, col, epsilon=0.1, iterations=300)
        self.assertEqual(plan.shape, (6, 5))
        self.assertTrue(bool(torch.isfinite(plan).all()))
        self.assertTrue(bool((plan > 0).all()))
        torch.testing.assert_close(plan.sum(dim=1), row, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(plan.sum(dim=0), col, rtol=1e-3, atol=1e-4)
        self.assertAlmostEqual(plan.sum().item(), 1.0, places=3)

    def test_peaked_marginal_with_large_costs(self):
        # Peaked marginals (~0.96 in one cell) and a large cost scale; float64
        # plus more iterations keep the residual small at this sharpness.
        torch.manual_seed(2)
        cost = torch.rand(5, 4, dtype=torch.float64) * 40.0
        row = torch.tensor([6.0, 0.0, -0.4, 0.3, -1.0], dtype=torch.float64)
        col = torch.tensor([5.0, -0.5, 0.2, 0.0], dtype=torch.float64)
        row = torch.softmax(row, dim=0)
        col = torch.softmax(col, dim=0)
        self.assertGreater(row.max().item(), 0.9)
        plan = log_sinkhorn(cost, row, col, epsilon=0.5, iterations=2000)
        self.assertTrue(bool(torch.isfinite(plan).all()))
        self.assertTrue(bool((plan > 0).all()))
        torch.testing.assert_close(plan.sum(dim=1), row, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(plan.sum(dim=0), col, rtol=1e-4, atol=1e-5)

    def test_singletons_and_rectangular(self):
        # 1x1: the only cell must carry the full unit mass.
        plan = log_sinkhorn(
            torch.tensor([[2.0]]), torch.tensor([1.0]), torch.tensor([1.0]),
            epsilon=0.1, iterations=10,
        )
        torch.testing.assert_close(plan, torch.ones(1, 1), rtol=1e-5, atol=1e-5)
        # 1xn: rows of the plan are the single row marginal's mass split.
        row = _marginal(1, seed=4)
        col = _marginal(7, seed=5)
        plan = log_sinkhorn(torch.rand(1, 7), row, col, epsilon=0.1, iterations=300)
        self.assertEqual(plan.shape, (1, 7))
        torch.testing.assert_close(plan.sum(dim=1), row, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(plan.sum(dim=0), col, rtol=1e-3, atol=1e-4)
        # mx1
        row = _marginal(4, seed=6)
        col = _marginal(1, seed=7)
        plan = log_sinkhorn(torch.rand(4, 1), row, col, epsilon=0.1, iterations=300)
        self.assertEqual(plan.shape, (4, 1))
        torch.testing.assert_close(plan.sum(dim=1), row, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(plan.sum(dim=0), col, rtol=1e-3, atol=1e-4)

    def test_backward_to_cost_and_marginals(self):
        torch.manual_seed(SEED)
        cost = torch.rand(4, 3, requires_grad=True)
        logits_r = torch.randn(4, requires_grad=True)
        logits_c = torch.randn(3, requires_grad=True)
        row, col = torch.softmax(logits_r, dim=0), torch.softmax(logits_c, dim=0)
        plan = log_sinkhorn(cost, row, col, epsilon=0.2, iterations=50)
        # Total mass is constant; nonseparable weights exercise cost gradients.
        weights = torch.arange(12, dtype=cost.dtype).reshape(4, 3).square()
        (plan * weights).sum().backward()
        for tensor in (cost.grad, logits_r.grad, logits_c.grad):
            self.assertIsNotNone(tensor)
            gradient = tensor
            assert gradient is not None
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(gradient.abs().max().item(), 1e-6)

    def test_weighted_transport_gradcheck(self):
        cost = torch.tensor([[0.1, 0.4], [0.3, 0.2]], dtype=torch.float64,
                            requires_grad=True)
        logits_r = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
        logits_c = torch.tensor([-0.1, 0.2], dtype=torch.float64, requires_grad=True)
        weights = torch.tensor([[0.3, -0.7], [1.1, 0.2]], dtype=torch.float64)

        def objective(cost, logits_r, logits_c):
            plan = log_sinkhorn(cost, logits_r.softmax(0), logits_c.softmax(0),
                                epsilon=0.7, iterations=60)
            return (plan * weights).sum()

        self.assertTrue(torch.autograd.gradcheck(
            objective, (cost, logits_r, logits_c), eps=1e-6, atol=1e-5, rtol=1e-3
        ))

    def test_sharp_column_offsets_preserve_unit_mass(self):
        cost = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32)
        marginal = torch.full((2,), 0.5)
        plan = log_sinkhorn(cost, marginal, marginal, epsilon=1e-8, iterations=100)
        self.assertEqual(plan.dtype, cost.dtype)
        torch.testing.assert_close(plan, torch.full((2, 2), 0.25))
        torch.testing.assert_close(plan.sum(), torch.tensor(1.0))

    def test_finite_float32_extreme_costs(self):
        marginal = torch.full((2,), 0.5)
        # The ratio cost/epsilon is finite in float32, but centering in that
        # dtype overflows.  Include both offset-only and nontrivial costs.
        for cost, expected in (
            ([[-3e38, 3e38], [-3e38, 3e38]], torch.full((2, 2), 0.25)),
            ([[-3e38, 3e38], [3e38, -3e38]], torch.eye(2) * 0.5),
        ):
            with self.subTest(cost=cost):
                cost = torch.tensor(cost, dtype=torch.float32)
                plan = log_sinkhorn(cost, marginal, marginal,
                                    epsilon=1.0, iterations=100)
                self.assertEqual(plan.dtype, cost.dtype)
                self.assertTrue(bool(torch.isfinite(plan).all()))
                torch.testing.assert_close(plan, expected)
                torch.testing.assert_close(plan.sum(0), marginal)
                torch.testing.assert_close(plan.sum(1), marginal)

    def test_cost_potentials_do_not_change_plan(self):
        cost = torch.tensor([[0.1, 0.4], [0.3, 0.2]], dtype=torch.float64)
        row = torch.tensor([0.4, 0.6], dtype=torch.float64)
        col = torch.tensor([0.7, 0.3], dtype=torch.float64)
        offsets = torch.tensor([[100.0], [-200.0]], dtype=torch.float64)
        offsets = offsets + torch.tensor([500.0, -300.0], dtype=torch.float64)
        expected = log_sinkhorn(cost, row, col, epsilon=0.3)
        actual = log_sinkhorn(cost + offsets, row, col, epsilon=0.3)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_rejects_unrepresentable_float64_arithmetic(self):
        marginal = torch.full((2,), 0.5, dtype=torch.float64)
        for cost, epsilon in (
            (torch.tensor([[-1.7e308, 1.7e308], [1.7e308, -1.7e308]],
                          dtype=torch.float64), 1.0),
            (torch.tensor([[0.0, 1e308], [1e308, 0.0]], dtype=torch.float64), 1e-10),
        ):
            with (self.subTest(epsilon=epsilon),
                  self.assertRaisesRegex(ValueError, "not representable")):
                log_sinkhorn(cost, marginal, marginal, epsilon=epsilon)

    def test_finite_nonconvergence_is_not_arithmetic_error(self):
        cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
        row = torch.tensor([0.9, 0.1], dtype=torch.float64)
        col = torch.tensor([0.1, 0.9], dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, "did not converge.*1 iterations"):
            log_sinkhorn(cost, row, col, epsilon=0.1, iterations=1)
        plan = log_sinkhorn(cost, row, col, epsilon=0.1, iterations=100)
        torch.testing.assert_close(plan.sum(1), row)
        torch.testing.assert_close(plan.sum(0), col)

    def test_rejects_nonfinite_cost(self):
        row, col = _marginal(2), _marginal(2)
        for bad in (torch.tensor([[float("nan"), 1.0], [0.5, 0.5]]),
                    torch.tensor([[float("inf"), 1.0], [0.5, 0.5]])):
            with self.assertRaises(ValueError):
                log_sinkhorn(bad, row, col)

    def test_rejects_bad_shapes(self):
        row, col = _marginal(2), _marginal(3)
        with self.assertRaises(ValueError):
            log_sinkhorn(torch.rand(2), row, col)  # 1-D cost
        with self.assertRaises(ValueError):
            log_sinkhorn(torch.rand(2, 3), _marginal(4), col)  # wrong row length
        with self.assertRaises(ValueError):
            log_sinkhorn(torch.rand(2, 3), row, _marginal(2))  # wrong col length
        with self.assertRaises(ValueError):
            log_sinkhorn(torch.rand(0, 3), _marginal(0), col)  # empty

    def test_rejects_non_probability_marginals(self):
        cost = torch.rand(3, 3)
        col = _marginal(3)
        with self.assertRaises(ValueError):  # not strictly positive
            log_sinkhorn(cost, torch.tensor([0.0, 0.5, 0.5]), col)
        with self.assertRaises(ValueError):  # negative entry
            log_sinkhorn(cost, torch.tensor([-0.1, 0.6, 0.5]), col)
        with self.assertRaises(ValueError):  # does not sum to 1
            log_sinkhorn(cost, torch.tensor([0.5, 0.2, 0.1]), col)
        with self.assertRaises(ValueError):  # non-finite entry
            log_sinkhorn(
                cost,
                torch.tensor([float("nan"), 0.5, 0.5]),
                col,
            )

    def test_rejects_bad_epsilon_and_iterations(self):
        cost, row, col = torch.rand(2, 2), _marginal(2), _marginal(2)
        for epsilon in (0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                log_sinkhorn(cost, row, col, epsilon=epsilon)
        for iterations in (0, -5):
            with self.assertRaises(ValueError):
                log_sinkhorn(cost, row, col, iterations=iterations)


class PCMTests(unittest.TestCase):
    def _module(self, channels=8, prototypes=6, heads=1, epsilon=0.1,
                sinkhorn_iterations=100):
        torch.manual_seed(SEED)
        return PrototypeCorrelationMatching(
            channels=channels,
            prototypes=prototypes,
            heads=heads,
            epsilon=epsilon,
            sinkhorn_iterations=sinkhorn_iterations,
        )

    def _forward(self, module=None, **episode_kwargs):
        support, query, masks = _episode(**episode_kwargs)
        module = module or self._module()
        return module, support, query, masks, module(support, query, masks)

    # ------------------------------------------------------------------ #
    # contract / loss semantics                                          #
    # ------------------------------------------------------------------ #

    def test_forward_contract(self):
        _, _, _, _, out = self._forward()
        self.assertEqual(set(out), {"loss_be", "matches"})
        self.assertEqual(out["loss_be"].dim(), 0)
        self.assertTrue(bool(torch.isfinite(out["loss_be"])))
        self.assertEqual(len(out["matches"]), 2)
        for match in out["matches"]:
            rank = match["rank"]
            self.assertGreaterEqual(rank, 1)
            self.assertLessEqual(rank, min(6, 25, 6, 8))
            self.assertEqual(match["transport"].shape, (rank, rank))
            self.assertEqual(match["Mb"].shape, (rank, rank))
            self.assertEqual(match["Wr"].shape, (rank, rank))
            self.assertEqual(match["cost"].shape, (rank, rank))
            self.assertEqual(match["W_star"].shape, (rank, rank))
            self.assertEqual(match["row_marginal"].shape, (rank,))
            self.assertEqual(match["col_marginal"].shape, (rank,))
            self.assertEqual(match["attention_support"].shape, (rank, 8))
            self.assertEqual(match["attention_query"].shape, (rank, 8))
            self.assertEqual(match["prototypes_support"].shape, (rank, 8))
            self.assertEqual(match["prototypes_query"].shape, (rank, 8))
            self.assertEqual(
                match["bases_query"].shape, (match["num_query_pixels"], rank)
            )
            self.assertEqual(
                match["bases_support"].shape, (rank, match["num_fg_pixels"])
            )

    def test_loss_is_exact_sum_of_pre_vs_post_squared_frobenius(self):
        _, _, _, _, out = self._forward()
        matches = out["matches"]
        self.assertGreater(len(matches), 1)
        squared_terms, unsquared_terms = [], []
        for match in matches:
            residual = match["W_star"] - match["Wr"]
            squared = (residual ** 2).sum()
            # W* is built as Mb (elementwise) T, per paper Eq. 8.
            torch.testing.assert_close(
                match["W_star"], match["Mb"] * match["transport"],
                rtol=1e-6, atol=1e-7,
            )
            torch.testing.assert_close(match["pair_loss"], squared, rtol=1e-6, atol=1e-7)
            squared_terms.append(squared)
            unsquared_terms.append(torch.linalg.norm(residual))
        expected_sum = torch.stack(squared_terms).sum()
        torch.testing.assert_close(
            out["loss_be"], expected_sum, rtol=1e-6, atol=1e-6
        )
        # Squared, not unsquared Frobenius.
        self.assertFalse(
            torch.allclose(out["loss_be"], torch.stack(unsquared_terms).sum())
        )
        # A sum over support pairs, not a mean.
        self.assertFalse(torch.allclose(out["loss_be"], expected_sum / len(matches)))

    def test_target_is_pre_attention_mb_is_post_attention(self):
        _, _, _, _, out = self._forward()
        for match in out["matches"]:
            pre_support = torch.nn.functional.normalize(
                match["prototypes_support"], dim=-1
            )
            pre_query = torch.nn.functional.normalize(match["prototypes_query"], dim=-1)
            expected_wr = pre_support @ pre_query.transpose(0, 1)
            torch.testing.assert_close(match["Wr"], expected_wr, rtol=1e-5, atol=1e-6)
            post_support = torch.nn.functional.normalize(
                match["refined_support"], dim=-1
            )
            post_query = torch.nn.functional.normalize(match["refined_query"], dim=-1)
            expected_mb = post_support @ post_query.transpose(0, 1)
            torch.testing.assert_close(match["Mb"], expected_mb, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(match["cost"], 1.0 - match["Mb"])
            # Pre-attention target differs from the post-attention similarity.
            self.assertFalse(torch.allclose(expected_wr, expected_mb))
            # Both are cosine matrices, hence bounded by 1 in magnitude.
            self.assertLessEqual(expected_wr.abs().max().item(), 1.0 + 1e-5)
            self.assertLessEqual(expected_mb.abs().max().item(), 1.0 + 1e-5)

    def test_marginals_strictly_positive_and_normalized(self):
        _, _, _, _, out = self._forward()
        for match in out["matches"]:
            for key in ("row_marginal", "col_marginal"):
                marginal = match[key]
                self.assertTrue(bool((marginal > 0).all()))
                self.assertAlmostEqual(marginal.sum().item(), 1.0, places=5)
            # Sinkhorn plan respects both marginals up to convergence error.
            plan = match["transport"]
            torch.testing.assert_close(
                plan.sum(dim=1), match["row_marginal"], rtol=1e-2, atol=1e-2
            )
            torch.testing.assert_close(
                plan.sum(dim=0), match["col_marginal"], rtol=1e-2, atol=1e-2
            )

    # ------------------------------------------------------------------ #
    # attention semantics                                                 #
    # ------------------------------------------------------------------ #

    def test_attention_is_sigmoid_not_softmax(self):
        module, support, query, masks, out = self._forward()
        match = out["matches"][0]
        channels = module.channels
        query_pixels = query[0].reshape(channels, -1).transpose(0, 1)
        foreground = masks[0].reshape(-1).to(torch.bool)
        support_pixels = support[0].reshape(channels, -1).transpose(0, 1)[foreground]

        expected_support, logits = _expected_attention(
            match["prototypes_support"], support_pixels,
            module.support_q, module.support_k, module.support_v,
            module.heads, module.head_dim,
        )
        torch.testing.assert_close(
            match["attention_support"], expected_support, rtol=1e-5, atol=1e-6
        )
        softmax_weights = torch.softmax(logits, dim=-1)  # logits: [1, r, n]
        value = module.support_v(support_pixels).unsqueeze(0)  # [1, n, C]
        # Apply the same exact-count context mean so the comparison isolates the
        # weight semantics: a hidden softmax would match here.
        softmax_variant = (
            (softmax_weights @ value).squeeze(0) / support_pixels.shape[0]
        )
        self.assertFalse(
            torch.allclose(match["attention_support"], softmax_variant, atol=1e-6)
        )

        expected_query, _ = _expected_attention(
            match["prototypes_query"], query_pixels,
            module.query_q, module.query_k, module.query_v,
            module.heads, module.head_dim,
        )
        torch.testing.assert_close(
            match["attention_query"], expected_query, rtol=1e-5, atol=1e-6
        )

    def test_joint_attention_uses_sigmoid_and_concat_order(self):
        module, _, _, _, out = self._forward()
        match = out["matches"][0]
        joint = torch.cat([match["attention_support"], match["attention_query"]], dim=0)
        expected, _ = _expected_attention(
            joint, joint, module.joint_q, module.joint_k, module.joint_v,
            module.heads, module.head_dim,
        )
        refined = torch.cat(
            [match["refined_support"], match["refined_query"]], dim=0
        )
        torch.testing.assert_close(refined, expected, rtol=1e-5, atol=1e-6)

        softmax_expected = _expected_attention(
            joint, joint, module.joint_q, module.joint_k, module.joint_v,
            module.heads, module.head_dim, activation="softmax",
        )[0]
        self.assertFalse(torch.allclose(refined, softmax_expected, atol=1e-6))

    def test_attention_mean_is_invariant_to_duplicated_context(self):
        # The attended output is the exact context mean in every stage, so
        # replicating context tokens (weights and values alike) reproduces the
        # same O(1) output instead of growing with the context size.
        module = self._module()
        torch.manual_seed(SEED)
        prototypes = torch.randn(5, module.channels)
        context = torch.randn(7, module.channels)
        once = module._sigmoid_attention(
            prototypes, context, module.support_q, module.support_k, module.support_v
        )
        tripled = module._sigmoid_attention(
            prototypes, context.repeat(3, 1),
            module.support_q, module.support_k, module.support_v,
        )
        torch.testing.assert_close(once, tripled, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            once.norm(), tripled.norm(), rtol=1e-5, atol=1e-6
        )
        self.assertEqual(once.shape, (5, module.channels))
        self.assertTrue(bool(torch.isfinite(once).all()))
        # Mean of sigmoid weights is <= 1, so the norm cannot exceed the largest
        # value vector: an explicit O(1) bound independent of the context size.
        value_norm = module.support_v(context).norm(dim=-1).max().item()
        self.assertLessEqual(
            once.norm().item(), math.sqrt(module.heads) * value_norm + 1e-6
        )

    # ------------------------------------------------------------------ #
    # SVD handling                                                        #
    # ------------------------------------------------------------------ #

    def test_bases_sign_canonicalized_and_affinity_reconstructed(self):
        _, support, query, masks, out = self._forward()
        channels = 8
        query_pixels = query[0].reshape(channels, -1).transpose(0, 1)
        query_norm = torch.nn.functional.normalize(query_pixels, dim=-1)
        for match in out["matches"]:
            # Each support pair has its own affinity (its own foreground).
            index = match["index"]
            support_pixels = support[index].reshape(channels, -1).transpose(0, 1)
            support_pixels = support_pixels[
                masks[index].reshape(-1).to(torch.bool)
            ]
            affinity = query_norm @ torch.nn.functional.normalize(
                support_pixels, dim=-1
            ).transpose(0, 1)
            self.assertFalse(match["degenerate_basis"])
            bases_query = match["bases_query"]
            # Pivot entry (largest magnitude) of every left basis vector is > 0.
            pivots = bases_query.abs().argmax(dim=0)
            signs = bases_query[pivots, torch.arange(bases_query.shape[1])]
            self.assertTrue(bool((signs > 0).all()))
            # Truncated SVD reconstructs the normalized-pixel affinity.
            rank = match["rank"]
            singular = match["singular_values"][:rank]
            recon = (
                bases_query * singular.unsqueeze(0)
            ) @ match["bases_support"]
            torch.testing.assert_close(recon, affinity, rtol=1e-4, atol=1e-4)

    def test_rank_is_capped_and_negligible_directions_dropped(self):
        # Random features: the cap min(prototypes, Nq, Nfg, C) is reached.
        _, _, _, _, out = self._forward()
        for match in out["matches"]:
            self.assertEqual(match["rank"], min(6, 25, 6, 8))
        # Features confined to a 2-D channel subspace -> affinity rank <= 2,
        # so the numerically negligible singular directions must be dropped.
        support, query, masks = _episode()
        support = support.clone()
        query = query.clone()
        support[:, 2:, :, :] = 0.0
        query[:, 2:, :, :] = 0.0
        module = self._module(prototypes=6)
        out = module(support, query, masks)
        for match in out["matches"]:
            self.assertEqual(match["rank"], 2)
        # prototypes below the numerical rank truncates further.
        module = self._module(prototypes=1)
        out = module(support, query, masks)
        for match in out["matches"]:
            self.assertEqual(match["rank"], 1)

    def test_tiny_mask_and_rank_deficient_features(self):
        # 3x3 features, a single foreground pixel, constant (rank-deficient)
        # encoder features: must run with rank 1 and backprop finitely.
        torch.manual_seed(SEED)
        support = torch.full((1, 8, 3, 3), 0.7)
        support[0, :, 0, 0] = torch.linspace(0.1, 1.5, 8)  # only fg pixel varies
        query = torch.full((1, 8, 3, 3), -0.4)
        masks = torch.zeros(1, 3, 3)
        masks[0, 0, 0] = 1.0
        module = self._module(prototypes=16)
        support.requires_grad_(True)
        query.requires_grad_(True)
        out = module(support, query, masks)
        match = out["matches"][0]
        self.assertEqual(match["num_fg_pixels"], 1)
        self.assertEqual(match["rank"], 1)
        self.assertEqual(match["transport"].shape, (1, 1))
        self.assertTrue(bool(torch.isfinite(out["loss_be"])))
        out["loss_be"].backward()
        support_grad, query_grad = support.grad, query.grad
        assert support_grad is not None
        assert query_grad is not None
        self.assertTrue(bool(torch.isfinite(support_grad).all()))
        self.assertTrue(bool(torch.isfinite(query_grad).all()))

    def test_all_zero_features_use_deterministic_rank1_fallback(self):
        torch.manual_seed(SEED)
        support = torch.zeros(1, 8, 4, 4)
        query = torch.zeros(1, 8, 4, 4)
        masks = torch.zeros(1, 4, 4)
        masks[0, :2, :2] = 1.0
        support.requires_grad_(True)
        query.requires_grad_(True)
        module = self._module()
        first = module(support, query, masks)
        second = module(support, query, masks)
        match = first["matches"][0]
        self.assertTrue(match["degenerate_basis"])
        self.assertEqual(match["rank"], 1)
        # Nq = 4*4 = 16 query pixels, Nfg = 2*2 = 4 foreground pixels.
        torch.testing.assert_close(match["bases_query"][:, 0], torch.eye(16)[:, 0])
        torch.testing.assert_close(match["bases_support"][0], torch.eye(4)[0])
        # Deterministic across repeated calls (no dropout / no SVD ambiguity).
        self.assertTrue(torch.equal(first["loss_be"], second["loss_be"]))
        self.assertTrue(
            torch.equal(first["matches"][0]["transport"],
                        second["matches"][0]["transport"])
        )
        self.assertTrue(bool(torch.isfinite(first["loss_be"])))
        first["loss_be"].backward()
        self.assertIsNotNone(support.grad)
        support_grad = support.grad
        assert support_grad is not None
        self.assertTrue(bool(torch.isfinite(support_grad).all()))

    # ------------------------------------------------------------------ #
    # gradients                                                           #
    # ------------------------------------------------------------------ #

    def test_backward_is_finite_for_encoder_and_attention(self):
        torch.manual_seed(SEED)
        support = torch.randn(2, 8, 5, 5, requires_grad=True)
        query = torch.randn(1, 8, 5, 5, requires_grad=True)
        masks = torch.zeros(2, 5, 5)
        masks[:, :2, :3] = 1.0
        module = self._module()
        out = module(support, query, masks)
        out["loss_be"].backward()
        for name, tensor in (("support", support.grad), ("query", query.grad)):
            self.assertIsNotNone(tensor, name)
            gradient = tensor
            assert gradient is not None, name
            self.assertTrue(bool(torch.isfinite(gradient).all()), name)
            self.assertGreater(gradient.abs().sum().item(), 0.0, name)
        for name, parameter in module.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            gradient = parameter.grad
            assert gradient is not None, name
            self.assertTrue(bool(torch.isfinite(gradient).all()), name)
            self.assertGreater(gradient.abs().sum().item(), 0.0, name)

    def test_multi_head_forward_and_backward(self):
        torch.manual_seed(SEED)
        support = torch.randn(2, 8, 5, 5, requires_grad=True)
        query = torch.randn(1, 8, 5, 5, requires_grad=True)
        masks = torch.zeros(2, 5, 5)
        masks[:, :2, :3] = 1.0
        module = self._module(heads=2)
        out = module(support, query, masks)
        for match in out["matches"]:
            self.assertEqual(
                match["attention_support"].shape, (match["rank"], 8)
            )
            self.assertEqual(match["refined_query"].shape, (match["rank"], 8))
        out["loss_be"].backward()
        support_grad, query_grad = support.grad, query.grad
        assert support_grad is not None
        assert query_grad is not None
        self.assertTrue(bool(torch.isfinite(support_grad).all()))
        self.assertTrue(bool(torch.isfinite(query_grad).all()))

    # ------------------------------------------------------------------ #
    # input validation                                                    #
    # ------------------------------------------------------------------ #

    def test_cosine_normalization_preserves_small_vector_behavior(self):
        for dtype in (torch.float32, torch.float64):
            vectors = torch.tensor(
                [[0.0, 0.0], [1e-30, -2e-30], [1e-13, -2e-13],
                 [1e-12, -2e-12], [3.0, 4.0]], dtype=dtype, requires_grad=True,
            )
            normalized = _normalize_cosine(vectors)
            expected = torch.nn.functional.normalize(vectors, dim=-1)
            torch.testing.assert_close(normalized, expected, rtol=1e-6, atol=0.0)
            weights = torch.tensor([0.3, -0.7], dtype=dtype)
            actual_grad = torch.autograd.grad((normalized * weights).sum(), vectors)[0]
            expected_grad = torch.autograd.grad((expected * weights).sum(), vectors)[0]
            self.assertTrue(bool(torch.isfinite(actual_grad).all()))
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)

    def test_large_identical_features_have_unit_cosines(self):
        module = self._module(channels=2)
        # Keep attention logits representable while raw/refined vector norms
        # overflow the old float32 normalization.  No semantic attention change.
        with torch.no_grad():
            for name, layer in module.named_children():
                assert isinstance(layer, torch.nn.Linear)
                scale = 1.0 if name.endswith("_v") else 0.01
                layer.weight.copy_(torch.eye(2) * scale)
        features = torch.full((1, 2, 1, 2), 1e19, requires_grad=True)
        result = module(features, features, torch.ones(1, 1, 2))
        match = result["matches"][0]
        self.assertEqual(match["rank"], 1)
        self.assertFalse(match["degenerate_basis"])
        torch.testing.assert_close(match["Wr"], torch.ones(1, 1))
        torch.testing.assert_close(match["Mb"], torch.ones(1, 1))
        torch.testing.assert_close(match["transport"], torch.ones(1, 1))
        torch.testing.assert_close(result["loss_be"], torch.tensor(0.0), atol=1e-12, rtol=0)
        result["loss_be"].backward()
        features_grad = features.grad
        assert features_grad is not None
        self.assertTrue(bool(torch.isfinite(features_grad).all()))

    def test_rejects_nonfinite_intermediates(self):
        module = self._module(channels=2)
        with torch.no_grad():
            for layer in module.children():
                assert isinstance(layer, torch.nn.Linear)
                layer.weight.copy_(torch.eye(2))
        features = torch.full((1, 2, 1, 2), 1e20)
        with self.assertRaisesRegex(ValueError, "non-finite logits"):
            module(features, features, torch.ones(1, 1, 2))
        # Finite float64 inputs can still overflow the raw SVD projection.
        module = module.double()
        features = torch.full((1, 2, 1, 2), torch.finfo(torch.float64).max,
                              dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "non-finite vectors"):
            module(features, features, torch.ones(1, 1, 2))

    def test_rejects_empty_query_spatial_dimensions(self):
        module = self._module(channels=2)
        support = torch.ones(1, 2, 1, 2)
        for shape in ((1, 2, 0, 2), (1, 2, 2, 0)):
            with (self.subTest(shape=shape),
                  self.assertRaisesRegex(ValueError, "query feature map must be non-empty")):
                module(support, torch.empty(shape), torch.ones(1, 1, 2))

    def test_rejects_empty_foreground(self):
        support, query, masks = _episode()
        masks[0] = 0.0
        module = self._module()
        with self.assertRaises(ValueError) as ctx:
            module(support, query, masks)
        self.assertIn("empty foreground", str(ctx.exception))

    def test_rejects_nonfinite_inputs(self):
        support, query, masks = _episode()
        module = self._module()
        bad_support = support.clone()
        bad_support[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            module(bad_support, query, masks)
        bad_query = query.clone()
        bad_query[0, 0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            module(support, bad_query, masks)

    def test_rejects_bad_masks_and_shapes(self):
        support, query, masks = _episode()
        module = self._module()
        with self.assertRaises(ValueError):  # mask shape mismatch
            module(support, query, masks[:, :4, :])
        soft = masks.clone()
        soft[0, 0, 0] = 0.5
        with self.assertRaises(ValueError):  # non-binary mask
            module(support, query, soft)
        with self.assertRaises(ValueError):  # 3-D features
            module(support[0], query, masks[0])
        with self.assertRaises(ValueError):  # batch != 1 for query
            module(support, query.repeat(2, 1, 1, 1), masks)
        with self.assertRaises(ValueError):  # channel mismatch
            module(support, torch.randn(1, 4, 5, 5), masks)
        with self.assertRaises(ValueError):  # no support samples
            module(support[:0], query, masks[:0])

    def test_rejects_bad_constructor_arguments(self):
        with self.assertRaises(ValueError):
            PrototypeCorrelationMatching(channels=0)
        with self.assertRaises(ValueError):
            PrototypeCorrelationMatching(channels=8, prototypes=0)
        with self.assertRaises(ValueError):
            PrototypeCorrelationMatching(channels=8, heads=3)  # 8 not divisible by 3
        with self.assertRaises(ValueError):
            PrototypeCorrelationMatching(channels=8, epsilon=0.0)
        with self.assertRaises(ValueError):
            PrototypeCorrelationMatching(channels=8, epsilon=-0.5)
        with self.assertRaises(ValueError):
            PrototypeCorrelationMatching(channels=8, sinkhorn_iterations=0)


if __name__ == "__main__":
    unittest.main()
