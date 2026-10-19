"""CPU regression tests for :mod:`pmcr.simple_repro`.

Everything runs on CPU with a tiny injected encoder; no accelerator availability is
queried (XPU/CUDA probes are patched to ``False``), no COCO weights and no real
CHAOS data are touched, and nothing is written to disk.  Run from the repository
root::

    .venv-xpu212/bin/python -m unittest tests.test_simple_repro -v
"""

import ast
import copy
import hashlib
import inspect
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.execution import COMPOSITE_CE
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.pcm import RealPCM
from pmcr.reproduction.protocol import patient_split
from pmcr.reproduction.train import CHECKPOINT_FORMAT as SSL_CHECKPOINT_FORMAT
from pmcr.simple_repro import (
    ARMS,
    CRR,
    DEFAULT_PCM,
    PCM,
    PCM_MODES,
    SimplePMCR,
    SSLContext,
    alignment_loss,
    build_model,
    build_parser,
    candidate_pool,
    episode_stream,
    evaluate,
    global_soft_dice,
    ground_truth_stream,
    loss_shares,
    main,
    resolve_device,
    seed_all,
    supervised_loss,
    support_slices,
    train_gt,
    train_ssl,
)

SOURCE = Path(__file__).resolve().parents[1] / "pmcr" / "simple_repro.py"
CHANNELS = 16
FEATURE = 8


class TinyEncoder(torch.nn.Module):
    """Deterministic convolutional stand-in for ``COCOResNet101Encoder``."""

    def __init__(self, channels=CHANNELS):
        super().__init__()
        self.channels = channels
        self.stem = torch.nn.Conv2d(3, channels, 3, padding=1)
        self.act = torch.nn.ReLU()

    def forward(self, images):
        return self.act(self.stem(images))


class TinyFullEncoder(torch.nn.Module):
    """Small full-model encoder returning 4x4 latent maps for CRR/PCM parity."""

    def __init__(self, channels=8):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, channels, 3, padding=1)
        self.act = torch.nn.ReLU()

    def forward(self, images):
        return F.adaptive_avg_pool2d(self.act(self.conv(images)), (4, 4))


def no_accelerator(test):
    """Decorator: pretend no XPU/CUDA exists for the duration of ``test``."""

    def wrapper(self):
        with mock.patch.object(torch.xpu, "is_available", return_value=False), \
                mock.patch.object(torch.cuda, "is_available", return_value=False):
            return test(self)

    return wrapper


def feature_pair(seed=0, constant=False):
    generator = torch.Generator().manual_seed(seed)
    if constant:
        support = torch.ones(CHANNELS, FEATURE, FEATURE)
        query = torch.ones(CHANNELS, FEATURE, FEATURE)
    else:
        support = torch.randn(CHANNELS, FEATURE, FEATURE, generator=generator)
        query = torch.randn(CHANNELS, FEATURE, FEATURE, generator=generator)
    mask = torch.zeros(FEATURE, FEATURE)
    mask[2:6, 2:6] = 1.0
    return support, query, mask


class PCMSimilarityTest(unittest.TestCase):
    """a) ``Mb``/``Ref`` are cosine-bounded, so their entries lie in [-1, 1]."""

    def test_a_similarities_are_bounded(self):
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair()
        _, diagnostics = pcm.forward_shot(support, query, mask, "matched")
        self.assertGreaterEqual(diagnostics["mb_min"], -1.0 - 1e-5)
        self.assertLessEqual(diagnostics["mb_max"], 1.0 + 1e-5)
        # Ref is bounded too, which is what caps the residual at 4.
        self.assertLessEqual(diagnostics["reference_l1"], 36 + 1e-4)
        self.assertLessEqual(diagnostics["weighted_l1"], 1.0 + 1e-5)

    def test_a_raw_dot_products_are_never_formed(self):
        """Scaling every feature must not change any reported similarity."""
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair()
        _, base = pcm.forward_shot(support, query, mask, "matched")
        _, scaled = pcm.forward_shot(support * 100.0, query * 100.0, mask, "matched")
        self.assertAlmostEqual(base["mb_max"], scaled["mb_max"], places=5)
        self.assertAlmostEqual(base["reference_l1"], scaled["reference_l1"], places=5)


class PCMLossTest(unittest.TestCase):
    """b) ``matched`` is a squared residual of two unit matrices, hence in [0, 4]."""

    def test_b_matched_loss_within_bounds(self):
        pcm = PCM(CHANNELS, prototypes=6)
        for seed in range(5):
            support, query, mask = feature_pair(seed)
            loss, diagnostics = pcm.forward_shot(support, query, mask, "matched")
            self.assertGreaterEqual(float(loss.detach()), 0.0)
            self.assertLessEqual(float(loss.detach()), 4.0 + 1e-5)
            self.assertAlmostEqual(float(loss.detach()),
                                   diagnostics["loss_be_matched"], places=5)

    def test_b_matched_is_scale_invariant(self):
        """Dividing features by 10 leaves ``matched`` unchanged; it is a cosine loss."""
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair(3)
        full, _ = pcm.forward_shot(support, query, mask, "matched")
        small, _ = pcm.forward_shot(support * 0.1, query * 0.1, mask, "matched")
        self.assertLess(abs(float(full.detach()) - float(small.detach())), 1e-5)

    def test_b_literal_is_scale_invariant_in_this_cosine_pcm(self):
        """The full cosine PCM makes even the literal residual scale invariant."""
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair(4)
        full, _ = pcm.forward_shot(support, query, mask, "literal")
        scaled, _ = pcm.forward_shot(support * 100.0, query * 100.0, mask, "literal")
        self.assertLess(abs(float(full.detach()) - float(scaled.detach())), 1e-4)

    def test_b_literal_variant_is_logged(self):
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair(3)
        literal, diagnostics = pcm.forward_shot(support, query, mask, "literal")
        self.assertAlmostEqual(float(literal.detach()), diagnostics["loss_be_literal"],
                               places=5)
        self.assertNotAlmostEqual(float(literal.detach()),
                                  diagnostics["loss_be_matched"], places=3)

    def test_b_variant_is_validated(self):
        with self.assertRaises(ValueError):
            PCM(CHANNELS, variant="unsupported")


class PCMDegeneracyTest(unittest.TestCase):
    """c) The identical-constant probe is a limited historical example."""

    def test_c_constant_features_give_near_zero_loss(self):
        """This one identical-map probe is not a claim about every constant map."""
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair(constant=True)
        for variant in ("matched", "literal"):
            loss, diagnostics = pcm.forward_shot(support, query, mask, variant)
            self.assertLess(float(loss.detach()), 1e-3, variant)
            self.assertEqual(diagnostics["rank"], 1)

    def test_c_constant_features_have_no_gradient(self):
        """In this identical-constant probe the map is stationary; not a global claim."""
        pcm = PCM(CHANNELS, prototypes=6)
        support = torch.ones(CHANNELS, FEATURE, FEATURE, requires_grad=True)
        query = torch.ones(CHANNELS, FEATURE, FEATURE, requires_grad=True)
        mask = torch.zeros(FEATURE, FEATURE)
        mask[2:6, 2:6] = 1.0
        loss, _ = pcm.forward_shot(support, query, mask, "matched")
        loss.backward()
        self.assertIsNotNone(support.grad)
        self.assertIsNotNone(query.grad)
        assert support.grad is not None and query.grad is not None
        self.assertEqual(float(support.grad.norm()), 0.0)
        self.assertEqual(float(query.grad.norm()), 0.0)

    def test_c_independent_constant_vectors_are_not_assumed_zero(self):
        """Different constant vectors are still rank one, but not the zero probe."""
        pcm = PCM(CHANNELS, prototypes=6)
        generator = torch.Generator().manual_seed(5)
        support = torch.randn(CHANNELS, 1, 1, generator=generator).expand(
            CHANNELS, FEATURE, FEATURE).clone()
        query = torch.randn(CHANNELS, 1, 1, generator=generator).expand(
            CHANNELS, FEATURE, FEATURE).clone()
        mask = torch.zeros(FEATURE, FEATURE)
        mask[2:6, 2:6] = 1.0
        loss, diagnostics = pcm.forward_shot(support, query, mask, "literal")
        self.assertEqual(diagnostics["rank"], 1)
        self.assertGreater(float(loss.detach()), 0.0)

    def test_c_random_features_are_not_degenerate(self):
        pcm = PCM(CHANNELS, prototypes=6)
        support, query, mask = feature_pair(1)
        loss, diagnostics = pcm.forward_shot(support, query, mask, "matched")
        self.assertGreater(float(loss.detach()), 1e-3)
        self.assertGreater(diagnostics["rank"], 1)


class SinkhornTest(unittest.TestCase):
    """g) The transport plan has the requested row and column marginals."""

    def test_g_marginals_are_met(self):
        pcm = PCM(CHANNELS, prototypes=6)
        generator = torch.Generator().manual_seed(0)
        cost = torch.rand(6, 6, generator=generator)
        row = torch.softmax(torch.rand(6, generator=generator), dim=0)
        col = torch.softmax(torch.rand(6, generator=generator), dim=0)
        transport = pcm.sinkhorn(cost, row, col)
        self.assertLess(float((transport.sum(dim=1) - row).abs().max()), 1e-4)
        self.assertLess(float((transport.sum(dim=0) - col).abs().max()), 1e-4)

    def test_g_plan_is_non_negative_and_mass_preserving(self):
        pcm = PCM(CHANNELS, prototypes=6)
        generator = torch.Generator().manual_seed(1)
        transport = pcm.sinkhorn(torch.rand(5, 5, generator=generator),
                                 torch.full((5,), 0.2), torch.full((5,), 0.2))
        self.assertGreaterEqual(float(transport.min()), 0.0)
        self.assertAlmostEqual(float(transport.sum()), 1.0, places=4)


class SupervisedLossTest(unittest.TestCase):
    """d/e) Eq. 17 wiring: CE is divided once, lambda gates the prototype term."""

    def _outputs(self, seed=0):
        generator = torch.Generator().manual_seed(seed)
        logits = torch.randn(2, 2, FEATURE, FEATURE, generator=generator,
                             requires_grad=True)
        target = (torch.rand(2, FEATURE, FEATURE, generator=generator) > 0.5).long()
        prototype = torch.rand((), generator=generator) + 0.5
        return {"logits": logits, "loss_be": prototype}, target

    def test_d_ce_is_divided_by_the_class_count_exactly_once(self):
        outputs, target = self._outputs()
        terms = supervised_loss(outputs, target, "full", lambda_be=0.0)
        expected = F.cross_entropy(outputs["logits"], target).detach() / 2
        self.assertAlmostEqual(float(terms["segmentation"].detach()), float(expected),
                               places=6)
        self.assertAlmostEqual(float(terms["total"].detach()),
                               float(expected + terms["dice"].detach()), places=6)

    def test_e_lambda_zero_removes_the_prototype_gradient(self):
        outputs, target = self._outputs()
        total = supervised_loss(outputs, target, "full", lambda_be=0.0)["total"]
        total.backward()
        self.assertIsNotNone(outputs["logits"].grad)
        assert outputs["logits"].grad is not None
        with_lambda_zero = outputs["logits"].grad.clone()

        outputs2, target2 = self._outputs()
        terms2 = supervised_loss(outputs2, target2, "full", lambda_be=0.5)
        self.assertGreater(float(terms2["prototype"].detach()), 0.0)
        self.assertAlmostEqual(
            float(terms2["total"].detach() - terms2["segmentation"].detach()
                  - terms2["dice"].detach()),
            0.5 * float(terms2["prototype"].detach()), places=6)
        terms2["total"].backward()
        self.assertIsNotNone(outputs2["logits"].grad)
        assert outputs2["logits"].grad is not None
        self.assertGreater(float(outputs2["logits"].grad.norm()), 0.0)
        # The zero-lambda run still trains: CE and Dice gradients are untouched.
        self.assertGreater(float(with_lambda_zero.norm()), 0.0)

    def test_e_prototype_term_follows_the_arm(self):
        outputs, target = self._outputs()
        for arm in ARMS:
            terms = supervised_loss(outputs, target, arm, lambda_be=0.5)
            active = arm in ("pcm", "full")
            self.assertEqual(float(terms["prototype"].detach()) > 0.0, active, arm)

    def test_e_baseline_has_no_prototype_contribution(self):
        outputs, target = self._outputs()
        terms = supervised_loss(outputs, target, "baseline", lambda_be=0.5)
        self.assertEqual(float(terms["prototype"].detach()), 0.0)
        self.assertAlmostEqual(float(terms["total"].detach()),
                               float(terms["segmentation"].detach()
                                     + terms["dice"].detach()), places=6)


class DiceAndShareTest(unittest.TestCase):
    """f/i) Dice stays in [0, 1] and the reported shares reconstruct the total."""

    def test_i_dice_is_bounded(self):
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(2, 2, FEATURE, FEATURE, generator=generator)
        target = (torch.rand(2, FEATURE, FEATURE, generator=generator) > 0.5).long()
        value = global_soft_dice(logits, target)
        self.assertGreaterEqual(float(value.detach()), 0.0)
        self.assertLessEqual(float(value.detach()), 1.0)

    def test_i_perfect_prediction_gives_near_zero_dice_loss(self):
        target = torch.zeros(1, FEATURE, FEATURE, dtype=torch.long)
        target[:, 2:6, 2:6] = 1
        logits = F.one_hot(target, 2).permute(0, 3, 1, 2).float() * 50.0
        self.assertLess(float(global_soft_dice(logits, target).detach()), 1e-3)

    def test_f_shares_sum_to_one(self):
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(2, 2, FEATURE, FEATURE, generator=generator)
        target = (torch.rand(2, FEATURE, FEATURE, generator=generator) > 0.5).long()
        outputs = {"logits": logits, "loss_be": torch.tensor(0.7)}
        shares = loss_shares(supervised_loss(outputs, target, "full", 0.5))
        values = [value for value in shares.values() if value is not None]
        self.assertEqual(len(values), 3)
        self.assertAlmostEqual(abs(sum(values)), 1.0, places=6)

    def test_f_zero_total_has_no_shares(self):
        terms = {"total": torch.tensor(0.0), "segmentation": torch.tensor(0.0),
                 "prototype": torch.tensor(0.0), "dice": torch.tensor(0.0)}
        self.assertTrue(all(value is None for value in loss_shares(terms).values()))


class ModelWiringTest(unittest.TestCase):
    """h/j) Arms, CRR bank behaviour and the no-query-mask contract."""

    def _model(self, arm):
        model = SimplePMCR(TinyEncoder(), arm=arm, channels=CHANNELS,
                           feature_size=(16, 16))
        return model.to("cpu")

    def _inputs(self, seed=0):
        generator = torch.Generator().manual_seed(seed)
        support = torch.randn(1, 3, 16, 16, generator=generator)
        masks = (torch.rand(1, 16, 16, generator=generator) > 0.4).float()
        query = torch.randn(1, 3, 16, 16, generator=generator)
        return support, masks, query

    @no_accelerator
    def test_h_arms_produce_finite_logits(self):
        for arm in ARMS:
            model = self._model(arm).train()
            support, masks, query = self._inputs()
            bank = 0 if arm in ("crr", "full") else None
            outputs = model(support, masks, query, bank)
            self.assertEqual(tuple(outputs["logits"].shape), (1, 2, 16, 16), arm)
            self.assertTrue(bool(torch.isfinite(outputs["logits"]).all()), arm)
            self.assertEqual(tuple(outputs["support_features"].shape),
                             (1, CHANNELS, 16, 16), arm)
            self.assertEqual(tuple(outputs["query_features"].shape),
                             (1, CHANNELS, 16, 16), arm)
            self.assertEqual(tuple(outputs["feature_logits"].shape), (1, 2, 16, 16), arm)

    @no_accelerator
    def test_h_pcm_term_only_exists_for_pcm_arms(self):
        for arm in ARMS:
            model = self._model(arm).train()
            support, masks, query = self._inputs()
            bank = 0 if arm in ("crr", "full") else None
            outputs = model(support, masks, query, bank)
            if arm in ("pcm", "full"):
                self.assertGreater(float(outputs["loss_be"].detach()), 0.0, arm)
            else:
                self.assertEqual(float(outputs["loss_be"].detach()), 0.0, arm)

    @no_accelerator
    def test_h_crr_requires_an_explicit_bank_class(self):
        model = self._model("crr").train()
        support, masks, query = self._inputs()
        with self.assertRaises(ValueError):
            model(support, masks, query)

    @no_accelerator
    def test_h_crr_is_the_full_five_slot_module(self):
        model = self._model("crr")
        crr = model.crr
        self.assertEqual(tuple(crr.memory.shape), (4, 5, CHANNELS))
        self.assertEqual(tuple(crr.valid.shape), (4, 5))
        self.assertEqual(crr.memory_per_class, 5)
        self.assertEqual(crr.max_centroids, 10)
        self.assertEqual(crr.pixels_per_centroid, 80)
        self.assertEqual(crr.clustering_iterations, 5)
        self.assertEqual(crr.query_nodes, 16)
        self.assertEqual(crr.kernel_size, 3)
        self.assertEqual(crr.max_shots, 1)
        self.assertEqual(len(list(model.classifier.parameters())), 0)

    @no_accelerator
    def test_h_crr_bank_updates_only_the_addressed_class_slots(self):
        model = self._model("crr")
        model.train()
        before = model.crr.memory.clone()
        centroids = torch.randn(12, CHANNELS)
        model.crr.update_memory(2, centroids)
        self.assertFalse(torch.equal(before[2], model.crr.memory[2]))
        self.assertTrue(bool(model.crr.valid[2].all()))
        for slot in (0, 1, 3):
            self.assertTrue(torch.equal(before[slot], model.crr.memory[slot]))
            self.assertFalse(bool(model.crr.valid[slot].any()))

    @no_accelerator
    def test_h_unseen_bank_class_degrades_to_support_only(self):
        model = self._model("crr").train()
        support, masks, query = self._inputs()
        outputs = model(support, masks, query, 1)
        diagnostics = outputs["diagnostics"]["crr"]
        self.assertEqual(diagnostics["num_valid_memory"], 0)
        self.assertGreater(diagnostics["num_support_centroids"], 0)

    @no_accelerator
    def test_h_classifier_changes_when_the_support_mask_changes(self):
        model = self._model("baseline").eval()
        support, masks, query = self._inputs()
        other = (1.0 - masks).clamp(0.0, 1.0)
        with torch.no_grad():
            first = model(support, masks, query)["logits"]
            second = model(support, other, query)["logits"]
        self.assertFalse(torch.allclose(first, second))

    @no_accelerator
    def test_h_classifier_is_support_conditioned_and_scale_invariant(self):
        model = self._model("baseline").eval()
        generator = torch.Generator().manual_seed(9)
        support = torch.randn(1, CHANNELS, 16, 16, generator=generator)
        query = torch.randn(1, CHANNELS, 16, 16, generator=generator)
        foreground = torch.zeros(1, 16, 16)
        foreground[:, 2:10, 3:11] = 1.0
        with torch.no_grad():
            base = model.classify(support, query, foreground)
            scaled = model.classify(support * 100.0, query * 100.0, foreground)
        self.assertEqual(tuple(base.shape), (1, 2, 16, 16))
        self.assertTrue(torch.allclose(base, scaled, atol=1e-5))

    @no_accelerator
    def test_j_the_model_never_receives_a_query_mask(self):
        """The query ground truth must not be an input to any forward pass."""
        for owner in (SimplePMCR, PCM, CRR):
            for name, member in inspect.getmembers(owner, inspect.isfunction):
                parameters = inspect.signature(member).parameters
                for parameter in parameters:
                    self.assertNotIn("query_mask", parameter,
                                     f"{owner.__name__}.{name} takes a query mask")

    def test_j_source_has_no_query_mask_forward_argument(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name not in ("forward", "forward_shot", "encode", "classify"):
                continue
            arguments = [arg.arg for arg in node.args.args]
            arguments += [arg.arg for arg in node.args.kwonlyargs]
            offenders.extend(name for name in arguments if "query" in name and "mask" in name)
        self.assertEqual(offenders, [])

    @no_accelerator
    def test_j_unknown_arm_is_rejected(self):
        with self.assertRaises(ValueError):
            SimplePMCR(TinyEncoder(), arm="nope", channels=CHANNELS)


class HistoricalEquivalenceTest(unittest.TestCase):
    """The default historical path is the audited full PMCR path, not the local PCM."""

    CHANNELS = 8

    def _pair(self):
        torch.manual_seed(31)
        reference = PMCRALPNet(TinyFullEncoder(self.CHANNELS), arm="both",
                               channels=self.CHANNELS, feature_size=(4, 4),
                               pcm_numerics="rms_cosine", seed=7).train()
        candidate = SimplePMCR(TinyFullEncoder(self.CHANNELS), arm="full",
                               channels=self.CHANNELS, feature_size=(4, 4),
                               pcm_loss=DEFAULT_PCM, seed=7).train()
        # "Cloned" means identical parameters, buffers and the private CRR
        # generator state.  The state keys coincide by construction.
        self.assertEqual(set(reference.state_dict()), set(candidate.state_dict()))
        candidate.load_state_dict(copy.deepcopy(reference.state_dict()))
        support = torch.randn(1, 3, 32, 32)
        query = torch.randn(1, 3, 32, 32)
        mask = torch.zeros(1, 32, 32)
        mask[:, 8:24, 8:24] = 1
        target = torch.zeros(1, 32, 32, dtype=torch.long)
        target[:, 10:26, 6:22] = 1
        return reference, candidate, support, mask, query, target

    def _assert_close(self, left, right, message):
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-8, msg=message)

    def test_historical_default_builds_the_audited_real_pcm(self):
        model = SimplePMCR(TinyEncoder(), channels=CHANNELS)
        self.assertEqual(model.pcm_loss, "historical")
        self.assertIsInstance(model.pcm, RealPCM)
        self.assertEqual(model.pcm.numerics, "rms_cosine")
        self.assertEqual(model.pcm_numerics, "rms_cosine")
        projections = (model.pcm.q_support, model.pcm.k_support, model.pcm.v_support,
                       model.pcm.q_query, model.pcm.k_query, model.pcm.v_query,
                       model.pcm.q_joint, model.pcm.k_joint, model.pcm.v_joint)
        self.assertEqual(len(projections), 9)
        for projection in projections:
            self.assertEqual(tuple(projection.weight.shape), (CHANNELS, CHANNELS))
            self.assertIsNone(projection.bias)
        for mode in ("matched", "literal"):
            experimental = SimplePMCR(TinyEncoder(), channels=CHANNELS, pcm_loss=mode)
            self.assertIsInstance(experimental.pcm, PCM)
            self.assertEqual(experimental.pcm_loss, mode)
            self.assertIsNone(experimental.pcm_numerics)

    @no_accelerator
    def test_historical_train_forward_matches_full_pmcr(self):
        reference, candidate, support, mask, query, _ = self._pair()
        expected = reference(support, mask, query, bank_class_id=0)
        actual = candidate(support, mask, query, 0)
        for key in ("logits", "support_features", "query_features",
                    "refined_query_features", "loss_be"):
            self._assert_close(actual[key], expected[key], key)
        self._assert_close(actual["loss_be"], expected["loss_be"], "raw BE")
        self._assert_close(actual["centroids"], expected["centroids"], "centroids")
        self._assert_close(
            torch.tensor(actual["pcm_diagnostics"]["loss_be"]),
            torch.tensor(expected["pcm_diagnostics"]["loss_be"]), "PCM diagnostics BE")

    @no_accelerator
    def test_historical_loss_and_per_parameter_gradients_match_full_pmcr(self):
        reference, candidate, support, mask, query, target = self._pair()
        expected = reference(support, mask, query, bank_class_id=0)
        actual = candidate(support, mask, query, 0)
        expected_loss = ablation_loss(
            expected, target, pcm_enabled=True, dice_enabled=True,
            pcm_weight=0.5, dice_weight=1.0, ce_implementation=COMPOSITE_CE)
        actual_loss = supervised_loss(actual, target, "full", lambda_be=0.5,
                                      ce_implementation=COMPOSITE_CE)
        for key in ("total", "segmentation", "dice"):
            self._assert_close(actual_loss[key], expected_loss[key], f"loss {key}")
        self._assert_close(actual_loss["prototype"], expected_loss["pcm"], "pcm term")
        reference.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)
        expected_loss["total"].backward()
        actual_loss["total"].backward()
        reference_grads = dict(reference.named_parameters())
        candidate_grads = dict(candidate.named_parameters())
        self.assertEqual(set(reference_grads), set(candidate_grads))
        for name, parameter in reference_grads.items():
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(candidate_grads[name].grad, name)
            self._assert_close(candidate_grads[name].grad, parameter.grad, name)

    @no_accelerator
    def test_historical_crr_bank_and_eval_forward_match_full_pmcr(self):
        reference, candidate, support, mask, query, _ = self._pair()
        expected = reference(support, mask, query, bank_class_id=0)
        actual = candidate(support, mask, query, 0)
        reference.update_memory(0, expected)
        candidate.crr.update_memory(0, actual["centroids"])
        self._assert_close(candidate.crr.memory, reference.crr.memory, "CRR bank")
        self.assertTrue(torch.equal(candidate.crr.valid, reference.crr.valid))
        reference.eval()
        candidate.eval()
        with torch.no_grad():
            expected_eval = reference(support, mask, query, bank_class_id=0)
            actual_eval = candidate(support, mask, query, 0)
        for key in ("logits", "support_features", "query_features",
                    "refined_query_features"):
            self._assert_close(actual_eval[key], expected_eval[key], key)
        self._assert_close(actual_eval["centroids"], expected_eval["centroids"],
                           "eval centroids")

    def test_historical_entrypoint_marks_experimental_modes(self):
        parser = build_parser()
        args = parser.parse_args(["--out", "unused.json"])
        self.assertEqual(args.pcm_loss, DEFAULT_PCM)
        self.assertEqual(args.ce_implementation, COMPOSITE_CE)
        self.assertIsNone(args.ssl_init)
        self.assertIn("matched", PCM_MODES)
        self.assertIn("literal", PCM_MODES)


class ProtocolTest(unittest.TestCase):
    """j) Setting 2 must drop training slices whose truth contains the novel class."""

    def _volumes(self):
        slices, height, width = 6, 8, 8
        label = np.zeros((slices, height, width), dtype=np.uint8)
        pseudo = np.zeros((slices, height, width), dtype=np.int32)
        image = np.random.default_rng(0).random((slices, height, width)).astype(np.float32)
        for index in range(slices):
            pseudo[index, 1:4, 1:4] = 1
        label[4, 1:4, 1:4] = 2   # the novel class appears only on slice 4
        label[0, 5:7, 5:7] = 1

        class FakeVolumes:
            patient_ids = ("1",)

            def get(self, patient_id):
                return {"image": image, "label": label, "pseudo": pseudo}

        return FakeVolumes()

    def test_j_setting_one_keeps_every_pseudo_slice(self):
        pool = candidate_pool(self._volumes(), {"train_ids": ("1",)}, (1, 3, 4), (2,), 1)
        self.assertEqual([index for _, index in pool], list(range(6)))

    def test_j_setting_two_drops_novel_class_slices(self):
        pool = candidate_pool(self._volumes(), {"train_ids": ("1",)}, (1, 3, 4), (2,), 2)
        indices = [index for _, index in pool]
        self.assertNotIn(4, indices)
        self.assertEqual(indices, [0, 1, 2, 3, 5])

    def test_j_support_slices_returns_one_middle_slice_per_part(self):
        label = np.zeros((9, 4, 4), dtype=np.uint8)
        label[1:8, 1:2, 1:2] = 3
        indices = support_slices(label, 3, parts=3)
        self.assertEqual(len(indices), 3)
        self.assertEqual(len(set(indices)), 3)
        self.assertTrue(all(1 <= index <= 7 for index in indices))


class EpisodeAndStageTest(unittest.TestCase):
    """d) Determinism of the episode stream and of the supervised stage."""

    def _volumes(self):
        rng = np.random.default_rng(7)
        label = np.zeros((20, 6, 8, 8), dtype=np.uint8)
        pseudo = np.zeros((20, 6, 8, 8), dtype=np.int32)
        image = rng.random((20, 6, 8, 8)).astype(np.float32)
        for patient in range(20):
            for index in range(6):
                pseudo[patient, index, 1:4, 1:4] = 1
            label[patient, 2:5, 1:4, 1:4] = 1 + patient % 4

        class FakeVolumes:
            patient_ids = tuple(str(index) for index in range(1, 21))

            def get(self, patient_id):
                index = int(patient_id) - 1
                return {"image": image[index], "label": label[index],
                        "pseudo": pseudo[index]}

        return FakeVolumes()

    def test_d_episode_stream_is_seed_reproducible(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 21))}
        first = episode_stream(volumes, split, (1, 2, 3, 4), (2,), 1, seed=5, count=4)
        second = episode_stream(volumes, split, (1, 2, 3, 4), (2,), 1, seed=5, count=4)
        for left, right in zip(first, second, strict=False):
            self.assertEqual(left["support_patient"], right["support_patient"])
            np.testing.assert_array_equal(left["support_mask"], right["support_mask"])
            np.testing.assert_array_equal(left["query_image"], right["query_image"])

    def test_d_episode_stream_uses_one_source_for_two_views(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 21))}
        stream = episode_stream(volumes, split, (1, 2, 3, 4), (2,), 1, seed=2, count=20)
        for episode in stream:
            self.assertEqual(episode["support_patient"], episode["query_patient"])
            self.assertEqual(episode["support_slice"], episode["query_slice"])
            self.assertEqual(episode["support_image"].shape, episode["query_image"].shape)
            self.assertEqual(episode["support_mask"].shape, episode["query_mask"].shape)

    @no_accelerator
    def test_d_train_ssl_restores_the_arm_and_never_uses_semantic_branches(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 21))}
        seed_all(13)
        model = SimplePMCR(TinyEncoder(), arm="full", channels=CHANNELS,
                           feature_size=(FEATURE, FEATURE))
        episodes = episode_stream(volumes, split, (1, 2, 3, 4), (2,), 1, seed=13)
        with mock.patch.object(model.pcm, "forward",
                               side_effect=AssertionError("PCM used during SSL")), \
                mock.patch.object(model.crr, "forward",
                                  side_effect=AssertionError("CRR used during SSL")):
            history = train_ssl(model, episodes, steps=1, device="cpu",
                                log=lambda *_: None)
        self.assertEqual(model.arm, "full")
        self.assertFalse(bool(model.crr.valid.any()))
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]["total"]))
        self.assertEqual(len(history[0]["episode"]["fingerprint"]), 64)

    @no_accelerator
    def test_d_supervised_stage_repeats_exactly(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 21)),
                 "query_ids": (), "support_id": "1"}
        runs = []
        history = []
        for _ in range(2):
            seed_all(11)
            model = SimplePMCR(TinyEncoder(), arm="full", channels=CHANNELS,
                               feature_size=(FEATURE, FEATURE))
            history = train_gt(model, volumes, split, (1, 2, 3), seed=11, steps=2,
                               device="cpu", lambda_be=0.5, log=lambda *_: None)
            runs.append([entry["total"] for entry in history])
        self.assertEqual(runs[0], runs[1])
        self.assertTrue(all(np.isfinite(value) for value in runs[0]))
        for entry in history:
            self.assertEqual(entry["step_index"], entry["step"] - 1)
            self.assertEqual(entry["pcm_numerics"], "rms_cosine")
            self.assertIn("pcm_loss_be", entry)
            self.assertNotIn("pcm_loss_be_matched", entry)
            self.assertEqual(len(entry["episode"]["fingerprint"]), 64)
            self.assertAlmostEqual(entry["lr"], 1e-3)

    @no_accelerator
    def test_d_train_gt_updates_crr_with_c8_feature_centroids(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 21)),
                 "query_ids": (), "support_id": "1"}
        seed_all(17)
        model = SimplePMCR(TinyEncoder(channels=8), arm="crr", channels=8,
                           feature_size=(FEATURE, FEATURE))
        history = train_gt(model, volumes, split, (1, 2, 3), seed=17, steps=1,
                           device="cpu", log=lambda *_: None)
        self.assertEqual(len(history), 1)
        self.assertEqual(tuple(model.crr.memory.shape), (4, 5, 8))
        self.assertTrue(bool(model.crr.valid.any()))
        self.assertTrue(bool(torch.isfinite(model.crr.memory).all()))
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))


class GroundTruthStreamTest(unittest.TestCase):
    """Class-balanced one-shot ground-truth episodes with Setting 2 filtering."""

    def _volumes(self, single_patient_class=None):
        rng = np.random.default_rng(21)
        count, slices, height, width = 6, 6, 8, 8
        label = np.zeros((count, slices, height, width), dtype=np.uint8)
        pseudo = np.zeros((count, slices, height, width), dtype=np.int32)
        image = rng.random((count, slices, height, width)).astype(np.float32)
        for patient in range(count):
            label[patient, 1:5, 1:3, 1:3] = 1
            label[patient, 3:5, 4:6, 4:6] = 3
            label[patient, 2, 6:8, 6:8] = 2
            pseudo[patient, 1:5, 1:3, 1:3] = 1
        if single_patient_class is not None:
            label[1:, 1:5, 1:3, 1:3][label[1:, 1:5, 1:3, 1:3] == single_patient_class] = 0

        class FakeVolumes:
            patient_ids = tuple(str(index) for index in range(1, count + 1))

            def get(self, patient_id):
                index = int(patient_id) - 1
                return {"image": image[index], "label": label[index],
                        "pseudo": pseudo[index]}

        return FakeVolumes()

    def test_ground_truth_stream_is_class_balanced_and_counted(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 7))}
        episodes = list(ground_truth_stream(volumes, split, (1, 3), (2,), 1,
                                            seed=7, count=6))
        self.assertEqual(len(episodes), 6)
        counts = {class_id: sum(episode["class"] == class_id for episode in episodes)
                  for class_id in (1, 3)}
        self.assertEqual(counts, {1: 3, 3: 3})

    def test_ground_truth_stream_is_one_shot_and_patient_disjoint(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 7))}
        for episode in ground_truth_stream(volumes, split, (1, 3), (2,), 1,
                                           seed=3, count=12):
            self.assertEqual(episode["support_image"].ndim, 2)
            self.assertEqual(episode["query_image"].ndim, 2)
            self.assertNotEqual(episode["support_patient"], episode["query_patient"])
            self.assertIn(episode["support_patient"], split["train_ids"])
            self.assertIn(episode["query_patient"], split["train_ids"])
            self.assertTrue(set(np.unique(episode["support_mask"])) <= {0, 1})
            self.assertTrue(set(np.unique(episode["query_mask"])) <= {0, 1})
            self.assertIn(episode["class"], (1, 3))

    def test_ground_truth_stream_setting_two_excludes_slices_with_held_class(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 7))}
        for episode in ground_truth_stream(volumes, split, (1,), (2,), 2,
                                           seed=3, count=20):
            # Slice 2 of every patient also contains held class 2, so Setting 2
            # must remove it from the class-1 candidate pool.
            self.assertNotEqual(episode["support_slice"], 2)
            self.assertNotEqual(episode["query_slice"], 2)
            label = np.asarray(volumes.get(episode["support_patient"])["label"])
            self.assertFalse(bool((label[episode["support_slice"]] == 2).any()))

    def test_ground_truth_stream_setting_one_can_keep_the_overlap_slice(self):
        volumes = self._volumes()
        split = {"train_ids": tuple(str(index) for index in range(1, 7))}
        episodes = list(ground_truth_stream(volumes, split, (1,), (2,), 1,
                                            seed=3, count=40))
        self.assertTrue(any(episode["support_slice"] == 2 for episode in episodes))

    def test_ground_truth_stream_fails_preflight_for_one_patient_class(self):
        volumes = self._volumes(single_patient_class=1)
        split = {"train_ids": tuple(str(index) for index in range(1, 7))}
        with self.assertRaises(ValueError):
            ground_truth_stream(volumes, split, (1,), (2,), 1, seed=3, count=1)


class AlignmentTest(unittest.TestCase):
    """The SSL alignment branch uses the ALP classifier and keeps gradients."""

    def test_alignment_loss_is_finite_and_differentiable(self):
        generator = torch.Generator().manual_seed(4)
        support = torch.randn(1, CHANNELS, FEATURE, FEATURE, generator=generator,
                              requires_grad=True)
        query = torch.randn(1, CHANNELS, FEATURE, FEATURE, generator=generator,
                            requires_grad=True)
        masks = torch.zeros(1, FEATURE, FEATURE)
        masks[:, 2:6, 2:6] = 1.0
        loss = alignment_loss(support, query, masks, masks.clone())
        self.assertTrue(bool(torch.isfinite(loss).all()))
        loss.backward()
        assert support.grad is not None and query.grad is not None
        self.assertTrue(bool(torch.isfinite(support.grad).all()))
        self.assertTrue(bool(torch.isfinite(query.grad).all()))
        self.assertGreater(float(support.grad.norm()), 0.0)
        self.assertGreater(float(query.grad.norm()), 0.0)


class EvaluationTest(unittest.TestCase):
    """The P=3 evaluator scores the contiguous ROI and reports bounded Dice."""

    def _volumes(self):
        rng = np.random.default_rng(3)
        count, slices, height, width = 20, 5, 16, 16
        label = np.zeros((count, slices, height, width), dtype=np.uint8)
        pseudo = np.zeros((count, slices, height, width), dtype=np.int32)
        image = rng.random((count, slices, height, width)).astype(np.float32)
        for patient in range(count):
            for index in range(1, 4):
                label[patient, index, 4:12, 4:12] = 2
                pseudo[patient, index, 4:12, 4:12] = 1

        class FakeVolumes:
            patient_ids = tuple(str(index) for index in range(1, count + 1))

            def get(self, patient_id):
                index = int(patient_id) - 1
                return {"image": image[index], "label": label[index],
                        "pseudo": pseudo[index]}

        return FakeVolumes()

    @no_accelerator
    def test_evaluate_reports_bounded_dice(self):
        model = SimplePMCR(TinyEncoder(), arm="baseline", channels=CHANNELS,
                           feature_size=(FEATURE, FEATURE))
        report = evaluate(model, self._volumes(), fold=0, novel_class=2, device="cpu")
        self.assertEqual(len(report["patients"]), 4)
        self.assertEqual(len(report["support_slices"]), 3)
        for record in report["patients"]:
            self.assertGreaterEqual(record["dice"], 0.0)
            self.assertLessEqual(record["dice"], 1.0)
        self.assertGreaterEqual(report["mean_foreground_dice"], 0.0)


class DeviceTest(unittest.TestCase):
    """A requested accelerator must fail loudly instead of silently using CPU."""

    @no_accelerator
    def test_xpu_request_fails_when_unavailable(self):
        with self.assertRaises(RuntimeError):
            resolve_device("xpu")
        with self.assertRaises(RuntimeError):
            resolve_device("cuda")

    def test_cpu_is_accepted(self):
        self.assertEqual(str(resolve_device("cpu")), "cpu")

    def test_unknown_device_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_device("tpu")


class BuildModelTest(unittest.TestCase):
    """SSL restoration is explicit, provenance-checked and mutation-safe."""

    def _fixture(self, *, fold=0, setting=1, novel_class=2, global_step=10000,
                 payload_overrides=None, state_mutator=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        split = patient_split(tuple(str(index) for index in range(1, 21)), fold)
        source = SimplePMCR(TinyEncoder(), arm="baseline", channels=CHANNELS)
        state = {f"encoder.{key}": value.detach().clone()
                 for key, value in source.encoder.state_dict().items()}
        if state_mutator is not None:
            state_mutator(state)
        payload = {
            "format": SSL_CHECKPOINT_FORMAT,
            "global_step": global_step,
            "config": {"fold": fold, "setting": setting, "novel_class": novel_class},
            "split": split,
            "dataset_manifest_sha256": "fixture-manifest-sha256",
            "classes": {"train": [1, 3, 4], "test": [novel_class]},
            "model": state,
        }
        if payload_overrides is not None:
            payload.update(payload_overrides)
        path = root / "ssl.pt"
        torch.save(payload, path)
        context = SSLContext(
            fold=fold, setting=setting, novel_class=novel_class, split=split,
            dataset_manifest_sha256=payload["dataset_manifest_sha256"],
            step=global_step, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path, context, state

    def _assert_rejected(self, path, context, fragment):
        encoder = TinyEncoder()
        before = copy.deepcopy(encoder.state_dict())
        with self.assertRaises(ValueError) as caught:
            build_model("baseline", ssl_init=path, channels=CHANNELS, device="cpu",
                        encoder=encoder, ssl_context=context)
        self.assertIn(fragment, str(caught.exception))
        for key, value in encoder.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    @no_accelerator
    def test_ssl_init_restores_encoder_and_records_provenance(self):
        path, context, state = self._fixture()
        built, report = build_model("baseline", ssl_init=path, channels=CHANNELS,
                                    device="cpu", encoder=TinyEncoder(),
                                    ssl_context=context)
        self.assertEqual(report["kind"], "ssl-init")
        self.assertEqual(report["restored"], len(state))
        self.assertEqual(report["ssl_step"], 10000)
        self.assertEqual(report["ssl_init_sha256"],
                         hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report["source_protocol"],
                         "ssl-alp-setting1-novel-class-independent")
        for key, value in state.items():
            name = key.split("encoder.", 1)[1]
            self.assertTrue(torch.equal(built.encoder.state_dict()[name], value))

    def test_missing_ssl_initializer_fails_loudly(self):
        with self.assertRaises(FileNotFoundError):
            build_model("baseline", ssl_init="definitely-not-present.pt",
                        channels=CHANNELS, device="cpu", encoder=TinyEncoder())

    @no_accelerator
    def test_ssl_initializer_requires_the_full_encoder_state(self):
        def drop_one(state):
            state.pop(next(iter(state)))

        path, context, _ = self._fixture(state_mutator=drop_one)
        encoder = TinyEncoder()
        before = copy.deepcopy(encoder.state_dict())
        with self.assertRaisesRegex(ValueError, "keys do not match"):
            build_model("baseline", ssl_init=path, channels=CHANNELS, device="cpu",
                        encoder=encoder, ssl_context=context)
        for name, value in encoder.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_malformed_ssl_tensor_state_rejected_without_encoder_mutation(self):
        cases = (
            ("shape", lambda state: state.__setitem__(
                next(iter(state)), next(iter(state.values())).reshape(-1))),
            ("dtype", lambda state: state.__setitem__(
                next(iter(state)), next(iter(state.values())).to(torch.float64))),
            ("non-finite", lambda state: state[next(iter(state))].fill_(float("nan"))),
        )
        for label, mutate in cases:
            with self.subTest(kind=label):
                path, context, _ = self._fixture(state_mutator=mutate)
                encoder = TinyEncoder()
                before = copy.deepcopy(encoder.state_dict())
                with self.assertRaises(ValueError):
                    build_model("baseline", ssl_init=path, channels=CHANNELS,
                                device="cpu", encoder=encoder, ssl_context=context)
                for key, value in encoder.state_dict().items():
                    torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_ssl_init_without_context_fails_closed(self):
        path, _, _ = self._fixture()
        encoder = TinyEncoder()
        before = copy.deepcopy(encoder.state_dict())
        with self.assertRaises(ValueError):
            build_model("baseline", ssl_init=path, channels=CHANNELS, device="cpu",
                        encoder=encoder)
        for key, value in encoder.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_fresh_encoder_needs_no_context(self):
        built, report = build_model("baseline", channels=CHANNELS, device="cpu",
                                    encoder=TinyEncoder())
        self.assertEqual(report["kind"], "fresh-encoder")
        self.assertIsNone(report["ssl_step"])
        self.assertEqual(report["restored"], 0)

    @no_accelerator
    def test_mismatched_provenance_is_rejected_without_mutation(self):
        path, context, _ = self._fixture()
        other_split = patient_split(tuple(str(index) for index in range(1, 21)), 1)
        cases = {
            "fold": replace(context, fold=1),
            "setting": replace(context, setting=2),
            "split": replace(context, split=other_split),
            "manifest": replace(context, dataset_manifest_sha256="wrong"),
            "step": replace(context, step=9999),
            "sha": replace(context, sha256="0" * 64),
        }
        for name, wrong in cases.items():
            with self.subTest(name=name):
                self._assert_rejected(path, wrong, name if name != "sha" else "hash")
        missing_step, _, _ = self._fixture(payload_overrides={"global_step": None})
        self._assert_rejected(missing_step, context, "global_step")

    @no_accelerator
    def test_setting2_requires_exact_novel_class(self):
        path, context, _ = self._fixture(setting=2, novel_class=2)
        self._assert_rejected(path, replace(context, novel_class=3), "novel_class")

    @no_accelerator
    def test_setting1_initializer_is_reusable_across_novel_classes(self):
        path, context, _ = self._fixture(setting=1, novel_class=2)
        built, report = build_model("baseline", ssl_init=path, channels=CHANNELS,
                                    device="cpu", encoder=TinyEncoder(),
                                    ssl_context=replace(context, novel_class=3))
        self.assertEqual(report["setting"], 1)
        self.assertEqual(report["novel_class"], 2)
        self.assertIn("setting1", report["source_protocol"])

    def test_cli_rejects_unsafe_paths_before_device_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases: list[tuple[str, list[str], type[BaseException]]] = [
                ("random", ["--out", str(root / "random.json")], SystemExit)]
            existing = root / "existing.json"
            existing.write_text("sentinel", encoding="utf-8")
            cases.append(("existing-report", ["--weights", "fake", "--out", str(existing)],
                          FileExistsError))
            dangling = root / "dangling.json"
            dangling.symlink_to(root / "absent.json")
            cases.append(("dangling-report", ["--weights", "fake", "--out", str(dangling)],
                          FileExistsError))
            checkpoint_report = root / "existing-pt.json"
            (root / "existing-pt.pt").write_text("sentinel", encoding="utf-8")
            cases.append(("existing-checkpoint", ["--weights", "fake", "--out",
                                                    str(checkpoint_report)], FileExistsError))
            cases.append(("collision", ["--weights", "fake", "--out",
                                          str(root / "collision.pt")], ValueError))
            for name, arguments, error_type in cases:
                with self.subTest(name=name), mock.patch(
                        "pmcr.simple_repro.resolve_device",
                        side_effect=AssertionError("device resolution reached")), \
                        self.assertRaises(error_type):
                    main(arguments)
            self.assertEqual(existing.read_text(encoding="utf-8"), "sentinel")

    def test_checkpoint_publish_safe_roundtrip_refuses_overwrite_and_cleans_owned_temp(self):
        from pmcr.simple_repro import _publish_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "model.pt"
            sentinel = root / "unrelated.txt"
            sentinel.write_text("untouched", encoding="utf-8")
            payload = {"model": {"weight": torch.arange(4)},
                       "artifact": "model-only-no-resume", "resume_supported": False}
            _publish_checkpoint(payload, target)
            loaded = torch.load(target, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["artifact"], "model-only-no-resume")
            self.assertFalse(loaded["resume_supported"])
            self.assertNotIn("optimizer", loaded)
            self.assertNotIn("scheduler", loaded)
            torch.testing.assert_close(loaded["model"]["weight"], payload["model"]["weight"])
            with self.assertRaises(FileExistsError):
                _publish_checkpoint(payload, target)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")

            for failure, operation in (("save", "torch.save"), ("link", "os.link"),
                                       ("fsync", "os.fsync")):
                failed_target = root / f"{failure}.pt"
                patcher = mock.patch(f"pmcr.simple_repro.{operation}",
                                     side_effect=OSError(f"injected {failure} failure"))
                with self.subTest(failure=failure), patcher, \
                        self.assertRaisesRegex(OSError, f"injected {failure} failure"):
                    _publish_checkpoint(payload, failed_target)
                self.assertFalse(failed_target.exists())
                self.assertEqual(list(root.glob(f".{failure}.pt.*.tmp")), [])
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")

    def test_checkpoint_publish_preserves_primary_and_reports_cleanup_failure(self):
        from pmcr.simple_repro import _publish_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "model.pt"
            sentinel = root / "sentinel"
            sentinel.write_text("untouched", encoding="utf-8")
            original_unlink = Path.unlink

            def fail_owned_temp(path, *args, **kwargs):
                if path.parent == root and path.name.startswith(".model.pt."):
                    raise PermissionError("injected temp cleanup failure")
                return original_unlink(path, *args, **kwargs)

            with mock.patch("pmcr.simple_repro.os.link",
                            side_effect=OSError("primary link failure")), \
                    mock.patch.object(Path, "unlink", fail_owned_temp), \
                    self.assertRaisesRegex(OSError, "primary link failure") as caught:
                _publish_checkpoint({"model": {}}, target)
            self.assertTrue(any("temp cleanup failure" in note
                                for note in getattr(caught.exception, "__notes__", ())))
            self.assertEqual(len(list(root.glob(".model.pt.*.tmp"))), 1)
            self.assertFalse(target.exists())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")

            with mock.patch.object(Path, "unlink", fail_owned_temp), \
                    self.assertRaisesRegex(PermissionError, "temp cleanup failure"):
                _publish_checkpoint({"model": {"weight": torch.ones(1)}}, target)
            self.assertTrue(target.is_file())  # link succeeded; cleanup failure is not hidden
            self.assertEqual(len(list(root.glob(".model.pt.*.tmp"))), 2)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
