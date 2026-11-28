"""CPU-only tests for the minimal stage-2 PMCR driver.

No accelerator is queried.  The plan path must not load a checkpoint, a volume or
a tensor, and every training test uses a tiny CPU encoder or a spy model.
"""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from pmcr import minimal_repro as driver
from pmcr import simple_repro as simple
from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.execution import COMPOSITE_CE
from pmcr.reproduction.losses import full_pmcr_loss
from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    dot_similarity,
    fixed_transport_plan,
    gpu_svd,
    identity_features,
    identity_transport,
    l1_dot_mean,
    log_softmax_dot_mean,
    noop_head_initializer,
    softmax_dot_mean,
    squared_frobenius_sum,
)
from pmcr.reproduction.protocol import patient_split
from tests.test_paper_pcm_log import CPUOnlyTests


def _argv(**overrides) -> list[str]:
    values = {
        "marginal": "l1_dot_mean",
        "transport-convention": "standard_convex",
        "sinkhorn-iterations": "100",
        "sinkhorn-tolerance": "1e-4",
        "ssl-init": "teacher.pt",
        "ssl-step": "10000",
        "ssl-sha256": "0" * 64,
    }
    values.update({key.replace("_", "-"): value for key, value in overrides.items()})
    argv = []
    for key, value in values.items():
        argv.extend((f"--{key}", value))
    return argv


def _plan(**overrides) -> dict:
    output = io.StringIO()
    with redirect_stdout(output):
        driver.main(_argv(**overrides))
    return json.loads(output.getvalue())


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 256, kernel_size=8, stride=8)

    def forward(self, images):
        return self.conv(images)


class SpyModel(nn.Module):
    """Minimal stand-in that records model inputs and the memory bank order."""

    def __init__(self, loss_be: float = 0.25) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.loss_be = loss_be
        self.calls: list[dict] = []
        self.memory_calls: list[int] = []

    def forward(self, support_images, support_masks, query_image, *,
                bank_class_id=None, **_kwargs):
        self.calls.append({
            "support_images": support_images,
            "support_masks": support_masks,
            "query_image": query_image,
            "bank_class_id": bank_class_id,
        })
        value = query_image[:, :1] * self.weight
        logits = torch.cat((value - 1.0, value + 1.0), dim=1)
        loss_be = self.weight.square() * self.loss_be
        if self.loss_be == float("inf"):
            loss_be = self.weight * float("inf")
        return {
            "logits": logits,
            "loss_be": loss_be,
            "pcm_diagnostics": {"shots": [{"log_floor_active": False}]},
        }

    def update_memory(self, bank_class_id, outputs) -> None:
        self.memory_calls.append(int(bank_class_id))


def _episode(class_id: int = 3, size: int = 16):
    images = torch.zeros(1, 3, size, size)
    support_mask = torch.zeros(1, size, size)
    support_mask[:, 2:6, 2:6] = 1.0
    query_mask = torch.zeros(1, size, size, dtype=torch.int64)
    query_mask[:, 2:6, 2:6] = 1
    return SimpleNamespace(
        support_images=images,
        support_masks=support_mask,
        query_image=images.clone(),
        query_mask=query_mask,
        class_id=class_id,
        bank_class_id=class_id - 1,
        provenance={"support_patient_id": "10", "query_patient_id": "13"},
    )


class PlanTests(unittest.TestCase):
    def test_plan_has_no_hardware_tensor_checkpoint_or_volume_access(self):
        with patch.object(torch.xpu, "is_available", return_value=False), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch, "load", side_effect=AssertionError("checkpoint load")), \
                patch.object(driver, "ChaosVolumes",
                             side_effect=AssertionError("volume access")):
            recipe = _plan()
        self.assertEqual(recipe["mode"], "plan-only")
        self.assertFalse(recipe["evaluation"]["enabled"])
        self.assertTrue(recipe["execution"]["execute_required"])

    def test_marginal_and_transport_are_required(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            driver.build_parser().parse_args([])
        argv = _argv()
        index = argv.index("--marginal")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            driver.build_parser().parse_args(argv[:index] + argv[index + 2:])

    def test_softmax_choice_uses_log_representation_and_disables_floor(self):
        args = driver.build_parser().parse_args(_argv(marginal="softmax_dot_mean"))
        config = driver._pcm_config(args)
        self.assertEqual(config.kernel_shift, "row")
        self.assertIs(config.log_marginal, log_softmax_dot_mean)
        self.assertIsNone(config.log_floor)
        recipe = driver.build_recipe(args)
        self.assertEqual(recipe["pcm"]["kernel_shift"], "row")
        self.assertIn("absorbed by the first Sinkhorn row scaling",
                      recipe["pcm"]["kernel_shift_arithmetic"])
        self.assertIn("diagnostic only", recipe["pcm"]["convergence_metric"])
        self.assertEqual(recipe["pcm"]["sinkhorn_iterations"], 100)
        self.assertEqual(recipe["pcm"]["sinkhorn_tolerance"], 1e-4)
        self.assertEqual(recipe["pcm"]["marginal_representation"], "log")
        self.assertIsNone(recipe["pcm"]["log_floor"])
        self.assertIn("raw unclipped", recipe["pcm"]["log_arithmetic"])
        l1 = driver.build_parser().parse_args(_argv(marginal="l1_dot_mean"))
        l1_config = driver._pcm_config(l1)
        self.assertIsNone(l1_config.log_marginal)
        self.assertEqual(l1_config.log_floor, -80.0)
        self.assertEqual(driver.build_recipe(l1)["pcm"]["marginal_representation"],
                         "probability")

    def test_transport_gradient_cli_defaults_to_unrolled_and_records_policy(self):
        args = driver.build_parser().parse_args(_argv())
        self.assertEqual(args.transport_gradient, "unrolled")
        self.assertIs(driver._pcm_config(args).transport_for_loss, identity_transport)
        recipe = driver.build_recipe(args)
        self.assertEqual(recipe["pcm"]["transport_gradient"], "unrolled")
        self.assertEqual(recipe["pcm"]["transport_for_loss"], "identity_transport")
        self.assertEqual(recipe["pcm"]["head_initializer"], "noop_head_initializer")
        self.assertFalse(recipe["pcm"]["head_initializer_nondefault"])
        attention = recipe["underdetermined_choices"][
            "attention_projection_initialization"]
        self.assertEqual(attention["head_initializer"], "noop_head_initializer")
        self.assertFalse(attention["head_initializer_nondefault"])
        self.assertIn("untouched", attention["provenance"])

        fixed = driver.build_parser().parse_args(_argv(transport_gradient="fixed-plan"))
        self.assertIs(driver._pcm_config(fixed).transport_for_loss,
                      fixed_transport_plan)
        fixed_recipe = driver.build_recipe(fixed)
        self.assertEqual(fixed_recipe["pcm"]["transport_gradient"], "fixed-plan")
        self.assertEqual(fixed_recipe["pcm"]["transport_for_loss"],
                         "fixed_transport_plan")
        self.assertEqual(
            fixed_recipe["underdetermined_choices"]["transport_gradient"]["value"],
            "fixed-plan")

    def test_paper_constants_and_raw_similarity_have_no_repairs(self):
        args = driver.build_parser().parse_args(_argv())
        config = driver._pcm_config(args)
        self.assertEqual((config.channels, config.prototypes, config.heads),
                         (256, 16, 1))
        self.assertEqual(config.channels // config.heads, 256)
        self.assertEqual(config.mu, 0.1)
        self.assertEqual(config.marginal_mass, 1.0)
        self.assertIs(config.similarity, dot_similarity)
        self.assertIs(config.features, identity_features)
        self.assertIs(config.reduction, squared_frobenius_sum)
        self.assertIs(config.svd, gpu_svd)
        self.assertIs(config.marginal, l1_dot_mean)
        self.assertEqual(config.kernel_shift, "row")
        self.assertFalse(config.normalize_operands)
        recipe = driver.build_recipe(args)
        encoded = json.dumps(recipe["pcm"]).lower()
        self.assertNotIn("rms", encoded)
        self.assertNotIn("cosine", encoded)
        self.assertNotIn("rank", encoded)
        self.assertEqual(recipe["underdetermined_choices"]["marginal_normalizer_N"]["value"],
                         "l1_dot_mean")
        self.assertIn("not author-identical",
                      recipe["underdetermined_choices"]["marginal_normalizer_N"]["status"])
        self.assertIn("literal Eq. 6 optimizer",
                      recipe["underdetermined_choices"]["transport_convention"]["status"])
        self.assertIn("reject", recipe["pcm"]["log_floor_rule"])
        self.assertIn("implicit PyTorch CPU fallback", recipe["pcm"]["svd_fallback"])
        self.assertEqual(recipe["objective"]["ce_implementation"], COMPOSITE_CE)
        self.assertEqual(recipe["references"]["doi"], "10.1109/TMI.2024.3412420")
        self.assertNotIn("4041", json.dumps(recipe["references"]))
        self.assertEqual(recipe["objective"]["lambda_be"], 0.5)
        self.assertEqual(recipe["scope"]["stage"], "stage2-supervised-ground-truth-only")
        self.assertIn("complete two-stage PMCR reproduction",
                      recipe["scope"]["not_claimed"])


class RecipeMetadataTests(CPUOnlyTests):
    def test_native_svd_orientation_is_not_claimed_paper_defined(self):
        orientation = _plan()["underdetermined_choices"]["svd_orientation"]
        self.assertIn("native PyTorch paired signs", orientation["value"])
        self.assertIn("no canonicalization", orientation["value"])
        self.assertIn("no paired-sign", orientation["paper_status"])
        self.assertIn("sigmoid attention", orientation["downstream"])
        self.assertIn("not author-verified", orientation["status"])

    def test_cosine_marginal_is_labeled_as_a_printed_operand_departure(self):
        args = driver.build_parser().parse_args(_argv())
        dot = driver.build_recipe(args)["underdetermined_choices"]["marginal_normalizer_N"]
        self.assertIn("raw dot products retained", dot["printed_operand"])
        args.marginal = "softmax_cosine_mean"
        cosine = driver.build_recipe(args)["underdetermined_choices"]["marginal_normalizer_N"]
        self.assertIn("changes the printed", cosine["printed_operand"])
        self.assertIn("operand departure", cosine["status"])

    def test_ssl_schedule_and_testing_updates_are_not_claimed_recovered(self):
        recipe = _plan()
        self.assertIn("not a paper-defined", recipe["scope"]["stage_numbering"])
        lifecycle = recipe["underdetermined_choices"]["training_lifecycle"]
        self.assertIn("fresh PCM/CRR", lifecycle["value"])
        self.assertIn("no integration schedule", lifecycle["paper_status"])
        self.assertIn("SSL only", lifecycle["reference_ssl"])
        self.assertIn("not a recovered author protocol", lifecycle["status"])
        testing = recipe["underdetermined_choices"]["test_time_parameter_updates"]
        self.assertIn("no optimizer or bank updates", testing["value"])
        self.assertIn("no testing optimizer", testing["paper_status"])
        self.assertIn("neither implemented nor established as required", testing["interpretation"])
        self.assertEqual(recipe["references"]["ssl_arxiv"], "2007.09886v2")

    def test_underdetermined_choices_expose_existing_local_conventions(self):
        recipe = _plan()
        choices = recipe["underdetermined_choices"]
        attention = choices["attention_projection_initialization"]
        self.assertIn("nine", attention["value"])
        self.assertIn("reset_parameters", attention["value"])
        self.assertIn("not loaded from the SSL head", attention["provenance"])
        self.assertIn("not author-verified", attention["status"])
        crr = choices["inherited_crr_conventions"]
        self.assertIn("Ns=min(10,max(1,area//80),latent_fg)", crr["centroids"])
        self.assertIn("16", crr["query_nodes"])
        self.assertIn("node axis 0", crr["softmax_axes"])
        self.assertIn("spatial axis", crr["softmax_axes"])
        self.assertIn("Dirac", crr["initialization"])
        self.assertIn("identity", crr["initialization"])
        self.assertIn("1e-3", crr["initialization"])
        self.assertIn("with replacement if fewer than 5", crr["memory_update"])
        self.assertIn("not author-verified", crr["status"])
        folds = choices["fold_construction"]
        self.assertIn("4 consecutive", folds["value"])
        self.assertIn("remaining 15 train", folds["value"])
        self.assertIn("not exact ids", folds["paper_status"])
        self.assertIn("unchanged canonical", folds["evaluation"])
        self.assertIn("not author-verified", folds["status"])
        self.assertNotIn("stabil", json.dumps(choices).lower())


class EnergyMarginalTests(CPUOnlyTests):
    def test_log_energy_matches_direct_row_norms_and_gradient(self):
        torch.manual_seed(0)
        p = torch.randn(16, 7, dtype=torch.float64)
        p[0, 0] = p[1, 1] = 0.0
        p.requires_grad_(True)
        eye = torch.eye(7, dtype=torch.float64)
        got = driver.log_energy_n(p, eye)
        norms = torch.linalg.vector_norm(p, dim=1)
        want = torch.log(norms) - torch.log(norms.sum())
        self.assertTrue(torch.allclose(got, want, atol=1e-12, rtol=0))
        weights = torch.randn(16, dtype=torch.float64)
        got_grad, = torch.autograd.grad((got * weights).sum(), p)
        want_grad, = torch.autograd.grad((want * weights).sum(), p)
        self.assertTrue(torch.allclose(got_grad, want_grad, atol=1e-10, rtol=0))
        self.assertTrue(torch.isfinite(got_grad).all())
        self.assertEqual(float(got_grad[0, 0]), 0.0)
        self.assertTrue(torch.isfinite(driver.energy_n(p, eye)).all())

    def test_row_sign_and_extreme_scale_invariance(self):
        p = torch.randn(16, 6, dtype=torch.float64)
        eye = torch.eye(6, dtype=torch.float64)
        signs = torch.where(torch.arange(16) % 2 == 0, 1.0, -1.0).double()
        base = driver.log_energy_n(p, eye)
        self.assertTrue(torch.allclose(
            base, driver.log_energy_n(p * signs[:, None], eye), atol=1e-12, rtol=0))
        for scale in (1e200, 1e-200):
            self.assertTrue(torch.allclose(
                base, driver.log_energy_n(p * scale, eye), atol=1e-10, rtol=0))

    def test_zero_row_fails_without_epsilon_or_feature_repair(self):
        p = torch.zeros(4, 3, dtype=torch.float64)
        p[1, 2] = 1.0
        eye = torch.eye(3, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "nonzero mass"):
            driver.log_energy_n(p, eye)
        with self.assertRaises(ValueError):
            driver.energy_n(p, eye)


_ROLES = ("w_s_q", "w_s_k", "w_s_v", "w_q_q", "w_q_k", "w_q_v",
          "w_b_q", "w_b_k", "w_b_v")


class HeadInitializerTests(CPUOnlyTests):
    def test_default_cli_is_noop_and_legacy_namespace_keeps_defaults(self):
        args = driver.build_parser().parse_args(_argv())
        self.assertEqual(args.head_init, "torch-default")
        self.assertFalse(args.normalize_operands)
        config = driver._pcm_config(args)
        self.assertIs(config.head_initializer, noop_head_initializer)
        self.assertFalse(config.normalize_operands)
        legacy = SimpleNamespace(
            marginal="l1_dot_mean", transport_convention="standard_convex",
            sinkhorn_iterations=100, sinkhorn_tolerance=1e-4)
        legacy_config = driver._pcm_config(legacy)
        self.assertIs(legacy_config.head_initializer, noop_head_initializer)
        self.assertFalse(legacy_config.normalize_operands)
        self.assertIs(legacy_config.transport_for_loss, identity_transport)

    def test_noop_default_weights_and_rng_match_nine_constructor_sequence(self):
        saved = torch.get_rng_state()
        try:
            torch.manual_seed(11)
            control = [nn.Linear(8, 8, bias=False) for _ in _ROLES]
            control_state = torch.get_rng_state().clone()
            torch.manual_seed(11)
            pcm = PaperPCM(PaperPCMConfig(channels=8, prototypes=4))
            self.assertTrue(torch.equal(torch.get_rng_state(), control_state))
            for role, expected in zip(_ROLES, control, strict=True):
                self.assertTrue(torch.equal(getattr(pcm, role).weight, expected.weight))
        finally:
            torch.set_rng_state(saved)

    def test_metric_config_uses_actual_callable_and_recipe_names_it(self):
        args = driver.build_parser().parse_args(
            _argv(head_init="metric-preserving") + ["--normalize-operands"])
        config = driver._pcm_config(args)
        self.assertIs(config.head_initializer, driver.metric_init)
        self.assertIs(driver.HEAD_INITIALIZERS["metric-preserving"], driver.metric_init)
        self.assertIs(driver.HEAD_INITIALIZERS["torch-default"],
                      noop_head_initializer)
        self.assertTrue(config.normalize_operands)
        recipe = driver.build_recipe(args)
        self.assertEqual(recipe["pcm"]["head_initializer"], "metric_init")
        self.assertEqual(recipe["pcm"]["head_init_cli"], "metric-preserving")
        attention = recipe["underdetermined_choices"][
            "attention_projection_initialization"]
        self.assertIn("four pixel-QK", attention["provenance"])
        self.assertIn("I/16", attention["provenance"])
        self.assertIn("unreported", attention["provenance"])
        self.assertIn("not author-verified", attention["status"])

    def test_metric_heads_match_manual_sequence_and_preserve_global_rng(self):
        saved = torch.get_rng_state()
        try:
            torch.manual_seed(7)
            control = [nn.Linear(8, 8, bias=False) for _ in _ROLES]
            control_state = torch.get_rng_state().clone()
            torch.manual_seed(7)
            pcm = PaperPCM(PaperPCMConfig(
                channels=8, prototypes=4, head_initializer=driver.metric_init))
            self.assertTrue(torch.equal(torch.get_rng_state(), control_state))
            weights = [getattr(pcm, role).weight for role in _ROLES]
            self.assertEqual(len({weight.data_ptr() for weight in weights}), len(_ROLES))
            scaled = torch.eye(8) / math.sqrt(8)
            for role, weight in zip(_ROLES, weights, strict=True):
                self.assertTrue(weight.requires_grad)
                want = torch.eye(8) if role in driver._METRIC_QK else scaled
                self.assertTrue(torch.allclose(weight.detach(), want, atol=1e-7, rtol=0))
            self.assertEqual(len(control), 9)
        finally:
            torch.set_rng_state(saved)


class MethodVariantRecipeTests(CPUOnlyTests):
    def test_raw_default_recipe_keeps_raw_labels(self):
        recipe = _plan()
        self.assertEqual(recipe["scope"]["method_variant"], "raw-paper-constrained")
        self.assertFalse(recipe["pcm"]["normalize_operands"])
        self.assertFalse(recipe["scope"]["eq9_operand_normalization"])
        self.assertEqual(recipe["objective"]["lbe_normalization"], "raw")
        self.assertIn("raw Eq. 9 Frobenius sum", recipe["objective"]["lbe"])
        self.assertIn("none: raw Mb*T", recipe["objective"]["lbe_stage"])
        self.assertEqual(recipe["objective"]["lambda_be_applies_to"],
                         "raw printed L_be")

    def test_scale_invariant_recipe_labels_eq9_departure_after_transport(self):
        args = driver.build_parser().parse_args(
            _argv(marginal="energy_n", head_init="metric-preserving",
                  sinkhorn_iterations="1000", sinkhorn_tolerance="1e-3")
            + ["--normalize-operands"])
        config = driver._pcm_config(args)
        self.assertIs(config.marginal, driver.energy_n)
        self.assertIs(config.log_marginal, driver.log_energy_n)
        self.assertIsNone(config.log_floor)
        self.assertIs(config.head_initializer, driver.metric_init)
        self.assertTrue(config.normalize_operands)
        recipe = driver.build_recipe(args)
        self.assertEqual(recipe["scope"]["method_variant"],
                         "scale-invariant-improvement")
        self.assertTrue(recipe["pcm"]["normalize_operands"])
        self.assertTrue(recipe["scope"]["eq9_operand_normalization"])
        self.assertEqual(recipe["objective"]["lbe_normalization"],
                         "abs_l1_operands_after_transport")
        self.assertIn("applied after transport", recipe["objective"]["lbe"])
        self.assertIn("after transport", recipe["objective"]["lbe_stage"])
        self.assertIn("paper coefficient 0.5 retained",
                      recipe["objective"]["lambda_be_applies_to"])

    def test_energy_n_recipe_is_explicit_raw_log_completion(self):
        repository = _plan(marginal="energy_n", sinkhorn_iterations="1000",
                           sinkhorn_tolerance="1e-3")
        pcm = repository["pcm"]
        self.assertEqual(pcm["marginal_representation"], "log")
        self.assertEqual(pcm["log_marginal"], "log_energy_n")
        self.assertIsNone(pcm["log_floor"])
        self.assertIn("logsumexp", pcm["log_arithmetic"])
        self.assertIn("row max-abs", pcm["log_arithmetic"])
        self.assertIn("no epsilon", pcm["log_arithmetic"])
        self.assertNotIn("log_softmax", pcm["log_arithmetic"])
        self.assertIn("raw dot-product P", pcm["marginal_operand"])
        self.assertIn("not cosine", pcm["marginal_operand"])
        normalizer = repository["underdetermined_choices"]["marginal_normalizer_N"]
        self.assertEqual(normalizer["value"], "energy_n")
        self.assertIn("raw dot products retained", normalizer["printed_operand"])
        self.assertIn("local N completion", normalizer["status"])
        self.assertIn("zero row raises", normalizer["rule"])

    def test_plan_with_and_without_departure_loads_no_hardware_or_checkpoint(self):
        variants = ([], ["--normalize-operands"],
                    ["--head-init", "metric-preserving"])
        for extra in variants:
            with self.subTest(extra=extra), \
                    patch.object(torch, "load",
                                 side_effect=AssertionError("checkpoint load")), \
                    patch.object(driver, "ChaosVolumes",
                                 side_effect=AssertionError("volume access")):
                output = io.StringIO()
                with redirect_stdout(output):
                    driver.main(_argv() + extra)
                self.assertEqual(json.loads(output.getvalue())["mode"], "plan-only")


class ExecutionGuardTests(unittest.TestCase):
    def test_existing_out_fails_before_anything_else(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "existing"
            out.mkdir()
            args = driver.build_parser().parse_args(
                _argv(out=str(out), steps="1"))
            # Store_true options do not accept a value; build explicitly instead.
            args.execute = True
            args.out = str(out)
            args.steps = 1
            with self.assertRaises(FileExistsError):
                driver._prepare_out(args)

    def test_ssl_provenance_rejected_before_model_construction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed"
            processed.mkdir()
            ids = tuple(str(index) for index in range(1, 21))
            split = patient_split(ids, 0)
            payload = {
                "format": simple.SSL_CHECKPOINT_FORMAT,
                "global_step": 5,
                "config": {"fold": 0, "setting": 1, "group": 0},
                "split": split,
                "classes": {"train": [1, 4], "test": [2, 3]},
                "dataset_manifest_sha256": None,
                "model": {"encoder.weight": torch.zeros(1)},
            }
            teacher = root / "teacher.pt"
            torch.save(payload, teacher)
            args = driver.build_parser().parse_args(_argv(
                ssl_init=str(teacher), ssl_step="6",
                ssl_sha256=simple._sha256_file(teacher)))
            args.processed = str(processed)
            args.out = str(root / "out")
            args.steps = 1
            args.execute = True
            constructed = []

            class FakeVolumes:
                patient_ids = ids

            with patch.object(simple, "resolve_device", return_value=torch.device("cpu")), \
                    patch.object(driver, "ChaosVolumes", return_value=FakeVolumes()), \
                    patch.object(driver, "_build_pmcr_model",
                                 side_effect=lambda *a, **k: constructed.append(True)), \
                    self.assertRaises(ValueError):
                driver._run_execute(args)
            self.assertEqual(constructed, [])
            self.assertFalse((root / "out").exists())

    def test_encoder_validation_rejects_before_mutation(self):
        module = nn.Linear(2, 2)
        before = {key: value.clone() for key, value in module.state_dict().items()}
        with self.assertRaises(ValueError):
            simple._validate_encoder_state({"encoder.wrong": torch.zeros(2, 2)},
                                           module.state_dict(), Path("teacher.pt"))
        for key, value in module.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


class PcmGradientTests(unittest.TestCase):
    def test_full_paper_pcm_has_finite_nonzero_gradients_with_ni_below_channels(self):
        model = PMCRALPNet(TinyEncoder(), arm="both", feature_size=(12, 12),
                           seed=1234, shots=1)
        model.pcm = PaperPCM(PaperPCMConfig(  # type: ignore[assignment]
            channels=256, prototypes=16, heads=1, mu=0.1,
            marginal=softmax_dot_mean, reduction=squared_frobenius_sum,
            svd=gpu_svd, similarity=dot_similarity, features=identity_features,
            iterations=100, tolerance=1e-4, log_floor=-80.0, marginal_mass=1.0,
            normalize_operands=False, transport_convention="standard_convex",
        ))
        torch.manual_seed(0)
        support = torch.randn(1, 3, 96, 96)
        support_mask = torch.zeros(1, 96, 96)
        support_mask[:, 16:32, 16:32] = 1.0
        query = torch.randn(1, 3, 96, 96)
        target = torch.zeros(1, 96, 96, dtype=torch.int64)
        target[:, 16:32, 16:32] = 1
        outputs = model(support, support_mask, query, bank_class_id=0)
        diagnostics = outputs["pcm_diagnostics"]["shots"][0]
        self.assertTrue(math.isfinite(float(diagnostics["mb_mean"])))
        self.assertEqual(outputs["loss_be"].ndim, 0)
        terms = full_pmcr_loss(outputs, target, ce_implementation=COMPOSITE_CE)
        terms["total"].backward()
        pcm_grads = []
        for name, parameter in model.named_parameters():
            if name.startswith("pcm."):
                self.assertIsNotNone(parameter.grad)
                assert parameter.grad is not None
                pcm_grads.append(parameter.grad)
        self.assertTrue(pcm_grads)
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in pcm_grads))
        self.assertTrue(any(float(gradient.abs().sum()) > 0 for gradient in pcm_grads))
        encoder_grad = model.encoder.conv.weight.grad  # type: ignore[attr-defined]
        assert isinstance(encoder_grad, torch.Tensor)
        self.assertTrue(bool(torch.isfinite(encoder_grad).all()))
        self.assertGreater(float(encoder_grad.abs().sum()), 0.0)


class ExecuteWiringTests(unittest.TestCase):
    def test_run_execute_wires_sample_only_sampler_with_and_without_prefetch(self):
        ids = tuple(str(index) for index in range(1, 21))

        class FakeVolumes:
            patient_ids = ids

        class SampleOnlySampler:
            def __init__(self):
                self.calls = 0

            def sample(self):
                self.calls += 1
                return _episode(3)

        for prefetch in (0, 2):
            with self.subTest(prefetch=prefetch), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sampler = SampleOnlySampler()
                args = driver.build_parser().parse_args(
                    _argv(out=str(root / "out"), steps="2"))
                args.execute = True
                args.processed = str(root / "processed")
                args.prefetch = prefetch
                args.log_every = 1
                with patch.object(simple, "resolve_device",
                                  return_value=torch.device("cpu")), \
                        patch.object(driver, "ChaosVolumes", return_value=FakeVolumes()), \
                        patch.object(driver, "_load_teacher_payload",
                                     return_value=({}, {"path": "fake"})), \
                        patch.object(driver, "_build_pmcr_model",
                                     side_effect=lambda *a, **k: SpyModel()), \
                        patch.object(driver, "SupervisedEpisodes",
                                     return_value=sampler):
                    summary = driver._run_execute(args)
                lines = [json.loads(line) for line in
                         (root / "out" / "steps.jsonl").read_text().splitlines()]
                self.assertEqual(sampler.calls, 2)
                self.assertEqual(summary["completed_steps"], 2)
                self.assertEqual(len(lines), 2)
                self.assertTrue(all(line["status"] == "ok" for line in lines))
                self.assertTrue((root / "out" / "final-model.pt").is_file())
                self.assertTrue((root / "out" / "summary.json").is_file())


class TransportExecutionTests(CPUOnlyTests):
    def test_defaults_keep_native_fixed_execution(self):
        args = driver.build_parser().parse_args(_argv())
        config = driver._pcm_config(args)
        recipe = driver.build_recipe(args)
        self.assertEqual(config.transport_backend, "native")
        self.assertIs(config.svd, gpu_svd)
        self.assertFalse(config.epsilon_scaling)
        self.assertFalse(recipe["pcm"]["epsilon_scaling"])
        self.assertFalse(config.column_preconditioner)
        self.assertFalse(recipe["pcm"]["column_preconditioner"])
        self.assertEqual(recipe["pcm"]["svd_backend"], "native")
        self.assertFalse(config.adaptive_sinkhorn)
        self.assertEqual(config.sinkhorn_check_interval, 25)
        self.assertEqual(recipe["pcm"]["sinkhorn_iterations_kind"], "fixed")
        self.assertEqual(recipe["scope"]["method_variant"], "raw-paper-constrained")
        self.assertEqual(recipe["execution"]["cpu_fallback"],
                         "none for the requested accelerator")

    def test_opt_in_controls_and_execution_disclosure(self):
        argv = _argv(marginal="energy_n", sinkhorn_iterations="10000",
                     transport_backend="cpu64", sinkhorn_check_interval="7",
                     svd_backend="cpu64")
        args = driver.build_parser().parse_args(
            argv + ["--adaptive-sinkhorn", "--normalize-operands"])
        config = driver._pcm_config(args)
        with patch.object(driver, "_build_pmcr_model", side_effect=AssertionError("plan construction")):
            recipe = driver.build_recipe(args)
        self.assertEqual(config.transport_backend, "cpu64")
        self.assertIs(config.svd, driver.SVD_BACKENDS["cpu64"])
        self.assertIn("signs may differ", recipe["pcm"]["svd_fallback"])
        self.assertIn("CPU64", recipe["underdetermined_choices"]["svd_orientation"]["value"])
        self.assertTrue(config.adaptive_sinkhorn)
        self.assertEqual(config.sinkhorn_check_interval, 7)
        self.assertEqual(config.iterations, 10000)
        self.assertEqual(recipe["pcm"]["sinkhorn_iterations_kind"], "maximum")
        self.assertIn("live device/dtype copies", recipe["pcm"]["transport_arithmetic"])
        self.assertEqual(recipe["execution"]["device"], "xpu")
        self.assertIn("offload is explicit", recipe["execution"]["cpu_fallback"])
        self.assertEqual(recipe["scope"]["method_variant"], "scale-invariant-improvement")
        budget = recipe["underdetermined_choices"]["sinkhorn_budget"]
        self.assertEqual(budget["exhaustion"], "raise; never use an unconverged coupling")

    def test_legacy_namespace_uses_unchanged_defaults(self):
        args = driver.build_parser().parse_args(_argv())
        for name in ("transport_backend", "adaptive_sinkhorn", "sinkhorn_check_interval",
                     "svd_backend", "epsilon_scaling", "column_preconditioner",
                     "column_policy"):
            delattr(args, name)
        config = driver._pcm_config(args)
        self.assertEqual(config.transport_backend, "native")
        self.assertFalse(config.adaptive_sinkhorn)
        self.assertEqual(config.sinkhorn_check_interval, 25)
        self.assertEqual(config.column_policy, "single-column-once")
        recipe = driver.build_recipe(args)
        self.assertEqual(recipe["pcm"]["column_policy"], "single-column-once")
        budget = recipe["underdetermined_choices"]["sinkhorn_budget"]
        self.assertEqual(budget["column_policy"], "single-column-once")
        self.assertIsNone(budget["group_root_coordinate_rule"])

    def test_homotopy_is_explicit_global_and_fixed_target(self):
        argv = _argv(marginal="energy_n", sinkhorn_iterations="10000",
                     transport_backend="cpu64") + ["--adaptive-sinkhorn", "--epsilon-scaling"]
        args = driver.build_parser().parse_args(argv)
        config = driver._pcm_config(args)
        recipe = driver.build_recipe(args)
        self.assertTrue(config.epsilon_scaling)
        self.assertEqual(config.mu, 0.1)
        self.assertIsNone(config.log_floor)
        self.assertEqual(recipe["pcm"]["transport_execution_variant"], "numerical_homotopy")
        self.assertEqual(recipe["pcm"]["sinkhorn_iterations_kind"],
                         "global maximum across all homotopy stages")
        self.assertIn("marginals never rescaled", recipe["pcm"]["homotopy_policy"])
        self.assertEqual(recipe["underdetermined_choices"]["sinkhorn_budget"]["target_mu"], 0.1)
        self.assertEqual(recipe["scope"]["method_variant"], "raw-paper-constrained")

    def test_column_control_is_opt_in_and_conservatively_budgeted(self):
        argv = _argv(marginal="energy_n", sinkhorn_iterations="10000",
                     transport_backend="cpu64", svd_backend="cpu64") + [
                         "--adaptive-sinkhorn", "--epsilon-scaling",
                         "--column-preconditioner", "--normalize-operands"]
        args = driver.build_parser().parse_args(argv)
        config = driver._pcm_config(args)
        with patch.object(driver, "_build_pmcr_model", side_effect=AssertionError("plan only")):
            recipe = driver.build_recipe(args)
        self.assertTrue(config.column_preconditioner)
        self.assertEqual(config.mu, 0.1)
        self.assertIsNone(config.log_floor)
        self.assertEqual(recipe["pcm"]["transport_execution_variant"],
                         "column-preconditioned-numerical-homotopy")
        self.assertIn("scalar-root updates", recipe["pcm"]["sinkhorn_iterations_kind"])
        self.assertIn("never a physical cost-column shift",
                      recipe["pcm"]["column_preconditioner_policy"])
        self.assertEqual(recipe["underdetermined_choices"]["sinkhorn_budget"]["column_root_updates"], 53)
        self.assertEqual(recipe["underdetermined_choices"]["sinkhorn_budget"]["row_check_updates"], 1)
        self.assertEqual(recipe["scope"]["method_variant"], "scale-invariant-improvement")
        self.assertEqual(config.marginal_mass, 1.0)
        self.assertEqual(config.similarity.__name__, "dot_similarity")

    def test_column_control_requires_cpu64_and_homotopy(self):
        cases = [
            _argv(marginal="energy_n") + ["--column-preconditioner"],
            _argv(marginal="energy_n", transport_backend="cpu64") + [
                "--adaptive-sinkhorn", "--column-preconditioner"],
            _argv(marginal="energy_n", transport_backend="cpu64",
                  sinkhorn_check_interval="7") + [
                      "--adaptive-sinkhorn", "--epsilon-scaling", "--column-preconditioner"],
        ]
        for argv in cases:
            with self.assertRaises(ValueError):
                driver._pcm_config(driver.build_parser().parse_args(argv))

    def test_column_policy_defaults_to_single_column_once(self):
        args = driver.build_parser().parse_args(_argv())
        self.assertEqual(args.column_policy, "single-column-once")
        config = driver._pcm_config(args)
        self.assertEqual(config.column_policy, "single-column-once")
        self.assertFalse(config.column_preconditioner)
        recipe = driver.build_recipe(args)
        self.assertEqual(recipe["pcm"]["column_policy"], "single-column-once")
        self.assertEqual(recipe["pcm"]["transport_execution_variant"],
                         "single_target_kernel")
        self.assertIsNone(recipe["pcm"]["column_preconditioner_policy"])
        budget = recipe["underdetermined_choices"]["sinkhorn_budget"]
        self.assertEqual(budget["column_policy"], "single-column-once")
        self.assertEqual(budget["column_root_updates"], 0)
        self.assertEqual(budget["row_check_updates"], 0)
        self.assertIsNone(budget["group_root_coordinate_rule"])

    def test_residual_block_policy_is_explicit_and_keeps_full_s16_mu(self):
        argv = _argv(marginal="energy_n", sinkhorn_iterations="10000",
                     transport_backend="cpu64") + [
                         "--adaptive-sinkhorn", "--epsilon-scaling",
                         "--column-preconditioner",
                         "--column-policy", "residual-block-per-check"]
        args = driver.build_parser().parse_args(argv)
        config = driver._pcm_config(args)
        self.assertEqual(config.column_policy, "residual-block-per-check")
        self.assertTrue(config.column_preconditioner)
        self.assertEqual((config.channels, config.prototypes, config.heads),
                         (256, 16, 1))
        self.assertEqual(config.channels // config.heads, 256)
        self.assertEqual(config.mu, 0.1)
        recipe = driver.build_recipe(args)
        pcm = recipe["pcm"]
        self.assertEqual((pcm["channels"], pcm["prototypes"], pcm["heads"],
                          pcm["mu"]), (256, 16, 1, 0.1))
        self.assertEqual(pcm["column_policy"], "residual-block-per-check")
        self.assertEqual(pcm["transport_execution_variant"],
                         "residual-block-preconditioned-numerical-homotopy")
        policy = pcm["column_preconditioner_policy"]
        self.assertIn("residual-sign block correction", policy)
        self.assertIn("full original plan, cost and marginals retained", policy)
        self.assertIn("not model dimension reduction", policy)
        self.assertIn("52 bisections", policy)
        budget = recipe["underdetermined_choices"]["sinkhorn_budget"]
        self.assertEqual(budget["column_policy"], "residual-block-per-check")
        self.assertEqual(budget["column_root_updates"], 53)
        self.assertEqual(budget["row_check_updates"], 1)
        self.assertEqual(budget["target_mu"], 0.1)
        self.assertIn("global_tolerance*2/original_columns",
                      budget["group_root_coordinate_rule"])
        self.assertIn("global_tolerance/(2*original_columns)",
                      budget["group_root_coordinate_rule"])
        self.assertIn("scalar-root updates", pcm["sinkhorn_iterations_kind"])

    def test_residual_block_policy_requires_explicit_column_flag(self):
        for argv in (_argv() + ["--column-policy", "residual-block-per-check"],
                     _argv(marginal="energy_n", sinkhorn_iterations="10000",
                           transport_backend="cpu64") + [
                               "--adaptive-sinkhorn", "--epsilon-scaling",
                               "--column-policy", "residual-block-per-check"]):
            with self.subTest(argv=argv):
                args = driver.build_parser().parse_args(argv)
                self.assertEqual(args.column_policy, "residual-block-per-check")
                self.assertFalse(args.column_preconditioner)
                with self.assertRaisesRegex(ValueError,
                                            "column_preconditioner=True"):
                    driver._pcm_config(args)

    def test_bad_column_policy_choice_is_rejected_by_parser(self):
        for value in ("block-every-stage", ""):
            with self.subTest(value=value):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    driver.build_parser().parse_args(_argv(column_policy=value))
                self.assertEqual(error.exception.code, 2)
                message = stderr.getvalue()
                self.assertIn("invalid choice", message)
                self.assertIn("--column-policy", message)
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            driver.build_parser().parse_args(_argv() + ["--column-policy"])
        for policy in ("single-column-once", "residual-block-per-check"):
            args = driver.build_parser().parse_args(_argv(column_policy=policy))
            self.assertEqual(args.column_policy, policy)

    def test_homotopy_rejects_fixed_iterations_and_kernel_floor(self):
        for flags in (["--epsilon-scaling"],
                      ["--adaptive-sinkhorn", "--epsilon-scaling"]):
            args = driver.build_parser().parse_args(_argv() + flags)
            with self.assertRaises(ValueError):
                driver._pcm_config(args)

    def test_invalid_backend_and_interval_are_rejected(self):
        for name in ("transport_backend", "svd_backend"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                driver.build_parser().parse_args(_argv(**{name: "silent-fallback"}))
        for interval in ("0", "-1"):
            args = driver.build_parser().parse_args(_argv(sinkhorn_check_interval=interval))
            with self.assertRaises(ValueError):
                driver._pcm_config(args)


class TrainLoopTests(unittest.TestCase):
    def test_bank_order_query_mask_not_a_model_input_and_record_is_honest(self):
        model = SpyModel()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.jsonl"
            with open(path, "x", encoding="utf-8") as stream:
                records = driver.train_steps(model, iter([_episode(3)]), 1, "cpu",
                                             stream, log_every=1, print_fn=lambda *a, **k: None)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["bank_class_id"], 2)
        self.assertEqual(model.memory_calls, [2])
        self.assertEqual(model.calls[0]["bank_class_id"], 2)
        self.assertNotIn("query_mask", model.calls[0])
        self.assertEqual(lines[0]["status"], "ok")
        self.assertTrue(lines[0]["bank_updated"])
        self.assertEqual(lines[0]["optimizer_steps_completed"], 1)
        self.assertEqual(lines[0]["provenance"]["support_patient_id"], "10")

    def test_finite_state_checked_after_every_step_before_ok_log(self):
        model = SpyModel()
        calls = []

        def checker(_model, _optimizer):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("nonfinite model state")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.jsonl"
            with open(path, "x", encoding="utf-8") as stream, \
                    patch.object(driver, "require_finite_training_state",
                                 side_effect=checker), \
                    self.assertRaisesRegex(RuntimeError, "nonfinite model state"):
                driver.train_steps(model, iter([_episode(2), _episode(3)]), 2, "cpu",
                                   stream, log_every=1, print_fn=lambda *a, **k: None)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        self.assertEqual([line["status"] for line in lines], ["ok", "error"])

    def test_error_json_preserves_nonfinite_diagnostics_and_original_error(self):
        model = SpyModel()
        original_forward = model.forward

        def guarded_forward(*args, **kwargs):
            outputs = original_forward(*args, **kwargs)
            outputs["pcm_diagnostics"] = {
                "shots": [{"log_floor_active": True, "value": float("inf")}],
                "nan": float("nan"),
            }
            return outputs

        model.forward = guarded_forward
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.jsonl"
            with open(path, "x", encoding="utf-8") as stream, \
                    self.assertRaisesRegex(RuntimeError, "log_floor"):
                driver.train_steps(model, iter([_episode(2)]), 1, "cpu",
                                   stream, log_every=1, print_fn=lambda *a, **k: None)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(lines[-1]["status"], "error")
        self.assertIn("log_floor", lines[-1]["error"])
        self.assertIn("inf", lines[-1]["diagnostics_repr"])
        self.assertIn("nan", lines[-1]["diagnostics_repr"])

    def test_nonfinite_loss_fails_before_optimizer_step(self):
        model = SpyModel(loss_be=float("inf"))
        before = model.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.jsonl"
            with open(path, "x", encoding="utf-8") as stream, \
                    self.assertRaises((ValueError, RuntimeError)):
                driver.train_steps(model, iter([_episode(2)]), 1, "cpu",
                                   stream, log_every=1, print_fn=lambda *a, **k: None)
            lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertTrue(torch.equal(model.weight.detach(), before))
        self.assertEqual(model.memory_calls, [])
        self.assertEqual(lines[-1]["status"], "error")

    def test_active_log_floor_fails_before_optimizer_step(self):
        model = SpyModel()
        original_forward = model.forward

        def guarded_forward(*args, **kwargs):
            outputs = original_forward(*args, **kwargs)
            outputs["pcm_diagnostics"] = {"shots": [{"log_floor_active": True}]}
            return outputs

        model.forward = guarded_forward
        before = model.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.jsonl"
            with open(path, "x", encoding="utf-8") as stream, \
                    self.assertRaisesRegex(RuntimeError, "log_floor"):
                driver.train_steps(model, iter([_episode(2)]), 1, "cpu",
                                   stream, log_every=1, print_fn=lambda *a, **k: None)
        self.assertTrue(torch.equal(model.weight.detach(), before))
        self.assertEqual(model.memory_calls, [])


class PublicationTests(unittest.TestCase):
    def test_checkpoint_helper_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "final-model.pt"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                simple._publish_checkpoint({"model": {}}, path)
            self.assertEqual(path.read_bytes(), b"existing")

    def test_json_publication_never_replaces(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                driver._publish_json(path, {"ok": True})
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")


if __name__ == "__main__":
    unittest.main()
