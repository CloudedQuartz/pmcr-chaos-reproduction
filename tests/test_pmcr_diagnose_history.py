"""Pure CPU unit tests for the read-only training-episode gradient audit.

Everything uses tiny synthetic tensors and fake modules on CPU: no CNN, no
XPU, no real CHAOS data, no optimizer, no ``backward``.  Run from the repo
root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_pmcr_diagnose_history.py'
"""

import math
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from pmcr.reproduction.diagnose_history import (
    _assert_native_replay,
    _scan_report,
    _validate_history_identity,
    _validate_native_history_reference,
    _value_digest,
    audit_training_episode,
    gradient_summary,
    main,
    run_history_audit,
)
from pmcr.reproduction.pcm import RealPCM


class GradientSummaryTests(unittest.TestCase):
    def test_directional_derivatives_and_norms(self):
        parameter = nn.Parameter(torch.tensor([0.5, -0.25]))
        original = parameter.detach().clone()
        terms = {
            "ce": -parameter[0],
            "be": 3.0 * parameter[0],
            "dice": 0.25 * parameter[1],
        }
        margins = {
            "foreground": 2.0 * parameter[0] - parameter[1],
            "background": parameter[1] - 2.0 * parameter[0],
        }
        report = gradient_summary(terms, margins, [("p", parameter)])

        self.assertAlmostEqual(report["terms"]["ce"], 1.0)
        self.assertAlmostEqual(report["terms"]["be"], 3.0)
        self.assertAlmostEqual(report["terms"]["dice"], 0.25)
        self.assertAlmostEqual(report["total_norm"], math.hypot(2.0, 0.25))
        self.assertAlmostEqual(report["segmentation_norm"], math.hypot(1.0, 0.25))
        self.assertAlmostEqual(report["be_over_ce_plus_dice"], 3.0 / math.hypot(1.0, 0.25))
        self.assertAlmostEqual(report["cosine_be_segmentation"], -1.0 / math.hypot(1.0, 0.25))
        self.assertAlmostEqual(report["cosine_be_ce"], -1.0)
        self.assertAlmostEqual(report["cosine_be_dice"], 0.0)

        foreground = report["margins"]["foreground"]
        self.assertAlmostEqual(foreground["norm"], math.sqrt(5.0))
        self.assertAlmostEqual(foreground["direction"]["ce"], 2.0)
        self.assertAlmostEqual(foreground["direction"]["be"], -6.0)
        self.assertAlmostEqual(foreground["direction"]["dice"], 0.25)
        self.assertAlmostEqual(foreground["sum_segmentation"], 2.25)
        self.assertAlmostEqual(foreground["total"], -3.75)

        background = report["margins"]["background"]
        self.assertAlmostEqual(background["direction"]["ce"], -2.0)
        self.assertAlmostEqual(background["direction"]["be"], 6.0)
        self.assertAlmostEqual(background["direction"]["dice"], -0.25)
        self.assertAlmostEqual(background["sum_segmentation"], -2.25)
        self.assertAlmostEqual(background["total"], 3.75)

        self.assertIsNone(parameter.grad)
        self.assertTrue(torch.equal(parameter.detach(), original))

    def test_inactive_be_is_none_not_an_artificial_zero_term(self):
        parameter = nn.Parameter(torch.tensor([0.5, -0.25]))
        for be_value in (None, torch.zeros(())):
            with self.subTest(be=repr(be_value)):
                report = gradient_summary(
                    {"ce": -parameter[0], "be": be_value, "dice": 0.25 * parameter[1]},
                    {"foreground": 2.0 * parameter[0] - parameter[1]},
                    [("p", parameter)],
                )
                self.assertIsNone(report["terms"]["be"])
                self.assertIsNone(report["be_over_ce_plus_dice"])
                self.assertIsNone(report["cosine_be_ce"])
                self.assertIsNone(report["margins"]["foreground"]["direction"]["be"])
                self.assertAlmostEqual(report["margins"]["foreground"]["sum_segmentation"], 2.25)
                self.assertAlmostEqual(report["margins"]["foreground"]["total"], 2.25)

    def test_opposing_ce_and_dice_use_norm_of_sum_not_sum_of_norms(self):
        parameter = nn.Parameter(torch.tensor(1.0))
        report = gradient_summary(
            {"ce": parameter, "be": 2 * parameter, "dice": -parameter},
            {"foreground": parameter}, [("p", parameter)],
        )
        self.assertEqual(report["segmentation_norm"], 0.0)
        self.assertIsNone(report["be_over_ce_plus_dice"])
        self.assertEqual(report["total_norm"], 2.0)

    def test_nonfinite_gradient_is_rejected_even_when_loss_is_finite(self):
        parameter = nn.Parameter(torch.tensor(0.0))
        with self.assertRaisesRegex(RuntimeError, "non-finite gradient"):
            gradient_summary({"ce": parameter.sqrt()}, {}, [("p", parameter)])

    def test_groups_reduce_by_prefix_and_exact_name(self):
        left = nn.Parameter(torch.tensor(1.0))
        right = nn.Parameter(torch.tensor(1.0))
        report = gradient_summary(
            {"ce": 2.0 * left}, {}, [("block.left", left), ("head.right", right)],
            groups={"block": "block", "head": ["head.right"]},
        )
        self.assertAlmostEqual(report["groups"]["block"]["terms"]["ce"], 2.0)
        self.assertEqual(report["groups"]["block"]["n_parameters"], 1)
        self.assertAlmostEqual(report["groups"]["head"]["terms"]["ce"], 0.0)
        self.assertAlmostEqual(report["groups"]["head"]["total_norm"], 0.0)


class _FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_conv = nn.Conv2d(1, 1, kernel_size=1)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, images):
        return self.bn(self.local_conv(images))


class _FakeEpisodeModel(nn.Module):
    """Baseline-like model: no PCM, no CRR, logits driven by a real parameter."""

    pcm_enabled = False
    crr_enabled = False

    def __init__(self):
        super().__init__()
        self.encoder = _FakeEncoder()

    def forward(self, support_images, support_masks, query_image,
                support_background_masks=None, compute_alignment=False, *,
                bank_class_id=None, compute_auxiliary=True):
        features = self.encoder(query_image.float())
        logits = torch.cat((torch.zeros_like(features), features), dim=1)
        return {
            "logits": logits,
            "support_features": features,
            "query_features": features,
            "loss_be": features.new_zeros(()),
            "alignment_loss": None,
        }


class _PCMTestModel(nn.Module):
    pcm_enabled = True
    crr_enabled = False

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 4, 1), nn.BatchNorm2d(4))
        self.pcm = RealPCM(channels=4, prototypes=2, numerics="rms_cosine")

    def forward(self, support_images, support_masks, query_image, *,
                bank_class_id=None, compute_auxiliary=True):
        features = self.encoder(torch.cat((support_images, query_image)))
        support, query = features[:1], features[1:]
        return {"logits": query[:, :2], "support_features": support,
                "query_features": query,
                "loss_be": self.pcm(support, query, support_masks)["loss_be"]}


class AuditTrainingEpisodeTests(unittest.TestCase):
    def test_baseline_episode_restores_state_and_reports_plain_data(self):
        model = _FakeEpisodeModel().eval()
        running = {name: buffer.detach().clone()
                   for name, buffer in model.encoder.bn.named_buffers()}
        masks = torch.tensor([[[1, 1, 0, 0], [1, 1, 0, 0],
                               [0, 0, 0, 0], [0, 0, 0, 0]]])
        spec = SimpleNamespace(
            support_images=torch.randn(1, 1, 4, 4),
            support_masks=masks.float(),
            query_image=torch.randn(1, 1, 4, 4),
            query_mask=masks.clone(),
            class_id=2,
            fingerprint="episode-7",
        )
        report = audit_training_episode(model, vars(spec), "cpu")

        self.assertFalse(model.training)
        for name, value in running.items():
            self.assertTrue(torch.equal(model.encoder.bn.get_buffer(name), value))
        for _, parameter in model.named_parameters():
            self.assertIsNone(parameter.grad)
        self.assertIsNone(report["losses"]["be"])
        self.assertIsNotNone(report["margins"]["foreground"])
        self.assertIsNotNone(report["margins"]["background"])
        self.assertIsNone(report["pcm_geometry"])
        checks = report["checks"]
        self.assertTrue(checks["finite"])
        self.assertEqual(checks["tensors"], [])
        self.assertEqual(checks["non_finite"], [])
        self.assertFalse(checks["parameter_grads_created"])
        self.assertTrue(checks["parameter_versions_unchanged"])
        self.assertTrue(checks["bn_restored"])
        self.assertTrue(checks["crr_unchanged"])
        self.assertIsNone(checks["pcm_be_match_abs_diff"])
        self.assertEqual(_scan_report(report)["tensors"], [])


    def test_autograd_failure_still_restores_bn_flags_and_persistent_state(self):
        model = _FakeEpisodeModel().eval()
        before = _value_digest(model.state_dict())
        masks = torch.tensor([[[0, 1], [0, 1]]])
        spec = {"support_images": torch.randn(1, 1, 2, 2),
                "support_masks": masks.float(), "query_image": torch.randn(1, 1, 2, 2),
                "query_mask": masks, "class_id": 1, "fingerprint": "failure-episode"}
        with (
            mock.patch("pmcr.reproduction.diagnose_history.gradient_summary",
                       side_effect=RuntimeError("autograd audit failed")),
            self.assertRaisesRegex(RuntimeError, "autograd audit failed"),
        ):
            audit_training_episode(model, spec, "cpu")
        self.assertFalse(model.training)
        self.assertEqual(_value_digest(model.state_dict()), before)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))


    def test_be_decomposition_replays_native_forward_and_leaves_graph_for_native_gradients(self):
        torch.manual_seed(12)
        model = _PCMTestModel().eval()
        masks = torch.tensor([[[1, 1, 0, 0], [1, 1, 0, 0],
                               [0, 0, 0, 0], [0, 0, 0, 0]]])
        spec = {"support_images": torch.randn(1, 1, 4, 4),
                "support_masks": masks.float(), "query_image": torch.randn(1, 1, 4, 4),
                "query_mask": masks, "class_id": 1, "fingerprint": "pcm-integration"}
        before = _value_digest(model.state_dict())
        native = audit_training_episode(model, spec, "cpu")
        result = audit_training_episode(model, spec, "cpu", decompose_pcm=True)
        for field in ("losses", "margins", "metrics", "gradients"):
            _assert_native_replay(result[field], native[field], field)
        decomposition = result["be_decomposition"]
        self.assertTrue(decomposition["checks"]["gradient_additivity"]["ok"])
        self.assertTrue(decomposition["checks"]["scalar_additivity"]["ok"])
        self.assertEqual(set(decomposition["components"]), {"reference", "coupled", "cross"})
        self.assertEqual(_value_digest(model.state_dict()), before)
        self.assertFalse(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertNotIn("_sinkhorn", vars(model.pcm))
        self.assertNotIn("_pixel_bases", vars(model.pcm))

    def test_decomposition_rejects_baseline_before_forward(self):
        model = _FakeEpisodeModel().eval()
        masks = torch.tensor([[[0, 1], [0, 1]]])
        spec = {"support_images": torch.zeros(1, 1, 2, 2),
                "support_masks": masks.float(), "query_image": torch.zeros(1, 1, 2, 2),
                "query_mask": masks, "class_id": 1, "fingerprint": "baseline-rejection"}
        with self.assertRaisesRegex(ValueError, "active PCM"):
            audit_training_episode(model, spec, "cpu", decompose_pcm=True)
        self.assertFalse(model.training)


class NativeReplayTests(unittest.TestCase):
    def test_replay_checks_counts_and_keys_exactly_but_float_tolerance(self):
        expected = {"tp": 4, "dice": 0.5, "be": None, "ok": True}
        _assert_native_replay({**expected, "dice": 0.500001}, expected)
        for changed in ({**expected, "tp": 4.0}, {**expected, "tp": 5},
                        {**expected, "dice": 0.6}, {**expected, "dice": float("nan")},
                        {**expected, "extra": 1}, {**expected, "be": 0.0}):
            with self.assertRaisesRegex(RuntimeError, "native replay"):
                _assert_native_replay(changed, expected)

    def test_decomposition_flags_must_be_paired_before_file_or_device_access(self):
        for decompose_pcm, history_reference in ((True, None), (False, "unused")):
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                run_history_audit(None, None, None, "cpu", decompose_pcm=decompose_pcm,
                                  history_reference=history_reference)

    def test_cli_passes_only_explicit_decomposition_and_history_reference(self):
        with (
            mock.patch("pmcr.reproduction.diagnose_history.run_history_audit",
                       return_value={"checks": {"ok": True}}) as run,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(main(["--experiment-spec", "spec", "--reference-report", "ref",
                                   "--output-dir", "out", "--decompose-pcm",
                                   "--history-reference", "history"]), 0)
        run.assert_called_once_with("spec", "ref", "out", "xpu",
                                    decompose_pcm=True, history_reference="history")

    def test_native_reference_guards_source_checkpoints_inputs_and_success(self):
        common = {"seed": 1234}
        specs = [{"fingerprint": "episode"}]
        checkpoints = {"checkpoint": "sha"}
        runtime = {"/source/model.py": "math", "/source/diagnose_history.py": "new-harness"}
        reference: dict = {
            "kind": "pmcr-native-training-history-gradient-diagnostic", "common_config": common,
            "experiment_spec": {"sha256": "spec"}, "scope": {"model_forwards": 36},
            "checks": {"ok": True}, "checkpoint_sha256": checkpoints,
            "sampler": {"tensors_sha256": "frozen", "fingerprints": ["episode"]},
            "runtime_source_sha256": {**runtime, "/source/diagnose_history.py": "old-harness"},
            "initial_encoder_sha256": {"baseline_001": "same", "pcm_101": "same"},
        }
        with mock.patch("pmcr.reproduction.diagnose_history.sampler_tensors_hash", return_value="frozen"):
            _validate_native_history_reference(reference, common, "spec", checkpoints, runtime, specs)
            for field, value in (("checks", {"ok": False}), ("checkpoint_sha256", {}),
                                 ("sampler", {}), ("scope", {"model_forwards": 18}),
                                 ("runtime_source_sha256", {"/source/model.py": "changed"}),
                                 ("initial_encoder_sha256", {"pcm_101": "different"})):
                with self.assertRaises(ValueError):
                    _validate_native_history_reference({**reference, field: value}, common,
                                                       "spec", checkpoints, runtime, specs)


class HistoryIdentityTests(unittest.TestCase):
    def test_all_predefined_stages_and_arms_accept_exact_native_identity(self):
        common = {"seed": 1234, "ssl_init_sha256": "a" * 64}
        payload = {"source_sha256": "a" * 64, "episode_hash": "b" * 64,
                   "gradient_convention": "finite-check-before-step-no-clip"}
        for name, arm in (("baseline_001", "baseline"), ("pcm_101", "pcm")):
            for step in (0, 100, 2000):
                config = {"arm": arm, "global_step": step, "seed": 1234, "shots": 1,
                          "checkpoint_config": {"dice_enabled": True, "steps": 2000,
                                                "device": "xpu"}}
                _validate_history_identity(payload, config, name, step, common)
                for key, wrong in (("arm", "both"), ("global_step", 17),
                                   ("seed", 0), ("shots", 2)):
                    bad = {**config, key: wrong}
                    with (
                        self.subTest(name=name, step=step, key=key),
                        self.assertRaisesRegex(ValueError, "identity mismatch"),
                    ):
                        _validate_history_identity(payload, bad, name, step, common)
                for key, wrong in (("dice_enabled", False), ("steps", 3000),
                                   ("device", "cpu")):
                    bad = deepcopy(config)
                    bad["checkpoint_config"][key] = wrong
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        _validate_history_identity(payload, bad, name, step, common)
                for key in ("source_sha256", "episode_hash", "gradient_convention"):
                    bad_payload = {**payload, key: "wrong"}
                    with self.assertRaises(ValueError):
                        _validate_history_identity(bad_payload, config, name, step, common)
        with self.assertRaisesRegex(ValueError, "outside the predefined"):
            _validate_history_identity({}, {}, "full_111", 2000, common)

    def test_content_digest_detects_tensor_and_rng_payload_changes(self):
        value = {"weight": torch.tensor([1., 2.]), "rng": [1, "state", {"counter": 4}]}
        self.assertEqual(_value_digest(value), _value_digest(deepcopy(value)))
        changed = deepcopy(value)
        changed["weight"][0] += 1
        self.assertNotEqual(_value_digest(value), _value_digest(changed))
        changed = deepcopy(value)
        changed["rng"][2]["counter"] += 1
        self.assertNotEqual(_value_digest(value), _value_digest(changed))


if __name__ == "__main__":
    unittest.main()
