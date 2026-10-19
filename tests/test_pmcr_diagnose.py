"""Pure/mocked CPU unit tests for the frozen PMCR read-only diagnostic.

Everything runs on CPU with tiny synthetic tensors, small fake modules and no
CNN/XPU/model checkpoints; no helper here calls ``resolve_device`` or touches
the real CHAOS data.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_pmcr_diagnose.py'
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import torch
from torch import nn

from pmcr.reproduction.diagnose import (
    JOINT_MODE,
    MODES,
    _VolumeGuard,
    _completion_interactions,
    _run_mode,
    _validate_completion_reference,
    _validate_spec,
    check_output_dir,
    crr_state_hash,
    evaluate_model,
    feature_separation,
    foreground_metrics,
    hash_paths,
    reconstruct_geometry,
    restore_state,
    run_pcm_geometry,
    sampler_tensors_hash,
    select_two_per_class,
    set_forward_mode,
    snapshot_state,
    validate_episodes,
)
from pmcr.reproduction.pcm import RealPCM


class ForegroundMetricTests(unittest.TestCase):
    def test_counts_dice_and_probabilities(self):
        predicted = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        target = torch.tensor([[1, 0], [1, 0]], dtype=torch.int64)
        logits = torch.stack([(1 - predicted) * 10.0, predicted * 10.0]).unsqueeze(0)
        metrics = foreground_metrics(logits, target.unsqueeze(0))
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 1))
        self.assertAlmostEqual(metrics["dice"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["target_fg_fraction"], 0.5)
        self.assertAlmostEqual(metrics["predicted_fg_fraction"], 0.5)
        self.assertIsNotNone(metrics["mean_p_fg_foreground"])
        self.assertIsNotNone(metrics["mean_p_fg_background"])
        self.assertGreater(metrics["cross_entropy_over_classes"], 0.0)
        self.assertGreaterEqual(metrics["global_soft_dice"], 0.0)

    def test_empty_target_is_degenerate_not_a_crash(self):
        logits = torch.zeros(1, 2, 2, 2)
        mask = torch.zeros(1, 2, 2, dtype=torch.int64)
        metrics = foreground_metrics(logits, mask)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (0, 0, 0))
        self.assertEqual(metrics["dice"], 1.0)
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["mean_p_fg_foreground"])


class FeatureGeometryTests(unittest.TestCase):
    def test_separation_and_norms(self):
        torch.manual_seed(0)
        features = torch.randn(1, 8, 2, 2)
        mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
        result = feature_separation(features, mask)
        self.assertEqual(result["fg_count"], 2)
        self.assertEqual(result["bg_count"], 2)
        self.assertIsNotNone(result["mean_vector_cosine"])
        self.assertAlmostEqual(result["cosine_separation"], 1.0 - result["mean_vector_cosine"])

    def test_capture_reconstructs_the_actual_be(self):
        torch.manual_seed(0)
        pcm = RealPCM(channels=256, prototypes=16)
        support = torch.randn(1, 256, 4, 4)
        query = torch.randn(1, 256, 4, 4)
        mask = torch.zeros(1, 32, 32)
        mask[:, :16, :] = 1.0
        geometry = run_pcm_geometry(pcm, support, query, mask)
        self.assertEqual(geometry["bases_calls"], 1)
        self.assertEqual(geometry["sinkhorn_calls"], 1)
        self.assertGreaterEqual(geometry["rank"], 1)
        self.assertGreaterEqual(geometry["effective_s"], 1)
        self.assertLess(geometry["be_match_abs_diff"], 1e-3)
        self.assertGreater(geometry["weighted_total_mass"], 0.0)
        self.assertGreaterEqual(geometry["top_singular_energy"], 0.0)

    def test_reconstruct_requires_a_capture(self):
        torch.manual_seed(0)
        pcm = RealPCM(channels=256, prototypes=16)
        support = torch.randn(1, 256, 4, 4)
        query = torch.randn(1, 256, 4, 4)
        mask = torch.zeros(1, 32, 32)
        mask[:, :16, :] = 1.0
        with self.assertRaises(RuntimeError):
            reconstruct_geometry(pcm, support, query, mask, {})


class _ClassSampler:
    def __init__(self, classes):
        self._classes = list(classes)
        self._index = 0

    def sample(self):
        class_id = self._classes[self._index % len(self._classes)]
        self._index += 1
        return SimpleNamespace(class_id=class_id)


class _FakeEpisode:
    def __init__(self, class_id, support, query):
        self.class_id = class_id
        self.provenance = SimpleNamespace(support_patient_id=support, query_patient_id=query)


class EpisodeSelectionTests(unittest.TestCase):
    def test_selects_exactly_two_per_class(self):
        sampler = _ClassSampler([1, 1, 1, 3, 3, 4, 4, 2])
        selected = select_two_per_class(sampler, (1, 3, 4))
        self.assertEqual([episode.class_id for episode in selected], [1, 1, 3, 3, 4, 4])

    def test_missing_class_raises(self):
        with self.assertRaises(RuntimeError):
            select_two_per_class(_ClassSampler([1, 3]), (1, 3, 4), max_attempts=8)

    def test_validate_rejects_held_and_same_patient(self):
        train = ("5", "6", "7")
        held = ("2",)
        validate_episodes([_FakeEpisode(1, "5", "6")], train, held)
        with self.assertRaises(ValueError):
            validate_episodes([_FakeEpisode(1, "5", "5")], train, held)
        with self.assertRaises(ValueError):
            validate_episodes([_FakeEpisode(1, "5", "2")], train, held)
        with self.assertRaises(ValueError):
            validate_episodes([_FakeEpisode(1, "5", "99")], train, held)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(2)
        self.classifier = nn.Sequential(nn.ReLU())


class _CRR(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("memory", torch.zeros(2, 2, 3))
        self.register_buffer("valid", torch.zeros(2, 2, dtype=torch.bool))
        self._generator = torch.Generator()
        self._generator.manual_seed(7)


class _StateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(2)
        self.classifier = nn.Sequential(nn.ReLU())
        self.crr = _CRR()


class ForwardModeTests(unittest.TestCase):
    def test_bn_mode_changes_only_batchnorm(self):
        model = _Tiny()
        set_forward_mode(model, "bn_batch_stats")
        self.assertTrue(model.bn.training)
        self.assertFalse(model.classifier.training)

    def test_pooling_mode_keeps_bn_frozen(self):
        model = _Tiny()
        set_forward_mode(model, "alp_train_pooling")
        self.assertTrue(model.classifier.training)
        self.assertFalse(model.bn.training)

    def test_joint_mode_changes_only_bn_and_classifier(self):
        model = _Tiny()
        set_forward_mode(model, JOINT_MODE)
        self.assertFalse(model.training)
        self.assertTrue(model.bn.training)
        self.assertTrue(model.classifier.training)

    def test_eval_mode_restores_everything(self):
        model = _Tiny()
        model.train()
        set_forward_mode(model, "eval_bn_stored")
        self.assertFalse(model.bn.training)
        self.assertFalse(model.classifier.training)


class StateRestorationTests(unittest.TestCase):
    def test_state_restored_even_after_an_exception(self):
        model = _StateModel()
        running_before = cast(torch.Tensor, model.bn.running_mean).clone()
        state = snapshot_state(model)
        hash_before = crr_state_hash(model)

        try:
            set_forward_mode(model, "bn_batch_stats")
            model.bn(torch.randn(4, 2, 3, 3))
            raise RuntimeError("boom")
        except RuntimeError:
            restore_state(model, state)

        self.assertEqual(model.bn.training, state["training"]["bn"])
        self.assertTrue(torch.equal(cast(torch.Tensor, model.bn.running_mean), running_before))
        self.assertTrue(torch.equal(cast(torch.Tensor, model.crr.memory), torch.zeros(2, 2, 3)))
        self.assertEqual(crr_state_hash(model), hash_before)


    def test_bank_mutation_is_rejected_not_hidden_by_restoration(self):
        model = _StateModel()
        state = snapshot_state(model)
        cast(torch.Tensor, model.crr.memory).add_(1.0)
        with self.assertRaisesRegex(RuntimeError, "CRR memory"):
            restore_state(model, state)
        self.assertTrue(torch.equal(cast(torch.Tensor, model.crr.memory),
                                    torch.ones(2, 2, 3)))

    def test_rng_mutation_is_rejected(self):
        model = _StateModel()
        state = snapshot_state(model)
        torch.rand(1, generator=model.crr._generator)
        with self.assertRaisesRegex(RuntimeError, "private RNG"):
            restore_state(model, state)


class _DiagnosticBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer4 = nn.ModuleList([
            nn.Sequential(nn.Conv2d(256, 256, 1), nn.BatchNorm2d(256))
        ])


class _DiagnosticEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_conv = nn.Conv2d(3, 256, 1, bias=False)
        self.backbone = _DiagnosticBackbone()


class _DiagnosticModel(nn.Module):
    """Tiny CPU encoder with production gradient-target names and the real PCM."""

    def __init__(self):
        super().__init__()
        self.encoder = _DiagnosticEncoder()
        self.classifier = nn.Conv2d(256, 2, 1)
        self.pcm = RealPCM(channels=256, prototypes=16)
        self.crr = _CRR()

    def forward(self, support, support_masks, query, **kwargs):
        features = torch.nn.functional.adaptive_avg_pool2d(torch.cat((support, query)), (4, 4))
        features = self.encoder.local_conv(features)
        features = self.encoder.backbone.layer4[0](features)
        logits = torch.nn.functional.interpolate(self.classifier(features[1:]), (32, 32))
        return {"support_features": features[:1], "query_features": features[1:],
                "refined_query_features": features[1:], "logits": logits}


class DiagnosticIntegrationTests(unittest.TestCase):
    def test_actual_modes_geometry_and_component_gradients_are_readonly(self):
        torch.manual_seed(1234)
        model = _DiagnosticModel()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        modes_before = {name: module.training for name, module in model.named_modules()}
        mask = torch.zeros(1, 32, 32, dtype=torch.long)
        mask[:, :16] = 1
        spec = {"support_images": torch.randn(1, 3, 32, 32), "support_masks": mask.float(),
                "query_image": torch.randn(1, 3, 32, 32), "query_mask": mask,
                "class_id": 1, "provenance": {}, "fingerprint": "tiny-cpu-fixture"}
        with mock.patch.object(model.pcm, "_pixel_bases", wraps=model.pcm._pixel_bases) as bases:
            report = evaluate_model(model, [spec], torch.device("cpu"), want_grad=True)
            self.assertEqual(bases.call_count, 4)
        result = report["episodes"][0]
        self.assertEqual(len(result["modes"]), 3)
        self.assertEqual(result["gradients"]["mode"], "eval_bn_stored")
        joint = evaluate_model(model, [spec], torch.device("cpu"), want_grad=False,
                               modes=(JOINT_MODE,))["episodes"][0]
        self.assertEqual(set(joint["modes"]), {JOINT_MODE})
        self.assertNotIn("gradients", joint)
        for group in ("shared_encoder_projection", "final_resnet_block"):
            self.assertGreater(result["gradients"][group]["ce_norm"], 0.0)
            self.assertGreater(result["gradients"][group]["be_norm"], 0.0)
            self.assertGreater(result["gradients"][group]["dice_norm"], 0.0)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertEqual({name: module.training for name, module in model.named_modules()},
                         modes_before)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_mode_restores_bn_and_flags_when_representation_fails(self):
        model = _DiagnosticModel()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        modes_before = {name: module.training for name, module in model.named_modules()}
        mask = torch.zeros(1, 32, 32, dtype=torch.long)
        mask[:, :16] = 1
        with (mock.patch("pmcr.reproduction.diagnose._representation",
                         side_effect=RuntimeError("injected probe failure")),
              self.assertRaisesRegex(RuntimeError, "injected probe failure")):
            _run_mode(model, torch.randn(1, 3, 32, 32), mask.float(),
                      torch.randn(1, 3, 32, 32), mask, 0, "bn_batch_stats")
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertEqual({name: module.training for name, module in model.named_modules()},
                         modes_before)

    def test_spec_restricts_scope_before_loading_models(self):
        common = {"processed": "fixture", "ssl_init": "fixture.pt", "fold": 0,
                  "novel_class": 2, "setting": 1, "seed": 1234, "shots": 1,
                  "steps": 2000, "device": "xpu", "ssl_init_sha256": "a" * 64,
                  "dataset_manifest_sha256": "b" * 64}
        self.assertEqual(_validate_spec({"common": common}), common)
        for key, value in (("fold", 1), ("novel_class", 3), ("setting", 2),
                           ("shots", 2), ("device", "cpu"), ("steps", 100)):
            with self.assertRaisesRegex(ValueError, "authorization"):
                _validate_spec({"common": {**common, key: value}})


class ModeCompletionTests(unittest.TestCase):
    def test_paired_interaction_arithmetic(self):
        old = {"fingerprint": "paired", "class_id": 1,
               "modes": {m: {"metrics": {"dice": d}}
                         for m, d in zip(MODES, (0.2, 0.4, 0.3), strict=True)}}
        new = {"fingerprint": "paired", "class_id": 1,
               "modes": {JOINT_MODE: {"metrics": {"dice": 0.8}}}}
        reference = {"models": {"fixture": {"result": {"episodes": [old]}}}}
        models = {"fixture": {"result": {"episodes": [new]}}}
        result = _completion_interactions(reference, models)["fixture"]
        self.assertAlmostEqual(result["mean_interaction_dice"], 0.3)
        self.assertAlmostEqual(result["mean_dice_by_mode"][JOINT_MODE], 0.8)
        new["fingerprint"] = "not-paired"
        with self.assertRaisesRegex(ValueError, "unpaired"):
            _completion_interactions(reference, models)

    def test_completion_checks_source_checkpoints_and_identical_tensors(self):
        specs = [{"fingerprint": f"f{i}", **{key: torch.ones(1) * i for key in
                  ("support_images", "support_masks", "query_image", "query_mask")}}
                 for i in range(6)]
        common = {"fixture": True}
        checkpoints = {name: Path(name + ".pt")
                       for name in ("initial_ssl", "baseline_001", "full_111")}
        shas = {str(path): "pinned-checkpoint" for path in checkpoints.values()}
        sources = {"/source/pcm.py": "pinned-source", "/source/diagnose.py": "new-harness"}
        reference = {
            "kind": "pmcr-frozen-readonly-xpu-diagnostic", "common_config": common,
            "experiment_spec_sha256": "spec-sha", "scope": {"forwards": list(MODES)},
            "checks": {"passed": True},
            "sampler": {"tensors_sha256": sampler_tensors_hash(specs),
                        "fingerprints": [s["fingerprint"] for s in specs]},
            "core_source_sha256": {**sources, "/source/diagnose.py": "original-harness"},
            "checkpoints": {name: {"sha256": shas[str(path)]}
                            for name, path in checkpoints.items()},
            "models": {name: {"result": {"episodes": [
                {"fingerprint": s["fingerprint"]} for s in specs]}} for name in checkpoints},
        }
        _validate_completion_reference(reference, common, "spec-sha", checkpoints,
                                       shas, sources, specs)
        with self.assertRaisesRegex(ValueError, "production source"):
            _validate_completion_reference(reference, common, "spec-sha", checkpoints,
                                           shas, {**sources, "/source/pcm.py": "changed"}, specs)
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            _validate_completion_reference(reference, common, "spec-sha", checkpoints,
                                           {**shas, "full_111.pt": "changed"}, sources, specs)
        specs[0]["query_mask"].add_(1)
        with self.assertRaisesRegex(ValueError, "tensors/fingerprints"):
            _validate_completion_reference(reference, common, "spec-sha", checkpoints,
                                           shas, sources, specs)


class OutputGuardTests(unittest.TestCase):
    def test_fresh_directory_created_and_nonempty_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "out"
            self.assertEqual(check_output_dir(fresh), fresh)
            self.assertTrue(fresh.is_dir())
            (fresh / "report.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                check_output_dir(fresh)

    def test_existing_empty_directory_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            check_output_dir(Path(tmp))

    def test_symlinked_directory_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real"
            real.mkdir()
            link = Path(tmp) / "link"
            link.symlink_to(real)
            with self.assertRaises(FileExistsError):
                check_output_dir(link)


class HashAndVolumeGuardTests(unittest.TestCase):
    def test_hash_paths_detects_input_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            path.write_text("a")
            before = hash_paths([path])
            path.write_text("b")
            self.assertNotEqual(hash_paths([path]), before)

    def test_volume_guard_blocks_held_reads(self):
        class _Volumes:
            patient_ids = ("1", "2")

            def get(self, patient_id):
                return {"patient_id": patient_id}

        guard = _VolumeGuard(_Volumes(), ("2",))
        self.assertEqual(guard.get("1")["patient_id"], "1")
        with self.assertRaises(AssertionError):
            guard.get("2")
        with self.assertRaises(AssertionError):
            guard.assert_no_held()


if __name__ == "__main__":
    unittest.main()
