"""CPU contract tests for the new PMCR CLI, checkpoint restore and GT sampler.

Everything here runs on CPU with tiny synthetic fixtures (``TinyEncoder`` and
in-memory corner volumes); the real COCO/CHAOS data, the XPU stack and any
network access are never touched.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_pmcr_cli.py' -v
"""

import json
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from pmcr.encoder import TinyEncoder
from pmcr.reproduction import fit
from pmcr.reproduction.__main__ import (
    _training_config,
    build_parser,
    load_pmcr_evaluation_model,
    resolve_pmcr_evaluation_config,
    run_evaluate_pmcr,
    run_fit,
)
from pmcr.reproduction.ablation_model import MODEL_RECIPE, PMCRALPNet
from pmcr.reproduction.episodes import SupervisedEpisodes
from pmcr.reproduction.protocol import leave_one_organ_classes, patient_split
from pmcr.reproduction.train import _dataset_sha256, _sha256_file

SEED = 1234
CHANNELS = 8
FEATURE = (4, 4)
PATIENT_IDS = tuple(str(index) for index in range(1, 21))


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


class _MiniVolumes:
    """Minimal ``ChaosVolumes``-shaped accessor over in-memory volumes."""

    def __init__(self, volumes):
        self._volumes = {str(key): value for key, value in volumes.items()}

    @property
    def patient_ids(self):
        return tuple(self._volumes)

    def get(self, patient_id):
        return self._volumes[str(patient_id)]


class _IdentityView:
    """Deterministic augmenter double returning fresh copies, touching no state."""

    def view(self, rng, image, mask):
        return (
            np.array(image, dtype=np.float32, copy=True),
            np.array(mask, dtype=np.uint8, copy=True),
        )


def _corner_volume(seed, *, size=16, z=6, with_class4=True):
    """Image/label where every GT class sits in a disjoint foreground corner."""
    rng = np.random.RandomState(seed)
    image = rng.rand(z, size, size).astype(np.float32)
    label = np.zeros((z, size, size), np.uint8)
    label[:, 0:4, 0:4] = 1
    label[:, 0:4, size - 4:size] = 2
    label[:, size - 4:size, 0:4] = 3
    if with_class4:
        label[:, size - 4:size, size - 4:size] = 4
    return {"image": image, "label": label}


def _volumes(*, class4_ids=None):
    """20 patients; class 4 is present for every patient unless ``class4_ids`` is set."""
    volumes = {}
    for patient_id in PATIENT_IDS:
        with_class4 = class4_ids is None or patient_id in class4_ids
        volumes[patient_id] = _corner_volume(int(patient_id), with_class4=with_class4)
    return _MiniVolumes(volumes)


def _processed(root):
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "manifest.json").write_text(
        json.dumps({"files": ["synthetic"]}), encoding="utf-8"
    )
    return processed


def _config(root, **overrides):
    override = overrides.pop("processed", None)
    processed = _processed(root) if override is None else Path(override)
    config = fit.PMCRConfig(
        processed=str(processed),
        run_dir=str(root / "run"),
        ssl_init=str(root / "source.pt"),
        weights=None,
        fold=0,
        novel_class=2,
        setting=1,
        steps=2000,
        seed=SEED,
        device="cpu",
        arm="both",
        dice_enabled=True,
        shots=1,
        resume=None,
        snapshot_every=100,
        log_every=100,
    )
    return replace(config, **overrides) if overrides else config


def _protocol(config):
    train_classes, test_classes = leave_one_organ_classes(config.novel_class)
    split = patient_split(PATIENT_IDS, config.fold)
    return {
        "fold": config.fold,
        "novel_class": config.novel_class,
        "setting": config.setting_number,
        "train_classes": list(train_classes),
        "test_classes": list(test_classes),
        "split": {
            "train_ids": list(split["train_ids"]),
            "query_ids": list(split["query_ids"]),
            "support_id": split["support_id"],
        },
    }


def _model_recipe(config):
    return {
        **MODEL_RECIPE,
        "channels": 256,
        "pcm_numerics": fit.PCM_NUMERICS,
        "arm": config.arm,
        "pcm_enabled": config.arm in ("pcm", "both"),
        "crr_enabled": config.arm in ("crr", "both"),
        "dice_enabled": config.dice_enabled,
        "shots": config.shots,
    }


def _built_model(config, *, seed=None):
    model = PMCRALPNet(
        TinyEncoder(CHANNELS),
        arm=config.arm,
        channels=CHANNELS,
        feature_size=FEATURE,
        pcm_numerics=fit.PCM_NUMERICS,
        seed=config.seed if seed is None else seed,
        shots=config.shots,
    )
    # Advance the private CRR generator so restoration is not trivially a fresh seed.
    torch.rand(5, generator=model.crr._generator)
    return model


def _payload(root, config, *, model_state=None):
    return {
        "format": fit.PMCR_CHECKPOINT_FORMAT,
        "config": asdict(config),
        "protocol": _protocol(config),
        "model_recipe": _model_recipe(config),
        "pcm_numerics": fit.PCM_NUMERICS,
        "model": _built_model(config).state_dict() if model_state is None else model_state,
        "global_step": 7,
        "source": {"kind": "ssl-init", "coco_sha256": None, "global_step": 0},
        "dataset_manifest_sha256": _dataset_sha256(Path(config.processed)),
        "episode_hash": "pmcr-test-episode-hash",
    }


def _fresh_factory(config, *, seed=999, calls=None):
    def factory(weights_path, device):
        if calls is not None:
            calls.append((weights_path, str(device)))
        return _built_model(config, seed=seed)

    return factory


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------


class PMCRParserTests(unittest.TestCase):
    def test_fit_parser_defaults_evaluate_defaults_and_source_exclusivity(self):
        parser = build_parser()
        args = parser.parse_args(["fit", "--run-dir", "run", "--ssl-init", "s.pt"])
        self.assertEqual(args.arm, "both")
        self.assertEqual(args.steps, 2000)
        self.assertEqual(args.novel_class, 2)
        self.assertEqual(args.setting, 1)
        self.assertEqual(args.shots, 1)
        self.assertEqual(args.device, "xpu")
        self.assertFalse(args.no_dice)

        weights = parser.parse_args(["fit", "--run-dir", "run", "--weights", "w.pth"])
        self.assertEqual(weights.weights, "w.pth")
        self.assertIsNone(weights.ssl_init)
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser.parse_args(
                ["fit", "--run-dir", "run", "--ssl-init", "s.pt", "--weights", "w.pth"]
            )
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser.parse_args(["fit", "--run-dir", "run"])

        evaluate = parser.parse_args(["evaluate-pmcr", "--checkpoint", "c.pt"])
        self.assertIsNone(evaluate.fold)
        self.assertIsNone(evaluate.novel_class)
        self.assertIsNone(evaluate.setting)
        self.assertIsNone(evaluate.output_dir)
        self.assertEqual(evaluate.device, "xpu")

    def test_fit_no_dice_is_explicit_and_disables_dice(self):
        parser = build_parser()
        args = parser.parse_args(
            ["fit", "--run-dir", "run", "--ssl-init", "s.pt", "--no-dice", "--shots", "1"]
        )
        self.assertTrue(args.no_dice)
        captured = {}

        def fake_train(config):
            captured["config"] = config
            return {}

        with mock.patch("pmcr.reproduction.fit.train", fake_train):
            run_fit(args)
        self.assertFalse(captured["config"].dice_enabled)
        self.assertEqual(captured["config"].shots, 1)
        self.assertTrue(captured["config"].dice_enabled is False)

    def test_legacy_novel_class_is_forwarded_to_training_config(self):
        parser = build_parser()
        plain = parser.parse_args(["train", "--weights", "w.pth", "--run-dir", "r"])
        self.assertIsNone(_training_config(plain).novel_class)
        organ = parser.parse_args(
            ["train", "--weights", "w.pth", "--run-dir", "r", "--novel-class", "3"]
        )
        self.assertEqual(_training_config(organ).novel_class, 3)
        evaluate = parser.parse_args(["evaluate", "--checkpoint", "c.pt", "--novel-class", "2"])
        self.assertEqual(evaluate.novel_class, 2)


# ---------------------------------------------------------------------------
# evaluation config resolution
# ---------------------------------------------------------------------------


class PMCREvaluationConfigTests(unittest.TestCase):
    def test_resolve_returns_declared_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root)
            resolved = resolve_pmcr_evaluation_config(_payload(root, config))
            self.assertEqual(resolved["fold"], 0)
            self.assertEqual(resolved["novel_class"], 2)
            self.assertEqual(resolved["setting"], 1)
            self.assertEqual(resolved["arm"], "both")
            self.assertEqual(resolved["shots"], 1)
            self.assertEqual(resolved["seed"], SEED)
            self.assertEqual(resolved["global_step"], 7)

    def test_resolve_rejects_incompatible_recipe_and_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root)

            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(_payload(root, config), fold=1)
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(_payload(root, config), novel_class=3)
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(_payload(root, config), setting=2)

            bad_protocol = _payload(root, config)
            bad_protocol["protocol"] = dict(bad_protocol["protocol"])
            bad_protocol["protocol"]["fold"] = 1
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(bad_protocol)

            bad_classes = _payload(root, config)
            bad_classes["protocol"] = dict(bad_classes["protocol"])
            bad_classes["protocol"]["test_classes"] = [3]
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(bad_classes)

            bad_recipe = _payload(root, config)
            bad_recipe["model_recipe"] = dict(bad_recipe["model_recipe"])
            bad_recipe["model_recipe"]["pcm_enabled"] = False
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(bad_recipe)

            missing_recipe_key = _payload(root, config)
            missing_recipe_key["model_recipe"] = dict(missing_recipe_key["model_recipe"])
            missing_recipe_key["model_recipe"].pop("version")
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(missing_recipe_key)

            bad_numerics = _payload(root, config)
            bad_numerics["pcm_numerics"] = "raw"
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(bad_numerics)

            multi_shot = _config(root, shots=3, run_dir=str(root / "run3"))
            with self.assertRaises(ValueError):
                resolve_pmcr_evaluation_config(_payload(root, multi_shot))


# ---------------------------------------------------------------------------
# strict full-state restoration
# ---------------------------------------------------------------------------


class PMCREvaluationModelTests(unittest.TestCase):
    def test_load_restores_full_state_read_only_and_in_eval_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root)
            source = _built_model(config)
            state = source.state_dict()
            saved_generator = state["crr._extra_state"]["rng_state"].tolist()
            checkpoint = root / "checkpoint.pt"
            torch.save(_payload(root, config, model_state=state), checkpoint)
            before = _sha256_file(checkpoint)

            calls = []
            model, resolved = load_pmcr_evaluation_model(
                checkpoint,
                processed=str(Path(config.processed)),
                model_factory=_fresh_factory(config, calls=calls),
            )

            self.assertEqual(_sha256_file(checkpoint), before)
            self.assertEqual(calls, [(None, "cpu")])
            self.assertFalse(model.training)
            for module in model.modules():
                self.assertFalse(module.training)

            restored = model.state_dict()
            self.assertEqual(
                restored["crr._extra_state"]["rng_state"].tolist(), saved_generator
            )
            self.assertEqual(set(restored), set(state))
            self.assertIn("crr._extra_state", restored)
            for key, value in state.items():
                if key == "crr._extra_state":
                    self.assertEqual(
                        restored[key]["rng_state"].tolist(), value["rng_state"].tolist()
                    )
                else:
                    self.assertTrue(torch.equal(restored[key], value), key)

            self.assertEqual(resolved["arm"], "both")
            self.assertEqual(resolved["shots"], 1)
            self.assertEqual(resolved["global_step"], 7)

    def test_load_rejects_missing_and_extra_model_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root)
            state = _built_model(config).state_dict()
            factory = _fresh_factory(config)

            missing = dict(state)
            missing.pop("crr._extra_state")
            missing_path = root / "missing.pt"
            torch.save({**_payload(root, config), "model": missing}, missing_path)
            with self.assertRaises(RuntimeError):
                load_pmcr_evaluation_model(missing_path, model_factory=factory)

            extra = dict(state)
            extra["unexpected.weight"] = torch.zeros(1)
            extra_path = root / "extra.pt"
            torch.save({**_payload(root, config), "model": extra}, extra_path)
            with self.assertRaises(RuntimeError):
                load_pmcr_evaluation_model(extra_path, model_factory=factory)

    def test_load_checks_dataset_manifest_and_patient_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root)
            checkpoint = root / "checkpoint.pt"
            torch.save(_payload(root, config), checkpoint)
            factory = _fresh_factory(config)

            other = root / "other"
            other.mkdir()
            (other / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pmcr_evaluation_model(checkpoint, processed=str(other), model_factory=factory)

            volumes = _MiniVolumes(
                {pid: _corner_volume(int(pid)) for pid in range(100, 120)}
            )
            with self.assertRaises(ValueError):
                load_pmcr_evaluation_model(checkpoint, volumes=volumes, model_factory=factory)


# ---------------------------------------------------------------------------
# non-clobbering evaluation output
# ---------------------------------------------------------------------------


class PMCREvaluationOutputTests(unittest.TestCase):
    def test_evaluate_pmcr_refuses_to_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root)
            checkpoint = root / "checkpoint.pt"
            torch.save(_payload(root, config), checkpoint)
            output_dir = root / "out"
            output_dir.mkdir()
            target = output_dir / "eval_fold0_novel2.json"
            target.write_text("keep", encoding="utf-8")

            args = build_parser().parse_args(
                [
                    "evaluate-pmcr",
                    "--checkpoint", str(checkpoint),
                    "--processed", str(config.processed),
                    "--output-dir", str(output_dir),
                    "--device", "cpu",
                ]
            )
            with self.assertRaises(FileExistsError):
                run_evaluate_pmcr(args)
            self.assertEqual(target.read_text(encoding="utf-8"), "keep")


# ---------------------------------------------------------------------------
# supervised ground-truth episodes
# ---------------------------------------------------------------------------


class SupervisedEpisodeSamplerTests(unittest.TestCase):
    def test_shots3_draws_disjoint_train_patients_on_cpu(self):
        volumes = _volumes()
        sampler = SupervisedEpisodes(
            volumes, fold=0, novel_class=2, setting=1, seed=SEED,
            augmenter=_IdentityView(), shots=3,
        )
        episode = sampler.sample()
        provenance = episode.provenance

        self.assertIn(episode.class_id, (1, 3, 4))
        self.assertNotEqual(episode.class_id, 2)  # Setting 1 never samples the novel organ
        self.assertEqual(episode.class_id, provenance.class_id)
        self.assertEqual(episode.bank_class_id, episode.class_id - 1)

        self.assertEqual(tuple(episode.support_images.shape), (3, 3, 16, 16))
        self.assertEqual(tuple(episode.support_masks.shape), (3, 16, 16))
        self.assertEqual(tuple(episode.query_image.shape), (1, 3, 16, 16))
        self.assertEqual(tuple(episode.query_mask.shape), (1, 16, 16))
        self.assertEqual(episode.support_images.dtype, torch.float32)
        self.assertEqual(episode.support_masks.dtype, torch.float32)
        self.assertEqual(episode.query_image.dtype, torch.float32)
        self.assertEqual(episode.query_mask.dtype, torch.int64)
        for tensor in (episode.support_images, episode.support_masks,
                       episode.query_image, episode.query_mask):
            self.assertEqual(tensor.device.type, "cpu")

        self.assertEqual(len(provenance.support_patient_ids), 3)
        self.assertEqual(len(set(provenance.support_patient_ids)), 3)
        self.assertNotIn(provenance.query_patient_id, provenance.support_patient_ids)
        for patient_id in (*provenance.support_patient_ids, provenance.query_patient_id):
            self.assertIn(patient_id, sampler.patient_ids)

        self.assertEqual(provenance.support_patient_id, provenance.support_patient_ids[0])
        self.assertEqual(provenance.support_slice, provenance.support_slices[0])
        self.assertEqual(provenance.support_area, provenance.support_areas[0])
        self.assertEqual(len(provenance.support_slices), 3)
        self.assertEqual(len(provenance.support_areas), 3)
        self.assertEqual(
            int(episode.query_mask.sum()), provenance.query_area
        )
        self.assertTrue(bool(((episode.query_mask == 0) | (episode.query_mask == 1)).all()))

    def test_never_samples_the_novel_class_across_draws(self):
        volumes = _volumes()
        sampler = SupervisedEpisodes(
            volumes, fold=0, novel_class=2, setting=1, seed=SEED,
            augmenter=_IdentityView(), shots=1,
        )
        self.assertEqual(sampler.test_classes, (2,))
        for _ in range(20):
            self.assertNotEqual(sampler.sample().class_id, 2)

    def test_rejects_insufficient_capacity_and_bad_shots(self):
        volumes = _volumes(class4_ids={"6", "7"})
        with self.assertRaises(ValueError):
            SupervisedEpisodes(
                volumes, fold=0, novel_class=2, seed=SEED,
                augmenter=_IdentityView(), shots=3,
            )
        one_shot = SupervisedEpisodes(
            volumes, fold=0, novel_class=2, seed=SEED,
            augmenter=_IdentityView(), shots=1,
        )
        self.assertIn(one_shot.sample().class_id, (1, 3, 4))

        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                SupervisedEpisodes(volumes, novel_class=2, shots=bad)

    def test_private_rng_replay_is_deterministic_and_leaves_global_rng_alone(self):
        volumes = _volumes()
        before = np.random.get_state()
        first = SupervisedEpisodes(
            volumes, fold=0, novel_class=2, seed=SEED,
            augmenter=_IdentityView(), shots=3,
        )
        second = SupervisedEpisodes(
            volumes, fold=0, novel_class=2, seed=SEED,
            augmenter=_IdentityView(), shots=3,
        )
        for _ in range(4):
            left = first.sample()
            right = second.sample()
            self.assertEqual(left.class_id, right.class_id)
            self.assertEqual(left.provenance, right.provenance)
            for name in ("support_images", "support_masks", "query_image", "query_mask"):
                self.assertTrue(
                    torch.equal(getattr(left, name), getattr(right, name)), name
                )

        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(before[2:], after[2:])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
