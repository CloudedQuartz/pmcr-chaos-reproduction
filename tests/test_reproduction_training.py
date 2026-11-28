"""Unit tests for the SSL-ALPNet training controller, CLI, and joint augmentation.

Everything runs on CPU with a tiny injected encoder and synthetic volumes; the real
COCO-ResNet101 / CHAOS data paths are never touched.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_reproduction_training.py'
"""

import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction import __main__ as cli
from pmcr.reproduction import augment, data, train
from pmcr.reproduction.model import SSLALPNet
from pmcr.reproduction.protocol import group_classes, patient_split
from pmcr.reproduction.train import CHECKPOINT_FORMAT, SSLController, TrainConfig

SEED = 1234
Z_SLICES = 4
SIZE = 32


class _TinyEncoder(nn.Module):
    """OS8 encoder (32 -> 4) built from one projection; no COCO weights needed."""

    def __init__(self, channels=4):
        super().__init__()
        self.channels = channels
        self.proj = nn.Conv2d(3, channels, 3, stride=1, padding=1)

    def forward(self, images):
        return F.avg_pool2d(self.proj(images), 8)


def _tiny_model(seed=SEED):
    """Fresh, deterministically initialised SSL-ALPNet around a tiny encoder."""
    torch.manual_seed(seed)
    return SSLALPNet(_TinyEncoder(4), channels=4)


class _FakeVolumes:
    """Minimal ``ChaosVolumes``-shaped accessor over in-memory volumes."""

    def __init__(self, volumes):
        self._volumes = {str(key): value for key, value in volumes.items()}

    @property
    def patient_ids(self):
        return tuple(self._volumes)

    def get(self, patient_id):
        return self._volumes[str(patient_id)]

    def __len__(self):
        return len(self._volumes)


def _ssl_volumes(count, *, seed=0, with_test_class=True):
    """Synthetic volumes: every slice has a train-class pseudo object (id 1).

    ``with_test_class`` adds the group-0 held-out class 2 to slice 0 only, which is
    what the Setting 2 exclusion is defined on.
    """
    rng = np.random.RandomState(seed)
    volumes = {}
    for index in range(1, count + 1):
        image = rng.rand(Z_SLICES, SIZE, SIZE).astype(np.float32)
        label = np.zeros((Z_SLICES, SIZE, SIZE), np.uint8)
        pseudo = np.zeros((Z_SLICES, SIZE, SIZE), np.int32)
        for slice_index in range(Z_SLICES):
            label[slice_index, 4:24, 4:24] = 1
            pseudo[slice_index, 4:24, 4:24] = 1
        if with_test_class:
            label[0, 24:30, 24:30] = 2
        volumes[str(index)] = {
            "patient_id": str(index),
            "image": image,
            "label": label,
            "pseudo": pseudo,
        }
    return volumes


def _controller(volumes, *, run_dir, processed=None, steps=1, seed=SEED, setting=1,
                fold=0, group=0, model=None):
    fake = _FakeVolumes(volumes)
    split = patient_split(fake.patient_ids, fold)
    train_classes, test_classes = group_classes(group)
    if processed is None:
        processed = Path(run_dir).parent / "processed"
    config = TrainConfig(
        processed=str(processed),
        run_dir=str(run_dir),
        weights=None,
        fold=fold,
        group=group,
        setting=setting,
        steps=steps,
        seed=seed,
        device="cpu",
        resume=None,
        snapshot_every=1,
        log_every=1,
    )
    return SSLController(
        config,
        _tiny_model(seed) if model is None else model,
        fake,
        split=split,
        train_classes=train_classes,
        test_classes=test_classes,
        device="cpu",
    )


def _write_manifest(processed_dir, marker="main"):
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "manifest.json").write_text(
        json.dumps({"synthetic": True, "marker": marker, "patient_ids": ["1"]}),
        encoding="utf-8",
    )


class JointAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.augmenter = augment.JointViewAugmenter()
        self.mask = np.zeros((SIZE, SIZE), np.uint8)
        self.mask[8:24, 8:24] = 1
        self.image = self.mask.astype(np.float32) * 5.0

    def test_image_and_mask_are_transformed_by_the_same_affine(self):
        matrix = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0], [0.0, 0.0, 1.0]])
        warped_image, warped_mask = augment.transform_geometry(self.image, self.mask, matrix)
        self.assertEqual(warped_mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(warped_mask)).issubset({0, 1}))
        self.assertTrue(np.isfinite(warped_image).all())

        def centroid(array):
            rows, cols = np.nonzero(array)
            return float(rows.mean()), float(cols.mean())

        mask_centroid = centroid(warped_mask)
        image_centroid = centroid(warped_image > 3.0)
        self.assertAlmostEqual(mask_centroid[0], image_centroid[0], delta=1.5)
        self.assertAlmostEqual(mask_centroid[1], image_centroid[1], delta=1.5)
        # The pair really moved together; only one of them moving would also show up
        # as a centroid mismatch above.
        self.assertNotAlmostEqual(centroid(self.mask)[0], mask_centroid[0], delta=0.5)
        # Absolute forward placement: ``M`` translates content by (+6, -4) in
        # (x, y) == (column, row); the old un-inverted warp moved it the other way.
        self.assertAlmostEqual(mask_centroid[0], 15.5 - 4.0, delta=0.6)
        self.assertAlmostEqual(mask_centroid[1], 15.5 + 6.0, delta=0.6)

    def test_nonunit_zoom_places_content_forward(self):
        # ``get_zoom_matrix((sx, sy))`` with the default centred=True is the
        # angle-0 rotation matrix with scale ``sx``; OpenCV inverts it, so content
        # scales *up* away from the pinned centre.
        marker = np.zeros((SIZE, SIZE), np.uint8)
        marker[20:24, 20:24] = 1
        matrix = augment._rotation_matrix(0.0, 1.5, (SIZE, SIZE))
        _, warped = augment.transform_geometry(marker.astype(np.float32), marker, matrix)
        rows, cols = np.nonzero(warped)
        centre = 16.0  # SIZE / 2 == SIZE // 2 for this square fixture
        self.assertAlmostEqual(float(rows.mean()), centre + 1.5 * (21.5 - centre), delta=1.0)
        self.assertAlmostEqual(float(cols.mean()), centre + 1.5 * (21.5 - centre), delta=1.0)

    def test_non_square_centre_matches_the_pinned_reference_quirk(self):
        # Reference ``get_rotation_matrix`` hands cv2 the centre
        # ``(input_shape[0]/2, input_shape[1]//2)`` as (x, y), i.e. the swapped
        # (H/2, W//2) ordering for non-square inputs.  It is intentional here.
        height, width = 8, 16
        matrix = augment._rotation_matrix(30.0, 1.0, (height, width))
        theta = math.radians(30.0)
        cos, sin = math.cos(theta), math.sin(theta)
        cx, cy = height / 2.0, width // 2
        self.assertAlmostEqual(float(matrix[0, 2]), (1 - cos) * cx - sin * cy, places=6)
        self.assertAlmostEqual(float(matrix[1, 2]), sin * cx + (1 - cos) * cy, places=6)
        canonical = np.array(
            [
                [cos, sin, (1 - cos) * (width / 2) - sin * (height / 2)],
                [-sin, cos, sin * (width / 2) + (1 - cos) * (height / 2)],
                [0.0, 0.0, 1.0],
            ]
        )
        self.assertFalse(np.allclose(matrix, canonical))

    def test_anisotropic_scale_draws_sy_but_applies_only_sx(self):
        affine = {**augment.SABS_AUG["affine"], "scale": (0.9, 1.2), "scale_iso": False}
        isotropic = {**affine, "scale_iso": True}
        rng_aniso = np.random.RandomState(3)
        rng_iso = np.random.RandomState(3)
        aniso = augment.sample_affine_matrix(rng_aniso, (SIZE, SIZE), affine)
        iso = augment.sample_affine_matrix(rng_iso, (SIZE, SIZE), isotropic)
        # The unused ``sy`` draw is kept, so the RNG stream advances one extra step.
        self.assertNotEqual(rng_aniso.get_state()[2], rng_iso.get_state()[2])
        # Only ``sx`` reaches the matrix, exactly as ``get_zoom_matrix`` does.
        self.assertTrue(np.allclose(aniso, iso, atol=1e-6))

    def test_sampled_affines_are_orientation_preserving_and_flips_are_off(self):
        self.assertFalse(self.augmenter.flips_enabled)
        for axis in ("h", "v", "t"):
            self.assertFalse(bool(augment.SABS_AUG["flip"][axis]))
        rng = np.random.RandomState(7)
        for _ in range(32):
            matrix = augment.sample_affine_matrix(rng, (SIZE, SIZE), augment.SABS_AUG["affine"])
            self.assertGreater(float(np.linalg.det(matrix[:2, :2])), 0.0)

    def test_two_views_from_one_seed_are_reproducible_and_seed_dependent(self):
        first = self.augmenter.pair(np.random.RandomState(11), self.image, self.mask)
        again = self.augmenter.pair(np.random.RandomState(11), self.image, self.mask)
        other = self.augmenter.pair(np.random.RandomState(12), self.image, self.mask)
        for (first_image, first_mask), (again_image, again_mask) in zip(first, again, strict=True):
            self.assertTrue(np.array_equal(first_image, again_image))
            self.assertTrue(np.array_equal(first_mask, again_mask))
        self.assertFalse(np.array_equal(first[0][0], other[0][0]))

    def test_degenerate_views_are_rejected_within_a_bounded_budget(self):
        empty = np.zeros((SIZE, SIZE), np.uint8)
        full = np.ones((SIZE, SIZE), np.uint8)
        with self.assertRaises(augment.AugmentationError):
            augment.rejected_view(lambda: (self.image, empty), max_attempts=3)
        with self.assertRaises(augment.AugmentationError):
            augment.rejected_view(lambda: (self.image, full), max_attempts=3)

        attempts = {"count": 0}

        def third_time_valid():
            attempts["count"] += 1
            return self.image, (empty if attempts["count"] < 3 else self.mask)

        image, mask = augment.rejected_view(third_time_valid, max_attempts=3)
        self.assertEqual(attempts["count"], 3)
        self.assertEqual(int(mask.sum()), int(self.mask.sum()))
        self.assertTrue(np.array_equal(image, self.image))
        with self.assertRaises(ValueError):
            augment.rejected_view(lambda: (self.image, self.mask), max_attempts=0)


class ControllerSamplingTests(unittest.TestCase):
    def _tiny_source(self):
        """A one-pixel pseudo object, the shape that stalls the view loop."""
        image = np.zeros((SIZE, SIZE), np.float32)
        mask = np.zeros((SIZE, SIZE), bool)
        mask[0, 0] = True
        return "1", 0, 1, image, mask

    def _controller_rejecting_tiny(self, tmp, *, attempts=8):
        volumes = _ssl_volumes(5)
        fake = _FakeVolumes(volumes)
        split = patient_split(fake.patient_ids, 0)
        train_classes, test_classes = group_classes(0)
        config = TrainConfig(
            processed=str(Path(tmp) / "processed"),
            run_dir=str(Path(tmp) / "run"),
            weights=None,
            steps=1,
            seed=SEED,
            device="cpu",
            resume=None,
            snapshot_every=1,
            log_every=1,
            max_source_attempts=attempts,
        )
        controller = SSLController(
            config, _tiny_model(), fake, split=split,
            train_classes=train_classes, test_classes=test_classes, device="cpu",
        )
        real_view = controller.augmenter.view

        def view(rng, image, mask, max_attempts=10):
            if int(np.asarray(mask).sum()) == 1:
                raise augment.AugmentationError("tiny source vanishes under resampling")
            return real_view(rng, image, mask, max_attempts=max_attempts)

        controller.augmenter.view = view
        return controller

    def test_a_tiny_source_is_resampled_instead_of_aborting(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = self._controller_rejecting_tiny(tmp)
            normal = None
            for patient_id, slice_index in controller.candidate_slices:
                volume = controller.volumes.get(patient_id)
                pseudo = np.asarray(volume["pseudo"])[slice_index]
                present = [int(value) for value in np.unique(pseudo) if value > 0]
                mask = pseudo == present[0]
                if int(mask.sum()) > 1:
                    normal = (
                        str(patient_id), int(slice_index), present[0],
                        np.asarray(volume["image"], np.float32)[slice_index], mask,
                    )
                    break
            if normal is None:
                self.fail("fixture has no non-degenerate candidate")
            with mock.patch.object(
                controller, "sample_source",
                side_effect=[self._tiny_source(), normal, normal, normal],
            ):
                episode = controller.sample_episode()
            self.assertEqual(len(episode["source_rejections"]), 1)
            self.assertEqual(episode["source_rejections"][0]["source_area"], 1)
            self.assertEqual(episode["provenance"]["patient_id"], normal[0])
            self.assertGreater(episode["support_area"], 0)
            self.assertGreater(episode["query_area"], 0)
            self.assertEqual(len(controller.source_rejections), 1)

    def test_an_exhausted_source_budget_fails_closed_and_names_the_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = self._controller_rejecting_tiny(tmp, attempts=3)
            calls = {"count": 0}

            def always_tiny():
                calls["count"] += 1
                return self._tiny_source()

            with (
                mock.patch.object(controller, "sample_source", side_effect=always_tiny),
                self.assertRaises(augment.AugmentationError) as caught,
            ):
                controller.sample_episode()
            self.assertEqual(calls["count"], 3)
            self.assertIn("no usable source after 3 bounded candidates", str(caught.exception))
            self.assertIn("area 1", str(caught.exception))
            self.assertEqual(len(controller.source_rejections), 3)

    def test_a_successful_episode_draws_the_same_rng_as_the_pre_fallback_path(self):
        """No extra RNG draws on success: the accepted stream is unchanged."""
        with tempfile.TemporaryDirectory() as tmp:
            patched = self._controller_rejecting_tiny(tmp)
            legacy = self._controller_rejecting_tiny(tmp)
            episode = patched.sample_episode()

            patient_id, slice_index, pseudo_id, image, mask = legacy.sample_source()
            support_image, support_mask = legacy.augmenter.view(
                legacy.rng, image, mask, max_attempts=legacy.max_aug_attempts
            )
            query_image, query_mask = legacy.augmenter.view(
                legacy.rng, image, mask, max_attempts=legacy.max_aug_attempts
            )

            self.assertEqual(episode["source_rejections"], [])
            self.assertEqual(episode["provenance"],
                             {"patient_id": patient_id, "slice": slice_index,
                              "pseudo_id": pseudo_id})
            torch.testing.assert_close(episode["support_mask"],
                                       legacy._mask_tensor(support_mask))
            torch.testing.assert_close(episode["query_mask"],
                                       legacy._mask_tensor(query_mask))
            torch.testing.assert_close(episode["support_image"],
                                       legacy._tile(support_image))
            torch.testing.assert_close(episode["query_image"], legacy._tile(query_image))
            self.assertEqual(patched.rng.get_state()[1].tolist(),
                             legacy.rng.get_state()[1].tolist())

    def test_train_pool_excludes_query_and_support_patients(self):
        with tempfile.TemporaryDirectory() as tmp:
            volumes = _ssl_volumes(5)
            controller = _controller(volumes, run_dir=Path(tmp) / "run")
            pool = {patient_id for patient_id, _ in controller.candidate_slices}
            self.assertTrue(pool)
            self.assertTrue(pool.issubset(set(controller.split["train_ids"])))
            self.assertTrue(pool.isdisjoint(set(controller.split["query_ids"])))
            self.assertNotIn(controller.split["support_id"], pool)
            patient_id, _, pseudo_id, _, mask = controller.sample_source()
            self.assertIn(patient_id, controller.split["train_ids"])
            self.assertGreater(pseudo_id, 0)
            self.assertGreater(int(mask.sum()), 0)

    def test_setting2_drops_test_class_slices_only_from_the_training_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            volumes = _ssl_volumes(5, with_test_class=True)
            setting1 = _controller(volumes, run_dir=Path(tmp) / "s1", setting=1)
            setting2 = _controller(volumes, run_dir=Path(tmp) / "s2", setting=2)
            train_patient = setting1.split["train_ids"][0]
            query_patient = setting1.split["query_ids"][0]
            slices1 = {z for pid, z in setting1.candidate_slices if pid == train_patient}
            slices2 = {z for pid, z in setting2.candidate_slices if pid == train_patient}
            self.assertEqual(slices1, set(range(Z_SLICES)))
            self.assertEqual(slices2, set(range(1, Z_SLICES)))
            for controller in (setting1, setting2):
                patients = {pid for pid, _ in controller.candidate_slices}
                self.assertNotIn(query_patient, patients)
                self.assertNotIn(controller.split["support_id"], patients)


class ControllerResumeTests(unittest.TestCase):
    def _run(self, run_dir, processed, *, steps, resume=None, seed=SEED, weights=None):
        volumes = _ssl_volumes(5)
        split = patient_split(_FakeVolumes(volumes).patient_ids, 0)
        train_classes, test_classes = group_classes(0)
        config = TrainConfig(
            processed=str(processed),
            run_dir=str(run_dir),
            weights=weights,
            fold=0,
            group=0,
            setting=1,
            steps=steps,
            seed=seed,
            device="cpu",
            resume=resume,
            snapshot_every=1,
            log_every=1,
        )
        controller = SSLController(
            config,
            _tiny_model(seed),
            _FakeVolumes(volumes),
            split=split,
            train_classes=train_classes,
            test_classes=test_classes,
            device="cpu",
        )
        return controller.run(), run_dir

    def test_resume_replays_the_same_episode_rng_global_step_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            summary_a, run_a = self._run(root / "a", processed, steps=2)
            _, run_b = self._run(root / "b", processed, steps=1)
            resume_path = run_b / "checkpoint-00000001.pt"
            self.assertTrue(resume_path.is_file())
            summary_b, _ = self._run(run_b, processed, steps=2, resume=str(resume_path))
            self.assertEqual(summary_b["resumed_from_step"], 1)
            self.assertEqual(summary_b["steps_executed"], 2)

            checkpoint_a = torch.load(run_a / "checkpoint-00000002.pt", weights_only=True)
            checkpoint_b = torch.load(run_b / "checkpoint-00000002.pt", weights_only=True)
            self.assertEqual(checkpoint_b["global_step"], 2)
            self.assertEqual(checkpoint_b["scheduler_last_epoch"], 2)
            for name, tensor in checkpoint_a["model"].items():
                self.assertTrue(torch.equal(tensor, checkpoint_b["model"][name]), name)
            # The episode drawn after resuming is the one the uninterrupted run drew.
            metrics_a = [json.loads(line) for line in
                         (run_a / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            metrics_b = [json.loads(line) for line in
                         (run_b / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(metrics_a), 2)
            self.assertEqual(len(metrics_b), 2)
            self.assertEqual(metrics_a[1]["provenance"], metrics_b[1]["provenance"])
            self.assertEqual(metrics_a[1]["lr"], metrics_b[1]["lr"])
            self.assertAlmostEqual(metrics_a[1]["total"], metrics_b[1]["total"], places=5)

    def test_checkpoint_loads_with_weights_only_and_primitives_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            _, run_dir = self._run(root / "one", processed, steps=1)
            path = run_dir / "checkpoint-00000001.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["format"], CHECKPOINT_FORMAT)
            self.assertEqual(payload["global_step"], 1)
            self.assertIsInstance(payload["model"], dict)
            self.assertIsInstance(payload["rng"]["numpy"]["keys"], list)
            self.assertIsInstance(payload["rng"]["numpy"]["cached_gaussian"], float)
            self.assertIsInstance(payload["config"]["processed"], str)
            self.assertIsInstance(payload["dataset_manifest_sha256"], str)
            self.assertIsInstance(payload["controller_rng"]["keys"], list)
            self.assertEqual(payload["device"], "cpu")
            self.assertEqual(payload["torch_version"], str(torch.__version__))
            self.assertEqual(
                payload["scheduler_recipe"],
                {"name": "StepLR", "step_size": 1000, "gamma": 0.95},
            )

    def test_resume_rejects_a_different_scheduler_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            _, run_dir = self._run(root / "a", processed, steps=1)
            payload = torch.load(run_dir / "checkpoint-00000001.pt", weights_only=True)
            self.assertEqual(
                payload["scheduler_recipe"],
                {"name": "StepLR", "step_size": 1000, "gamma": 0.95},
            )
            payload["scheduler_recipe"] = {
                "name": "MultiStepLR", "milestones": [1000], "gamma": 0.95,
            }
            tampered = root / "tampered.pt"
            torch.save(payload, tampered)
            with self.assertRaises(ValueError):
                self._run(run_dir, processed, steps=2, resume=str(tampered))

    def test_resume_rejects_a_different_coco_encoder_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            weights = root / "coco.pth"
            weights.write_bytes(b"weights-A")
            run_dir = root / "run"
            self._run(run_dir, processed, steps=1, weights=str(weights))
            checkpoint = run_dir / "checkpoint-00000001.pt"
            payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(payload["coco_sha256"], train._sha256_file(weights))
            weights.write_bytes(b"weights-B")
            with self.assertRaises(ValueError):
                self._run(run_dir, processed, steps=2, resume=str(checkpoint),
                          weights=str(weights))

    def test_resume_across_the_1000_step_milestone_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            _, run_full = self._run(root / "full", processed, steps=1001)
            _, run_part = self._run(root / "part", processed, steps=998)
            resume_path = run_part / "checkpoint-00000998.pt"
            self.assertTrue(resume_path.is_file())
            summary, _ = self._run(run_part, processed, steps=1001, resume=str(resume_path))
            self.assertEqual(summary["resumed_from_step"], 998)
            self.assertEqual(summary["steps_executed"], 1001)

            full = torch.load(run_full / "checkpoint-00001001.pt", weights_only=True)
            resumed = torch.load(run_part / "checkpoint-00001001.pt", weights_only=True)
            self.assertEqual(full["scheduler_last_epoch"], 1001)
            self.assertEqual(resumed["scheduler_last_epoch"], 1001)
            for name, tensor in full["model"].items():
                self.assertTrue(torch.equal(tensor, resumed["model"][name]), name)
            self.assertTrue(torch.equal(full["rng"]["torch_cpu"], resumed["rng"]["torch_cpu"]))
            self.assertEqual(full["rng"]["python"], resumed["rng"]["python"])
            self.assertEqual(full["rng"]["numpy"], resumed["rng"]["numpy"])
            self.assertEqual(full["controller_rng"], resumed["controller_rng"])
            # The absolute LR is the reference decayed value on both sides of the
            # resume: one milestone crossed at step 1000.
            expected_lr = 1e-3 * 0.95
            self.assertAlmostEqual(full["optimizer"]["param_groups"][0]["lr"], expected_lr,
                                   places=12)
            self.assertAlmostEqual(resumed["optimizer"]["param_groups"][0]["lr"], expected_lr,
                                   places=12)
            metrics_full = [json.loads(line) for line in
                            (run_full / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            metrics_resumed = [json.loads(line) for line in
                               (run_part / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(metrics_full), 1001)
            self.assertEqual(len(metrics_resumed), 1001)
            self.assertEqual(metrics_full[-1]["lr"], metrics_resumed[-1]["lr"])
            self.assertAlmostEqual(metrics_resumed[-1]["lr"], expected_lr, places=12)

    def test_run_refuses_existing_nonempty_directory_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "keep.txt").write_text("user artifact", encoding="utf-8")
            controller = _controller(_ssl_volumes(5), run_dir=run_dir)
            with self.assertRaises(FileExistsError):
                controller.run()
            self.assertEqual((run_dir / "keep.txt").read_text(encoding="utf-8"), "user artifact")


class SchedulerTests(unittest.TestCase):
    def test_reference_step_schedule_is_independent_of_the_step_horizon(self):
        self.assertEqual(
            train.SCHEDULER_RECIPE,
            {"name": "StepLR", "step_size": 1000, "gamma": 0.95},
        )
        optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-3)
        scheduler = train.build_scheduler(optimizer, 1999)
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.StepLR)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-3, places=12)
        for _ in range(1000):
            optimizer.step()
            scheduler.step()
        # 1999 is a non-multiple horizon that the old milestone list left without
        # any decay at all; it must match the 2000-step horizon at step 1000.
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-3 * 0.95, places=12)
        other = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-3)
        scheduler_2000 = train.build_scheduler(other, 2000)
        for _ in range(1000):
            other.step()
            scheduler_2000.step()
        self.assertAlmostEqual(other.param_groups[0]["lr"], 1e-3 * 0.95, places=12)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"],
                               other.param_groups[0]["lr"], places=12)


class TrainEntrypointSeedingTests(unittest.TestCase):
    def test_train_reseeds_before_the_model_factory_runs(self):
        """Two CLI-shaped runs with the same seed build identical initial weights.

        The factory mirrors ``train.build_model``'s RNG-consuming construction but
        deliberately never seeds itself, so the test fails unless
        :func:`pmcr.reproduction.train.train` reseeds before calling it.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            weights = root / "coco.pth"
            weights.write_bytes(b"placeholder")
            volumes = _FakeVolumes(_ssl_volumes(5))
            initial_states = []

            def factory(weights_path, device):
                model = SSLALPNet(_TinyEncoder(4), channels=4)
                initial_states.append(
                    {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
                )
                return model

            for index, perturbed_seed in enumerate((999, 4321)):
                torch.manual_seed(perturbed_seed)
                np.random.seed(perturbed_seed)
                config = TrainConfig(
                    processed=str(processed),
                    run_dir=str(root / f"run{index}"),
                    weights=str(weights),
                    steps=0,
                    seed=SEED,
                    device="cpu",
                    snapshot_every=0,
                    log_every=0,
                )
                with mock.patch.object(train, "build_model", factory), \
                        mock.patch.object(data, "ChaosVolumes",
                                          lambda _path: volumes):
                    train.train(config)

            self.assertEqual(len(initial_states), 2)
            for name, tensor in initial_states[0].items():
                self.assertTrue(torch.equal(tensor, initial_states[1][name]), name)


class CliTests(unittest.TestCase):
    def test_defaults_match_the_training_configuration(self):
        parser = cli.build_parser()
        args = parser.parse_args(["train", "--weights", "w.pth", "--run-dir", "run"])
        self.assertEqual(args.steps, 100100)
        self.assertEqual(args.device, "xpu")
        self.assertEqual(args.fold, 0)
        self.assertEqual(args.group, 0)
        self.assertEqual(args.setting, 1)
        self.assertEqual(args.seed, 1234)
        self.assertEqual(args.snapshot_every, 25000)
        self.assertEqual(args.log_every, 100)

        benchmark = parser.parse_args(["benchmark", "--weights", "w.pth", "--run-dir", "run"])
        self.assertEqual(benchmark.steps, 100)
        self.assertEqual(benchmark.device, "xpu")

        for command, handler in (
            ("preprocess", cli.run_preprocess),
            ("train", cli.run_train),
            ("benchmark", cli.run_benchmark),
            ("evaluate", cli.run_evaluate),
        ):
            argv = [command]
            if command in ("train", "benchmark"):
                argv += ["--weights", "w.pth", "--run-dir", "run"]
            elif command == "evaluate":
                argv += ["--checkpoint", "ckpt.pt"]
            self.assertEqual(parser.parse_args(argv).handler, handler)

    @unittest.skipIf(getattr(torch, "xpu", None) is None, "torch.xpu is not available")
    def test_unavailable_xpu_is_an_explicit_error_without_cpu_fallback(self):
        with mock.patch.object(torch.xpu, "is_available", return_value=False):
            with self.assertRaises(RuntimeError) as raised:
                train.resolve_device("xpu")
            self.assertIn("xpu", str(raised.exception))
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                weights = root / "coco.pth"
                weights.write_bytes(b"checkpoint placeholder")
                run_dir = root / "run"
                exit_code = cli.main(
                    [
                        "train",
                        "--weights",
                        str(weights),
                        "--run-dir",
                        str(run_dir),
                        "--processed",
                        str(root / "processed"),
                    ]
                )
                self.assertEqual(exit_code, 2)
                self.assertFalse(run_dir.exists())
        self.assertEqual(str(train.resolve_device("cpu")), "cpu")

    def test_evaluate_refuses_to_overwrite_an_existing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint-00000000.pt"
            torch.save(
                {
                    "format": CHECKPOINT_FORMAT,
                    "scheduler_recipe": {"name": "StepLR", "step_size": 1000, "gamma": 0.95},
                    "global_step": 0,
                    "config": {"fold": 0, "group": 0, "setting": 1},
                    "model": {"weight": torch.zeros(1)},
                    "split": {},
                    "dataset_manifest_sha256": None,
                },
                checkpoint,
            )
            output_dir = root / "eval"
            output_dir.mkdir()
            existing = output_dir / "eval_fold0_group0.json"
            existing.write_text("{}", encoding="utf-8")
            args = argparse.Namespace(
                checkpoint=str(checkpoint),
                processed=str(root / "processed"),
                output_dir=str(output_dir),
                fold=None,
                group=None,
                setting=None,
                device="cpu",
            )
            with self.assertRaises(FileExistsError):
                cli.run_evaluate(args)
            self.assertEqual(existing.read_text(encoding="utf-8"), "{}")

    def test_load_evaluation_model_restores_strict_state_and_checks_config_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            _write_manifest(processed)
            run_dir = root / "run"
            controller = _controller(_ssl_volumes(5), run_dir=run_dir, processed=processed,
                                     steps=1)
            controller.run()
            checkpoint = run_dir / "checkpoint-00000001.pt"
            payload = torch.load(checkpoint, weights_only=True)

            calls = {}

            def factory(weights_path, device):
                calls["weights_path"] = weights_path
                calls["device"] = device
                return _tiny_model(SEED)

            volumes = _FakeVolumes(_ssl_volumes(5))
            model, config = cli.load_evaluation_model(
                str(checkpoint),
                processed=processed,
                volumes=volumes,
                fold=0,
                group=0,
                setting=1,
                device="cpu",
                model_factory=factory,
            )
            self.assertIsNone(calls["weights_path"])
            self.assertEqual(config["fold"], 0)
            self.assertEqual(config["group"], 0)
            self.assertEqual(config["global_step"], 1)
            restored = model.state_dict()
            self.assertEqual(set(restored), set(payload["model"]))
            for name, tensor in payload["model"].items():
                self.assertTrue(torch.equal(restored[name], tensor), name)

            # fold/group/setting mismatches and a different dataset manifest are refused
            with self.assertRaises(ValueError):
                cli.load_evaluation_model(str(checkpoint), volumes=volumes, fold=1,
                                          device="cpu", model_factory=factory)
            with self.assertRaises(ValueError):
                cli.load_evaluation_model(str(checkpoint), volumes=volumes, group=1,
                                          device="cpu", model_factory=factory)
            with self.assertRaises(ValueError):
                cli.load_evaluation_model(str(checkpoint), volumes=volumes, setting=2,
                                          device="cpu", model_factory=factory)
            _write_manifest(root / "other", marker="other")
            with self.assertRaises(ValueError):
                cli.load_evaluation_model(str(checkpoint), processed=root / "other",
                                          volumes=volumes, device="cpu",
                                          model_factory=factory)

            # a mismatched architecture cannot be restored: the load is strict
            def wrong_factory(weights_path, device):
                return SSLALPNet(_TinyEncoder(8), channels=8)

            with self.assertRaises(RuntimeError):
                cli.load_evaluation_model(str(checkpoint), volumes=volumes, device="cpu",
                                          model_factory=wrong_factory)


if __name__ == "__main__":
    unittest.main()
