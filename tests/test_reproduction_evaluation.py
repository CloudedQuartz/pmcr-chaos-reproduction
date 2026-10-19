"""Unit tests for fold evaluation and its protocol integration.

All fixtures are synthetic volumes and a mock model; no CHAOS data or checkpoint is
touched.  Run from the repository root with::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_reproduction_evaluation.py'
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pmcr.reproduction.evaluation import (
    evaluate_fold,
    organ_roi_range,
    patient_split,
    query_part_index,
    support_slice_indices,
)

Z_SLICES = 8
#: Fixture organ bands: class 2 in rows 20:40, class 3 in rows 40:60.
BANDS = {2: (20, 40), 3: (40, 60)}


class _FakeVolumes:
    """Minimal ChaosVolumes-shaped accessor."""

    def __init__(self, volumes, patient_ids):
        self._volumes = volumes
        self.patient_ids = tuple(patient_ids)

    def get(self, patient_id):
        return self._volumes[str(patient_id)]

    def __len__(self):
        return len(self.patient_ids)


def _build_volumes(patient_ids):
    volumes = {}
    for patient_id in patient_ids:
        label = np.zeros((Z_SLICES, 256, 256), dtype=np.uint8)
        for class_id, (low, high) in BANDS.items():
            label[:, low:high, :] = class_id
        image = np.empty((Z_SLICES, 256, 256), dtype=np.float32)
        for z in range(Z_SLICES):
            image[z] = float(z)  # lets the fixture model recover the slice index
        volumes[str(patient_id)] = {
            "image": image,
            "label": label,
            "metadata": {"patient_id": str(patient_id)},
        }
    return _FakeVolumes(volumes, patient_ids)


class _BandModel(nn.Module):
    """Test fixture only: predicts the support organ band on every or every other slice."""

    def __init__(self, always=False):
        super().__init__()
        self.always = always
        self.calls = 0

    def forward(self, support_images, support_masks, query_image):
        self.calls += 1
        foreground = support_masks[0].detach().cpu().numpy()
        rows = np.flatnonzero(foreground.any(axis=1))
        low, high = int(rows[0]), int(rows[-1]) + 1
        z = int(round(float(query_image[0, 0, 0, 0].detach().cpu())))
        logits = np.zeros((1, 2, 256, 256), dtype=np.float32)
        # Equal channels would tie and argmax would fall back to background; only
        # the support band gets a positive foreground score.
        if self.always or z % 2 == 0:
            logits[0, 1, low:high, :] = 1.0
        return {"logits": torch.as_tensor(logits)}


class VolumeDiceTests(unittest.TestCase):
    def test_volume_dice_is_not_the_mean_of_slice_dice(self):
        volumes = _build_volumes(("1", "2", "3", "4", "5"))
        result = evaluate_fold(_BandModel(), volumes, fold=0, group=0, device="cpu")

        area = (BANDS[2][1] - BANDS[2][0]) * 256
        predicted = Z_SLICES // 2  # even slices only
        tp = predicted * area
        fn = (Z_SLICES - predicted) * area
        expected_volume = 2 * tp / (2 * tp + fn)
        expected_slice_mean = predicted / Z_SLICES

        self.assertAlmostEqual(result["roi_volume_dice_fraction"], expected_volume, places=9)
        self.assertNotAlmostEqual(result["roi_volume_dice_fraction"], expected_slice_mean, places=3)
        self.assertAlmostEqual(result["organ_scores"]["2"], expected_volume, places=9)
        self.assertAlmostEqual(result["organ_scores"]["3"], expected_volume, places=9)
        self.assertEqual(result["held_out_classes"], [2, 3])
        self.assertEqual(result["train_classes"], [1, 4])
        self.assertEqual(len(result["cases"]), 2)
        case = result["cases"][0]
        self.assertEqual(len(case["slices"]), Z_SLICES)
        self.assertEqual(len(case["part_matches"]), Z_SLICES)
        self.assertEqual(case["tp"], tp)
        self.assertEqual(case["fp"], 0)
        self.assertEqual(case["fn"], fn)

    def test_perfect_fixture_scores_one(self):
        volumes = _build_volumes(("1", "2", "3", "4", "5"))
        result = evaluate_fold(_BandModel(always=True), volumes, fold=0, group=0, device="cpu")
        self.assertAlmostEqual(result["roi_volume_dice_fraction"], 1.0, places=9)
        self.assertAlmostEqual(result["organ_scores"]["2"], 1.0, places=9)
        self.assertAlmostEqual(result["organ_scores"]["3"], 1.0, places=9)


class SplitTests(unittest.TestCase):
    def test_query_support_and_train_are_disjoint(self):
        volumes = _build_volumes(("1", "2", "3", "4", "5"))
        result = evaluate_fold(_BandModel(always=True), volumes, fold=0, group=0, device="cpu")
        split = result["split"]
        self.assertEqual(len(split["query_ids"]), 1)
        self.assertEqual(len(split["train_ids"]), 3)
        self.assertNotIn(split["support_id"], split["query_ids"])
        self.assertTrue(set(split["query_ids"]).isdisjoint(split["train_ids"]))
        self.assertNotIn(split["support_id"], split["train_ids"])

    def test_twenty_patient_split_shape(self):
        ids = [str(index) for index in range(1, 21)]
        for fold in range(5):
            split = patient_split(ids, fold)
            self.assertEqual(len(split["train_ids"]), 15)
            self.assertEqual(len(split["query_ids"]), 4)
            self.assertTrue(set(split["query_ids"]).isdisjoint(split["train_ids"]))
            self.assertTrue(set(split["train_ids"]).isdisjoint({split["support_id"]}))
            self.assertTrue(set(split["query_ids"]).isdisjoint({split["support_id"]}))


class SliceSelectionTests(unittest.TestCase):
    def test_three_parts_come_from_percent_of_positive_slices(self):
        label = np.zeros((12, 256, 256), dtype=np.uint8)
        label[3:12, 10:20, 10:20] = 2  # positive slices z = 3..11 (nine slices)
        indices = support_slice_indices(label, 2, npart=3)
        # int(1/6 * 9) = 1, int(1/2 * 9) = 4, int(5/6 * 9) = 7 into the positive list.
        self.assertEqual(indices, (4, 7, 10))

    def test_tiny_positive_range_repeats_one_slice(self):
        label = np.zeros((10, 256, 256), dtype=np.uint8)
        label[4, 10:20, 10:20] = 2  # a single positive slice
        indices = support_slice_indices(label, 2, npart=3)
        self.assertEqual(indices, (4, 4, 4))
        self.assertEqual(organ_roi_range(label, 2), (4, 4))
        self.assertEqual(query_part_index(4, 4, 4, npart=3), 0)
        self.assertEqual(query_part_index(4, 4, 5, npart=3), 0)
        self.assertEqual(query_part_index(5, 4, 5, npart=3), 2)


class ArtifactTests(unittest.TestCase):
    def test_no_artifact_without_output_dir(self):
        volumes = _build_volumes(("1", "2", "3", "4", "5"))
        result = evaluate_fold(_BandModel(always=True), volumes, fold=0, group=0, device="cpu")
        self.assertNotIn("output_path", result)
        self.assertIsNone(result["weights_path"])
        self.assertIsNone(result["coco_sha256"])
        self.assertIn("split", result)

    def test_output_dir_writes_json_artifact(self):
        volumes = _build_volumes(("1", "2", "3", "4", "5"))
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate_fold(_BandModel(always=True), volumes, fold=0, group=0,
                                   device="cpu", output_dir=Path(tmp))
            path = Path(result["output_path"])
            self.assertTrue(path.is_file())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["roi_volume_dice_fraction"], result["roi_volume_dice_fraction"])
            self.assertEqual(payload["split"], result["split"])
            self.assertEqual(payload["organ_scores"], result["organ_scores"])
            self.assertEqual(len(payload["cases"]), 2)


if __name__ == "__main__":
    unittest.main()
