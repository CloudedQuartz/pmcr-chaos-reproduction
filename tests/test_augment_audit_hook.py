"""CPU-only tests for the explicit-augmenter hook used by the audit runner.

``pmcr.audit_simple_augment`` compares two augmentation regimes under an
otherwise identical setup, which is only meaningful if both arms draw the same
patients, slices and classes.  That requires the augmentation draws to come from
their own RNG stream instead of the selection stream.
"""
from __future__ import annotations

import unittest

import numpy as np

from pmcr import simple_repro
from pmcr.audit_simple_augment import _augmenter_for
from tests.test_simple_training_control import CPUOnlyTests


class WideFakeVolumes:
    """Volumes large enough that affine/elastic views stay non-degenerate."""

    def __init__(self, labels):
        self.labels = labels
        self.patient_ids = tuple(labels)
        self.reads = []

    def get(self, patient_id):
        self.reads.append(str(patient_id))
        label = self.labels[str(patient_id)]
        image = np.linspace(0, 1, label.size, dtype=np.float32).reshape(label.shape)
        return {"image": image, "label": label, "pseudo": np.ones(label.shape, np.int32)}


def wide_volumes():
    labels = {}
    for patient in range(1, 21):
        label = np.zeros((6, 32, 32), dtype=np.uint8)
        label[1:5, 6:18, 6:18] = 1 + patient % 4
        labels[str(patient)] = label
    return WideFakeVolumes(labels)


def selection(volumes, split, augmenter, count=8, seed=1234):
    stream = simple_repro.ground_truth_stream(
        volumes, split, (1, 2, 3), (4,), 1, seed, count=count, augmenter=augmenter)
    return [(entry["class"], entry["support_patient"], entry["query_patient"],
             entry["support_slice"], entry["query_slice"]) for entry in stream]


class AugmenterSelectionTests(CPUOnlyTests):
    def setUp(self):
        super().setUp()
        self.volumes = wide_volumes()
        self.split = {"train_ids": self.volumes.patient_ids,
                      "query_ids": (), "support_id": "1"}

    def test_explicit_augmenters_see_the_same_episode_selection(self):
        flip = _augmenter_for("flip")
        sabs = _augmenter_for("sabs")
        self.assertEqual(selection(self.volumes, self.split, flip),
                         selection(self.volumes, self.split, sabs))

    def test_same_augmenter_is_deterministic(self):
        sabs = _augmenter_for("sabs")
        self.assertEqual(selection(self.volumes, self.split, sabs),
                         selection(self.volumes, self.split, sabs))

    def test_augmentations_actually_differ_on_the_same_object(self):
        flip = _augmenter_for("flip")
        sabs = _augmenter_for("sabs")
        left = next(iter(simple_repro.ground_truth_stream(
            self.volumes, self.split, (1, 2, 3), (4,), 1, 1234, count=1,
            augmenter=flip)))
        right = next(iter(simple_repro.ground_truth_stream(
            self.volumes, self.split, (1, 2, 3), (4,), 1, 1234, count=1,
            augmenter=sabs)))
        self.assertFalse(np.array_equal(left["support_image"], right["support_image"]))
        self.assertEqual(left["support_mask"].dtype, np.bool_)
        self.assertEqual(right["support_mask"].dtype, np.bool_)
        self.assertTrue(right["support_mask"].any())
        self.assertFalse(right["support_mask"].all())

    def test_unknown_augmentation_is_rejected(self):
        with self.assertRaises(ValueError):
            _augmenter_for("elastic-only")


if __name__ == "__main__":
    unittest.main()
