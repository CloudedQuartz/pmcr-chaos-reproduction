"""CPU-only tests for simple trainer interruption and narrow pairing controls."""
from __future__ import annotations

import copy
import unittest
from unittest import mock

import numpy as np
import torch

from pmcr import simple_repro
from tests.test_simple_repro import TinyEncoder


class FakeVolumes:
    def __init__(self, labels):
        self.labels = labels
        self.patient_ids = tuple(labels)
        self.reads = []

    def get(self, patient_id):
        self.reads.append(str(patient_id))
        label = self.labels[str(patient_id)]
        image = np.linspace(0, 1, label.size, dtype=np.float32).reshape(label.shape)
        pseudo = np.ones(label.shape, dtype=np.int32)
        return {"image": image, "label": label, "pseudo": pseudo}


def standard_volumes():
    labels = {}
    for patient in range(1, 21):
        label = np.zeros((6, 8, 8), dtype=np.uint8)
        label[2:5, 1:4, 1:4] = 1 + patient % 4
        labels[str(patient)] = label
    return FakeVolumes(labels)


def tiny_model(*, arm="crr"):
    return simple_repro.SimplePMCR(
        TinyEncoder(channels=8), arm=arm, channels=8, feature_size=(8, 8), seed=23)


class CPUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(torch.xpu, "is_available", return_value=False))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", return_value=False))


class TrainControlTests(CPUOnlyTests):
    def setUp(self):
        super().setUp()
        torch.manual_seed(19)
        self.volumes = standard_volumes()
        self.split = {"train_ids": self.volumes.patient_ids,
                      "query_ids": (), "support_id": "1"}

    def test_pre_requested_stop_performs_no_update_or_episode_draw(self):
        model = tiny_model()
        before = copy.deepcopy(model.state_dict())
        observers = []
        logs = []
        with mock.patch("pmcr.simple_repro.augment",
                        side_effect=AssertionError("episode was drawn")):
            history = simple_repro.train_gt(
                model, self.volumes, self.split, (1, 2, 3), seed=9, steps=3,
                device="cpu", log=lambda *entry: logs.append(entry),
                stop_requested=lambda: True, optimizer_observer=observers.append)
        self.assertEqual(history, [])
        self.assertEqual(logs, [])
        self.assertEqual(len(observers), 1)
        self.assertEqual(observers[0].state, {})
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_stop_in_optimizer_posthook_commits_complete_step_then_stops(self):
        model = tiny_model()
        stop = {"requested": False}
        observers, logs, optimizer_steps = [], [], []
        scheduler_type = torch.optim.lr_scheduler.StepLR
        schedulers = []

        class ObservedStepLR(scheduler_type):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                schedulers.append(self)

        def observe(optimizer):
            observers.append(optimizer)
            optimizer.register_step_post_hook(
                lambda *_: (optimizer_steps.append(len(optimizer_steps) + 1),
                            stop.__setitem__("requested", True)))

        with mock.patch("pmcr.simple_repro.torch.optim.lr_scheduler.StepLR", ObservedStepLR):
            history = simple_repro.train_gt(
                model, self.volumes, self.split, (1, 2, 3), seed=12, steps=5,
                device="cpu", log=lambda step, entry: logs.append((step, entry)),
                stop_requested=lambda: stop["requested"], optimizer_observer=observe)
        self.assertEqual(len(observers), 1)
        self.assertEqual(optimizer_steps, [1])
        self.assertEqual(len(history), 1)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0][0], 1)
        self.assertEqual(history[0]["step"], 1)
        self.assertEqual(schedulers[0].last_epoch, 1)
        self.assertEqual(schedulers[0]._step_count, 2)
        bank = history[0]["class"] - 1
        self.assertTrue(bool(model.crr.valid[bank].any()))
        # Eligibility scans each patient once per base class, then draws support.
        self.assertEqual(self.volumes.reads.count(history[0]["episode"]["support_patient"]), 4)
        self.assertEqual(history[0]["pair_policy"], "strict")

    def test_uninterrupted_run_has_exact_updates_history_and_logs(self):
        model = tiny_model(arm="baseline")
        observers, log_steps, physical_steps, schedulers = [], [], [], []
        scheduler_type = torch.optim.lr_scheduler.StepLR

        class ObservedStepLR(scheduler_type):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                schedulers.append(self)

        def observe(optimizer):
            observers.append(optimizer)
            optimizer.register_step_post_hook(lambda *_: physical_steps.append(1))

        with mock.patch("pmcr.simple_repro.torch.optim.lr_scheduler.StepLR", ObservedStepLR):
            history = simple_repro.train_gt(
                model, self.volumes, self.split, (1, 2, 3), seed=12, steps=3,
                device="cpu", log=lambda step, entry: log_steps.append(step),
                optimizer_observer=observe)
        self.assertEqual(len(observers), 1)
        self.assertEqual(len(physical_steps), 3)
        self.assertEqual([entry["step"] for entry in history], [1, 2, 3])
        self.assertEqual(log_steps, [1, 2, 3])
        self.assertEqual(schedulers[0].last_epoch, 3)
        self.assertEqual(schedulers[0]._step_count, 4)


class GroundTruthPairPolicyTests(CPUOnlyTests):
    def _source(self, *, eligible_slices, novel_slice=None):
        label = np.zeros((3, 8, 8), dtype=np.uint8)
        for index in eligible_slices:
            label[index, 1:4, 1:4] = 1
        if novel_slice is not None:
            label[novel_slice, 5:7, 5:7] = 2
        return FakeVolumes({"train": label, "held": np.zeros_like(label)})

    def test_strict_default_requires_two_distinct_training_patients(self):
        volumes = self._source(eligible_slices=(0,))
        with self.assertRaisesRegex(ValueError, "at least 2"):
            next(simple_repro.ground_truth_stream(
                volumes, {"train_ids": ("train",)}, (1,), (2,), 1, seed=3, count=1))
        self.assertEqual(volumes.reads, ["train"])

    def test_single_source_exception_yields_two_independent_augmented_binary_views(self):
        volumes = self._source(eligible_slices=(0,))
        calls = []
        original = simple_repro.augment

        def record_augment(rng, image, mask):
            calls.append((image.copy(), mask.copy()))
            return original(rng, image, mask)

        with mock.patch("pmcr.simple_repro.augment", side_effect=record_augment):
            episode = next(simple_repro.ground_truth_stream(
                volumes, {"train_ids": ("train",)}, (1,), (2,), 1, seed=17,
                count=1, pair_policy="single-source-views-v1"))
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[0][0], calls[1][0])
        self.assertEqual(episode["support_patient"], "train")
        self.assertEqual(episode["query_patient"], "train")
        self.assertEqual(episode["support_slice"], episode["query_slice"])
        self.assertEqual(episode["pair_origin"], "independent-views-single-source")
        self.assertEqual(episode["pair_policy"], "single-source-views-v1")
        for key in ("support_mask", "query_mask"):
            self.assertEqual(set(np.unique(episode[key])), {0, 1})
        self.assertEqual(volumes.reads, ["train", "train", "train"])

    def test_single_source_exception_is_exactly_one_image(self):
        for slices, message in (((), "only 0"), ((0, 1), "only 1")):
            volumes = self._source(eligible_slices=slices)
            with self.subTest(slices=slices), self.assertRaisesRegex(ValueError, message):
                next(simple_repro.ground_truth_stream(
                    volumes, {"train_ids": ("train",)}, (1,), (2,), 1, seed=5,
                    count=1, pair_policy="single-source-views-v1"))

    def test_unknown_policy_fails_and_setting2_removes_novel_slice(self):
        volumes = self._source(eligible_slices=(0, 1), novel_slice=1)
        with self.assertRaisesRegex(ValueError, "unknown training pair policy"):
            simple_repro.ground_truth_stream(
                volumes, {"train_ids": ("train",)}, (1,), (2,), 1, seed=5,
                pair_policy="guess")
        # One eligible image remains; the novel-bearing slice cannot become a view.
        episode = next(simple_repro.ground_truth_stream(
            volumes, {"train_ids": ("train",)}, (1,), (2,), 2, seed=5,
            count=1, pair_policy="single-source-views-v1"))
        self.assertEqual((episode["support_slice"], episode["query_slice"]), (0, 0))
        self.assertEqual(episode["support_patient"], "train")
        self.assertEqual(set(volumes.reads), {"train"})


if __name__ == "__main__":
    unittest.main()
