"""Unit tests for supervised ground-truth episode sampling.

Everything runs on CPU over tiny synthetic volumes; the real CHAOS data and the
PyTorch/Intel-XPU stack are never touched.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests \
        -p 'test_reproduction_episodes.py'
"""

import unittest

import numpy as np
import torch

from pmcr.reproduction.episodes import (
    EpisodeSamplingError,
    SupervisedEpisodes,
    group_classes,
)

SEED = 1234
SIZE = 48
Z_SLICES = 6
BASE_A = 1
BASE_B = 4
NOVEL = 2


class _MiniVolumes:
    """Minimal ``ChaosVolumes``-shaped accessor over in-memory volumes."""

    def __init__(self, volumes):
        self._volumes = {str(key): value for key, value in volumes.items()}

    @property
    def patient_ids(self):
        return tuple(self._volumes)

    def get(self, patient_id):
        return self._volumes[str(patient_id)]

    def __getitem__(self, patient_id):
        return self.get(patient_id)

    def values(self):
        return self._volumes.values()

    def __len__(self):
        return len(self._volumes)


class _IdentityView:
    """Deterministic augmenter double: returns the view unchanged."""

    def view(
        self, rng: np.random.RandomState, image: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(image, dtype=np.float32), np.asarray(mask, dtype=np.uint8)


class _EmptyView:
    """Augmenter double that always returns a void (all-background) view."""

    def __init__(self):
        self.calls = 0

    def view(
        self, rng: np.random.RandomState, image: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        return np.zeros_like(np.asarray(image, dtype=np.float32)), np.zeros(
            np.asarray(mask).shape, dtype=np.uint8
        )


def _mini_volume(seed, *, novel_slices=(), size=SIZE, z=Z_SLICES):
    rng = np.random.RandomState(seed)
    image = rng.rand(z, size, size).astype(np.float32)
    label = np.zeros((z, size, size), np.uint8)
    for index in range(1, z - 1):
        label[index, 4:22, 4:22] = BASE_A
        label[index, 26:44, 26:44] = BASE_B
    for index in novel_slices:
        label[index, 4:14, 28:40] = NOVEL
    pseudo = np.zeros((z, size, size), np.int32)
    return {"image": image, "label": label, "pseudo": pseudo}


def _mini_volumes(count=20, *, seed=0, novel_slices=()):
    return _MiniVolumes(
        {
            str(index): _mini_volume(seed + index, novel_slices=novel_slices)
            for index in range(1, count + 1)
        }
    )


def _assert_episodes_equal(testcase, first, second):
    testcase.assertEqual(first.class_id, second.class_id)
    testcase.assertEqual(first.provenance, second.provenance)
    testcase.assertEqual(first.bank_class_id, second.bank_class_id)
    for name in ("support_images", "support_masks", "query_image", "query_mask"):
        testcase.assertTrue(
            torch.equal(getattr(first, name), getattr(second, name)),
            f"{name} differs between replayed episodes",
        )


class GroupClassesContractTest(unittest.TestCase):
    def test_group_classes_returns_train_test_dict(self):
        self.assertEqual(group_classes(0), {"train": (1, 4), "test": (2, 3)})
        self.assertEqual(group_classes(1), {"train": (2, 3), "test": (1, 4)})

    def test_group_classes_rejects_bad_group(self):
        with self.assertRaises(ValueError):
            group_classes(2)


class SupervisedEpisodeContractTest(unittest.TestCase):
    def test_episode_shapes_dtypes_and_bank_id(self):
        volumes = _mini_volumes(count=10)
        sampler = SupervisedEpisodes(volumes, seed=SEED, augmenter=_IdentityView())
        episode = sampler.sample()

        self.assertEqual(tuple(episode.support_images.shape), (1, 3, SIZE, SIZE))
        self.assertEqual(tuple(episode.support_masks.shape), (1, SIZE, SIZE))
        self.assertEqual(tuple(episode.query_image.shape), (1, 3, SIZE, SIZE))
        self.assertEqual(tuple(episode.query_mask.shape), (1, SIZE, SIZE))
        self.assertEqual(episode.support_images.dtype, torch.float32)
        self.assertEqual(episode.support_masks.dtype, torch.float32)
        self.assertEqual(episode.query_image.dtype, torch.float32)
        self.assertEqual(episode.query_mask.dtype, torch.int64)
        self.assertEqual(episode.support_images.device.type, "cpu")
        self.assertEqual(episode.query_mask.device.type, "cpu")
        self.assertIn(episode.class_id, (BASE_A, BASE_B))
        self.assertEqual(episode.bank_class_id, episode.class_id - 1)

        mask = episode.query_mask[0].numpy()
        self.assertTrue(set(np.unique(mask)) <= {0, 1})
        self.assertEqual(mask.sum(), episode.provenance.query_area)
        self.assertEqual(
            episode.support_masks[0].numpy().sum(), episode.provenance.support_area
        )

    def test_episode_zero_is_deterministic_across_sampler_instances(self):
        volumes = _mini_volumes(count=10)
        first = SupervisedEpisodes(volumes, seed=SEED, augmenter=_IdentityView())
        second = SupervisedEpisodes(volumes, seed=SEED, augmenter=_IdentityView())
        _assert_episodes_equal(self, first.sample(), second.sample())

    def test_seed_changes_the_episode_stream(self):
        volumes = _mini_volumes(count=10)
        first = SupervisedEpisodes(volumes, seed=1, augmenter=_IdentityView())
        second = SupervisedEpisodes(volumes, seed=2, augmenter=_IdentityView())
        stream_a = [first.sample().provenance for _ in range(8)]
        stream_b = [second.sample().provenance for _ in range(8)]
        self.assertNotEqual(stream_a, stream_b)


class SamplingDisciplineTest(unittest.TestCase):
    def test_distinct_train_patients_same_organ_and_no_leak(self):
        volumes = _mini_volumes(count=20)
        sampler = SupervisedEpisodes(
            volumes, fold=0, group=0, setting=1, seed=5, augmenter=_IdentityView()
        )
        train_ids = set(sampler.split["train_ids"])
        held_out = set(sampler.split["query_ids"]) | {sampler.split["support_id"]}
        self.assertEqual(len(train_ids), 15)
        self.assertTrue(train_ids.isdisjoint(held_out))

        seen_support = set()
        for _ in range(200):
            episode = sampler.sample()
            support = episode.provenance.support_patient_id
            query = episode.provenance.query_patient_id
            self.assertNotEqual(support, query)
            self.assertIn(support, train_ids)
            self.assertIn(query, train_ids)
            self.assertNotIn(support, held_out)
            self.assertNotIn(query, held_out)
            self.assertEqual(episode.class_id, episode.provenance.class_id)
            self.assertIn(episode.class_id, sampler.train_classes)
            self.assertNotIn(episode.class_id, sampler.test_classes)
            seen_support.add(support)

        # All 15 train patients are reachable support sources, not one fixed pair.
        self.assertEqual(seen_support, train_ids)

    def test_query_mask_marks_only_the_target_organ(self):
        # Every class-A slice also contains the novel/test organ, which must be
        # background in the binary target (Setting 1 complement).
        volumes = _mini_volumes(count=20, novel_slices=range(1, Z_SLICES - 1))
        sampler = SupervisedEpisodes(
            volumes, group=0, setting=1, seed=3, augmenter=_IdentityView()
        )
        checked = 0
        for _ in range(100):
            episode = sampler.sample()
            if episode.class_id != BASE_A:
                continue
            patient = episode.provenance.query_patient_id
            index = episode.provenance.query_slice
            label = volumes[patient]["label"][index]
            self.assertTrue((label == NOVEL).any())
            expected = (label == BASE_A).astype(np.int64)
            self.assertTrue(np.array_equal(episode.query_mask[0].numpy(), expected))
            self.assertTrue((episode.query_mask[0].numpy()[label == NOVEL] == 0).all())
            self.assertTrue((episode.query_mask[0].numpy()[label == BASE_B] == 0).all())
            checked += 1
        self.assertGreater(checked, 0)

    def test_setting2_excludes_novel_slices_from_train_candidates(self):
        volumes = _mini_volumes(count=20, novel_slices=(1,))
        setting1 = SupervisedEpisodes(
            volumes, setting=1, seed=11, augmenter=_IdentityView()
        )
        setting2 = SupervisedEpisodes(
            volumes, setting=2, seed=11, augmenter=_IdentityView()
        )

        slices1 = {index for cid, _, index in setting1.candidate_slices if cid == BASE_A}
        slices2 = {index for cid, _, index in setting2.candidate_slices if cid == BASE_A}
        self.assertEqual(slices1, {1, 2, 3, 4})
        self.assertNotIn(1, slices2)
        self.assertEqual(slices2, {2, 3, 4})

        # The setting filters train candidates only; the target mask is untouched and
        # still marks just the target organ (evaluation is not modified).
        for _ in range(100):
            episode = setting2.sample()
            patient = episode.provenance.support_patient_id
            index = episode.provenance.support_slice
            label = volumes[patient]["label"][index]
            self.assertFalse((label == NOVEL).any())
            if episode.class_id == BASE_A:
                expected = (label == BASE_A).astype(np.int64)
                self.assertTrue(np.array_equal(episode.query_mask[0].numpy(), expected))

    def test_ground_truth_not_pseudo_targets(self):
        volumes = _mini_volumes(count=5)
        for record in volumes.values():
            record["pseudo"][:, 30:48, 0:14] = 1  # outside the class-A block
        sampler = SupervisedEpisodes(volumes, group=0, seed=2, augmenter=_IdentityView())
        checked = 0
        for _ in range(40):
            episode = sampler.sample()
            if episode.class_id != BASE_A:
                continue
            patient = episode.provenance.query_patient_id
            index = episode.provenance.query_slice
            label = volumes[patient]["label"][index]
            pseudo = volumes[patient]["pseudo"][index]
            self.assertTrue(np.array_equal(
                episode.query_mask[0].numpy(), (label == BASE_A).astype(np.int64)
            ))
            self.assertTrue((episode.query_mask[0].numpy()[pseudo == 1] == 0).all())
            checked += 1
        self.assertGreater(checked, 0)

    def test_void_foreground_rejection_is_bounded(self):
        augmenter = _EmptyView()
        sampler = SupervisedEpisodes(
            _mini_volumes(count=5), seed=4, augmenter=augmenter
        )
        with self.assertRaises(EpisodeSamplingError):
            sampler.sample()
        self.assertEqual(sampler.max_attempts, 10)
        self.assertEqual(augmenter.calls, sampler.max_attempts)

    def test_requires_two_train_patients_per_class(self):
        volumes = _mini_volumes(count=5)
        for index in range(2, 6):
            label = volumes[str(index)]["label"]
            label[label == BASE_A] = 0
        with self.assertRaises(ValueError) as context:
            SupervisedEpisodes(volumes, group=0, seed=1, augmenter=_IdentityView())
        self.assertIn("class 1", str(context.exception))


class RngReplayTest(unittest.TestCase):
    def test_resume_rng_state_replays_random_augmented_episodes(self):
        volumes = _mini_volumes(count=20)
        # The default JointViewAugmenter is a non-identity, random augmenter driven by
        # the sampler's stream; replay must hold exactly.
        sampler = SupervisedEpisodes(volumes, group=0, seed=7)
        first = sampler.sample()
        state = sampler.rng.get_state()
        second = sampler.sample()

        resumed = SupervisedEpisodes(volumes, group=0, seed=7)
        _assert_episodes_equal(self, resumed.sample(), first)
        resumed.rng.set_state(state)
        _assert_episodes_equal(self, resumed.sample(), second)

    def test_controller_payload_round_trip(self):
        from pmcr.reproduction.train import _numpy_rng_payload, _restore_numpy_rng

        volumes = _mini_volumes(count=20)
        sampler = SupervisedEpisodes(volumes, group=0, seed=7)
        sampler.sample()
        payload = _numpy_rng_payload(sampler.rng.get_state())
        expected = sampler.sample()

        resumed = SupervisedEpisodes(volumes, group=0, seed=7)
        resumed.sample()
        _restore_numpy_rng(resumed.rng, payload)
        _assert_episodes_equal(self, resumed.sample(), expected)


if __name__ == "__main__":
    unittest.main()
