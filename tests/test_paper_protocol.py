"""Paper leave-one-organ episodic protocol, separate from legacy label groups."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pmcr.reproduction.episodes import SupervisedEpisodes
from pmcr.reproduction.evaluation import evaluate_fold
from pmcr.reproduction.losses import full_pmcr_loss
from pmcr.reproduction.protocol import (
    CANONICAL_PATIENT_IDS,
    ORGAN_CLASS_IDS,
    group_classes,
    leave_one_organ_classes,
    paper_query_part_index,
    paper_support_slice_indices,
    support_slice_indices,
)


class IdentityView:
    def view(self, rng, image, mask):
        return image.copy(), mask.copy()


class FourOrganVolumes:
    patient_ids = CANONICAL_PATIENT_IDS

    def __init__(self):
        self.records = {}
        for pid in self.patient_ids:
            labels = np.zeros((3, 16, 16), dtype=np.uint8)
            labels[:, 1:5, 1:5] = 1
            labels[1:, 1:5, 10:14] = 2
            labels[:, 10:14, 1:5] = 3
            labels[:, 10:14, 10:14] = 4
            image = labels.astype(np.float32) + int(pid) / 100
            image += np.arange(3, dtype=np.float32)[:, None, None] / 1000
            self.records[pid] = {"label": labels, "image": image}

    def get(self, patient_id):
        return self.records[patient_id]


class PaperProtocolTests(unittest.TestCase):
    def test_all_four_leave_one_organ_splits(self):
        for novel in ORGAN_CLASS_IDS:
            base, held = leave_one_organ_classes(novel)
            self.assertEqual(held, (novel,))
            self.assertEqual(len(base), 3)
            self.assertNotIn(novel, base)
            self.assertEqual(set(base) | set(held), set(ORGAN_CLASS_IDS))
        self.assertEqual(group_classes(0), ((1, 4), (2, 3)))

    def test_invalid_novel_classes(self):
        for invalid in (0, 5, -1, True):
            with self.assertRaises(ValueError):
                leave_one_organ_classes(invalid)

    def test_three_semantic_base_classes_without_patient_leakage(self):
        volumes = FourOrganVolumes()
        sampler = SupervisedEpisodes(volumes, novel_class=2, augmenter=IdentityView())
        self.assertEqual(sampler.train_classes, (1, 3, 4))
        self.assertEqual(sampler.test_classes, (2,))
        seen = set()
        for _ in range(60):
            episode = sampler.sample()
            p = episode.provenance
            seen.add(episode.class_id)
            self.assertEqual(episode.bank_class_id, episode.class_id - 1)
            self.assertIn(p.support_patient_id, sampler.split["train_ids"])
            self.assertIn(p.query_patient_id, sampler.split["train_ids"])
            self.assertNotEqual(p.support_patient_id, p.query_patient_id)
            truth = volumes.get(p.query_patient_id)["label"][p.query_slice]
            torch.testing.assert_close(episode.query_mask[0],
                                       torch.from_numpy((truth == episode.class_id).astype(np.int64)))
            self.assertFalse(bool(episode.query_mask[0][torch.from_numpy(truth == 2)].any()))
        self.assertEqual(seen, {1, 3, 4})

    def test_setting2_excludes_only_training_slices_containing_novel(self):
        sampler = SupervisedEpisodes(FourOrganVolumes(), novel_class=2,
                                     setting=2, augmenter=IdentityView())
        self.assertTrue(sampler.candidate_slices)
        self.assertTrue(all(z == 0 for _, _, z in sampler.candidate_slices))
        for _ in range(6):
            episode = sampler.sample()
            self.assertEqual(episode.provenance.support_slice, 0)
            self.assertEqual(episode.provenance.query_slice, 0)

    def test_same_seed_and_sampler_state_replay(self):
        volumes = FourOrganVolumes()
        a = SupervisedEpisodes(volumes, novel_class=2, augmenter=IdentityView())
        b = SupervisedEpisodes(volumes, novel_class=2, augmenter=IdentityView())
        for _ in range(4):
            ea, eb = a.sample(), b.sample()
            self.assertEqual(ea.provenance, eb.provenance)
            torch.testing.assert_close(ea.query_image, eb.query_image)
        state = a.rng.get_state()
        expected = a.sample()
        b.rng.set_state(state)
        actual = b.sample()
        self.assertEqual(expected.provenance, actual.provenance)
        torch.testing.assert_close(expected.support_images, actual.support_images)


class RecordingOneShotModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, support_images, support_masks, query_image, *, bank_class_id):
        if support_images.shape[0] != 1 or support_masks.shape[0] != 1:
            raise ValueError("partition must provide one support slice")
        self.calls.append((bank_class_id, float(support_images[0, 0, 0, 0])))
        # Test-only images encode their labels in the integer intensity part.
        foreground = query_image[:, 0].floor() == bank_class_id + 1
        return {"logits": torch.stack((~foreground, foreground), dim=1).float()}


class PaperPartitionTests(unittest.TestCase):
    def test_partition_counts_both_roi_endpoints(self):
        parts = [paper_query_part_index(z, 10, 17) for z in range(10, 18)]
        self.assertEqual(parts, [0, 0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(paper_query_part_index(10, 10, 10), 0)
        with self.assertRaises(ValueError):
            paper_query_part_index(18, 10, 17)

    def test_support_uses_contiguous_roi_not_filtered_positive_list(self):
        labels = np.zeros((9, 8, 8), dtype=np.uint8)
        labels[[0, 8], 2:4, 2:4] = 2
        self.assertEqual(paper_support_slice_indices(labels, 2), (1, 4, 7))
        self.assertEqual(support_slice_indices(labels, 2), (0, 8, 8))

    def test_evaluator_supplies_matching_one_shot_and_semantic_id(self):
        model = RecordingOneShotModel()
        result = evaluate_fold(model, FourOrganVolumes(), fold=0, novel_class=2,
                               device="cpu", semantic_classes=True)
        self.assertEqual(result["train_classes"], [1, 3, 4])
        self.assertEqual(result["held_out_classes"], [2])
        self.assertEqual(result["support_protocol"], "partition-matched-one-shot")
        self.assertEqual(result["support_slices"]["2"], [1, 2, 2])
        self.assertEqual(len(model.calls), 8)
        for first, second in zip(model.calls[::2], model.calls[1::2], strict=True):
            self.assertEqual(first[0], 1)
            self.assertAlmostEqual(first[1], .081, places=6)
            self.assertAlmostEqual(second[1], .082, places=6)
        self.assertEqual(result["roi_volume_dice_fraction"], 1)
        for case in result["cases"]:
            self.assertEqual([p["support_z"] for p in case["part_matches"]], [1, 2])
            self.assertEqual(case["dice"], 2 * case["tp"] / (2 * case["tp"] + case["fp"] + case["fn"]))

    def test_paper_evaluation_rejects_legacy_pooling(self):
        with self.assertRaises(ValueError):
            evaluate_fold(RecordingOneShotModel(), FourOrganVolumes(), fold=0,
                          novel_class=2, partition_support=False, device="cpu")
        with self.assertRaises(ValueError):
            evaluate_fold(RecordingOneShotModel(), FourOrganVolumes(), fold=0,
                          novel_class=2, group=0, device="cpu")

    def test_evaluation_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluate_fold(RecordingOneShotModel(), FourOrganVolumes(), fold=0,
                          novel_class=2, device="cpu", semantic_classes=True,
                          output_dir=directory)
            path = Path(directory) / "eval_fold0_novel2.json"
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                evaluate_fold(RecordingOneShotModel(), FourOrganVolumes(), fold=0,
                              novel_class=2, device="cpu", semantic_classes=True,
                              output_dir=directory)
            self.assertEqual(path.read_bytes(), before)


class FullObjectiveTests(unittest.TestCase):
    def test_full_objective_has_both_auxiliary_terms_and_printed_weights(self):
        logits = torch.zeros(1, 2, 4, 4, requires_grad=True)
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        auxiliary = torch.tensor(3.0, requires_grad=True)
        losses = full_pmcr_loss({"logits": logits, "loss_be": auxiliary}, target)
        # FP32 CE reductions differ by a few ULPs across torch backends.
        torch.testing.assert_close(
            losses["segmentation"].detach(), logits.new_tensor(np.log(2) / 2),
            rtol=0, atol=torch.finfo(logits.dtype).eps,
        )
        self.assertEqual(float(losses["dice"].detach()), .5)
        self.assertAlmostEqual(float(losses["total"].detach()), float(np.log(2) / 2 + 2))
        losses["total"].backward()
        assert auxiliary.grad is not None
        self.assertEqual(float(auxiliary.grad), .5)
        self.assertIsNotNone(logits.grad)

    def test_missing_pcm_auxiliary_cannot_be_silently_disabled(self):
        with self.assertRaises(ValueError):
            full_pmcr_loss({"logits": torch.zeros(1, 2, 4, 4)},
                           torch.zeros(1, 4, 4, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
