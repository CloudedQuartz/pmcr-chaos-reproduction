"""CPU-only tests for the staged training-episode packer.

Every fixture here is synthetic NumPy data written to a temporary directory.  No
clinical array, model, GPU, Torch or author preprocessing code is touched.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from equation_pmcr.episodes import (
    CANONICAL_PATIENT_IDS,
    MAX_FOREGROUND_DRAWS,
    make_split,
    pack_training_episodes,
)

SIZE = 16
Z = 4
CLASS_NAMES = ["background", "liver", "right_kidney", "left_kidney", "spleen"]


def identity_normalizer(volume):
    return np.asarray(volume, dtype=np.float32)


def identity_augmenter(image, mask, seed):
    del seed
    return np.asarray(image, dtype=np.float32), np.asarray(mask, dtype=np.uint8)


def make_fixture(root: Path, *, novel_everywhere: bool = False) -> Path:
    """Write a synthetic 20-patient native-grid store and return its directory."""
    processed = root / "processed"
    processed.mkdir()
    rng = np.random.default_rng(20261023)
    subjects = []
    for pindex, patient_id in enumerate((str(value) for value in range(100, 120))):
        image = (rng.standard_normal((Z, SIZE, SIZE)) + pindex).astype(np.float32)
        label = np.zeros((Z, SIZE, SIZE), dtype=np.uint8)
        pseudo = np.zeros((Z, SIZE, SIZE), dtype=np.int32)
        for z in range(Z):
            label[z, 1:5, 1:5] = 1
            label[z, 5:9, 5:9] = 3
            label[z, 9:13, 9:13] = 4
            if novel_everywhere:
                label[z, 0:2, 0:2] = 2
            pseudo[z, 1:5, 1:5] = 1
            pseudo[z, 5:9, 5:9] = 2
            pseudo[z, 9:13, 9:13] = 3
        npz_name = f"chaos_t2spir_{patient_id}.npz"
        pseudo_name = f"chaos_t2spir_{patient_id}_pseudo.npz"
        np.savez_compressed(
            processed / npz_name,
            image=image,
            label=label,
            origin=np.zeros(3),
            spacing=np.asarray([1.25, 1.25, 7.7]),
            crop_reference=np.zeros(2, dtype=np.int64),
            crop_size=np.asarray([SIZE, SIZE], dtype=np.int64),
            class_ids_present=np.asarray([1, 3, 4], dtype=np.uint8),
        )
        np.savez_compressed(
            processed / pseudo_name,
            pseudo=pseudo,
            foreground=(pseudo > 0).astype(np.uint8),
        )
        subjects.append(
            {
                "patient_id": patient_id,
                "npz": npz_name,
                "pseudo_npz": pseudo_name,
            }
        )
    manifest = {
        "schema_version": 1,
        "class_names": CLASS_NAMES,
        "patient_ids": [str(value) for value in range(100, 120)],
        "subjects": subjects,
        "converter_departure": "synthetic native-grid fixture; no NIfTI orientation claim",
        "pseudo": {"renumber_per_slice": "synthetic contiguous 1..N per slice"},
    }
    (processed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return processed


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EpisodePackerTests(unittest.TestCase):
    def test_make_split_declares_query_support_and_disjoint_train_roles(self):
        split = make_split(CANONICAL_PATIENT_IDS, fold=0)
        self.assertEqual(split["query_ids"], ["1", "2", "3", "5"])
        self.assertEqual(split["support_id"], "8")
        self.assertEqual(len(split["train_ids"]), 15)
        self.assertEqual(split["train_classes"], [1, 3, 4])
        self.assertEqual(split["novel_classes"], [2])
        held = set(split["query_ids"]) | {split["support_id"]}
        self.assertFalse(held & set(split["train_ids"]))

        # The helper is intentionally generic so it can be tested with 20 fake
        # numeric ids, not only the canonical clinical ids.
        fake = [str(100 + index) for index in range(20)]
        folded = make_split(fake, fold=2)
        self.assertEqual(folded["query_ids"], fake[8:12])
        self.assertEqual(folded["support_id"], fake[12])
        self.assertEqual(len(folded["train_ids"]), 15)
        self.assertFalse(
            (set(folded["query_ids"]) | {folded["support_id"]}) & set(folded["train_ids"])
        )

    def test_gt_pack_is_deterministic_hashed_and_has_distinct_training_patients(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            out_a = root / "episodes-a"
            out_b = root / "episodes-b"
            kwargs = dict(
                stage="gt",
                count=3,
                seed=1234,
                fold=0,
                novel_class=2,
                setting=1,
                input_size=SIZE,
                augmenter=identity_augmenter,
                normalizer=identity_normalizer,
            )
            first = pack_training_episodes(source, out_a, **kwargs)
            second = pack_training_episodes(source, out_b, **kwargs)
            manifest_a = json.loads(first.read_text(encoding="utf-8"))
            manifest_b = json.loads(second.read_text(encoding="utf-8"))

            # Declared order/decisions and archive bytes are seed-deterministic.
            self.assertEqual(manifest_a["episodes"], manifest_b["episodes"])
            self.assertEqual(manifest_a["episode_records"], manifest_b["episode_records"])
            self.assertEqual(len(manifest_a["episodes"]), 3)
            self.assertTrue(all(isinstance(item, str) for item in manifest_a["episodes"]))
            self.assertEqual(manifest_a["episodes"], [record["path"] for record in manifest_a["episode_records"]])
            self.assertEqual(manifest_a["split"], manifest_b["split"])
            self.assertEqual(manifest_a["source_hashes_before"], manifest_b["source_hashes_before"])
            for record in manifest_a["episode_records"]:
                self.assertEqual(
                    (out_a / record["path"]).read_bytes(),
                    (out_b / record["path"]).read_bytes(),
                )
            self.assertEqual(len(manifest_a["episodes"]), 3)
            self.assertFalse(manifest_a["repeat_episodes"])

            # Hashes are real file hashes, recorded before and after packing.
            self.assertEqual(
                manifest_a["source_hashes_before"], manifest_a["source_hashes_after"]
            )
            self.assertEqual(
                manifest_a["source"]["hashes_before"], manifest_a["source"]["hashes_after"]
            )
            self.assertEqual(
                manifest_a["source_hashes_before"]["manifest.json"],
                sha256(source / "manifest.json"),
            )
            split = manifest_a["split"]
            for patient_id in split["train_ids"]:
                record = next(
                    item for item in json.loads((source / "manifest.json").read_text())["subjects"]
                    if item["patient_id"] == patient_id
                )
                self.assertEqual(
                    manifest_a["source_hashes_before"][record["npz"]],
                    sha256(source / record["npz"]),
                )
                self.assertEqual(
                    manifest_a["source_hashes_before"][record["pseudo_npz"]],
                    sha256(source / record["pseudo_npz"]),
                )
            for record in manifest_a["episode_records"]:
                archive = out_a / record["path"]
                self.assertEqual(record["sha256"], sha256(archive))
                self.assertEqual(record["bytes"], archive.stat().st_size)

            for record in manifest_a["episode_records"]:
                with np.load(out_a / record["path"], allow_pickle=False) as archive:
                    support = archive["support"]
                    query = archive["query"]
                    mask = archive["mask"]
                    target = archive["target"]
                    self.assertEqual(support.shape, (1, 3, SIZE, SIZE))
                    self.assertEqual(query.shape, (1, 3, SIZE, SIZE))
                    self.assertEqual(mask.shape, (1, SIZE, SIZE))
                    self.assertEqual(target.shape, (1, SIZE, SIZE))
                    self.assertEqual(target.dtype, np.int64)
                    self.assertTrue(np.isin(mask, (0, 1)).all())
                    self.assertTrue(np.isin(target, (0, 1)).all())
                    self.assertGreater(int(mask.sum()), 0)
                    self.assertGreater(int(target.sum()), 0)
                    self.assertEqual(int(archive["class_id"]), record["class_id"])
                    self.assertIn(int(archive["class_id"]), split["train_classes"])
                    self.assertNotEqual(
                        str(archive["support_patient"]), str(archive["query_patient"])
                    )
                    self.assertEqual(int(archive["support_z"]), record["support_z"])
                    self.assertEqual(int(archive["query_z"]), record["query_z"])
                    self.assertIn("support_augment_seed", archive.files)
                    self.assertIn("query_augment_seed", archive.files)

    def test_gt_packing_never_opens_held_query_or_support_array_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            split = make_split([str(value) for value in range(100, 120)], fold=0)
            held = set(split["query_ids"]) | {split["support_id"]}
            held_names = {
                f"chaos_t2spir_{patient_id}{suffix}.npz"
                for patient_id in held
                for suffix in ("", "_pseudo")
            }
            opened: list[str] = []
            original = np.load

            def guarded(path, *args, **kwargs):
                name = Path(path).name
                opened.append(name)
                if name in held_names:
                    raise AssertionError(f"held array file was opened: {name}")
                return original(path, *args, **kwargs)

            with mock.patch.object(np, "load", side_effect=guarded):
                manifest_path = pack_training_episodes(
                    source,
                    root / "episodes",
                    stage="gt",
                    count=1,
                    seed=1234,
                    input_size=SIZE,
                    augmenter=identity_augmenter,
                    normalizer=identity_normalizer,
                )
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(opened)
            self.assertFalse(held_names & set(opened))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertFalse(
                manifest["sampling"]["held_query_support_array_files_read"]
            )

    def test_ssl_pack_uses_one_patient_class_zero_and_two_augmentations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            manifest_path = pack_training_episodes(
                source,
                root / "episodes",
                stage="ssl",
                count=3,
                seed=1234,
                input_size=SIZE,
                augmenter=identity_augmenter,
                normalizer=identity_normalizer,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["stage"], "ssl")
            self.assertEqual(len(manifest["episodes"]), 3)
            train_ids = set(manifest["split"]["train_ids"])
            for record in manifest["episode_records"]:
                self.assertEqual(record["support_patient"], record["query_patient"])
                self.assertIn(record["support_patient"], train_ids)
                self.assertEqual(record["class_id"], 0)
                self.assertEqual(record["support_z"], record["query_z"])
                self.assertGreaterEqual(record["pseudo_max"], 2)
                self.assertGreaterEqual(record["pseudo_region_id"], 1)
                self.assertLess(record["pseudo_region_id"], record["pseudo_max"])
                with np.load(
                    manifest_path.parent / record["path"], allow_pickle=False
                ) as archive:
                    self.assertEqual(int(archive["class_id"]), 0)
                    self.assertEqual(
                        str(archive["support_patient"]), str(archive["query_patient"])
                    )
                    self.assertEqual(int(archive["support_z"]), int(archive["query_z"]))
                    self.assertGreater(int(archive["mask"].sum()), 0)
                    self.assertGreater(int(archive["target"].sum()), 0)
                    self.assertEqual(archive["target"].dtype, np.int64)
                    self.assertIn("support_augment_seed", archive.files)
                    self.assertIn("query_augment_seed", archive.files)

    def test_setting_two_fails_when_novel_class_removes_all_pools(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root, novel_everywhere=True)
            for stage in ("gt", "ssl"):
                out = root / f"episodes-{stage}"
                with self.subTest(stage=stage):
                    with self.assertRaises(ValueError):
                        pack_training_episodes(
                            source,
                            out,
                            stage=stage,
                            count=1,
                            seed=1234,
                            setting=2,
                            novel_class=2,
                            input_size=SIZE,
                            augmenter=identity_augmenter,
                            normalizer=identity_normalizer,
                        )
                    # Pool failure is detected before any output is created and
                    # no fallback sampling is attempted.
                    self.assertFalse(out.exists())

    def test_output_directory_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            out = root / "episodes"
            kwargs = dict(
                stage="gt",
                count=1,
                seed=1234,
                input_size=SIZE,
                augmenter=identity_augmenter,
                normalizer=identity_normalizer,
            )
            pack_training_episodes(source, out, **kwargs)
            with self.assertRaises(FileExistsError):
                pack_training_episodes(source, out, **kwargs)

    def test_post_augmentation_empty_foreground_retries_are_bounded_and_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            calls = {"count": 0}

            def empty_first(image, mask, seed):
                del seed
                calls["count"] += 1
                if calls["count"] == 1:
                    return image, np.zeros_like(mask)
                return image, mask

            manifest_path = pack_training_episodes(
                source,
                root / "episodes",
                stage="gt",
                count=1,
                seed=1234,
                input_size=SIZE,
                augmenter=empty_first,
                normalizer=identity_normalizer,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["budget"]["rejections"]["total"], 1)
            self.assertEqual(manifest["budget"]["rejections"]["per_episode"], [1])
            self.assertGreaterEqual(calls["count"], 3)
            self.assertLessEqual(calls["count"], 2 * MAX_FOREGROUND_DRAWS)


if __name__ == "__main__":
    unittest.main()
