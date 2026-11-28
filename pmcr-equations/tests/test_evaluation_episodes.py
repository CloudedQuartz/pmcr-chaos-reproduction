"""CPU-only contract tests for the frozen P=3 evaluation-episode packer.

All source arrays are synthetic.  No clinical volume, model, GPU, author data
loader or training volume is touched.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from equation_pmcr.evaluation_episodes import (
    EVAL_PROTOCOL,
    SUPPORT_PCTS,
    pack_evaluation_episodes,
    query_part_index,
    support_pct_indices,
)

SIZE = 16
Z = 9
IDS = (
    "1", "2", "3", "5", "8", "10", "13", "15", "19", "20",
    "21", "22", "31", "32", "33", "34", "36", "37", "38", "39",
)
NOVEL_SLICES = {
    "1": [2, 3, 4, 5, 6],
    "2": [1],
    "3": [2, 4, 6],
    "5": [3, 4, 5],
    "8": [1, 3, 5, 7],
}
DEPARTURE = "synthetic native-grid fixture; no NIfTI orientation claim"


def identity_normalizer(volume):
    return np.asarray(volume, dtype=np.float32)


def training_split():
    return {
        "train_ids": [pid for pid in IDS if pid not in ("1", "2", "3", "5", "8")],
        "query_ids": ["1", "2", "3", "5"],
        "support_id": "8",
        "train_classes": [1, 3, 4],
        "novel_classes": [2],
        "fold": 0,
    }


def make_fixture(root: Path, *, missing_novel: str | None = None) -> Path:
    processed = root / "processed"
    processed.mkdir()
    rng = np.random.default_rng(20261101)
    subjects = []
    for pindex, pid in enumerate(IDS):
        image = (rng.standard_normal((Z, SIZE, SIZE)) + pindex).astype(np.float32)
        label = np.zeros((Z, SIZE, SIZE), dtype=np.uint8)
        for z in range(Z):
            label[z, 0:4, 0:4] = 1
            label[z, 4:8, 4:8] = 3
            label[z, 8:12, 8:12] = 4
        if pid != missing_novel:
            for z in NOVEL_SLICES.get(pid, [2, 3, 4]):
                label[z, 12:16, 0:4] = 2
        name = f"chaos_t2spir_{pid}.npz"
        np.savez_compressed(processed / name, image=image, label=label)
        subjects.append({"patient_id": pid, "npz": name})
    manifest = {
        "schema_version": 1,
        "patient_ids": list(IDS),
        "subjects": subjects,
        "converter_departure": DEPARTURE,
    }
    (processed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return processed


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EvaluationEpisodeTests(unittest.TestCase):
    def test_exact_author_pcts_and_query_part_endpoints(self):
        self.assertEqual(SUPPORT_PCTS, (1 / 6, 1 / 2, 5 / 6))
        self.assertEqual(support_pct_indices(6), (1, 3, 5))
        self.assertEqual(support_pct_indices(10), (1, 5, 8))
        self.assertEqual(support_pct_indices(1), (0, 0, 0))

        # Endpoints of the author integer part assignment.
        self.assertEqual(query_part_index(2, 2, 6), 0)
        self.assertEqual(query_part_index(3, 2, 6), 0)
        self.assertEqual(query_part_index(4, 2, 6), 1)
        self.assertEqual(query_part_index(5, 2, 6), 2)
        self.assertEqual(query_part_index(6, 2, 6), 2)
        # A single valid slice is always part 0, including margin slices.
        for z in (0, 1, 2):
            self.assertEqual(query_part_index(z, 1, 1), 0)

    def test_pack_shapes_semantic_targets_and_fixed_support_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            out = root / "episodes"
            manifest_path = pack_evaluation_episodes(
                source,
                out,
                split=training_split(),
                novel_class=2,
                input_size=SIZE,
                z_margin=0,
                normalizer=identity_normalizer,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["protocol"], EVAL_PROTOCOL)
            self.assertEqual(manifest["split"], training_split())
            self.assertEqual(manifest["normalization"]["policy"], "injected normalizer")
            self.assertTrue(manifest["no_augmentation"])
            self.assertTrue(manifest["no_tta"])

            # ROI counts: 5 + 1 + 5 + 3, not the 4*9 whole-volume total.
            self.assertEqual(manifest["count"], 14)
            self.assertEqual(len(manifest["records"]), 14)
            self.assertEqual(manifest['episodes'], manifest['records'])
            from equation_pmcr.runner import _eval_records, _split
            roles = _split(manifest, required=True)
            self.assertEqual(len(_eval_records(manifest, manifest_path.parent, roles)), 14)
            self.assertLess(manifest["count"], 4 * Z)

            # Support zlist [1, 3, 5, 7] -> pct indices (0, 2, 3) -> [1, 5, 7].
            self.assertEqual(manifest["support"]["zlist"], [1, 3, 5, 7])
            self.assertEqual(manifest["support"]["candidate_slices"], [1, 5, 7])
            fixed_support = set()
            fixed_masks = set()
            for record in manifest["records"]:
                archive_path = out / record["path"]
                self.assertEqual(record["sha256"], sha256(archive_path))
                with np.load(archive_path, allow_pickle=False) as archive:
                    support = archive["support"]
                    mask = archive["mask"]
                    query = archive["query"]
                    target = archive["target"]
                    self.assertEqual(support.shape, (3, 3, SIZE, SIZE))
                    self.assertEqual(support.dtype, np.float32)
                    self.assertEqual(mask.shape, (3, SIZE, SIZE))
                    self.assertEqual(query.shape, (1, 3, SIZE, SIZE))
                    self.assertEqual(query.dtype, np.float32)
                    self.assertEqual(target.shape, (1, SIZE, SIZE))
                    self.assertEqual(target.dtype, np.int64)
                    self.assertTrue(np.isin(mask, (0, 1)).all())
                    self.assertTrue(np.isin(target, (0, 1)).all())
                    self.assertEqual(int(archive["class_id"]), 2)
                    self.assertEqual(str(archive["support_patient"]), "8")
                    self.assertEqual(str(archive["query_patient"]), record["query_patient"])
                    self.assertEqual(int(archive["query_slice"]), record["query_slice"])
                    self.assertEqual(int(archive["query_part"]), record["query_part"])
                    self.assertEqual(archive["support_z"].tolist(), [1, 5, 7])
                    fixed_support.add(support.tobytes())
                    fixed_masks.add(mask.tobytes())

                    # The target is the novel class only, not all foreground
                    # classes 1/3/4 that are also present on every slice.
                    with np.load(source / f"chaos_t2spir_{record['query_patient']}.npz",
                                 allow_pickle=False) as held:
                        expected = (held["label"][record["query_slice"]] == 2)
                    self.assertTrue(np.array_equal(target[0].astype(bool), expected))
                    self.assertEqual(int(target.sum()),
                                     16 if record['query_slice'] in NOVEL_SLICES[record['query_patient']] else 0)
                    expected_part = query_part_index(
                        record["query_slice"],
                        record["query_z_min"],
                        record["query_z_max"],
                    )
                    self.assertEqual(record["query_part"], expected_part)
                self.assertIn(record["query_slice"], range(
                    record["roi_inclusive"][0], record["roi_inclusive"][1] + 1
                ))

            # All records carry byte-identical fixed support candidates.
            self.assertEqual(len(fixed_support), 1)
            self.assertEqual(len(fixed_masks), 1)

    def test_roi_margin_is_inclusive_and_bounded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            out = root / "episodes"
            manifest_path = pack_evaluation_episodes(
                source,
                out,
                split=training_split(),
                input_size=SIZE,
                z_margin=1,
                normalizer=identity_normalizer,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = {
                "1": (1, 7),
                "2": (0, 2),
                "3": (1, 7),
                "5": (2, 6),
            }
            for pid, (lower, upper) in expected.items():
                self.assertEqual(manifest["queries"][pid]["roi_inclusive"], [lower, upper])
            for record in manifest["records"]:
                lower, upper = record["roi_inclusive"]
                self.assertGreaterEqual(record["query_slice"], lower)
                self.assertLessEqual(record["query_slice"], upper)
            self.assertEqual(manifest["count"], sum(b - a + 1 for a, b in expected.values()))
            self.assertEqual(manifest["count"], 22)

    def test_only_declared_query_and_support_volumes_are_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            split = training_split()
            held = set(split["query_ids"]) | {split["support_id"]}
            held_names = {f"chaos_t2spir_{pid}.npz" for pid in held}
            train_names = {f"chaos_t2spir_{pid}.npz" for pid in split["train_ids"]}
            opened: list[str] = []
            original = np.load

            def guarded(path, *args, **kwargs):
                name = Path(path).name
                opened.append(name)
                if name in train_names:
                    raise AssertionError(f"training volume opened: {name}")
                return original(path, *args, **kwargs)

            with mock.patch.object(np, "load", side_effect=guarded):
                manifest_path = pack_evaluation_episodes(
                    source,
                    root / "episodes",
                    split=split,
                    input_size=SIZE,
                    z_margin=0,
                    normalizer=identity_normalizer,
                )
            self.assertEqual(set(opened), held_names)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertFalse(manifest["source"]["train_volume_files_read"])
            self.assertEqual(set(manifest["source"]["roles_read"]["query_ids"]),
                             set(split["query_ids"]))
            self.assertFalse(train_names & set(opened))

    def test_source_hashes_provenance_and_input_immutability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            split = training_split()
            held = list(split["query_ids"]) + [split["support_id"]]
            before = {
                f"chaos_t2spir_{pid}.npz": sha256(source / f"chaos_t2spir_{pid}.npz")
                for pid in held
            }
            manifest_before = sha256(source / "manifest.json")
            manifest_path = pack_evaluation_episodes(
                source,
                root / "episodes",
                split=split,
                input_size=SIZE,
                normalizer=identity_normalizer,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["source_hashes_before"], manifest["source_hashes_after"])
            self.assertEqual(manifest["source_hashes_before"]["manifest.json"], manifest_before)
            for name, digest in before.items():
                self.assertEqual(manifest["source_hashes_before"][name], digest)
                self.assertEqual(sha256(source / name), digest)
            train_names = {f"chaos_t2spir_{pid}.npz" for pid in split["train_ids"]}
            self.assertFalse(train_names & set(manifest["source_hashes_before"]))
            provenance = manifest["provenance"]
            self.assertEqual(provenance["native_grid_conversion_departure"], DEPARTURE)
            self.assertEqual(
                provenance["native_grid_conversion_departure_sha256"],
                hashlib.sha256(DEPARTURE.encode("utf-8")).hexdigest(),
            )
            self.assertEqual(provenance["source_manifest_sha256"], manifest_before)
            self.assertIn("native-grid", provenance["policy"])

    def test_absent_novel_class_is_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root, missing_novel="2")
            out = root / "episodes"
            with self.assertRaisesRegex(ValueError, "no pixel of novel class"):
                pack_evaluation_episodes(
                    source,
                    out,
                    split=training_split(),
                    input_size=SIZE,
                    normalizer=identity_normalizer,
                )
            self.assertFalse(out.exists())

    def test_output_directory_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            out = root / "episodes"
            kwargs = dict(
                split=training_split(),
                input_size=SIZE,
                normalizer=identity_normalizer,
            )
            pack_evaluation_episodes(source, out, **kwargs)
            with self.assertRaises(FileExistsError):
                pack_evaluation_episodes(source, out, **kwargs)

    def test_default_normalizer_is_the_lazy_author_adapter(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = make_fixture(root)
            calls = []

            def recording(volume):
                calls.append(np.asarray(volume).shape)
                return np.asarray(volume, dtype=np.float32)

            with mock.patch(
                "equation_pmcr.data_upstream.normalize_mr", side_effect=recording
            ):
                manifest_path = pack_evaluation_episodes(
                    source,
                    root / "episodes",
                    split=training_split(),
                    input_size=SIZE,
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["normalization"]["policy"],
                             "data_upstream.normalize_mr")
            self.assertEqual(calls, [(Z, SIZE, SIZE)] * 5)


if __name__ == "__main__":
    unittest.main()
