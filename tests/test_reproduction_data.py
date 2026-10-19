"""Checks of the CHAOS T2SPIR data stage: protocol, preprocessing ports, and volume access.

The protocol and volume-access checks run everywhere.  Checks that need the medical
stack (SimpleITK / pydicom / scikit-image) are skipped only when those libraries are
missing; in the working XPU environment they must run.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from pmcr.reproduction import protocol
from pmcr.reproduction.data import MANIFEST_NAME, ChaosVolumes, RuntimeVolumeDataset

try:
    import pydicom  # noqa: F401
    import SimpleITK as sitk
    from skimage import io as skio  # noqa: F401
except ImportError:  # pragma: no cover - environment without the medical stack
    sitk = None

if sitk is not None:
    from pmcr.reproduction import preprocess
else:  # pragma: no cover - environment without the medical stack
    preprocess = None

NEEDS_MEDICAL = unittest.skipUnless(
    sitk is not None,
    "medical libraries (SimpleITK/pydicom/scikit-image) are not installed",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "chaos" / "processed"
AUDIT_DIR = REPO_ROOT / "data" / "chaos" / "audit"


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.pids = protocol.CANONICAL_PATIENT_IDS

    def test_canonical_patient_ids_are_numerically_sorted(self):
        self.assertEqual(len(self.pids), 20)
        self.assertEqual(list(self.pids), sorted(self.pids, key=int))

    def test_every_fold_is_disjoint_and_wraps_the_support(self):
        self.assertEqual(len(self.pids), 20)
        for fold in range(5):
            split = protocol.patient_split(self.pids, fold)
            train, query, support = split["train_ids"], split["query_ids"], split["support_id"]
            self.assertEqual(len(train), 15)
            self.assertEqual(len(query), 4)
            self.assertIsInstance(support, str)
            self.assertEqual(list(query), list(self.pids[4 * fold:4 * fold + 4]))
            self.assertEqual(support, self.pids[(4 * fold + 4) % 20])
            self.assertEqual(set(train) & set(query), set())
            self.assertNotIn(support, train)
            self.assertNotIn(support, query)
            self.assertEqual(set(train) | set(query) | {support}, set(self.pids))
        self.assertEqual(protocol.patient_split(self.pids, 4)["support_id"], self.pids[0])

    def test_split_is_independent_of_input_order(self):
        shuffled = list(reversed(self.pids))
        for fold in range(5):
            self.assertEqual(
                protocol.patient_split(shuffled, fold),
                protocol.patient_split(self.pids, fold),
            )

    def test_patient_split_rejects_bad_folds(self):
        # deliberately wrong runtime types: the fold guard must reject them
        bad_folds: list[Any] = [-1, 5, 2.0, True, "0"]
        for fold in bad_folds:
            with self.assertRaises(ValueError):
                protocol.patient_split(self.pids, fold)

    def test_group_classes_are_inverse(self):
        self.assertEqual(protocol.group_classes(0), ((1, 4), (2, 3)))
        self.assertEqual(protocol.group_classes(1), ((2, 3), (1, 4)))
        train, test = protocol.group_classes(1)
        self.assertEqual(set(train) | set(test), set(protocol.ORGAN_CLASS_IDS))
        with self.assertRaises(ValueError):
            protocol.group_classes(2)

    def test_support_slice_indices_uses_part_centres(self):
        labels = np.zeros((6, 4, 4), np.uint8)
        labels[:, 0, 0] = 1
        labels[2:, 1, 1] = 3
        self.assertEqual(protocol.support_slice_indices(labels, 1), (1, 3, 5))
        self.assertEqual(protocol.support_slice_indices(labels, 3), (2, 4, 5))

    def test_support_slice_indices_handles_a_single_positive_slice(self):
        labels = np.zeros((5, 3, 3), np.uint8)
        labels[4, 0, 0] = 4
        self.assertEqual(protocol.support_slice_indices(labels, 4), (4, 4, 4))

    def test_support_slice_indices_rejects_missing_class(self):
        labels = np.zeros((3, 3, 3), np.uint8)
        labels[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            protocol.support_slice_indices(labels, 2)
        with self.assertRaises(ValueError):
            protocol.support_slice_indices(labels, 0)

    def test_query_part_index_tiny_range_and_clamping(self):
        self.assertEqual(protocol.query_part_index(5, 5, 5), 0)
        self.assertEqual(protocol.query_part_index(0, 0, 0), 0)
        # an inverted ROI is a caller error, not a part selection
        with self.assertRaises(ValueError):
            protocol.query_part_index(0, 3, 2)
        parts = [protocol.query_part_index(z, 0, 9) for z in range(10)]
        self.assertEqual(parts, [0, 0, 0, 1, 1, 1, 2, 2, 2, 2])

    def test_organ_roi_range_spans_internal_gaps(self):
        labels = np.zeros((6, 3, 3), np.uint8)
        labels[1, 0, 0] = 2
        labels[4, 0, 0] = 2
        self.assertEqual(protocol.organ_roi_range(labels, 2), (1, 4))
        with self.assertRaises(ValueError):
            protocol.organ_roi_range(labels, 4)

    def test_candidate_ssl_slices_filter_only_the_training_pool(self):
        labels = np.zeros((4, 3, 3), np.uint8)
        labels[2, 0, 0] = 1
        pseudo = np.zeros((4, 3, 3), np.int32)
        pseudo[0, 0, 0] = 1
        pseudo[2, 0, 0] = 2
        self.assertEqual(list(protocol.candidate_ssl_slices(pseudo, labels, (1,), protocol.SETTING_1)), [0, 2])
        # Setting 2 drops the test-class slice from the *training* pool only
        self.assertEqual(list(protocol.candidate_ssl_slices(pseudo, labels, (1,), protocol.SETTING_2)), [0])
        # the query-side organ ROI is the same under either setting
        self.assertEqual(protocol.organ_roi_range(labels, 1), (2, 2))
        with self.assertRaises(ValueError):
            protocol.candidate_ssl_slices(pseudo, labels, (1,), "setting3")
        with self.assertRaises(ValueError):
            protocol.candidate_ssl_slices(pseudo.astype(np.float32), labels, (1,))


def _write_synthetic_processed(root, patient_id, scale):
    rng = np.random.default_rng(int(patient_id))
    slices = 3
    image = rng.normal(loc=scale, scale=1.0, size=(slices, 256, 256)).astype(np.float32)
    label = np.zeros((slices, 256, 256), np.uint8)
    for class_id in protocol.ORGAN_CLASS_IDS:
        label[:, class_id * 8:class_id * 8 + 4, :6] = class_id
    pseudo = np.zeros((slices, 256, 256), np.int32)
    pseudo[:, 0, 0] = 1
    np.savez_compressed(
        root / f"chaos_t2spir_{patient_id}.npz",
        image=image,
        label=label,
        origin=np.zeros(3),
        spacing=np.array([1.25, 1.25, 7.70]),
        crop_reference=np.array([128, 128]),
        crop_size=np.array([256, 256]),
        class_ids_present=np.arange(1, 5, dtype=np.uint8),
    )
    np.savez_compressed(
        root / f"chaos_t2spir_{patient_id}_pseudo.npz",
        pseudo=pseudo,
        foreground=(pseudo > 0).astype(np.uint8),
    )
    return {
        "patient_id": patient_id,
        "npz": f"chaos_t2spir_{patient_id}.npz",
        "pseudo_npz": f"chaos_t2spir_{patient_id}_pseudo.npz",
    }


class VolumeAccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        subjects = [
            _write_synthetic_processed(cls.tmp, "1", 100.0),
            _write_synthetic_processed(cls.tmp, "2", 5.0),
        ]
        manifest = {
            "schema_version": 1,
            "class_names": list(protocol.CLASS_NAMES),
            "subjects": subjects,
        }
        (cls.tmp / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        cls.volumes = ChaosVolumes(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_patient_ids_are_sorted_and_len_matches(self):
        self.assertEqual(self.volumes.patient_ids, ("1", "2"))
        self.assertEqual(len(self.volumes), 2)
        self.assertIn("2", self.volumes)

    def test_get_returns_expected_shapes_and_dtypes(self):
        item = self.volumes.get("1")
        for key in ("image", "raw_image", "label", "pseudo", "foreground", "metadata", "mean", "std"):
            self.assertIn(key, item)
        self.assertEqual(item["image"].shape, (3, 256, 256))
        self.assertEqual(item["image"].dtype, np.float32)
        self.assertEqual(item["raw_image"].dtype, np.float32)
        self.assertEqual(item["label"].dtype, np.uint8)
        self.assertEqual(item["pseudo"].dtype, np.int32)
        self.assertEqual(item["metadata"]["patient_id"], "1")
        self.assertAlmostEqual(float(item["raw_image"].mean()), 100.0, delta=0.5)
        self.assertAlmostEqual(item["std"], 1.0, delta=0.5)

    def test_normalization_is_whole_volume_and_per_subject(self):
        for patient_id in self.volumes.patient_ids:
            item = self.volumes.get(patient_id)
            self.assertAlmostEqual(float(item["image"].mean()), 0.0, places=4)
            self.assertAlmostEqual(float(item["image"].std()), 1.0, places=3)
        # a global (train-set) mean/std would leave the low-intensity subject far from 0
        self.assertLess(abs(float(self.volumes.get("2")["image"].mean())), 1e-3)

    def test_foreground_and_class_masks(self):
        labels = self.volumes.label("2")
        self.assertTrue(np.array_equal(self.volumes.foreground_mask("2"), labels != 0))
        self.assertTrue(np.array_equal(self.volumes.class_mask("2", 3), labels == 3))
        self.assertEqual(self.volumes.present_class_ids("1"), (1, 2, 3, 4))
        with self.assertRaises(ValueError):
            self.volumes.class_mask("1", 9)

    def test_runtime_dataset_exposes_whole_volumes(self):
        dataset = RuntimeVolumeDataset(self.volumes)
        self.assertEqual(len(dataset), 2)
        for index, patient_id in enumerate(self.volumes.patient_ids):
            item = dataset[index]
            self.assertEqual(item["patient_id"], patient_id)
            self.assertEqual(tuple(item["image"].shape), (3, 256, 256))
            self.assertEqual(item["image"].dtype, __import__("torch").float32)
            self.assertEqual(item["label"].dtype, __import__("torch").uint8)
            self.assertEqual(item["pseudo"].dtype, __import__("torch").int32)
            stored = self.volumes.get(patient_id)
            self.assertTrue(np.array_equal(item["image"].numpy(), stored["image"]))
            self.assertEqual(item["std"], stored["std"])
        subset = RuntimeVolumeDataset(self.volumes, ["2"])
        self.assertEqual([item["patient_id"] for item in [subset[0]]], ["2"])
        with self.assertRaises(KeyError):
            RuntimeVolumeDataset(self.volumes, ["99"])

    def test_manifest_validation_rejects_missing_pseudo_file(self):
        broken = Path(tempfile.mkdtemp())
        try:
            subject = _write_synthetic_processed(broken, "1", 1.0)
            (broken / subject["pseudo_npz"]).unlink()
            (broken / MANIFEST_NAME).write_text(
                json.dumps({"schema_version": 1, "class_names": list(protocol.CLASS_NAMES),
                            "subjects": [subject]}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                ChaosVolumes(broken)
        finally:
            shutil.rmtree(broken)

    def test_manifest_validation_rejects_unknown_class_names(self):
        broken = Path(tempfile.mkdtemp())
        try:
            subject = _write_synthetic_processed(broken, "1", 1.0)
            (broken / MANIFEST_NAME).write_text(
                json.dumps({"schema_version": 1, "class_names": ["background", "liver"],
                            "subjects": [subject]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ChaosVolumes(broken)
        finally:
            shutil.rmtree(broken)


@NEEDS_MEDICAL
class PreprocessPortTests(unittest.TestCase):
    def test_clip_histogram_clips_the_top_percentile(self):
        assert preprocess is not None, "the medical stack is required"
        array = np.linspace(0.0, 100.0, 1000, dtype=np.float32).reshape(10, 10, 10)
        clipped, upper = preprocess.clip_histogram(array)
        self.assertEqual(upper, float(np.percentile(array, 99.5)))
        self.assertEqual(float(clipped.max()), upper)
        self.assertEqual(int((clipped == upper).sum()), int((array >= upper).sum()))
        # the reference assigns in place, so an integer volume truncates the threshold
        integral, integral_upper = preprocess.clip_histogram(np.arange(1000, dtype=np.uint16))
        self.assertEqual(integral.dtype, np.uint16)
        self.assertEqual(int(integral.max()), int(integral_upper))

    def test_image_crop_centred_hand_case(self):
        assert preprocess is not None, "the medical stack is required"
        volume = np.arange(3 * 5 * 5, dtype=np.float32).reshape(3, 5, 5).transpose(1, 2, 0)
        patch = preprocess.image_crop(volume, [3, 3], [2, 2], padval=-1.0)
        self.assertEqual(patch.shape, (3, 3, 3))
        # the reference +1 expansion takes [ctr-2, ctr+2) before trimming to the crop size
        np.testing.assert_array_equal(patch, volume[0:3, 0:3, :])

    def test_image_crop_pads_small_volumes_with_the_pad_value(self):
        assert preprocess is not None, "the medical stack is required"
        volume = np.full((2, 2, 1), 7.0, dtype=np.float32)
        patch = preprocess.image_crop(volume, [4, 4], [1, 1], padval=0.0)
        self.assertEqual(patch.shape, (4, 4, 1))
        np.testing.assert_array_equal(patch[1:3, 1:3, 0], np.full((2, 2), 7.0))
        self.assertEqual(float(patch[0, 0, 0]), 0.0)
        self.assertEqual(float(patch[3, 3, 0]), 0.0)

    def test_resample_by_res_uses_the_notebook_size_rule(self):
        assert preprocess is not None and sitk is not None, "the medical stack is required"
        array = np.zeros((2, 2, 2), np.float32)
        array[0, 0, 0] = 1.0
        obj = sitk.GetImageFromArray(array)
        obj.SetSpacing((2.0, 2.0, 2.0))
        resampled = preprocess.resample_by_res(obj, (1.0, 1.0, 1.0))
        self.assertEqual(resampled.GetSize(), (5, 5, 5))
        self.assertEqual(preprocess.expected_resampled_size(obj, (1.0, 1.0, 1.0)), (5, 5, 5))

    def test_resample_label_onehot_round_trip_hand_case(self):
        assert preprocess is not None and sitk is not None, "the medical stack is required"
        # 2x2x2 volume at 2 mm: a single voxel resampled to 1 mm spreads with weights
        # (1, 0.5, 0, 0.5, 0) per axis, so np.rint keeps exactly one voxel per class.
        label = np.zeros((2, 2, 2), np.uint8)
        label[0, 0, 0] = 63
        label[1, 1, 1] = 126
        obj = sitk.GetImageFromArray(label)
        obj.SetSpacing((2.0, 2.0, 2.0))
        out = preprocess.resample_label_onehot(obj, (1.0, 1.0, 1.0))
        self.assertEqual(out.shape, (5, 5, 5))
        self.assertEqual(set(np.unique(out).tolist()), {0, 63, 126})
        self.assertEqual(int((out == 63).sum()), 1)
        self.assertEqual(int((out == 126).sum()), 1)
        self.assertEqual(int(out[0, 0, 0]), 63)
        self.assertEqual(int(out[2, 2, 2]), 126)

    def test_resample_label_onehot_rejects_unexpected_values(self):
        assert preprocess is not None and sitk is not None, "the medical stack is required"
        label = np.zeros((2, 2, 2), np.uint8)
        label[0, 0, 0] = 7
        with self.assertRaises(ValueError):
            preprocess.resample_label_onehot(sitk.GetImageFromArray(label), (1.0, 1.0, 1.0))

    def test_raw_to_class_does_not_shift_when_an_organ_is_missing(self):
        assert preprocess is not None, "the medical stack is required"
        raw = np.array([[[0, 63], [189, 252]]], np.uint8)  # no right kidney (126)
        mapped = preprocess.raw_to_class(raw)
        self.assertEqual(mapped.tolist(), [[[0, 1], [3, 4]]])
        self.assertNotIn(2, set(mapped.ravel().tolist()))
        with self.assertRaises(ValueError):
            preprocess.raw_to_class(np.array([[[1]]], np.uint8))

    def test_superpixel_masking_renumbers_contiguously(self):
        assert preprocess is not None, "the medical stack is required"
        raw = np.array([[0, 0, 1, 1], [0, 0, 2, 2], [0, 0, 2, 2]], np.int32)
        mask = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], np.float32)
        out = preprocess.superpixel_masking2d(raw, mask)
        self.assertEqual(set(np.unique(out).tolist()) - {0}, {1, 2})
        self.assertEqual(int((out == 1).sum()), 2)
        self.assertEqual(int((out == 2).sum()), 2)
        # a superpixel fully outside the mask consumes no id
        only_second = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]], np.float32)
        out2 = preprocess.superpixel_masking2d(raw, only_second)
        self.assertEqual(set(np.unique(out2).tolist()) - {0}, {1})
        self.assertEqual(int((out2 == 1).sum()), 4)

    def test_superpixel_masking_drops_the_raw_background_label(self):
        assert preprocess is not None, "the medical stack is required"
        # raw Felzenszwalb label 0 is background in the reference and never gets an id
        raw = np.array([[0, 0], [1, 1]], np.int32)
        out = preprocess.superpixel_masking2d(raw, np.ones((2, 2), np.float32))
        self.assertEqual(out.tolist(), [[0, 0], [1, 1]])

    def test_foreground_mask2d_keeps_the_largest_component(self):
        assert preprocess is not None, "the medical stack is required"
        image = np.full((8, 8), 10.0, np.float32)
        image[0:2, 0:2] = 100.0
        image[4:7, 4:7] = 100.0
        mask = preprocess.foreground_mask2d(image, 50.0)
        self.assertEqual(int(mask.sum()), 9)
        empty = preprocess.foreground_mask2d(np.zeros((4, 4), np.float32), 50.0)
        self.assertEqual(int(empty.sum()), 0)

    def test_write_guard_refuses_different_content(self):
        assert preprocess is not None, "the medical stack is required"
        tmp = Path(tempfile.mkdtemp())
        try:
            target = tmp / "volume.npz"
            arrays = {"label": np.zeros((2, 3, 3), np.uint8)}
            self.assertEqual(preprocess._write_npz_guarded(target, arrays), "written")
            self.assertEqual(preprocess._write_npz_guarded(target, arrays), "verified_identical")
            with self.assertRaises(RuntimeError):
                preprocess._write_npz_guarded(target, {"label": np.ones((2, 3, 3), np.uint8)})

            manifest = tmp / "manifest.json"
            payload = {"schema_version": 1, "generated_utc": "first"}
            self.assertEqual(preprocess._write_json_guarded(manifest, payload), "written")
            payload = {"schema_version": 1, "generated_utc": "second"}
            self.assertEqual(preprocess._write_json_guarded(manifest, payload), "verified_identical")
            with self.assertRaises(RuntimeError):
                preprocess._write_json_guarded(manifest, {"schema_version": 2, "generated_utc": "second"})
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(
    (PROCESSED_DIR / MANIFEST_NAME).is_file(),
    "run pmcr.reproduction.preprocess.preprocess_dataset() to build the real manifest first",
)
class RealChaosManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.volumes = ChaosVolumes(PROCESSED_DIR, cache_size=1)

    def test_all_twenty_patients_in_canonical_order(self):
        self.assertEqual(self.volumes.patient_ids, protocol.CANONICAL_PATIENT_IDS)
        self.assertTrue(self.volumes.manifest["canonical_patient_set"])
        self.assertEqual(self.volumes.manifest["summary"]["subjects"], 20)

    def test_manifest_records_native_geometry_and_the_converter_departure(self):
        manifest = self.volumes.manifest
        self.assertIn("native grid", manifest["converter_departure"])
        for record in manifest["subjects"]:
            geometry = record["geometry"]
            self.assertEqual(geometry["slice_positions"], sorted(geometry["slice_positions"]))
            self.assertEqual(len(geometry["slice_positions"]), len(geometry["slice_order"]))
            self.assertEqual(len(geometry["slice_order"]), len(geometry["ground_order"]))
            self.assertEqual(len(geometry["slice_positions"]), record["input"]["slice_count"])
            self.assertEqual(record["raster"]["comparison"], "exact")
            self.assertEqual(record["shapes"]["cropped"][1:], [256, 256])
            self.assertTrue(record["preprocess"]["label_grid_matches_image_grid"])
            self.assertEqual(record["pseudo"]["min_size"], 400)
            self.assertEqual(record["pseudo"]["sigma"], 1)
            self.assertAlmostEqual(record["pseudo"]["fg_thresh"], 50.0001, places=6)
            self.assertTrue(geometry["direction_matches_iop"])
            self.assertEqual(record["laterality"]["flip_applied"], False)
            self.assertIn("left_kidney_column_centroid", record["laterality"])

    def test_every_volume_preserves_all_four_organs_and_contiguous_pseudo_ids(self):
        for patient_id in self.volumes.patient_ids:
            item = self.volumes.get(patient_id)
            self.assertEqual(item["label"].dtype, np.uint8)
            self.assertEqual(item["pseudo"].dtype, np.int32)
            self.assertEqual(item["image"].dtype, np.float32)
            self.assertEqual(tuple(item["image"].shape[1:]), (256, 256))
            self.assertTrue(np.array_equal(item["class_ids_present"], (1, 2, 3, 4)))
            self.assertEqual(sorted(set(item["label"].ravel().tolist())), [0, 1, 2, 3, 4])
            self.assertAlmostEqual(float(item["image"].mean()), 0.0, places=4)
            self.assertAlmostEqual(float(item["image"].std()), 1.0, places=3)
            # every pseudo-labelled voxel lies inside the foreground mask (the raw
            # Felzenszwalb background superpixel gets no pseudo id)
            self.assertTrue(
                np.array_equal(item["pseudo"] > 0, (item["pseudo"] > 0) & (item["foreground"] > 0))
            )
            self.assertGreaterEqual(int(item["foreground"].sum()), int((item["pseudo"] > 0).sum()))
            for index in range(item["pseudo"].shape[0]):
                values = set(item["pseudo"][index].ravel().tolist())
                self.assertEqual(values, set(range(max(values) + 1)))

    def test_checks_json_documents_classes_and_overlay_paths(self):
        checks_path = AUDIT_DIR / "checks.json"
        if not checks_path.is_file():
            self.skipTest("audit checks.json was not written")
        checks = json.loads(checks_path.read_text(encoding="utf-8"))
        self.assertEqual(checks["patient_count"], 20)
        self.assertEqual(checks["total_slices"], 623)
        self.assertTrue(checks["summary"]["all_subjects_have_all_organs"])
        self.assertEqual(len(checks["overlays"]), 4)
        for overlay in checks["overlays"]:
            self.assertTrue(Path(overlay["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
