import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equation_pmcr import data_upstream as D

EXPECTED_SABS_AUG = {
    "flip": {"v": False, "h": False, "t": False, "p": 0.25},
    "affine": {
        "rotate": 5,
        "shift": (5, 5),
        "shear": 5,
        "scale": (0.9, 1.2),
    },
    "elastic": {"alpha": 10, "sigma": 5},
    "patch": 256,
    "reduce_2d": True,
    "gamma_range": (0.5, 1.5),
}


def _manual_views(source, image, mask, seed, calls):
    """Run the author transform under a matched, explicitly saved seed."""
    comp = np.concatenate([np.asarray(image), np.asarray(mask)[..., None]], axis=-1)
    transform = source.augutils.transform_with_label({'aug': source.augutils.augs['sabs_aug']})
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        raw = [
            transform(comp, c_label=1, c_img=3, use_onehot=False, nclass=2)
            for _ in range(calls)
        ]
    finally:
        np.random.set_state(state)
    result = []
    for t_img, t_label in raw:
        result.append(
            (
                np.ascontiguousarray(t_img, dtype=np.float32),
                np.ascontiguousarray(t_label[..., 0]).astype(bool, copy=False),
            )
        )
    return result


def _run_with_seed(fn, seed, *args, **kwargs):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return fn(*args, **kwargs)
    finally:
        np.random.set_state(state)


class TestDataSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = D.load_data_upstream()
        cls.image = np.random.RandomState(0).normal(size=(24, 20, 3)).astype(np.float32)
        cls.mask = (np.random.RandomState(1).rand(24, 20) > 0.5).astype(np.uint8)

    def test_pin_hashes_and_exact_compatibility_transforms(self):
        manifest = self.source.manifest
        self.assertEqual(manifest["pin"], D.PIN)
        self.assertEqual(manifest["git_head"], D.PIN)
        self.assertIs(manifest["git_status_clean"], True)
        self.assertEqual(set(manifest["files"]), set(D.EXPECTED_SHA256))
        self.assertEqual(manifest["source_scope"], sorted(D.EXPECTED_SHA256))

        for rel, expected in D.EXPECTED_SHA256.items():
            entry = manifest["files"][rel]
            self.assertEqual(entry["sha256"], expected)
            self.assertEqual(entry["expected_sha256"], expected)
            self.assertEqual(entry["git_blob_sha256"], expected)
            self.assertEqual(len(entry["adapted_sha256"]), 64)
            raw = (D.UPSTREAM_ROOT / rel).read_text()
            for old, new in D.SOURCE_TRANSFORMS[rel]:
                self.assertEqual(raw.count(old), 1)
                self.assertEqual(entry["transforms"][0]["matched_count"], 1)
            if D.SOURCE_TRANSFORMS[rel]:
                self.assertNotEqual(entry["adapted_sha256"], entry["sha256"])
            else:
                self.assertEqual(entry["adapted_sha256"], entry["sha256"])

        adapted = self.source.transformed_sources
        image_source = adapted["dataloaders/image_transforms.py"]
        self.assertIn("from collections.abc import Sequence", image_source)
        self.assertNotIn("from collections import Sequence", image_source)
        self.assertIn("from scipy.ndimage import gaussian_filter", image_source)
        self.assertIn("from scipy.ndimage import map_coordinates", image_source)
        self.assertNotIn("scipy.ndimage.filters", image_source)
        self.assertNotIn("scipy.ndimage.interpolation", image_source)
        aug_source = adapted["dataloaders/augutils.py"]
        self.assertIn("from . import image_transforms as myit", aug_source)
        self.assertNotIn("import dataloaders.image_transforms", aug_source)
        self.assertEqual(
            adapted["dataloaders/dataset_utils.py"],
            (D.UPSTREAM_ROOT / "dataloaders/dataset_utils.py").read_text(),
        )

    def test_numpy_meshgrid_container_compatibility_preserves_coordinates(self):
        for shape in ((3, 4), (3, 4, 5)):
            coordinates = np.meshgrid(*[np.arange(n) for n in shape])
            historical = list(coordinates)
            original_order = [historical[1], historical[0]] + historical[2:]
            modern = tuple(coordinates)
            patched_order = [modern[1], modern[0]] + list(modern[2:])
            self.assertEqual(len(original_order), len(patched_order))
            for original, patched in zip(original_order, patched_order):
                self.assertIs(original, patched)
                np.testing.assert_array_equal(original, patched)

    def test_hash_guard_and_transform_count_guard_reject_changes(self):
        with self.assertRaises(RuntimeError):
            D._apply_transforms("dataloaders/augutils.py", "no import here\n")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in D.EXPECTED_SHA256:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(D.UPSTREAM_ROOT / rel, dest)
            tampered = root / "dataloaders/augutils.py"
            tampered.write_text(tampered.read_text() + "\n# tampered\n")
            with self.assertRaises(RuntimeError):
                D.load_data_upstream(root, verify_git=False)

    def test_manifest_declares_config_rng_and_no_substitutes(self):
        manifest = self.source.manifest
        cfg = manifest["declared_config"]
        self.assertEqual(cfg["modality"], "MR")
        self.assertEqual(cfg["normalization"], "dataset_utils.get_normalize_op('MR', [])")
        self.assertEqual(cfg["augmentation"], "augutils.augs['sabs_aug']")
        self.assertEqual(cfg["augmentation_parameters"], EXPECTED_SABS_AUG)
        self.assertEqual(
            cfg["transform"],
            {"c_label": 1, "c_img": 3, "use_onehot": False, "nclass": 2},
        )
        self.assertEqual(
            cfg["composition"], "np.concatenate([image, mask[..., None]], axis=-1)"
        )
        self.assertEqual(cfg["image_output"]["dtype"], "float32")
        self.assertEqual(cfg["mask_output"]["dtype"], "bool")
        self.assertEqual(cfg["mask_output"]["values"], [0, 1])

        self.assertEqual(self.source.sabs_aug, EXPECTED_SABS_AUG)
        self.assertEqual(self.source.augutils.augs["sabs_aug"], EXPECTED_SABS_AUG)

        rng = manifest["rng_policy"]
        self.assertEqual(rng["policy"], "seeded-shared-numpy-stream")
        self.assertEqual(
            rng["upstream_default"], "np.random.RandomState(None), OS entropy"
        )
        self.assertFalse(rng["global_random_state_monkeypatch"])
        self.assertFalse(rng["pixel_identical_to_upstream_default"])
        self.assertTrue(manifest['semantic_parity']['elastic_rng'].startswith('declared seeded-str'))

    def test_namespace_isolation_and_no_global_replacements(self):
        model_before = "_pmcr_ssl_alpnet" in sys.modules
        self.assertNotIn("dataloaders", sys.modules)

        first = D.load_data_upstream()
        self.assertNotIn("dataloaders", sys.modules)
        self.assertEqual("_pmcr_ssl_alpnet" in sys.modules, model_before)

        torch_module = sys.modules.get("torch")
        torchvision_module = sys.modules.get("torchvision")
        self.assertIsNotNone(torch_module)
        self.assertIsNotNone(torchvision_module)

        second = D.load_data_upstream()
        self.assertIsNot(first, second)
        self.assertIs(sys.modules["torch"], torch_module)
        self.assertIs(sys.modules["torchvision"], torchvision_module)
        self.assertNotIn("dataloaders", sys.modules)
        self.assertEqual("_pmcr_ssl_alpnet" in sys.modules, model_before)

        self.assertEqual(first.package.__name__, D.DATA_PACKAGE)
        self.assertEqual(first.dataloaders.__name__, D.DATA_SUBPACKAGE)
        self.assertIs(first.package.dataloaders, first.dataloaders)
        self.assertIs(first.dataloaders.image_transforms, first.image_transforms)
        self.assertIs(first.augutils.myit, first.image_transforms)
        for module, rel in (
            (first.dataset_utils, "dataloaders/dataset_utils.py"),
            (first.image_transforms, "dataloaders/image_transforms.py"),
            (first.augutils, "dataloaders/augutils.py"),
        ):
            self.assertTrue(module.__name__.startswith(D.DATA_SUBPACKAGE + "."))
            self.assertEqual(
                Path(module.__file__).resolve(), (D.UPSTREAM_ROOT / rel).resolve()
            )

    def test_stable_attributes_and_original_objects(self):
        self.assertTrue(hasattr(self.source, "dataset_utils"))
        self.assertTrue(hasattr(self.source, "augutils"))
        self.assertTrue(hasattr(self.source, "image_transforms"))
        self.assertTrue(hasattr(self.source, "manifest"))
        self.assertIs(self.source.augs, self.source.augutils.augs)
        self.assertIs(self.source.sabs_aug, self.source.augutils.augs["sabs_aug"])
        self.assertIs(
            self.source.transform_with_label,
            self.source.augutils.transform_with_label,
        )
        self.assertEqual(
            self.source.dataset_utils.__name__,
            f"{D.DATA_SUBPACKAGE}.dataset_utils",
        )
        self.assertEqual(
            self.source.augutils.__name__, f"{D.DATA_SUBPACKAGE}.augutils"
        )
        self.assertEqual(
            self.source.image_transforms.__name__,
            f"{D.DATA_SUBPACKAGE}.image_transforms",
        )

    def test_normalize_mr_reference_value_and_original_closure(self):
        volume = np.array([0.0, 1.0, 2.0, 3.0])
        expected = np.array(
            [
                -1.3416407864998738,
                -0.4472135954999579,
                0.4472135954999579,
                1.3416407864998738,
            ]
        )
        np.testing.assert_allclose(
            self.source.normalize_mr(volume), expected, rtol=0.0, atol=1e-15
        )
        direct = self.source.dataset_utils.get_normalize_op(
            "MR", [Path("/does/not/exist.nii.gz")]
        )(volume)
        np.testing.assert_array_equal(self.source.normalize_mr(volume), direct)

    def test_elastic_rng_completion_matches_explicit_np_random(self):
        original = self.source.original_elastic_transform_nd
        patched = self.source.image_transforms.elastic_transform_nd
        self.assertIsNot(original, patched)
        self.assertIs(patched.__wrapped__, original)
        self.assertEqual(patched.pmcr_rng_policy, "seeded-shared-numpy-stream")

        comp = np.random.RandomState(1234).rand(12, 10, 5).astype(np.float32)
        expected = _run_with_seed(
            original, 77, comp, alpha=10, sigma=5, random_state=np.random
        )
        actual = _run_with_seed(patched, 77, comp, alpha=10, sigma=5)
        np.testing.assert_array_equal(actual, expected)

        expected_explicit = original(
            comp, 10, 5, random_state=np.random.RandomState(9)
        )
        actual_explicit = patched(
            comp, 10, 5, random_state=np.random.RandomState(9)
        )
        np.testing.assert_array_equal(actual_explicit, expected_explicit)

    def test_view_matches_original_transform_manual_concat(self):
        expected = _manual_views(self.source, self.image, self.mask, 2024, 1)[0]
        actual = self.source.augment_view(self.image, self.mask, 2024)
        self.assertEqual(actual[0].dtype, np.float32)
        self.assertEqual(actual[1].dtype, np.bool_)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])

    def test_pair_matches_two_original_calls_and_view_is_first(self):
        manual = _manual_views(self.source, self.image, self.mask, 7, 2)
        pair = self.source.augment_pair(self.image, self.mask, 7)
        view = self.source.augment_view(self.image, self.mask, 7)
        for actual, expected in zip(pair, manual):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
        np.testing.assert_array_equal(view[0], pair[0][0])
        np.testing.assert_array_equal(view[1], pair[0][1])
        self.assertFalse(
            np.array_equal(pair[0][0], pair[1][0])
            and np.array_equal(pair[0][1], pair[1][1])
        )

    def test_seed_determinism_and_global_rng_restoration(self):
        view_a = self.source.augment_view(self.image, self.mask, 11)
        view_b = self.source.augment_view(self.image, self.mask, 11)
        view_c = self.source.augment_view(self.image, self.mask, 12)
        np.testing.assert_array_equal(view_a[0], view_b[0])
        np.testing.assert_array_equal(view_a[1], view_b[1])
        self.assertFalse(np.array_equal(view_a[0], view_c[0]))

        pair_a = self.source.augment_pair(self.image, self.mask, 11)
        pair_b = self.source.augment_pair(self.image, self.mask, 11)
        for left, right in zip(pair_a, pair_b):
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])

        np.random.seed(31415)
        baseline = np.random.get_state()
        expected_next = np.random.random(8)
        np.random.set_state(baseline)
        self.source.augment_view(self.image, self.mask, 99)
        np.testing.assert_array_equal(np.random.random(8), expected_next)

        np.random.set_state(baseline)
        self.source.augment_pair(self.image, self.mask, 99)
        np.testing.assert_array_equal(np.random.random(8), expected_next)

    def test_invalid_inputs_are_rejected_without_repair(self):
        with self.assertRaises(ValueError):
            self.source.augment_view(self.image[..., :2], self.mask, 0)
        with self.assertRaises(ValueError):
            self.source.augment_view(self.image, self.mask[:, :-1], 0)
        with self.assertRaises(ValueError):
            self.source.augment_view(self.image, self.mask * 2, 0)
        with self.assertRaises(ValueError):
            self.source.augment_view(self.image, self.mask.astype(np.float32) * 0.5, 0)

        bad_image = self.image.copy()
        bad_image[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.source.augment_view(bad_image, self.mask, 0)

        bad_mask = self.mask.astype(np.float32)
        bad_mask[0, 0] = np.inf
        with self.assertRaises(ValueError):
            self.source.augment_view(self.image, bad_mask, 0)

        with self.assertRaises(ValueError):
            self.source.augment_view(self.image, self.mask, -1)
        with self.assertRaises(TypeError):
            self.source.augment_view(self.image, self.mask, 1.0)

    def test_outputs_are_binary_numpy_and_inputs_are_not_mutated(self):
        image_before = self.image.copy()
        mask_before = self.mask.copy()
        image, mask = self.source.augment_view(self.image, self.mask, 3)
        np.testing.assert_array_equal(self.image, image_before)
        np.testing.assert_array_equal(self.mask, mask_before)

        self.assertIsInstance(image, np.ndarray)
        self.assertIsInstance(mask, np.ndarray)
        self.assertEqual(image.shape, self.image.shape)
        self.assertEqual(image.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(image)))
        self.assertEqual(mask.shape, self.mask.shape)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue(np.all((mask == 0) | (mask == 1)))

    def test_module_level_api_matches_source(self):
        source_view = self.source.augment_view(self.image, self.mask, 5)
        module_view = D.augment_view(self.image, self.mask, 5)
        np.testing.assert_array_equal(module_view[0], source_view[0])
        np.testing.assert_array_equal(module_view[1], source_view[1])

        source_pair = self.source.augment_pair(self.image, self.mask, 5)
        module_pair = D.augment_pair(self.image, self.mask, 5)
        for left, right in zip(module_pair, source_pair):
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])

        volume = np.array([0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(
            D.normalize_mr(volume), self.source.normalize_mr(volume)
        )


if __name__ == "__main__":
    unittest.main()
