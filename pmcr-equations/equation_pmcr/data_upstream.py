"""Load the pinned author data/augmentation code in an isolated namespace.

Provenance
----------
Upstream: ``pmcr-equations/upstream/ssl-alpnet`` at commit
``a3029d82768678982a57b3b09158f3ce3ded6b51``.  Only these author files are
loaded:

* ``dataloaders/dataset_utils.py`` (author ``get_normalize_op``),
* ``dataloaders/image_transforms.py`` (author affine/elastic/flip transforms),
* ``dataloaders/augutils.py`` (author ``augs``, ``transform_with_label``).

They are executed in the private package
``_pmcr_ssl_alpnet_data.dataloaders``.  That is distinct from the model
loader's ``_pmcr_ssl_alpnet`` namespace.  No top-level ``dataloaders``,
``torch`` or ``torchvision`` module is registered or replaced.  The author
files on disk are never modified.

Compatibility transforms
------------------------
The author files predate current Python/SciPy and use absolute data-loader
imports.  Three import-only shims are applied in memory, each guarded by an
exact match count of one:

1. ``image_transforms.py``: ``from collections import Sequence`` becomes
   ``from collections.abc import Sequence``.
2. ``image_transforms.py``: the removed SciPy paths
   ``scipy.ndimage.filters.gaussian_filter`` and
   ``scipy.ndimage.interpolation.map_coordinates`` become the same functions
   imported from ``scipy.ndimage``.
3. ``augutils.py``: ``import dataloaders.image_transforms as myit`` becomes
   ``from . import image_transforms as myit``.
4. NumPy 2 returns a tuple from meshgrid: convert its coordinate tail to a list
   before the author's list concatenation. Coordinate arrays are unchanged.

No augmentation parameter or algorithm is changed.

RNG policy
----------
The author ``elastic_transform_nd`` creates ``np.random.RandomState(None)``
when ``random_state`` is omitted, so seeding ``np.random`` alone would not make
the elastic draw deterministic.  The private module's global
``elastic_transform_nd`` is therefore a wrapper around the unchanged original
function.  It passes ``random_state=np.random`` only when the caller passed
``None``; an explicit random state is forwarded unchanged.  This is a declared
completion, not a global monkeypatch of numpy's ``RandomState``, and it is not
pixel-identical to the upstream OS-entropy trajectory.

``augment_view`` and ``augment_pair`` save and restore the global numpy state in
a ``finally`` block.  ``augment_pair`` seeds one shared numpy stream and invokes
the original transform twice on the same input, yielding two independent draws
for SSL.  ``augment_view`` is the GT helper: one seeded stream, one invocation.

Declared configuration
----------------------
MR normalization is exactly ``get_normalize_op('MR', [])``.  Augmentation is
exactly ``augs['sabs_aug']`` with
``c_label=1, c_img=3, use_onehot=False, nclass=2``.  The composed input is
``np.concatenate([image, mask[..., None]], axis=-1)``.  The returned image is
float32 HWC and the returned mask is boolean HW.  Inputs are validated for
shapes, finiteness, and mask values in {0, 1}; nothing is clipped, normalized,
or repaired.  These choices are recorded in the returned manifest.

No clinical arrays, weights, GPU work, or network training are used here.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import numbers
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

__all__ = [
    "PIN",
    "UPSTREAM_ROOT",
    "DATA_PACKAGE",
    "DATA_SUBPACKAGE",
    "EXPECTED_SHA256",
    "SOURCE_TRANSFORMS",
    "DEFAULT_ELASTIC_RANDOM_STATE",
    "DataSource",
    "load_data_upstream",
    "normalize_mr",
    "augment_view",
    "augment_pair",
]

PIN = "a3029d82768678982a57b3b09158f3ce3ded6b51"
UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream" / "ssl-alpnet"
DATA_PACKAGE = "_pmcr_ssl_alpnet_data"
DATA_SUBPACKAGE = f"{DATA_PACKAGE}.dataloaders"

EXPECTED_SHA256 = {
    "dataloaders/dataset_utils.py": "949571397513db582fa22f46a2e3555b7344fce739856e7c1c0e37472927ba55",
    "dataloaders/image_transforms.py": "485dddca89eed732ab5489366f8cbf534f4829127548ef738fc2df5fc22558aa",
    "dataloaders/augutils.py": "ec41150a76a64fa63e94a3f04ce382738f9974b51bd6dceeadd96af3cd49bc27",
}

SOURCE_TRANSFORMS: dict[str, tuple[tuple[str, str], ...]] = {
    "dataloaders/dataset_utils.py": (),
    "dataloaders/image_transforms.py": (
        ("from collections import Sequence\n", "from collections.abc import Sequence\n"),
        (
            "from scipy.ndimage.filters import gaussian_filter\n",
            "from scipy.ndimage import gaussian_filter\n",
        ),
        (
            "from scipy.ndimage.interpolation import map_coordinates\n",
            "from scipy.ndimage import map_coordinates\n",
        ),
        (
            '[coord[1], coord[0]] + coord[2:]',
            '[coord[1], coord[0]] + list(coord[2:])',
        ),
    ),
    "dataloaders/augutils.py": (
        (
            "import dataloaders.image_transforms as myit\n",
            "from . import image_transforms as myit\n",
        ),
    ),
}

# The declared RNG completion target: the seeded global numpy stream.
DEFAULT_ELASTIC_RANDOM_STATE = np.random


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> bytes:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.PIPE
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"cannot verify upstream git state at {root}: {exc}") from exc


def _apply_transforms(rel: str, raw: str) -> str:
    text = raw
    for old, new in SOURCE_TRANSFORMS[rel]:
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"source transform for {rel} matched {count} times, expected "
                f"exactly 1: {old!r}"
            )
        text = text.replace(old, new)
    return text


def _verify_sources(root: Path, *, verify_git: bool) -> dict[str, Any]:
    """Pin the three author files by SHA-256 and (optionally) git state."""
    git_head = None
    git_status_clean = None
    if verify_git:
        git_head = _git(root, "rev-parse", "HEAD").decode().strip()
        if git_head != PIN:
            raise RuntimeError(f"upstream HEAD is {git_head}, expected pinned {PIN}")
        status = _git(root, "status", "--porcelain").decode()
        if status.strip():
            raise RuntimeError(f"upstream checkout is dirty; refusing to load:\n{status}")
        git_status_clean = True

    files: dict[str, Any] = {}
    for rel, expected in EXPECTED_SHA256.items():
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"missing upstream data source file: {path}")
        raw_bytes = path.read_bytes()
        actual = _sha256_bytes(raw_bytes)
        if actual != expected:
            raise RuntimeError(
                f"upstream source hash mismatch for {rel}: {actual} != {expected}"
            )
        blob_hash = None
        if verify_git:
            blob = _git(root, "show", f"{PIN}:{rel}")
            blob_hash = _sha256_bytes(blob)
            if blob_hash != expected:
                raise RuntimeError(
                    f"git blob at pinned commit hashes to {blob_hash}, expected {expected}"
                )
        raw = raw_bytes.decode("utf-8")
        adapted = _apply_transforms(rel, raw)
        files[rel] = {
            "sha256": actual,
            "expected_sha256": expected,
            "git_blob_sha256": blob_hash,
            "adapted_sha256": _sha256_bytes(adapted.encode("utf-8")),
            "transforms": [
                {"old": old, "new": new, "matched_count": 1}
                for old, new in SOURCE_TRANSFORMS[rel]
            ],
        }

    return {
        "pin": PIN,
        "root": str(root),
        "git_head": git_head,
        "git_status_clean": git_status_clean,
        "files": files,
    }


def _elastic_with_default_stream(original: Callable[..., Any]) -> Callable[..., Any]:
    """Complete an omitted author ``random_state`` with the seeded numpy stream.

    The original function object is kept unchanged and remains available as
    ``DataSource.original_elastic_transform_nd``.  Only this private module's
    global name is rebound, which is exactly what the author's
    ``ElasticTransform`` resolves at call time.
    """

    @functools.wraps(original)
    def elastic_transform_nd(
        image,
        alpha,
        sigma,
        random_state=None,
        order=1,
        lazy=False,
    ):
        if random_state is None:
            random_state = DEFAULT_ELASTIC_RANDOM_STATE
        return original(
            image,
            alpha,
            sigma,
            random_state=random_state,
            order=order,
            lazy=lazy,
        )

    elastic_transform_nd.__wrapped__ = original
    setattr(elastic_transform_nd, 'pmcr_rng_policy', 'seeded-shared-numpy-stream')
    return elastic_transform_nd


def _declared_config(augutils: types.ModuleType) -> dict[str, Any]:
    return {
        "modality": "MR",
        "normalization": "dataset_utils.get_normalize_op('MR', [])",
        "augmentation": "augutils.augs['sabs_aug']",
        "augmentation_parameters": copy.deepcopy(augutils.augs["sabs_aug"]),
        "transform": {
            "c_label": 1,
            "c_img": 3,
            "use_onehot": False,
            "nclass": 2,
        },
        "composition": "np.concatenate([image, mask[..., None]], axis=-1)",
        "image_output": {"layout": "HWC", "channels": 3, "dtype": "float32"},
        "mask_output": {"layout": "HW", "dtype": "bool", "values": [0, 1]},
        "ssl_pair": (
            "one seeded numpy stream; the original transform is invoked twice "
            "on the same input for two independent draws"
        ),
        "gt_single_view": (
            "augment_view; one seeded numpy stream; the original transform is "
            "invoked once"
        ),
        "seed": "required integer in [0, 2**32 - 1]",
        "validation": (
            "shape, finiteness and mask values in {0, 1} only; no clipping, "
            "normalization or repair"
        ),
    }


def _rng_policy() -> dict[str, Any]:
    return {
        "policy": "seeded-shared-numpy-stream",
        "seed_api": "numpy.random.seed",
        "scope": (
            "per augment_view/augment_pair call; global numpy state is saved "
            "and restored in a finally block"
        ),
        "elastic_default": (
            "private-module wrapper passes random_state=np.random only when "
            "the caller passed None"
        ),
        "upstream_default": "np.random.RandomState(None), OS entropy",
        "global_random_state_monkeypatch": False,
        "pixel_identical_to_upstream_default": False,
        "note": (
            "This makes seeded augmentation reproducible; it does not claim "
            "the upstream OS-entropy stochastic trajectory"
        ),
    }


def _semantic_parity() -> dict[str, str]:
    return {
        "dataset_utils": "author get_normalize_op/MR closure, unaltered",
        "image_transforms": "author transform algorithms, import-only shims",
        "augutils": "author augs and transform_with_label, import-only shim",
        "elastic_rng": "declared seeded-stream completion for omitted random_state",
        "output_conversion": (
            "author output image cast to float32 and compact label squeezed to "
            "bool; no clipping or normalization"
        ),
    }


@dataclass
class DataSource:
    """Loaded author data source with stable access attributes."""

    package: types.ModuleType
    dataloaders: types.ModuleType
    dataset_utils: types.ModuleType
    image_transforms: types.ModuleType
    augutils: types.ModuleType
    manifest: dict[str, Any]
    transformed_sources: dict[str, str] = field(repr=False)
    original_elastic_transform_nd: Callable[..., Any] = field(repr=False)
    _normalize_mr: Callable[[Any], Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._normalize_mr = self.dataset_utils.get_normalize_op("MR", [])

    @property
    def augs(self) -> dict[str, Any]:
        return self.augutils.augs

    @property
    def sabs_aug(self) -> dict[str, Any]:
        return self.augutils.augs["sabs_aug"]

    @property
    def transform_with_label(self) -> Callable[..., Any]:
        return self.augutils.transform_with_label

    def normalize_mr(self, volume):
        """Delegate to the original ``get_normalize_op('MR', [])`` closure."""
        return self._normalize_mr(volume)

    def augment_view(self, image, mask, seed):
        """Return one augmented ``(image HWC float32, mask HW bool)`` view."""
        return _augment(self, image, mask, seed, views=1)[0]

    def augment_pair(self, image, mask, seed):
        """Return two independent draws of the same SSL input."""
        first, second = _augment(self, image, mask, seed, views=2)
        return first, second


def load_data_upstream(
    upstream_root: str | Path | None = None,
    *,
    verify_git: bool = True,
) -> DataSource:
    """Load the pinned author data modules in a fresh private namespace.

    File SHA-256 values are always checked.  ``verify_git=True`` additionally
    requires the pinned commit, a clean checkout, and matching git blobs.
    """
    root = Path(upstream_root) if upstream_root is not None else UPSTREAM_ROOT
    root = root.resolve()
    manifest = _verify_sources(root, verify_git=verify_git)

    package = types.ModuleType(DATA_PACKAGE)
    setattr(package, '__path__', [str(root)])
    package.__package__ = DATA_PACKAGE
    package.__file__ = str(root)
    sys.modules[DATA_PACKAGE] = package

    dataloaders = types.ModuleType(DATA_SUBPACKAGE)
    setattr(dataloaders, '__path__', [str(root / 'dataloaders')])
    dataloaders.__package__ = DATA_SUBPACKAGE
    dataloaders.__file__ = str(root / "dataloaders" / "__init__.py")
    sys.modules[DATA_SUBPACKAGE] = dataloaders
    setattr(package, 'dataloaders', dataloaders)

    transformed: dict[str, str] = {}

    def execute(module: types.ModuleType, rel: str) -> None:
        path = root / rel
        adapted = _apply_transforms(rel, path.read_text(encoding="utf-8"))
        transformed[rel] = adapted
        exec(compile(adapted, str(path), "exec"), module.__dict__)

    dataset_utils = types.ModuleType(f"{DATA_SUBPACKAGE}.dataset_utils")
    dataset_utils.__package__ = DATA_SUBPACKAGE
    dataset_utils.__file__ = str(root / "dataloaders" / "dataset_utils.py")
    sys.modules[dataset_utils.__name__] = dataset_utils
    setattr(dataloaders, 'dataset_utils', dataset_utils)
    execute(dataset_utils, "dataloaders/dataset_utils.py")

    image_transforms = types.ModuleType(f"{DATA_SUBPACKAGE}.image_transforms")
    image_transforms.__package__ = DATA_SUBPACKAGE
    image_transforms.__file__ = str(root / "dataloaders" / "image_transforms.py")
    sys.modules[image_transforms.__name__] = image_transforms
    setattr(dataloaders, 'image_transforms', image_transforms)
    execute(image_transforms, "dataloaders/image_transforms.py")

    original_elastic = getattr(image_transforms, 'elastic_transform_nd')
    if not callable(original_elastic):
        raise RuntimeError('Author elastic transform is not callable')
    setattr(image_transforms, 'elastic_transform_nd', _elastic_with_default_stream(original_elastic))

    augutils = types.ModuleType(f"{DATA_SUBPACKAGE}.augutils")
    augutils.__package__ = DATA_SUBPACKAGE
    augutils.__file__ = str(root / "dataloaders" / "augutils.py")
    sys.modules[augutils.__name__] = augutils
    setattr(dataloaders, 'augutils', augutils)
    execute(augutils, "dataloaders/augutils.py")

    manifest["package"] = DATA_PACKAGE
    manifest["subpackage"] = DATA_SUBPACKAGE
    manifest["source_scope"] = sorted(EXPECTED_SHA256)
    manifest["declared_config"] = _declared_config(augutils)
    manifest["rng_policy"] = _rng_policy()
    manifest["semantic_parity"] = _semantic_parity()

    return DataSource(
        package=package,
        dataloaders=dataloaders,
        dataset_utils=dataset_utils,
        image_transforms=image_transforms,
        augutils=augutils,
        manifest=manifest,
        transformed_sources=transformed,
        original_elastic_transform_nd=original_elastic,
    )


def _validate_seed(seed) -> int:
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer")
    value = int(seed)
    if not 0 <= value < 2**32:
        raise ValueError("seed must be in [0, 2**32 - 1]")
    return value


def _compose_and_validate(image, mask) -> tuple[np.ndarray, tuple[int, int]]:
    image_arr = np.asarray(image)
    mask_arr = np.asarray(mask)

    if image_arr.ndim != 3 or image_arr.shape[2] != 3:
        raise ValueError("image must have shape [H, W, 3]")
    height, width = image_arr.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("image must be non-empty")
    if mask_arr.ndim != 2 or mask_arr.shape != (height, width):
        raise ValueError("mask must have shape [H, W] matching the image")

    if image_arr.dtype.kind not in "iufb" or image_arr.dtype.kind == "b":
        raise ValueError("image must have a real numeric dtype")
    if mask_arr.dtype.kind not in "iufb":
        raise ValueError("mask must have a real numeric or boolean dtype")

    if not np.all(np.isfinite(image_arr)):
        raise ValueError("image contains non-finite values")
    if not np.all(np.isfinite(mask_arr)):
        raise ValueError("mask contains non-finite values")
    if not np.all((mask_arr == 0) | (mask_arr == 1)):
        raise ValueError("mask values must be 0 or 1")

    comp = np.concatenate([image_arr, mask_arr[..., None]], axis=-1)
    return comp, (height, width)


def _postprocess(outcome, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    image, label = outcome
    image_arr = np.asarray(image)
    label_arr = np.asarray(label)

    if image_arr.shape != (height, width, 3):
        raise RuntimeError(f"author transform returned image shape {image_arr.shape}")
    if label_arr.shape != (height, width, 1):
        raise RuntimeError(f"author transform returned label shape {label_arr.shape}")
    if not np.all(np.isfinite(image_arr)):
        raise RuntimeError("author transform returned non-finite image values")
    if not np.all((label_arr == 0) | (label_arr == 1)):
        raise RuntimeError("author transform returned non-binary labels")

    image_out = np.ascontiguousarray(image_arr, dtype=np.float32)
    mask_out = np.ascontiguousarray(label_arr[..., 0]).astype(bool, copy=False)
    return image_out, mask_out


def _augment(
    source: DataSource,
    image,
    mask,
    seed,
    *,
    views: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    comp, shape = _compose_and_validate(image, mask)
    seed_value = _validate_seed(seed)
    transform = source.augutils.transform_with_label({'aug': source.augutils.augs['sabs_aug']})

    state = np.random.get_state()
    np.random.seed(seed_value)
    try:
        outcomes = [
            transform(comp, c_label=1, c_img=3, use_onehot=False, nclass=2)
            for _ in range(views)
        ]
    finally:
        np.random.set_state(state)

    return tuple(_postprocess(outcome, shape) for outcome in outcomes)


_DEFAULT_SOURCE: DataSource | None = None


def _default_source() -> DataSource:
    global _DEFAULT_SOURCE
    if _DEFAULT_SOURCE is None:
        _DEFAULT_SOURCE = load_data_upstream()
    return _DEFAULT_SOURCE


def normalize_mr(volume):
    """MR z-score using the original author normalization closure."""
    return _default_source().normalize_mr(volume)


def augment_view(image, mask, seed):
    """One GT view: ``(float32 HWC image, bool HW mask)``."""
    return _default_source().augment_view(image, mask, seed)


def augment_pair(image, mask, seed):
    """Two independent SSL draws of the same input."""
    return _default_source().augment_pair(image, mask, seed)
