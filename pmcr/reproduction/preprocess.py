"""Offline CHAOS T2SPIR preprocessing (REAL CHAOS baseline, data stage).

Ports the ALP preprocessing recipe onto the *native* DICOM/ground-truth-PNG grid
and writes validated per-patient NPZ volumes plus a manifest.

Reference recipe (pinned):
https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/
blob/a3029d82768678982a57b3b09158f3ce3ded6b51/data/CHAOST2/image_normalize.ipynb
and .../data/pseudolabel_gen.ipynb

Per subject:

1. joint slice ordering of the DICOM series and its paired ground-truth PNGs by
   ``ImagePositionPatient . cross(IOP_row, IOP_col)``;
2. ``SimpleITK.ImageSeriesReader`` over that exact ``.dcm`` file list, with the
   resulting raster asserted equal to the native pydicom pixel array (rescale
   slope/intercept accounted for) for every slice;
3. label stack read in the same order and given ``CopyInformation(image)``;
4. top-0.5% histogram clip, linear resample to ``(1.25, 1.25, 7.70)`` mm, and a
   centered 256x256 in-plane crop identical to the notebook;
5. raw grey levels mapped to class ids through the fixed mapping in
   :mod:`pmcr.reproduction.protocol` (never through value ordering);
6. per-slice Felzenszwalb pseudo-labels from the *raw* (not z-scored) processed
   intensities of the cropped volume.

Converter departure: the historical recipe converted DICOM to NIfTI (``dcm2nii``)
and then produced flipped PNG label stacks.  This pipeline never leaves the native
grid, so that conversion and its flip are intentionally not applied -- see
:data:`CONVERTER_DEPARTURE`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage import io as skio
from skimage.measure import label as measure_label
from skimage.segmentation import felzenszwalb

from .protocol import (
    CANONICAL_PATIENT_IDS,
    CLASS_NAMES,
    ORGAN_CLASS_IDS,
    RAW_LABEL_VALUES,
    RAW_TO_CLASS,
    support_slice_indices,
)

__all__ = [
    "AUDIT_OVERLAY_PATIENTS",
    "CONVERTER_DEPARTURE",
    "CROP_SIZE",
    "HIST_CUT_TOP",
    "NEW_SPACING",
    "PSEUDOLABEL",
    "expected_resampled_size",
    "clip_histogram",
    "discover_patients",
    "image_crop",
    "load_label_stack",
    "load_native_image",
    "main",
    "preprocess_dataset",
    "preprocess_subject",
    "pseudolabel_volume",
    "raw_to_class",
    "resample_by_res",
    "resample_label_onehot",
    "scan_raw_labels",
    "sort_series",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT / "data" / "chaos" / "raw" / "Train_Sets" / "MR"
PROCESSED_DIR = REPO_ROOT / "data" / "chaos" / "processed"
AUDIT_DIR = REPO_ROOT / "data" / "chaos" / "audit"

T2SPIR = "T2SPIR"
DICOM_DIRNAME = "DICOM_anon"
GROUND_DIRNAME = "Ground"

SCHEMA_VERSION = 1
HIST_CUT_TOP = 0.5
NEW_SPACING = (1.25, 1.25, 7.70)
CROP_SIZE = (256, 256)

#: Felzenszwalb / foreground settings from ``data/pseudolabel_gen.ipynb``
#: (``MODE == 'MIDDLE'``, ``CHAOST2`` config ``fg_thresh = 1e-4 + 50``).
PSEUDOLABEL = {
    "method": "skimage.segmentation.felzenszwalb",
    "mode": "MIDDLE",
    "scale": 1,
    "sigma": 1,
    "min_size": 400,
    "fg_thresh": 1e-4 + 50,
    "largest_cc": True,
    "fill_holes": True,
    "renumber_per_slice": (
        "contiguous 1..N per slice outside background 0; the reference assigns ascending ids "
        "to every raw value (including superpixels removed by the mask), which leaves sparse "
        "ids. The region partition is identical."
    ),
    "rng": "none (felzenszwalb is deterministic)",
    "seed": None,
}

SOURCE_RECIPE = {
    "repository": "cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation",
    "commit": "a3029d82768678982a57b3b09158f3ce3ded6b51",
    "image_recipe": "data/CHAOST2/image_normalize.ipynb",
    "pseudolabel_recipe": "data/pseudolabel_gen.ipynb",
}

CONVERTER_DEPARTURE = (
    "The historical recipe converted the DICOM series to NIfTI with dcm2nii and then "
    "generated PNG label stacks, which introduced an orientation/flip step. This pipeline "
    "stays on the native grid: it reads the DICOM series and the ground-truth PNGs directly, "
    "orders both jointly by the DICOM slice position, and asserts the SimpleITK raster equals "
    "the native pydicom pixel array before the labels are given CopyInformation(image). "
    "No NIfTI round-trip and no PNG flip are applied."
)

#: Patients rendered as audit overlays (1, 2, 8 from the requested list, plus one
#: further 320x320 subject, patient 20).
AUDIT_OVERLAY_PATIENTS = ("1", "2", "8", "20")

CLASS_COLORS = {
    1: (230, 60, 60),    # liver
    2: (60, 200, 90),    # right kidney
    3: (60, 130, 240),   # left kidney
    4: (240, 220, 60),   # spleen
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def _numeric_key(patient_id):
    text = str(patient_id)
    if not text.isdigit():
        raise ValueError(f"patient ids must be numeric strings, got {patient_id!r}")
    return int(text)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_digest(array):
    """Content digest that does not depend on zip timestamps."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}|{array.shape}|".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def copy_geometry(src, dst):
    """Copy spacing/origin/direction between SimpleITK images (notebook ``copy_spacing_ori``)."""
    dst.SetSpacing(src.GetSpacing())
    dst.SetOrigin(src.GetOrigin())
    dst.SetDirection(src.GetDirection())
    return dst


def library_versions():
    import scipy

    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-image": importlib.metadata.version("scikit-image"),
        "SimpleITK": sitk.Version_VersionString(),
        "pydicom": pydicom.__version__,
    }


def discover_patients(raw_root):
    """Patient ids with a T2SPIR DICOM/ground-truth pair, sorted numerically."""
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"no raw CHAOS directory at {root}")
    found = []
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        if (entry / T2SPIR / DICOM_DIRNAME).is_dir() and (entry / T2SPIR / GROUND_DIRNAME).is_dir():
            found.append(entry.name)
    return tuple(sorted(found, key=_numeric_key))


def subject_paths(raw_root, patient_id):
    """Unsorted ``(dicom_paths, png_paths)`` for one subject."""
    base = Path(raw_root) / str(patient_id) / T2SPIR
    dicoms = sorted((base / DICOM_DIRNAME).glob("*.dcm"))
    pngs = sorted((base / GROUND_DIRNAME).glob("*.png"))
    if not dicoms:
        raise FileNotFoundError(f"no DICOM slices under {base / DICOM_DIRNAME}")
    if not pngs:
        raise FileNotFoundError(f"no ground-truth PNGs under {base / GROUND_DIRNAME}")
    return dicoms, pngs


# --------------------------------------------------------------------------
# step 1: joint ordering and native raster validation
# --------------------------------------------------------------------------


def sort_series(dicom_paths, png_paths):
    """Jointly order DICOM slices and their paired PNGs along the slice normal.

    The ordering key is ``ImagePositionPatient . cross(IOP_row, IOP_col)``; all
    slices must share one ``ImageOrientationPatient`` and have distinct projected
    positions.  Each ``IMG-*.dcm`` is paired with the ``IMG-*.png`` of the same
    basename, and every PNG must have exactly one DICOM counterpart.

    Returns a list of records (ascending slice position) with ``path``,
    ``dataset``, ``png``, ``position``, ``ipp`` and ``iop``.
    """
    png_by_name = {path.name: path for path in png_paths}
    if len(png_by_name) != len(png_paths):
        raise ValueError("ground-truth PNG basenames are not unique")

    records = []
    reference_iop = None
    for path in dicom_paths:
        dataset = pydicom.dcmread(str(path))
        for attribute in ("ImageOrientationPatient", "ImagePositionPatient"):
            if not hasattr(dataset, attribute):
                raise ValueError(f"{path.name}: missing {attribute}")
        iop = tuple(float(value) for value in dataset.ImageOrientationPatient)
        ipp = tuple(float(value) for value in dataset.ImagePositionPatient)
        if reference_iop is None:
            reference_iop = iop
        elif any(abs(a - b) > 1e-6 for a, b in zip(iop, reference_iop, strict=True)):
            raise ValueError(f"{path.name}: ImageOrientationPatient differs from the first slice")

        normal = np.cross(np.array(iop[:3], dtype=np.float64), np.array(iop[3:], dtype=np.float64))
        record = {
            "path": path,
            "dataset": dataset,
            "png": png_by_name.get(f"{path.stem}.png"),
            "position": float(np.dot(np.array(ipp, dtype=np.float64), normal)),
            "ipp": ipp,
            "iop": iop,
        }
        if record["png"] is None:
            raise FileNotFoundError(f"no ground-truth PNG paired with {path.name}")
        records.append(record)

    paired = {record["png"].name for record in records}
    unpaired = sorted(set(png_by_name) - paired)
    if unpaired:
        raise ValueError(f"ground-truth PNGs without a DICOM slice: {unpaired}")

    records.sort(key=lambda record: record["position"])
    positions = [round(record["position"], 6) for record in records]
    if len(set(positions)) != len(positions):
        raise ValueError("duplicate slice positions in the series")
    return records


def series_geometry(records):
    """Slice-order and header metadata needed to reproduce the native grid."""
    first, last = records[0], records[-1]
    dataset = first["dataset"]
    thickness = getattr(dataset, "SliceThickness", None)
    return {
        "series_instance_uid": str(dataset.SeriesInstanceUID),
        "rows": int(dataset.Rows),
        "columns": int(dataset.Columns),
        "image_orientation_patient": [float(value) for value in first["iop"]],
        "image_position_patient_first": [float(value) for value in first["ipp"]],
        "image_position_patient_last": [float(value) for value in last["ipp"]],
        "slice_positions": [record["position"] for record in records],
        "slice_order": [record["path"].name for record in records],
        "ground_order": [record["png"].name for record in records],
        "pixel_spacing": [float(value) for value in dataset.PixelSpacing],
        "slice_thickness": None if thickness is None else float(thickness),
        "pixel_representation": int(dataset.PixelRepresentation),
        "bits_stored": int(dataset.BitsStored),
        "rescale_slope": [float(getattr(record["dataset"], "RescaleSlope", 1.0)) for record in records],
        "rescale_intercept": [float(getattr(record["dataset"], "RescaleIntercept", 0.0)) for record in records],
    }


def load_native_image(records):
    """Read the exact ordered DICOM file list and validate the native raster.

    Returns ``(image, native_array, comparison)`` where ``image`` is the SimpleITK
    image, ``native_array`` the pydicom pixel stack in the same slice order, and
    ``comparison`` names the equality check that passed.  A raster that does not
    match the native pixels raises instead of being silently accepted or flipped.
    """
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(record["path"]) for record in records])
    image = reader.Execute()

    native = np.stack([record["dataset"].pixel_array for record in records])
    array = sitk.GetArrayFromImage(image)
    rows = int(records[0]["dataset"].Rows)
    columns = int(records[0]["dataset"].Columns)
    if array.shape != native.shape:
        raise RuntimeError(
            f"SimpleITK raster shape {array.shape} != native pydicom stack {native.shape}"
        )
    if tuple(array.shape[1:]) != (rows, columns):
        raise RuntimeError(
            f"SimpleITK raster slice shape {array.shape[1:]} != (Rows, Columns) ({rows}, {columns})"
        )

    rescaled = any(
        record["dataset"].RescaleSlope != 1 or record["dataset"].RescaleIntercept != 0
        for record in records
        if hasattr(record["dataset"], "RescaleSlope") or hasattr(record["dataset"], "RescaleIntercept")
    )
    if np.array_equal(array, native):
        comparison = "exact"
    elif np.array_equal(array.astype(np.float64), native.astype(np.float64)):
        comparison = "exact_float64"
    elif rescaled and np.allclose(array.astype(np.float64), native.astype(np.float64), rtol=1e-6, atol=1e-6):
        comparison = "allclose_rescaled"
    else:
        difference = float(np.max(np.abs(array.astype(np.float64) - native.astype(np.float64))))
        raise RuntimeError(
            "SimpleITK raster does not match the native pydicom pixel array "
            f"(max |difference| = {difference}); refusing to continue with a non-native raster"
        )

    # In-plane direction cosines must be the DICOM orientation, never a convention
    # rebuilt by hand.  The z column is recorded but not used for ordering.
    direction = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    iop = np.array(records[0]["iop"], dtype=np.float64)
    if not np.allclose(direction[:, 0], iop[:3], atol=1e-5):
        raise RuntimeError(f"SimpleITK direction column 0 {direction[:, 0]} != IOP row {iop[:3]}")
    if not np.allclose(direction[:, 1], iop[3:], atol=1e-5):
        raise RuntimeError(f"SimpleITK direction column 1 {direction[:, 1]} != IOP column {iop[3:]}")

    return image, native, comparison


def load_label_stack(records, image):
    """Read the paired ground-truth PNGs in slice order on the native grid.

    Returns ``(raw_array, label_image)`` with ``raw_array`` the raw grey levels
    (restricted to :data:`RAW_LABEL_VALUES`) and ``label_image`` a SimpleITK image
    carrying ``CopyInformation(image)`` -- the geometry review confirmed that the
    native ground-truth PNG is pixel-aligned with the native DICOM raster for all
    20 subjects, so no flip or alignment is applied.
    """
    frames = []
    for record in records:
        frame = np.asarray(skio.imread(str(record["png"])))
        if frame.ndim != 2:
            raise ValueError(f"{record['png'].name}: expected a single-channel PNG, got shape {frame.shape}")
        frames.append(frame)
    raw = np.stack(frames)

    size = image.GetSize()  # (x, y, z) == (columns, rows, slices)
    if tuple(raw.shape[1:]) != (size[1], size[0]):
        raise ValueError(
            f"ground-truth PNG slice shape {raw.shape[1:]} != native DICOM (Rows, Columns) {(size[1], size[0])}"
        )
    unexpected = sorted(set(np.unique(raw).tolist()) - set(RAW_LABEL_VALUES))
    if unexpected:
        raise ValueError(
            f"ground-truth PNG uses values outside {RAW_LABEL_VALUES}: {unexpected}"
        )

    label_image = sitk.GetImageFromArray(np.ascontiguousarray(raw, dtype=np.uint8))
    label_image.CopyInformation(image)
    if label_image.GetSize() != image.GetSize() or label_image.GetSpacing() != image.GetSpacing():
        raise RuntimeError("ground-truth label geometry does not match the native image geometry")
    return raw, label_image


def raw_to_class(raw, mapping=None):
    """Map raw grey levels to class ids with the fixed mapping (never value order)."""
    mapping = RAW_TO_CLASS if mapping is None else mapping
    array = np.asarray(raw)
    unexpected = sorted(set(np.unique(array).tolist()) - set(mapping))
    if unexpected:
        raise ValueError(f"label values outside the fixed mapping {sorted(mapping)}: {unexpected}")
    out = np.zeros(array.shape, dtype=np.uint8)
    for raw_value, class_id in mapping.items():
        out[array == raw_value] = class_id
    return out


# --------------------------------------------------------------------------
# step 2: notebook ports (clip, resample, crop)
# --------------------------------------------------------------------------


def clip_histogram(array, cut_top=HIST_CUT_TOP):
    """Clip the top ``cut_top`` percent of the intensity histogram.

    Returns ``(clipped, upper)``.  Assignment stays in the native dtype, exactly as
    in the notebook port.
    """
    if not 0 < cut_top < 100:
        raise ValueError(f"cut_top must be in (0, 100), got {cut_top!r}")
    out = np.array(array, copy=True)
    upper = float(np.percentile(out, 100.0 - cut_top))
    out[out > upper] = upper
    return out, upper


def resample_by_res(mov_img_obj, new_spacing, interpolator=sitk.sitkLinear):
    """Port of ``resample_by_res`` from ``image_normalize.ipynb``.

    Keeps the input direction/origin and uses the notebook's ``int(size + 1)`` output
    size rule, so the reproduced geometry matches the reference recipe.
    """
    resample = sitk.ResampleImageFilter()
    resample.SetInterpolator(interpolator)
    resample.SetOutputDirection(mov_img_obj.GetDirection())
    resample.SetOutputOrigin(mov_img_obj.GetOrigin())
    resample.SetOutputSpacing(new_spacing)
    ratio = np.array(mov_img_obj.GetSpacing(), dtype=np.float64) / np.array(new_spacing, dtype=np.float64)
    new_size = np.array(mov_img_obj.GetSize(), dtype=np.float64) * ratio
    resample.SetSize([int(size + 1) for size in new_size])
    return resample.Execute(mov_img_obj)


def expected_resampled_size(mov_img_obj, new_spacing):
    """Output size implied by the notebook rule, without running the filter."""
    ratio = np.array(mov_img_obj.GetSpacing(), dtype=np.float64) / np.array(new_spacing, dtype=np.float64)
    new_size = np.array(mov_img_obj.GetSize(), dtype=np.float64) * ratio
    return tuple(int(size + 1) for size in new_size)


def _resample_binary_onto(binary, source_obj, reference, interpolator):
    """Resample a binary volume onto ``reference``'s grid in physical space."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(binary, dtype=np.float32))
    image.CopyInformation(source_obj)
    resample = sitk.ResampleImageFilter()
    resample.SetInterpolator(interpolator)
    resample.SetOutputDirection(reference.GetDirection())
    resample.SetOutputOrigin(reference.GetOrigin())
    resample.SetOutputSpacing(reference.GetSpacing())
    resample.SetSize(reference.GetSize())
    return resample.Execute(image)


def resample_label_onehot(label_obj, new_spacing, reference=None, interpolator=sitk.sitkLinear,
                          class_values=RAW_LABEL_VALUES):
    """Port of ``resample_lb_by_res``: one-hot linear resample + ``np.rint``.

    Every allowed raw value is resampled as its own binary volume with a linear
    interpolator and rounded back, then assigned back in ascending value order --
    the reference recipe explicitly does **not** use nearest-neighbour.  Output
    grids of absent classes are empty, so a volume that misses an organ cannot
    shift the remaining values.

    Returns the raw-value volume as ``uint8``.
    """
    source = sitk.GetArrayFromImage(label_obj)
    allowed = tuple(sorted({int(value) for value in class_values}))
    unexpected = sorted(set(np.unique(source).tolist()) - set(allowed))
    if unexpected:
        raise ValueError(f"label values outside {allowed}: {unexpected}")

    out = np.zeros(source.shape, dtype=np.uint8)
    for value in allowed:
        binary = (source == value).astype(np.float32)
        if reference is None:
            current = sitk.GetImageFromArray(binary)
            current.CopyInformation(label_obj)
            target = resample_by_res(current, new_spacing, interpolator)
        else:
            target = _resample_binary_onto(binary, label_obj, reference, interpolator)
        rounded = np.rint(sitk.GetArrayFromImage(target)).astype(np.uint8)
        if value == 0:
            out = np.zeros(rounded.shape, dtype=np.uint8)
        else:
            out[rounded == 1] = np.uint8(value)
    return out


def image_crop(ori_vol, crop_size, reference_ctr_idx, padval=0.0):
    """In-plane centered crop with padding (``only_2d=True`` branch of the notebook).

    ``ori_vol`` is the transposed ``[H, W, Z]`` view used by the reference recipe.
    """
    if len(crop_size) != 2:
        raise ValueError(f"crop_size must have 2 entries, got {crop_size!r}")
    if len(reference_ctr_idx) != 2:
        raise ValueError(f"reference_ctr_idx must have 2 entries, got {reference_ctr_idx!r}")

    expand_crop_size = [size + 1 for size in crop_size]
    expand_crop_size.append(ori_vol.shape[-1])
    image_patch = np.ones(tuple(expand_crop_size)) * padval
    half_size = tuple(int(size / 2) for size in expand_crop_size)

    bias_start = [0, 0]
    bias_end = [0, 0]
    for dim in range(2):
        bias_start[dim] = min(half_size[dim], reference_ctr_idx[dim])
        bias_end[dim] = min(half_size[dim], ori_vol.shape[dim] - reference_ctr_idx[dim])

    image_patch[half_size[0] - bias_start[0]: half_size[0] + bias_end[0],
                half_size[1] - bias_start[1]: half_size[1] + bias_end[1], ...] = \
        ori_vol[reference_ctr_idx[0] - bias_start[0]: reference_ctr_idx[0] + bias_end[0],
                reference_ctr_idx[1] - bias_start[1]: reference_ctr_idx[1] + bias_end[1], ...]
    return image_patch[0: crop_size[0], 0: crop_size[1], :]


# --------------------------------------------------------------------------
# step 3: pseudo-labels (raw intensities, per slice)
# --------------------------------------------------------------------------


def felzenszwalb_volume(image, params=None):
    """Per-slice Felzenszwalb superpixels on the raw processed intensities."""
    settings = PSEUDOLABEL if params is None else params
    out = np.zeros(image.shape)
    for index in range(image.shape[0]):
        segments = felzenszwalb(
            image[index, ...],
            scale=settings["scale"],
            sigma=settings["sigma"],
            min_size=settings["min_size"],
        )
        if segments.shape != image[index, ...].shape:
            raise RuntimeError(
                f"felzenszwalb returned shape {segments.shape} for a "
                f"{image[index, ...].shape} slice"
            )
        out[index, ...] = segments
    return out


def foreground_mask2d(image_2d, threshold) -> np.ndarray:
    """Port of ``fg_mask2d``: threshold, keep the largest component, fill holes."""
    mask = (image_2d > threshold).astype(np.float32)
    if float(mask.max()) < 0.999:
        return mask
    components = np.asarray(measure_label(mask != 0), dtype=np.int64)
    largest = components == int(np.argmax(np.bincount(components.ravel())[1:]) + 1)
    return np.asarray(ndi.binary_fill_holes(largest))


def superpixel_masking2d(raw_seg_2d, mask_2d):
    """Port of ``superpix_masking``: drop superpixels outside the mask, renumber 1..N.

    Background handling follows the reference (background becomes ``max + 1`` before
    masking, so it can never collide with a real superpixel).  Unlike the reference,
    only superpixels that actually survive the mask consume an id, which makes the
    per-slice numbering contiguous ``1..N`` while keeping the same region partition.
    """
    raw_seg_2d = np.array(raw_seg_2d, dtype=np.int32)
    values = np.unique(raw_seg_2d)
    max_value = values.max()
    raw_seg_2d[raw_seg_2d == 0] = max_value + 1
    masked = raw_seg_2d * mask_2d

    out = np.zeros(masked.shape, dtype=np.int32)
    new_value = 1
    for value in values:
        if value == 0:
            continue
        region = masked == value
        if not region.any():
            continue
        out[region] = new_value
        new_value += 1
    return out


def pseudolabel_volume(image, params=None):
    """Pseudo-labels for one processed volume from its raw intensities.

    Returns ``(foreground, pseudo, stats)`` with ``foreground`` ``uint8``
    ``[Z,H,W]`` (0/1) and ``pseudo`` ``int32`` ``[Z,H,W]`` renumbered ``1..N`` per
    The reference treats raw Felzenszwalb label ``0`` as background, so that
    superpixel never receives a pseudo id: ``foreground`` may therefore contain voxels
    whose pseudo value is ``0`` (``pseudo > 0`` is a subset of ``foreground``).
    """
    settings = PSEUDOLABEL if params is None else params
    raw_segments = felzenszwalb_volume(image, settings)
    foreground = np.zeros(raw_segments.shape, dtype=np.uint8)
    pseudo = np.zeros(raw_segments.shape, dtype=np.int32)
    slices_without_foreground = 0
    segment_counts = []
    for index in range(raw_segments.shape[0]):
        mask = foreground_mask2d(image[index, ...], settings["fg_thresh"])
        if not mask.any():
            slices_without_foreground += 1
        foreground[index, ...] = np.asarray(mask, dtype=np.uint8)
        slice_pseudo = superpixel_masking2d(raw_segments[index, ...], mask)
        pseudo[index, ...] = slice_pseudo
        segment_counts.append(int(slice_pseudo.max()))
    stats = {
        "slices": int(raw_segments.shape[0]),
        "slices_without_foreground": slices_without_foreground,
        "total_segments": int(sum(segment_counts)),
        "max_segments_per_slice": int(max(segment_counts)) if segment_counts else 0,
    }
    return foreground, pseudo, stats


# --------------------------------------------------------------------------
# step 4: per-subject pipeline
# --------------------------------------------------------------------------


def _laterality_record(raw_label, iop):
    """Record the LK/RK column-centroid relation against the IOP x projection.

    Nothing is flipped: this is a validation record.  Column index increases along
    ``ImageOrientationPatient[:3]``, so with a non-zero x projection the left
    kidney is expected on the larger column index.
    """
    right_kidney = raw_label == 126
    left_kidney = raw_label == 189
    record = {
        "geometry_review": "column centroid of LK (raw 189) vs RK (raw 126) vs sign of IOP[0]",
        "right_kidney_class": 2,
        "left_kidney_class": 3,
        "right_kidney_raw_value": 126,
        "left_kidney_raw_value": 189,
        "iop_row_first3": [float(value) for value in iop[:3]],
        "iop_first3_x": float(iop[0]),
        "column_axis_projection_nonzero": bool(abs(float(iop[0])) > 1e-9),
        "flip_applied": False,
        "note": "recorded for review; no undocumented orientation flip is applied",
    }
    if not right_kidney.any() or not left_kidney.any():
        record["available"] = False
        return record

    columns = np.arange(raw_label.shape[2], dtype=np.float64)
    record["available"] = True
    record["right_kidney_column_centroid"] = float(
        (right_kidney.sum(axis=(0, 1)) * columns).sum() / right_kidney.sum()
    )
    record["left_kidney_column_centroid"] = float(
        (left_kidney.sum(axis=(0, 1)) * columns).sum() / left_kidney.sum()
    )
    left_is_right_of_right = record["left_kidney_column_centroid"] > record["right_kidney_column_centroid"]
    record["left_kidney_column_centroid_larger"] = bool(left_is_right_of_right)
    if record["column_axis_projection_nonzero"]:
        record["consistent_with_iop_x_sign"] = bool(
            left_is_right_of_right == (float(iop[0]) > 0.0)
        )
    else:
        record["consistent_with_iop_x_sign"] = None
    return record


def _geometry_notes(resampled_shape, crop_size=CROP_SIZE):
    """Descriptive notes when the crop window changes the in-plane extent.

    No benchmark threshold is invented: the condition is exactly the comparison of
    the resampled in-plane size against the crop window size.
    """
    notes = []
    in_plane = (int(resampled_shape[1]), int(resampled_shape[2]))
    if in_plane[0] < crop_size[0] or in_plane[1] < crop_size[1]:
        notes.append(
            f"resampled in-plane size {in_plane} is smaller than the crop window {tuple(crop_size)}: "
            "the cropped volume is padded (image with image.min(), label with 0)"
        )
    if in_plane[0] > crop_size[0] or in_plane[1] > crop_size[1]:
        notes.append(
            f"resampled in-plane size {in_plane} is larger than the crop window {tuple(crop_size)}: "
            "voxels outside the center crop are discarded"
        )
    return notes


def _input_checksums(dicom_paths, png_paths):
    checksums = {}
    for path in dicom_paths:
        checksums[f"{DICOM_DIRNAME}/{path.name}"] = sha256_file(path)
    for path in png_paths:
        checksums[f"{GROUND_DIRNAME}/{path.name}"] = sha256_file(path)
    tree = hashlib.sha256()
    for name in sorted(checksums):
        tree.update(f"{name}:{checksums[name]}\n".encode())
    return checksums, tree.hexdigest()


def preprocess_subject(patient_id, raw_root=RAW_ROOT):
    """Preprocess one subject.

    Returns ``(record, arrays)`` where ``arrays`` holds the in-memory
    ``image``/``label``/``pseudo``/``foreground`` volumes used for writing and for
    optional audit overlays.
    """
    patient_id = str(patient_id)
    dicom_paths, png_paths = subject_paths(raw_root, patient_id)
    records = sort_series(dicom_paths, png_paths)
    geometry = series_geometry(records)
    image, native, raster_comparison = load_native_image(records)
    raw_label, label_obj = load_label_stack(records, image)
    native_class_present = sorted(
        RAW_TO_CLASS[value] for value in set(np.unique(raw_label).tolist()) if value != 0
    )

    clipped, clip_upper = clip_histogram(sitk.GetArrayFromImage(image))
    clipped_obj = copy_geometry(image, sitk.GetImageFromArray(clipped))
    resampled = resample_by_res(clipped_obj, NEW_SPACING, sitk.sitkLinear)

    # The label resample grid must coincide with the image grid; the notebook rule
    # is checked explicitly rather than assumed.
    notebook_size = expected_resampled_size(label_obj, NEW_SPACING)
    if tuple(resampled.GetSize()) != notebook_size:
        raise RuntimeError(
            f"label grid {notebook_size} != resampled image grid {resampled.GetSize()}"
        )
    raw_resampled = resample_label_onehot(label_obj, NEW_SPACING, reference=resampled)

    resampled_array = sitk.GetArrayFromImage(resampled)
    if raw_resampled.shape != resampled_array.shape:
        raise RuntimeError(
            f"resampled label {raw_resampled.shape} != resampled image {resampled_array.shape}"
        )

    crop_reference = [resampled_array.shape[1] // 2, resampled_array.shape[2] // 2]
    cropped_image = image_crop(
        resampled_array.transpose(1, 2, 0), list(CROP_SIZE), crop_reference,
        padval=resampled_array.min(),
    ).transpose(2, 0, 1)
    cropped_raw = image_crop(
        raw_resampled.transpose(1, 2, 0), list(CROP_SIZE), crop_reference,
        padval=0,
    ).transpose(2, 0, 1)

    labels = raw_to_class(cropped_raw.astype(np.uint8))
    image_f32 = np.ascontiguousarray(cropped_image, dtype=np.float32)
    if not np.array_equal(image_f32.astype(np.float64), np.asarray(cropped_image, dtype=np.float64)):
        raise RuntimeError("float32 conversion of the cropped image is not exact")

    present = tuple(int(class_id) for class_id in ORGAN_CLASS_IDS if (labels == class_id).any())
    missing = sorted(set(ORGAN_CLASS_IDS) - set(present))
    if missing:
        raise RuntimeError(
            f"patient {patient_id}: organ classes {[CLASS_NAMES[c] for c in missing]} are absent "
            f"after resample+crop (present before crop: {[CLASS_NAMES[c] for c in native_class_present]}); "
            "refusing to emit a volume with a missing class"
        )

    foreground, pseudo, pseudo_stats = pseudolabel_volume(image_f32)
    if pseudo.shape != image_f32.shape:
        raise RuntimeError(f"pseudo-label shape {pseudo.shape} != image shape {image_f32.shape}")

    notes = _geometry_notes(resampled_array.shape)
    for note in notes:
        warnings.warn(f"patient {patient_id}: {note}", stacklevel=2)

    checksums, checksum_tree = _input_checksums(dicom_paths, png_paths)
    voxel_counts = {str(class_id): int((labels == class_id).sum()) for class_id in ORGAN_CLASS_IDS}
    slice_counts = {str(class_id): int((labels == class_id).any(axis=(1, 2)).sum()) for class_id in ORGAN_CLASS_IDS}
    roi_range = {}
    for class_id in ORGAN_CLASS_IDS:
        positive = np.flatnonzero((labels == class_id).any(axis=(1, 2)))
        roi_range[str(class_id)] = [int(positive[0]), int(positive[-1])]

    image_obj = copy_geometry(resampled, sitk.GetImageFromArray(cropped_image))

    record = {
        "patient_id": patient_id,
        "npz": f"chaos_t2spir_{patient_id}.npz",
        "pseudo_npz": f"chaos_t2spir_{patient_id}_pseudo.npz",
        "input": {
            "slice_count": len(records),
            "dicom_count": len(dicom_paths),
            "ground_count": len(png_paths),
            "checksums": checksums,
            "checksum_tree_sha256": checksum_tree,
        },
        "geometry": {
            **geometry,
            "sitk_origin": [float(value) for value in image.GetOrigin()],
            "sitk_spacing": [float(value) for value in image.GetSpacing()],
            "sitk_direction": [float(value) for value in image.GetDirection()],
            "native_size_xyz": [int(value) for value in image.GetSize()],
            "direction_matches_iop": True,
        },
        "raster": {
            "comparison": raster_comparison,
            "native_dtype": str(native.dtype),
            "native_shape": [int(value) for value in native.shape],
        },
        "preprocess": {
            "hist_cut_top": HIST_CUT_TOP,
            "clip_upper": clip_upper,
            "new_spacing_xyz": list(NEW_SPACING),
            "crop_size": list(CROP_SIZE),
            "image_interpolator": "sitkLinear",
            "label_interpolator": "sitkLinear (one-hot per raw value) + np.rint",
            "label_grid_matches_image_grid": True,
            "crop_reference": [int(value) for value in crop_reference],
        },
        "shapes": {
            "native_yxz": [int(value) for value in native.shape],
            "resampled": [int(value) for value in resampled_array.shape],
            "cropped": [int(value) for value in image_f32.shape],
        },
        "store": {
            "image_dtype": str(image_f32.dtype),
            "label_dtype": str(labels.dtype),
            "output_origin_xyz": [float(value) for value in image_obj.GetOrigin()],
            "output_spacing_xyz": [float(value) for value in image_obj.GetSpacing()],
        },
        "class_names": list(CLASS_NAMES),
        "class_ids_present": list(present),
        "native_class_ids_present": native_class_present,
        "class_voxel_counts": voxel_counts,
        "class_slice_counts": slice_counts,
        "roi_slice_range": roi_range,
        "laterality": _laterality_record(raw_label, records[0]["iop"]),
        "pseudo": {**PSEUDOLABEL, **pseudo_stats},
        "digests": {
            "image": array_digest(image_f32),
            "label": array_digest(labels),
            "pseudo": array_digest(pseudo),
            "foreground": array_digest(foreground),
        },
        "warnings": notes,
        "files": {},
    }
    arrays = {
        "image": image_f32,
        "label": labels,
        "origin": np.asarray(image_obj.GetOrigin(), dtype=np.float64),
        "spacing": np.asarray(image_obj.GetSpacing(), dtype=np.float64),
        "crop_reference": np.asarray(crop_reference, dtype=np.int64),
        "crop_size": np.asarray(CROP_SIZE, dtype=np.int64),
        "class_ids_present": np.asarray(present, dtype=np.uint8),
        "pseudo": pseudo,
        "foreground": foreground,
    }
    return record, arrays


# --------------------------------------------------------------------------
# step 5: writing (never overwrite differing data)
# --------------------------------------------------------------------------


def _verify_existing_npz(path, arrays):
    with np.load(path, allow_pickle=False) as archive:
        existing = set(archive.files)
        expected = set(arrays)
        if existing != expected:
            raise RuntimeError(f"{path} holds arrays {sorted(existing)}, expected {sorted(expected)}")
        for key, expected_array in arrays.items():
            stored = archive[key]
            if stored.dtype != expected_array.dtype or stored.shape != expected_array.shape:
                raise RuntimeError(
                    f"{path}[{key}] is {stored.dtype}{stored.shape}, "
                    f"expected {expected_array.dtype}{expected_array.shape}"
                )
            if not np.array_equal(stored, expected_array):
                raise RuntimeError(f"{path}[{key}] differs from the recomputed volume")


def _write_npz_guarded(path, arrays):
    """Write an NPZ, or verify an identical existing one; differing data is refused."""
    path = Path(path)
    if path.exists():
        _verify_existing_npz(path, arrays)
        return "verified_identical"
    temporary = path.with_name(f"{path.name}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return "written"


def _json_comparable(payload):
    stripped = {key: value for key, value in payload.items() if key != "generated_utc"}
    if isinstance(stripped.get("subjects"), list):
        stripped = dict(stripped)
        stripped["subjects"] = [
            {key: value for key, value in record.items() if key != "files"}
            for record in stripped["subjects"]
        ]
    elif isinstance(stripped.get("patients"), list):
        stripped = dict(stripped)
        stripped["patients"] = [
            {key: value for key, value in record.items() if key != "files"}
            for record in stripped["patients"]
        ]
    return stripped


def _write_json_guarded(path, payload):
    path = Path(path)
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
        if _json_comparable(existing) != _json_comparable(payload):
            raise RuntimeError(f"{path} exists with different content; refusing to overwrite")
        return "verified_identical"
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(temporary, path)
    return "written"


def _write_png_guarded(path, rgb):
    path = Path(path)
    if path.exists():
        existing = np.asarray(skio.imread(str(path)))
        if existing.shape != rgb.shape or not np.array_equal(existing, rgb):
            raise RuntimeError(f"{path} exists with different pixels; refusing to overwrite")
        return "verified_identical"
    skio.imsave(str(path), rgb, check_contrast=False)
    return "written"


# --------------------------------------------------------------------------
# step 6: audit material
# --------------------------------------------------------------------------


def scan_raw_labels(raw_root=RAW_ROOT, patient_ids=None):
    """Raw ground-truth scan: per-subject PNG shapes and present grey levels."""
    ids = discover_patients(raw_root) if patient_ids is None else tuple(str(p) for p in patient_ids)
    scan = {}
    for patient_id in ids:
        _, pngs = subject_paths(raw_root, patient_id)
        values = set()
        shapes = set()
        for path in pngs:
            frame = np.asarray(skio.imread(str(path)))
            shapes.add(tuple(int(value) for value in frame.shape))
            values |= set(np.unique(frame).tolist())
        scan[patient_id] = {
            "slices": len(pngs),
            "shapes": sorted(list(shape) for shape in shapes),
            "raw_label_values": sorted(int(value) for value in values),
            "organ_class_ids_present": sorted(
                RAW_TO_CLASS[value] for value in values if value != 0 and value in RAW_TO_CLASS
            ),
            "all_four_organs": sorted(
                RAW_TO_CLASS[value] for value in values if value != 0
            ) == sorted(ORGAN_CLASS_IDS),
        }
    return scan


def _to_gray(image_2d):
    low, high = np.percentile(image_2d, [1.0, 99.0])
    span = float(high - low)
    scaled = (image_2d.astype(np.float64) - low) / (span if span > 0 else 1.0)
    return np.clip(scaled, 0.0, 1.0)


def _tint(rgb, mask, color, alpha=0.35):
    for channel in range(3):
        rgb[..., channel][mask] = (
            (1.0 - alpha) * rgb[..., channel][mask] + alpha * (color[channel] / 255.0)
        )


def _edges(mask):
    out = np.zeros(mask.shape, dtype=bool)
    out[:-1, :] |= mask[:-1, :] & ~mask[1:, :]
    out[1:, :] |= mask[1:, :] & ~mask[:-1, :]
    out[:, :-1] |= mask[:, :-1] & ~mask[:, 1:]
    out[:, 1:] |= mask[:, 1:] & ~mask[:, :-1]
    return out


def _overlay_ground_truth(image_2d, label_2d):
    rgb = np.repeat(_to_gray(image_2d)[..., None], 3, axis=-1)
    for class_id, color in CLASS_COLORS.items():
        mask = label_2d == class_id
        if not mask.any():
            continue
        _tint(rgb, mask, color)
        rgb[_edges(mask)] = np.asarray(color, dtype=np.float64) / 255.0
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _overlay_pseudo(image_2d, pseudo_2d, foreground_2d):
    rgb = np.repeat(_to_gray(image_2d)[..., None], 3, axis=-1)
    region = _edges(pseudo_2d > 0) & foreground_2d.astype(bool)
    rgb[region] = (1.0, 0.0, 1.0)
    rgb[_edges(foreground_2d.astype(bool))] = (0.0, 1.0, 1.0)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _overlay_mosaic(image, labels, pseudo, foreground):
    try:
        slices = support_slice_indices(labels, 1, npart=3)
    except ValueError:
        slices = (labels.shape[0] // 2,) * 3
    rows = [
        np.hstack([_overlay_ground_truth(image[z], labels[z]), _overlay_pseudo(image[z], pseudo[z], foreground[z])])
        for z in slices
    ]
    return np.vstack(rows), tuple(int(z) for z in slices)


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------


def preprocess_dataset(raw_root=RAW_ROOT, output_dir=PROCESSED_DIR, patient_ids=None,
                       audit_dir=None, audit_patients=AUDIT_OVERLAY_PATIENTS, progress=print):
    """Preprocess the whole dataset and return the manifest.

    ``raw_root`` is ``.../Train_Sets/MR``; ``output_dir`` receives one
    ``chaos_t2spir_<pid>.npz`` per subject, one ``chaos_t2spir_<pid>_pseudo.npz``
    and ``manifest.json``.  Existing files are never overwritten: an identical
    recomputation is accepted and reported as ``verified_identical``, anything else
    raises.  When ``audit_dir`` is given, the audit overlays and ``checks.json`` are
    written there too.
    """
    raw_root = Path(raw_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if audit_dir is not None:
        audit_dir = Path(audit_dir)
        audit_dir.mkdir(parents=True, exist_ok=True)

    ids = discover_patients(raw_root) if patient_ids is None else tuple(
        sorted((str(pid) for pid in patient_ids), key=_numeric_key)
    )
    if not ids:
        raise ValueError(f"no subjects found under {raw_root}")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "CHAOS - Combined (CT-MR) Healthy Abdominal Organ Segmentation Challenge Data",
        "subset": "MR T2SPIR, 20 training patients",
        "source_provenance": {
            "zenodo_record": "https://zenodo.org/records/3431873",
            "doi": "10.5281/zenodo.3431873",
            "license": "CC-BY-NC-SA-4.0",
            "archive": "CHAOS_Train_Sets.zip",
        },
        "reference_recipe": SOURCE_RECIPE,
        "converter_departure": CONVERTER_DEPARTURE,
        "class_names": list(CLASS_NAMES),
        "raw_to_class": {str(key): int(value) for key, value in RAW_TO_CLASS.items()},
        "preprocess": {
            "hist_cut_top": HIST_CUT_TOP,
            "new_spacing_xyz": list(NEW_SPACING),
            "crop_size": list(CROP_SIZE),
            "image_interpolator": "sitkLinear",
            "label_interpolator": "sitkLinear (one-hot per raw value) + np.rint",
            "slice_ordering": "ImagePositionPatient . cross(IOP_row, IOP_col) ascending",
            "note": "image stored as float32 native intensities; z-scoring happens at runtime per volume",
        },
        "pseudo": dict(PSEUDOLABEL),
        "versions": library_versions(),
        "patient_ids": list(ids),
        "canonical_patient_set": tuple(ids) == CANONICAL_PATIENT_IDS,
        "subjects": [],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }

    overlays = []
    audit_selection = set(audit_patients)
    for patient_id in ids:
        record, arrays = preprocess_subject(patient_id, raw_root)
        record["files"]["npz"] = _write_npz_guarded(
            output_dir / record["npz"],
            {key: arrays[key] for key in ("image", "label", "origin", "spacing",
                                          "crop_reference", "crop_size", "class_ids_present")},
        )
        record["files"]["pseudo_npz"] = _write_npz_guarded(
            output_dir / record["pseudo_npz"],
            {"pseudo": arrays["pseudo"], "foreground": arrays["foreground"]},
        )
        if audit_dir is not None and patient_id in audit_selection:
            mosaic, slices = _overlay_mosaic(
                arrays["image"], arrays["label"], arrays["pseudo"], arrays["foreground"]
            )
            name = f"overlay_patient_{patient_id}.png"
            record["files"]["overlay"] = _write_png_guarded(audit_dir / name, mosaic)
            overlays.append({
                "patient_id": patient_id,
                "path": str(audit_dir / name),
                "slices": list(slices),
                "panels": "left = ground-truth class tint+outline, right = pseudo-label region edges (magenta) and foreground mask edge (cyan)",
            })
        manifest["subjects"].append(record)
        if progress is not None:
            progress(
                f"patient {patient_id}: {record['input']['slice_count']} slices, "
                f"cropped {tuple(record['shapes']['cropped'])}, "
                f"classes {record['class_ids_present']}, pseudo segments "
                f"{record['pseudo']['total_segments']} [{record['files']['npz']}]"
            )

    manifest["summary"] = _summarize(manifest["subjects"], ids)
    manifest["files"] = {"manifest": _write_json_guarded(output_dir / "manifest.json", manifest)}

    if audit_dir is not None:
        checks = {
            "schema_version": SCHEMA_VERSION,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "processed_dir": str(output_dir),
            "raw_root": str(raw_root),
            "patient_count": len(ids),
            "total_slices": int(sum(record["input"]["slice_count"] for record in manifest["subjects"])),
            "raw_label_scan": scan_raw_labels(raw_root, ids),
            "pseudo_settings": dict(PSEUDOLABEL),
            "versions": manifest["versions"],
            "patients": manifest["subjects"],
            "overlays": overlays,
            "summary": manifest["summary"],
        }
        checks["files"] = {"checks": _write_json_guarded(audit_dir / "checks.json", checks)}
    return manifest


def _summarize(subjects, ids):
    total_slices = sum(record["input"]["slice_count"] for record in subjects)
    cropped_slices = sum(record["shapes"]["cropped"][0] for record in subjects)
    return {
        "subjects": len(subjects),
        "raw_slices": int(total_slices),
        "cropped_slices": int(cropped_slices),
        "all_subjects_have_all_organs": all(len(record["class_ids_present"]) == 4 for record in subjects),
        "class_ids_present": {record["patient_id"]: record["class_ids_present"] for record in subjects},
        "class_voxel_counts": {
            str(class_id): int(sum(record["class_voxel_counts"][str(class_id)] for record in subjects))
            for class_id in ORGAN_CLASS_IDS
        },
        "pseudo_total_segments": int(sum(record["pseudo"]["total_segments"] for record in subjects)),
        "pseudo_slices_without_foreground": int(
            sum(record["pseudo"]["slices_without_foreground"] for record in subjects)
        ),
        "raster_comparisons": sorted({record["raster"]["comparison"] for record in subjects}),
        "laterality_consistent_with_iop": {
            record["patient_id"]: record["laterality"].get("consistent_with_iop_x_sign")
            for record in subjects
        },
        "canonical_patient_ids": list(ids) == list(CANONICAL_PATIENT_IDS),
    }


def main():
    """Run the full data stage with the repository defaults (volumes + audit)."""
    manifest = preprocess_dataset(raw_root=RAW_ROOT, output_dir=PROCESSED_DIR, audit_dir=AUDIT_DIR)
    summary = manifest["summary"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"manifest: {PROCESSED_DIR / 'manifest.json'}")
    return manifest


if __name__ == "__main__":
    main()
