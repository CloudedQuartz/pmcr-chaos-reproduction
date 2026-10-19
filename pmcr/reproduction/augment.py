"""Joint image/mask augmentation for the SSL-ALP baseline.

Reference recipe (pinned):
https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/
blob/a3029d82768678982a57b3b09158f3ce3ded6b51/dataloaders/augutils.py

The reproduced knobs are the reference ``sabs_aug`` set: affine with rotate 5
degrees, shift (5, 5) px, shear 5 degrees, isotropic scale (0.9, 1.2), elastic
``alpha=10``/``sigma=5``, gamma range (0.5, 1.5) and **flipping disabled**.  One
training slice/pseudo object yields two independent views; the mask is always
transformed jointly with the image through the same affine matrix and the same
elastic displacement field.

Documented departures (this environment has no ``cv2``):

* The reference warps with ``cv2.warpAffine``; this module applies the identical
  affine-matrix composition with :func:`scipy.ndimage.affine_transform`.  The
  geometry (matrix composition order, degenerate handling, constant zero border)
  follows the reference, but SciPy's cubic B-spline kernel differs from OpenCV's
  cubic kernel; this is deliberately not claimed as byte-exact source parity.
  Both image and one-hot label use order 3 for affine warping, followed by joint
  order-1 elastic interpolation. The mask is recovered with ``np.rint`` + argmax,
  as in the reference.
* The reference seeds elastic displacements from a fresh, unseeded
  ``np.random.RandomState``.  Here every random draw comes from the supplied
  seeded generator, so a run is reproducible and resumable.
* A view whose warped foreground or background becomes empty is rejected and
  redrawn a bounded number of times (:class:`AugmentationError` otherwise).  The
  label is never silently edited to force foreground/background.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter

__all__ = [
    "AugmentationError",
    "JointViewAugmenter",
    "SABS_AUG",
    "apply_elastic",
    "apply_gamma",
    "rejected_view",
    "reseed",
    "sample_affine_matrix",
    "transform_geometry",
]

#: Reference ``sabs_aug`` (flips explicitly disabled for fixed medical orientation).
SABS_AUG = {
    "flip": {"h": False, "v": False, "t": False, "p": 0.0},
    "affine": {
        "rotate": 5.0,
        "shift": (5.0, 5.0),
        "shear": 5.0,
        "scale": (0.9, 1.2),
        "scale_iso": True,
    },
    "elastic": {"alpha": 10.0, "sigma": 5.0},
    "gamma_range": (0.5, 1.5),
    "image_order": 3,
    "mask_order": 3,
}


class AugmentationError(RuntimeError):
    """Raised when bounded view regeneration cannot produce a usable view."""


def reseed(seed):
    """Reseed Python, NumPy, and every torch backend (CPU/XPU/CUDA).

    Returns the integer seed so callers can record exactly what was used.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.manual_seed_all(seed)
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        xpu.manual_seed_all(seed)
    return seed


# ---------------------------------------------------------------------------
# reference affine geometry (cv2 matrix formulas, scipy application)
# ---------------------------------------------------------------------------


def _rotation_matrix(angle_deg, scale, input_shape):
    """``cv2.getRotationMatrix2D`` with the reference (possibly swapped) centre."""
    theta = math.radians(float(angle_deg))
    alpha = float(scale) * math.cos(theta)
    beta = float(scale) * math.sin(theta)
    centre_x = input_shape[0] / 2.0
    centre_y = input_shape[1] // 2
    matrix = np.array(
        [
            [alpha, beta, (1 - alpha) * centre_x - beta * centre_y],
            [-beta, alpha, beta * centre_x + (1 - alpha) * centre_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return matrix


def _translation_matrix(tx, ty):
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _shear_matrix(shear_angle):
    theta = math.radians(float(shear_angle))
    return np.array(
        [[1.0, -math.sin(theta), 0.0], [0.0, math.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def sample_affine_matrix(rng, input_shape, affine):
    """Sample the reference affine matrix for one view.

    The draw order (rotate, shift, shear, scale) and the composition order
    ``final = zoom @ shear @ translation @ rotation`` mirror
    ``augutils.get_geometric_transformer`` / ``image_transforms.RandomAffine``.
    The result is orientation preserving (determinant > 0), i.e. never a flip.
    """
    if input_shape[0] < 1 or input_shape[1] < 1:
        raise ValueError(f"input_shape must be positive, got {input_shape!r}")
    transforms = []
    rotate = affine.get("rotate")
    if rotate:
        angle = rng.uniform(-float(rotate), float(rotate))
        transforms.append(_rotation_matrix(angle, 1.0, input_shape))
    shift = affine.get("shift")
    if shift:
        tx = rng.uniform(-float(shift[0]), float(shift[0]))
        ty = rng.uniform(-float(shift[1]), float(shift[1]))
        transforms.append(_translation_matrix(tx, ty))
    shear = affine.get("shear")
    if shear:
        transforms.append(_shear_matrix(rng.uniform(-float(shear), float(shear))))
    scale = affine.get("scale")
    if scale:
        sx = rng.uniform(float(scale[0]), float(scale[1]))
        if not affine.get("scale_iso", True):
            # Reference still draws an anisotropic ``sy`` here even though
            # ``get_zoom_matrix`` centres on ``zoom[0]`` and ignores it; keep the
            # draw so the RNG stream matches, but apply only ``sx``.
            rng.uniform(float(scale[0]), float(scale[1]))
        transforms.append(_rotation_matrix(0.0, sx, input_shape))
    final = np.eye(3, dtype=np.float64)
    for matrix in transforms:
        final = matrix @ final
    return final.astype(np.float32)


def _warp2d(array, matrix, order):
    """Apply a 3x3 cv2-style *forward* affine matrix to one 2-D plane.

    Reference ``affine_transform_via_M`` calls ``cv2.warpAffine(image, M[:2],
    flags=order)`` without ``WARP_INVERSE_MAP``; OpenCV therefore inverts the
    matrix internally, so ``M`` is the forward map and the content at source
    ``p`` lands at destination ``M @ p``.  :func:`scipy.ndimage.affine_transform`
    instead samples ``input[matrix @ output + offset]`` and needs that same
    source-to-destination map in ``(row, col)`` order; this builds
    ``P @ M @ P`` (``P`` swaps ``(row, col)`` with ``(x, y)``), inverts it, and
    passes the homogeneous 3x3 result in which the offset is already encoded.

    Only the interpolation kernel still differs from the reference:
    ``order=3`` selects scipy's B-spline, not OpenCV's cubic kernel.
    """
    plane = np.asarray(array, dtype=np.float32)
    if plane.ndim != 2:
        raise ValueError(f"affine warp expects a 2-D plane, got shape {plane.shape}")
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"affine warp expects a 3x3 matrix, got shape {m.shape}")
    swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    backward = np.linalg.inv(swap @ m @ swap)
    order = int(order)
    return ndi.affine_transform(
        plane,
        backward,
        output_shape=plane.shape,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=order > 1,
    )


def _onehot(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    return np.stack([mask == 0, mask == 1], axis=-1).astype(np.float32)


def transform_geometry(image, mask, matrix, *, image_order=3, mask_order=3):
    """Jointly warp an image/mask with one affine matrix.

    Returns ``(image_warped[float32], mask_warped[uint8])``.  The image uses
    ``image_order`` and the one-hot mask uses ``mask_order``; the mask is
    recovered as ``np.rint(one-hot).argmax(-1)`` like the reference.
    """
    image_warped = _warp2d(image, matrix, image_order)
    onehot = _onehot(mask)
    warped = np.stack(
        [_warp2d(onehot[..., channel], matrix, mask_order) for channel in range(2)], axis=-1
    )
    return image_warped, np.rint(warped).argmax(-1).astype(np.uint8)


def apply_elastic(component, alpha, sigma, rng, order=1, mode="reflect"):
    """Reference elastic deformation with one shared field for all channels.

    Mirrors ``image_transforms.elastic_transform_nd``: a Gaussian-smoothed
    uniform displacement (``alpha`` scale, ``sigma`` blur, reference 21-wide
    kernel) sampled once on the (H, W) grid and applied to every channel with
    ``map_coordinates``.  The displacement is drawn from the supplied seeded
    generator instead of the reference's unseeded one.
    """
    component = np.asarray(component, dtype=np.float32)
    if component.ndim != 3:
        raise ValueError(f"elastic transform expects [H,W,C], got {component.shape}")
    height, width = component.shape[:2]
    blur_size = int(4 * float(sigma)) | 1
    if blur_size > 1:
        # truncate=2.0 gives radius 2*sigma, matching the reference kernel size.
        dy = gaussian_filter(rng.uniform(-1.0, 1.0, (height, width)), sigma=sigma,
                             mode="mirror", truncate=2.0) * float(alpha)
        dx = gaussian_filter(rng.uniform(-1.0, 1.0, (height, width)), sigma=sigma,
                             mode="mirror", truncate=2.0) * float(alpha)
    else:
        dy = np.zeros((height, width), dtype=np.float32)
        dx = np.zeros((height, width), dtype=np.float32)
    rows, cols = np.meshgrid(
        np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij"
    )
    coordinates = [rows + dy, cols + dx]
    out = np.empty_like(component)
    for channel in range(component.shape[2]):
        out[..., channel] = ndi.map_coordinates(
            component[..., channel], coordinates, order=int(order), mode=mode
        )
    return out


def apply_gamma(image, rng, gamma_range):
    """Reference gamma intensity transform (image only, never the mask)."""
    if gamma_range in (None, False):
        return np.asarray(image, dtype=np.float32)
    lo, hi = float(gamma_range[0]), float(gamma_range[1])
    gamma = float(rng.uniform(lo, hi))
    image = np.asarray(image, dtype=np.float32)
    cmin = float(image.min())
    irange = float(image.max() - cmin + 1e-5)
    shifted = image - cmin + 1e-5
    displaced = irange * np.power(shifted / irange, gamma)
    return (displaced + cmin).astype(np.float32)


def _valid_binary_mask(mask):
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        return False
    if not np.isin(np.unique(array), (0, 1)).all():
        return False
    return 0 < int(array.sum()) < array.size


def rejected_view(transform, max_attempts=10, valid=None):
    """Return the first non-degenerate ``(image, mask)`` from ``transform``.

    ``transform`` is a zero-argument callable that draws one view.  A view is
    rejected when its mask is empty, full, or not binary.  After
    ``max_attempts`` rejections :class:`AugmentationError` is raised; the mask is
    never modified to pass the check.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError(f"max_attempts must be a positive int, got {max_attempts!r}")
    check = _valid_binary_mask if valid is None else valid
    for _ in range(max_attempts):
        image, mask = transform()
        if check(mask):
            return image, np.asarray(mask)
    raise AugmentationError(
        f"no non-degenerate view after {max_attempts} bounded attempts "
        "(empty or full foreground/background mask)"
    )


class JointViewAugmenter:
    """Produces reference-style joint image/mask views for SSL training.

    ``sample`` draws one view; ``view`` wraps it in the bounded rejection loop;
    ``pair`` draws the two independent views of one training object.
    """

    def __init__(self, config=None):
        merged = dict(SABS_AUG)
        if config is not None:
            merged = {**merged, **config}
            if "affine" in config:
                merged["affine"] = {**SABS_AUG["affine"], **config["affine"]}
            if "elastic" in config:
                merged["elastic"] = {**SABS_AUG["elastic"], **config["elastic"]}
            if "flip" in config:
                merged["flip"] = {**SABS_AUG["flip"], **config["flip"]}
        self.config = merged
        self.affine = merged["affine"]
        self.elastic = merged["elastic"]
        self.gamma_range = merged["gamma_range"]
        self.image_order = int(merged.get("image_order", 3))
        self.mask_order = int(merged.get("mask_order", 3))
        self.flip = merged["flip"]
        self.flips_enabled = any(
            bool(self.flip.get(axis)) for axis in ("h", "v", "t")
        )

    def sample(self, rng, image, mask):
        """Draw one joint view (affine + elastic on mask, gamma on image)."""
        image = np.asarray(image, dtype=np.float32)
        matrix = sample_affine_matrix(rng, image.shape, self.affine)
        image_warped = _warp2d(image, matrix, self.image_order)
        onehot = _onehot(mask)
        warped = np.stack(
            [_warp2d(onehot[..., channel], matrix, self.mask_order) for channel in range(2)],
            axis=-1,
        )
        component = np.concatenate([image_warped[..., None], warped], axis=-1)
        component = apply_elastic(
            component, self.elastic["alpha"], self.elastic["sigma"], rng, order=1
        )
        image_out = component[..., 0].astype(np.float32)
        mask_out = np.rint(component[..., 1:]).argmax(-1).astype(np.uint8)
        image_out = apply_gamma(image_out, rng, self.gamma_range)
        return image_out, mask_out

    def view(self, rng, image, mask, max_attempts=10):
        """One view with bounded rejection of empty/full masks."""
        return rejected_view(
            lambda: self.sample(rng, image, mask), max_attempts=max_attempts
        )

    def pair(self, rng, image, mask, max_attempts=10):
        """Two independent views of the same object, in draw order."""
        first = self.view(rng, image, mask, max_attempts=max_attempts)
        second = self.view(rng, image, mask, max_attempts=max_attempts)
        return first, second
