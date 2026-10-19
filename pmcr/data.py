"""Validated preprocessed NPZ episodes; no implicit HU scaling or normalization."""

import numpy as np
import torch
from torch.utils.data import Dataset


class EpisodeDataset(Dataset):
    """Load fixed-size one-way episodes, with no pickle/object-array support."""

    def __init__(self, path, num_classes=1):
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        required = ("support_images", "support_masks", "query_images", "query_masks", "class_ids")
        with np.load(path, allow_pickle=False) as archive:
            if not set(required).issubset(archive.files):
                raise ValueError(f"NPZ requires fields {required}")
            arrays = {key: archive[key] for key in required}
        support = arrays["support_images"]
        if support.ndim != 5 or support.shape[2] != 3:
            raise ValueError("support_images must be [N,K,3,H,W]")
        count, shots, _, height, width = support.shape
        if min(count, shots) < 1 or min(height, width) < 8:
            raise ValueError("episodes/shots must be nonempty and spatial dimensions >= 8")
        expected = {"query_images": (count, 3, height, width),
                    "support_masks": (count, shots, height, width),
                    "query_masks": (count, height, width), "class_ids": (count,)}
        for key, shape in expected.items():
            if arrays[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        for key, array in arrays.items():
            if array.dtype.kind not in "buif" or not np.isfinite(array).all():
                raise ValueError(f"{key} must be finite numeric data")
        # __getitem__ casts images to float32; reject values that would
        # overflow to inf on that conversion (e.g. huge but finite float64).
        for key in ("support_images", "query_images"):
            with np.errstate(over="ignore"):
                converted = arrays[key].astype(np.float32, copy=False)
            if not np.isfinite(converted).all():
                raise ValueError(f"{key} must remain finite after float32 conversion")
        for key in ("support_masks", "query_masks"):
            if not np.isin(arrays[key], [0, 1]).all():
                raise ValueError(f"{key} must be binary")
        counts = arrays["support_masks"].sum(axis=(-2, -1))
        if ((counts == 0) | (counts == height * width)).any():
            raise ValueError("each support shot must have foreground and background")
        ids = arrays["class_ids"]
        if not ((ids == np.floor(ids)) & (ids >= 0) & (ids < num_classes)).all():
            raise ValueError("class_ids must be integral configured class indices")
        self.arrays = arrays
        self.max_shots = shots

    def __len__(self):
        return len(self.arrays["class_ids"])

    def __getitem__(self, index):
        return {
            "support_images": torch.tensor(self.arrays["support_images"][index], dtype=torch.float32),
            "support_masks": torch.tensor(self.arrays["support_masks"][index], dtype=torch.float32),
            "query_image": torch.tensor(self.arrays["query_images"][index], dtype=torch.float32).unsqueeze(0),
            "query_mask": torch.tensor(self.arrays["query_masks"][index], dtype=torch.long).unsqueeze(0),
            "class_id": int(self.arrays["class_ids"][index]),
        }
