"""Read-only XPU diagnostic for the frozen PMCR factorial endpoints.

This module compares three *predeclared*, read-only checkpoints (the common
initial SSL checkpoint plus the factorial ``baseline_001`` and ``full_111``
endpoints) over six fixed ground-truth *training* episodes (two per base organ
1/3/4) and three isolated forward modes.  It never trains, never takes an
optimizer step, never writes a model checkpoint/tensor, never updates the CRR
bank and never touches a held-out query volume: every episode is drawn from the
fold's 15 training patients and the held query/support ids (1, 2, 3, 5, 8) are
blocked at the volume accessor.

Modes (never an undifferentiated ``model.train()`` comparison):

* ``eval_bn_stored``  -- ``model.eval()`` (stored BN statistics, eval ALP pool);
* ``bn_batch_stats``  -- ``model.eval()`` then only ``_BatchNorm.training=True``;
* ``alp_train_pooling`` -- ``model.eval()`` then only ``classifier.train()``.

Every mode restores the full pre-forward module/BN/running-stat state in a
``finally`` block, and the CRR memory / validity / private-RNG hash is asserted
unchanged per model.  Forwards run under ``torch.inference_mode``; the separate
component-gradient probe (baseline/full only) runs with gradients enabled and
never calls ``backward``/``optimizer.step``/``update_memory``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import torch
from torch.nn import functional as F

from .augment import reseed
from .losses import _global_soft_dice, ablation_loss
from .pcm import _NORM_EPS
from .train import _sha256_file, resolve_device

__all__ = [
    "MODES",
    "BASE_CLASSES",
    "build_diagnostic_episodes",
    "check_output_dir",
    "crr_state_hash",
    "evaluate_model",
    "feature_separation",
    "foreground_metrics",
    "freeze_episodes",
    "hash_paths",
    "load_diagnostic_model",
    "main",
    "reconstruct_geometry",
    "restore_state",
    "run_diagnostic",
    "run_pcm_geometry",
    "sampler_tensors_hash",
    "select_two_per_class",
    "set_forward_mode",
    "snapshot_state",
    "validate_episodes",
]

MODES = ("eval_bn_stored", "bn_batch_stats", "alp_train_pooling")
JOINT_MODE = "bn_batch_stats_alp_train_pooling"
ORIGINAL_PROBE_SHA256 = "2fe3fa609974ba16c03eb3dd775616239ae310db51e05928f296228d3e474d9b"
BASE_CLASSES = (1, 3, 4)
EPISODES_PER_CLASS = 2
MAX_EPISODE_ATTEMPTS = 128
SEED = 1234
HELD_QUERY_IDS = ("1", "2", "3", "5")
HELD_SUPPORT_ID = "8"
CHECKPOINT_STEP = "checkpoint-00002000.pt"
REPORT_NAME = "pmcr_diagnose.json"
EPISODE_TENSOR_KEYS = ("support_images", "support_masks", "query_image", "query_mask")
CORE_SOURCE = ("pcm.py", "crr.py", "ablation_model.py", "model.py", "losses.py", "fit.py",
               "episodes.py", "augment.py", "protocol.py", "__main__.py", "train.py",
               "data.py", "diagnose.py")


# ---------------------------------------------------------------------------
# hashing / output guards
# ---------------------------------------------------------------------------


def hash_paths(paths):
    """SHA-256 of every requested path, keyed by its string form."""
    return {str(Path(path)): _sha256_file(Path(path)) for path in paths}


def _core_source_paths():
    here = Path(__file__).resolve().parent
    return [here / name for name in CORE_SOURCE]


def check_output_dir(output_dir):
    """Return a fresh, non-symlinked directory; refuse to reuse existing output."""
    path = Path(output_dir)
    if any(parent.is_symlink() for parent in path.parents):
        raise FileExistsError(f"refusing symlinked output ancestor: {path}")
    if path.is_symlink():
        raise FileExistsError(f"refusing symlinked output directory {path}")
    if path.exists():
        raise FileExistsError(f"refusing to reuse existing output path {path}")
    path.mkdir(parents=True)
    return path


class _VolumeGuard:
    """Wrap a volume accessor and block any read of a held-out patient."""

    def __init__(self, volumes, held_ids):
        self._volumes = volumes
        self._held = {str(patient_id) for patient_id in held_ids}
        self.get_calls: list[str] = []
        self.held_get_calls: list[str] = []

    @property
    def patient_ids(self):
        return self._volumes.patient_ids

    def get(self, patient_id):
        pid = str(patient_id)
        self.get_calls.append(pid)
        if pid in self._held:
            self.held_get_calls.append(pid)
            raise AssertionError(f"diagnostic attempted a held-volume get for {pid!r}")
        return self._volumes.get(patient_id)

    def __getattr__(self, name):
        return getattr(self._volumes, name)

    def assert_no_held(self):
        if self.held_get_calls:
            raise AssertionError(f"held volume read: {sorted(set(self.held_get_calls))}")


# ---------------------------------------------------------------------------
# segmentation + representation metrics (pure, CPU-friendly)
# ---------------------------------------------------------------------------


def foreground_metrics(logits, query_mask):
    """Foreground TP/FP/FN, Dice/precision/recall and CE/2 + global soft Dice."""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError("logits must be a [N,2,H,W] tensor")
    target = query_mask == 1
    predicted = logits.argmax(dim=1) == 1
    tp = int((predicted & target).sum())
    fp = int((predicted & ~target).sum())
    fn = int((~predicted & target).sum())
    denominator = 2 * tp + fp + fn
    probabilities = torch.softmax(logits, dim=1)[:, 1]
    foreground_pixels = target
    background_pixels = ~target
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": (2 * tp / denominator) if denominator else 1.0,
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "recall": (tp / (tp + fn)) if (tp + fn) else None,
        "target_fg_fraction": float(foreground_pixels.float().mean()),
        "predicted_fg_fraction": float(predicted.float().mean()),
        "mean_p_fg_foreground": (
            float(probabilities[foreground_pixels].mean())
            if bool(foreground_pixels.any()) else None
        ),
        "mean_p_fg_background": (
            float(probabilities[background_pixels].mean())
            if bool(background_pixels.any()) else None
        ),
        "cross_entropy_over_classes": float(F.cross_entropy(logits, query_mask).detach())
        / logits.shape[1],
        "global_soft_dice": float(_global_soft_dice(logits, query_mask).detach()),
    }


def _norm_summary(features):
    vectors = features.detach().reshape(features.shape[1], -1)
    norms = vectors.norm(dim=0)
    return {
        "tokens": int(norms.numel()),
        "mean": float(norms.mean()),
        "std": float(norms.std()),
        "min": float(norms.min()),
        "max": float(norms.max()),
        "spatial_variation_energy_fraction": float(
            (vectors - vectors.mean(dim=1, keepdim=True)).square().sum()
            / vectors.square().sum().clamp_min(_NORM_EPS)
        ),
    }


def feature_separation(features, mask):
    """Foreground/background norm means and mean-vector cosine separation."""
    binary = (mask > 0).to(torch.float32)
    if binary.ndim == 3:
        binary = binary.unsqueeze(1)
    pooled = F.adaptive_avg_pool2d(binary, features.shape[-2:])[0, 0] > 0
    flat = features.detach()[0].reshape(features.shape[1], -1)
    pooled = pooled.reshape(-1)
    foreground = flat[:, pooled]
    background = flat[:, ~pooled]
    cosine = None
    if foreground.shape[1] and background.shape[1]:
        left = F.normalize(foreground.mean(dim=1), dim=0, eps=_NORM_EPS)
        right = F.normalize(background.mean(dim=1), dim=0, eps=_NORM_EPS)
        cosine = float((left * right).sum())
    return {
        "fg_count": int(foreground.shape[1]),
        "bg_count": int(background.shape[1]),
        "fg_norm_mean": float(foreground.norm(dim=0).mean()) if foreground.shape[1] else None,
        "bg_norm_mean": float(background.norm(dim=0).mean()) if background.shape[1] else None,
        "mean_vector_cosine": cosine,
        "cosine_separation": None if cosine is None else 1.0 - cosine,
    }


# ---------------------------------------------------------------------------
# PCM geometry capture (temporary instance wrappers around the real solver)
# ---------------------------------------------------------------------------


@contextmanager
def _method_capture(pcm):
    """Wrap ``_pixel_bases``/``_sinkhorn`` on one instance and capture their I/O."""
    store: dict = {"bases_calls": 0, "sinkhorn_calls": 0}
    original_bases = pcm._pixel_bases
    original_sinkhorn = pcm._sinkhorn

    def bases(affinity):
        u, singular_values, vh = original_bases(affinity)
        store["u"], store["s"], store["vh"] = u.detach(), singular_values.detach(), vh.detach()
        store["bases_calls"] += 1
        return u, singular_values, vh

    def sinkhorn(cost, row, col, **kwargs):
        transport = original_sinkhorn(cost, row, col, **kwargs)
        store["cost"], store["row"], store["col"] = cost.detach(), row.detach(), col.detach()
        store["T"] = transport.detach()
        store["sinkhorn_calls"] += 1
        return transport

    with mock.patch.object(pcm, "_pixel_bases", bases), \
            mock.patch.object(pcm, "_sinkhorn", sinkhorn):
        yield store


def _empty_store(store):
    for key in ("u", "s", "vh", "cost", "T", "row", "col"):
        if key not in store:
            raise RuntimeError(f"PCM geometry capture missed {key!r}")


def reconstruct_geometry(pcm, support_features, query_features, support_masks, store):
    """Rebuild only the four live geometry lines from the captured real basis."""
    if support_features.shape[0] != 1:
        raise ValueError("geometry capture is one-shot only")
    _empty_store(store)
    support, query = support_features[0], query_features[0]
    channels, height, width = support.shape
    n_pixels = height * width
    foreground = pcm._foreground_mask(support_masks[0], (height, width))
    n_fg = int(foreground.sum())
    n_query = n_pixels
    support_raw = support.reshape(channels, n_pixels)[:, foreground]
    query_raw = query.reshape(channels, n_pixels)
    effective, rank = pcm._effective_rank(store["s"], (n_query, n_fg), n_fg, n_query)
    u = store["u"][:, :effective]
    vh = store["vh"][:effective, :]
    support_proto = vh @ support_raw.transpose(0, 1)
    query_proto = u.transpose(0, 1) @ query_raw.transpose(0, 1)
    reference = F.normalize(support_proto, dim=-1, eps=_NORM_EPS) @ F.normalize(
        query_proto, dim=-1, eps=_NORM_EPS
    ).transpose(0, 1)
    weighted = (1.0 - store["cost"]) * store["T"]
    total_energy = float(weighted.pow(2).sum())
    diagonal = float(weighted.diag().pow(2).sum())
    squared = store["s"].double().pow(2)
    return {
        "singular_values": [round(float(value), 6) for value in store["s"][:16]],
        "effective_s": int(effective),
        "rank": int(rank),
        "top_singular_energy": float(squared[0] / squared.sum()) if squared.numel() else None,
        "n_foreground": n_fg,
        "n_query": n_query,
        "reference_frobenius": float(reference.norm()),
        "reference_l1": float(reference.abs().sum()),
        "weighted_frobenius": float(weighted.norm()),
        "weighted_l1": float(weighted.abs().sum()),
        "weighted_diagonal_energy": diagonal,
        "weighted_offdiagonal_energy": total_energy - diagonal,
        "weighted_total_mass": float(weighted.sum()),
        "marginal_residual": float(
            (store["T"].sum(dim=1) - store["row"]).abs().sum()
            + (store["T"].sum(dim=0) - store["col"]).abs().sum()
        ),
        "weighted_be": float((weighted - reference).pow(2).sum()),
    }


def run_pcm_geometry(pcm, support_features, query_features, support_masks):
    """Run the real PCM solver under capture and report the reconstructed geometry."""
    with _method_capture(pcm) as store:
        result = pcm(support_features, query_features, support_masks)
    if store["bases_calls"] != 1 or store["sinkhorn_calls"] != 1:
        raise RuntimeError("expected exactly one captured basis and solver call for one shot")
    geometry = reconstruct_geometry(pcm, support_features, query_features, support_masks, store)
    geometry["bases_calls"] = int(store["bases_calls"])
    geometry["sinkhorn_calls"] = int(store["sinkhorn_calls"])
    geometry["loss_be_actual"] = float(result["loss_be"].detach())
    geometry["be_match_abs_diff"] = abs(geometry["weighted_be"] - geometry["loss_be_actual"])
    geometry["effective_s_diagnostic"] = int(result["diagnostics"]["effective_s"][0])
    geometry["rank_diagnostic"] = int(result["diagnostics"]["rank"][0])
    if (geometry["effective_s"] != geometry["effective_s_diagnostic"]
            or geometry["rank"] != geometry["rank_diagnostic"]
            or not torch.isfinite(result["loss_be"])
            or geometry["be_match_abs_diff"] > 1e-4):
        raise RuntimeError("captured PCM geometry does not match the production loss/rank")
    return geometry


# ---------------------------------------------------------------------------
# isolated forward modes + state restoration
# ---------------------------------------------------------------------------


def _bn_modules(model):
    batchnorm = torch.nn.modules.batchnorm._BatchNorm
    return [(name, module) for name, module in model.named_modules()
            if isinstance(module, batchnorm)]


def snapshot_bn_buffers(model):
    return {name: {buffer_name: buffer.detach().clone()
                   for buffer_name, buffer in module.named_buffers(recurse=False)}
            for name, module in _bn_modules(model)}


def restore_bn_buffers(model, state):
    modules = dict(_bn_modules(model))
    for name, buffers in state.items():
        for buffer_name, value in buffers.items():
            getattr(modules[name], buffer_name).copy_(value)


def snapshot_state(model):
    """Full pre-forward module/BN/CRR state, including the private CRR RNG."""
    crr = getattr(model, "crr", None)
    return {
        "bn_buffers": snapshot_bn_buffers(model),
        "training": {name: module.training for name, module in model.named_modules()},
        "crr": None if crr is None else {
            "memory": crr.memory.detach().clone(),
            "valid": crr.valid.detach().clone(),
            "rng": crr._generator.get_state().clone(),
        },
    }


def restore_state(model, state):
    modules = dict(model.named_modules())
    for name, flag in state["training"].items():
        if name in modules:
            modules[name].training = flag
    restore_bn_buffers(model, state["bn_buffers"])
    for name, buffers in state["bn_buffers"].items():
        for buffer_name, value in buffers.items():
            if not torch.equal(getattr(modules[name], buffer_name), value):
                raise RuntimeError(f"BN buffer restoration failed: {name}.{buffer_name}")
    crr = getattr(model, "crr", None)
    # Audit, never restore: a restore would write the bank and hide a mutation.
    if (crr is not None and state["crr"] is not None
            and (not torch.equal(crr.memory, state["crr"]["memory"])
                 or not torch.equal(crr.valid, state["crr"]["valid"])
                 or not torch.equal(crr._generator.get_state(), state["crr"]["rng"]))):
        raise RuntimeError("CRR memory/validity/private RNG changed during a forward")


def crr_state_hash(model):
    """Hash of the CRR memory/validity plus its private generator state."""
    crr = getattr(model, "crr", None)
    if crr is None:
        return None
    digest = hashlib.sha256()
    for tensor in (crr.memory, crr.valid):
        digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    digest.update(bytes(crr._generator.get_state().tolist()))
    return digest.hexdigest()


def set_forward_mode(model, mode):
    """Apply exactly one isolated forward mode; never ``model.train()`` wholesale."""
    if mode not in (*MODES, JOINT_MODE):
        raise ValueError(f"unknown diagnostic mode {mode!r}")
    model.eval()
    if mode in ("bn_batch_stats", JOINT_MODE):
        for _name, module in _bn_modules(model):
            module.training = True
    if mode in ("alp_train_pooling", JOINT_MODE):
        model.classifier.train()


def _representation(model, outputs, support_masks, query_mask):
    support = outputs["support_features"]
    query = outputs["query_features"]
    refined = outputs.get("refined_query_features", query)
    return {
        "support_norms": _norm_summary(support),
        "query_norms": _norm_summary(query),
        "refined_query_norms": _norm_summary(refined),
        "support_separation": feature_separation(support, support_masks),
        "query_separation": feature_separation(query, query_mask),
        "refined_query_separation": feature_separation(refined, query_mask),
        "pcm_geometry": run_pcm_geometry(model.pcm, support, query, support_masks),
    }


def evaluate_model(model, episode_specs, device, *, want_grad, modes=MODES):
    """Run every episode through every isolated mode (plus optional gradients)."""
    report = {"episodes": []}
    for spec in episode_specs:
        support = spec["support_images"].to(device)
        support_masks = spec["support_masks"].to(device)
        query = spec["query_image"].to(device)
        query_mask = spec["query_mask"].to(device)
        bank_class_id = int(spec["class_id"]) - 1
        entry = {
            "fingerprint": spec["fingerprint"],
            "class_id": int(spec["class_id"]),
            "provenance": spec["provenance"],
            "modes": {},
        }
        for mode in modes:
            entry["modes"][mode] = _run_mode(
                model, support, support_masks, query, query_mask, bank_class_id, mode)
        if want_grad:
            entry["gradients"] = _run_gradients(
                model, support, support_masks, query, query_mask, bank_class_id)
        report["episodes"].append(entry)
    return report


def _run_mode(model, support, support_masks, query, query_mask, bank_class_id, mode):
    state = snapshot_state(model)
    try:
        set_forward_mode(model, mode)
        with torch.inference_mode():
            outputs = model(support, support_masks, query, bank_class_id=bank_class_id,
                            compute_auxiliary=False)
            metrics = foreground_metrics(outputs["logits"], query_mask)
            representation = _representation(model, outputs, support_masks, query_mask)
    finally:
        restore_state(model, state)
    return {"metrics": metrics, "representation": representation}


# ---------------------------------------------------------------------------
# component gradients (baseline/full only; no optimizer, no bank write)
# ---------------------------------------------------------------------------


def _pad_grads(grads, params):
    return [grad if grad is not None else torch.zeros_like(param)
            for grad, param in zip(grads, params, strict=True)]


def _cat_grads(grads):
    return torch.cat([grad.reshape(-1) for grad in grads]) if grads else None


def _norm_or_none(vector):
    if vector is None:
        return None
    norm = float(vector.norm())
    return norm if norm > 0.0 else None


def _cosine_or_none(left, right):
    if left is None or right is None:
        return None
    left_norm, right_norm = float(left.norm()), float(right.norm())
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return float((left @ right) / (left_norm * right_norm))


def _group_gradients(term_grads, params):
    padded = {term: _pad_grads(grads, params) for term, grads in term_grads.items()}
    vectors = {term: _cat_grads(grads) for term, grads in padded.items()}
    segmentation = _cat_grads([a + b for a, b in zip(padded["ce"], padded["dice"], strict=True)])
    segmentation_norm = _norm_or_none(segmentation)
    be_norm = _norm_or_none(vectors["be"])
    ratio = (be_norm / segmentation_norm
             if be_norm is not None and segmentation_norm else None)
    return {
        "ce_norm": _norm_or_none(vectors["ce"]),
        "be_norm": be_norm,
        "dice_norm": _norm_or_none(vectors["dice"]),
        "cos_ce_be": _cosine_or_none(vectors["ce"], vectors["be"]),
        "cos_ce_dice": _cosine_or_none(vectors["ce"], vectors["dice"]),
        "cos_be_dice": _cosine_or_none(vectors["be"], vectors["dice"]),
        "cos_be_segmentation_ce_plus_dice": _cosine_or_none(vectors["be"], segmentation),
        "segmentation_ce_plus_dice_norm": segmentation_norm,
        "be_over_segmentation_ratio": ratio,
    }


def _run_gradients(model, support, support_masks, query, query_mask, bank_class_id):
    state = snapshot_state(model)
    try:
        model.eval()
        with torch.enable_grad():
            outputs = model(support, support_masks, query, bank_class_id=bank_class_id,
                            compute_auxiliary=False)
            pcm_result = model.pcm(outputs["support_features"], outputs["query_features"],
                                   support_masks)
            outputs = dict(outputs)
            outputs["loss_be"] = pcm_result["loss_be"]
            losses = ablation_loss(outputs, query_mask, pcm_enabled=True, dice_enabled=True)
            terms = {"ce": losses["segmentation"], "be": 0.5 * losses["pcm"],
                     "dice": losses["dice"]}
            encoder = model.encoder
            projection = [encoder.local_conv.weight]
            block = list(encoder.backbone.layer4[-1].parameters())
            projection_grads = {
                term: torch.autograd.grad(value, projection, retain_graph=True,
                                          allow_unused=True)
                for term, value in terms.items()
            }
            block_grads = {
                term: torch.autograd.grad(value, block, retain_graph=True, allow_unused=True)
                for term, value in terms.items()
            }
    finally:
        restore_state(model, state)
    return {
        "mode": "eval_bn_stored",
        "interpretation": "endpoint gradients under stored BN/eval pooling, not a training update",
        "projection_parameter_names": ["encoder.local_conv.weight"],
        "final_block_parameter_names": [
            f"encoder.backbone.layer4.{len(encoder.backbone.layer4) - 1}.{name}"
            for name, _parameter in encoder.backbone.layer4[-1].named_parameters()
        ],
        "losses": {name: float(value.detach()) for name, value in losses.items()},
        "shared_encoder_projection": _group_gradients(projection_grads, projection),
        "final_resnet_block": _group_gradients(block_grads, block),
    }


# ---------------------------------------------------------------------------
# episode sampling / patient guard
# ---------------------------------------------------------------------------


def select_two_per_class(sampler, base_classes=BASE_CLASSES, *,
                         per_class=EPISODES_PER_CLASS, max_attempts=MAX_EPISODE_ATTEMPTS):
    """Draw deterministically until ``per_class`` episodes exist for every base class."""
    counts = {int(class_id): 0 for class_id in base_classes}
    selected = []
    for _ in range(max_attempts):
        episode = sampler.sample()
        class_id = int(episode.class_id)
        if class_id not in counts or counts[class_id] >= per_class:
            continue
        selected.append(episode)
        counts[class_id] += 1
        if all(count >= per_class for count in counts.values()):
            return selected
    missing = {class_id: count for class_id, count in counts.items() if count < per_class}
    raise RuntimeError(
        f"could not draw {per_class} supervised episodes for classes {missing} "
        f"within {max_attempts} attempts")


def validate_episodes(episodes, train_ids, held_ids):
    """Every selected support/query patient must be a distinct training patient."""
    training = {str(patient_id) for patient_id in train_ids}
    held = {str(patient_id) for patient_id in held_ids}
    for episode in episodes:
        provenance = episode.provenance
        support = str(provenance.support_patient_id)
        query = str(provenance.query_patient_id)
        if support == query:
            raise ValueError("support and query patients must differ")
        for patient_id in (support, query):
            if patient_id not in training:
                raise ValueError(f"episode patient {patient_id!r} is not a training patient")
            if patient_id in held:
                raise ValueError(f"episode selected held-out patient {patient_id!r}")


def build_diagnostic_episodes(volumes, *, fold=0, novel_class=2, setting=1, seed=SEED):
    """Build the production sampler and draw the frozen diagnostic episode set."""
    from .episodes import SupervisedEpisodes

    sampler = SupervisedEpisodes(volumes, fold=fold, setting=setting, seed=seed,
                                 novel_class=novel_class, shots=1)
    episodes = select_two_per_class(sampler, tuple(int(c) for c in sampler.train_classes))
    validate_episodes(episodes, sampler.patient_ids, HELD_QUERY_IDS + (HELD_SUPPORT_ID,))
    return sampler, episodes


def freeze_episodes(episodes):
    """Freeze shared CPU tensors plus fingerprint/provenance for every model/mode."""
    from .fit import _episode_fingerprint

    specs = []
    for episode in episodes:
        spec = {
            "class_id": int(episode.class_id),
            "provenance": asdict(episode.provenance),
            "fingerprint": _episode_fingerprint(episode),
        }
        for key in EPISODE_TENSOR_KEYS:
            spec[key] = getattr(episode, key).detach().to("cpu").contiguous()
        specs.append(spec)
    return specs


def sampler_tensors_hash(specs):
    digest = hashlib.sha256()
    for spec in specs:
        for key in EPISODE_TENSOR_KEYS:
            digest.update(spec[key].numpy().tobytes())
        digest.update(str(spec["fingerprint"]).encode("utf-8"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# model loading / orchestration / CLI
# ---------------------------------------------------------------------------


def load_diagnostic_model(name, path, common, volumes, device):
    """Strictly restore one predeclared checkpoint; never construct an optimizer."""
    from .__main__ import load_pmcr_evaluation_model
    from .ablation_model import build_ablation_model

    reseed(int(common["seed"]))
    if name == "initial_ssl":
        model = build_ablation_model(arm="baseline", seed=int(common["seed"]), device=device)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if int(payload.get("global_step", -1)) != 10000:
            raise ValueError("initial SSL diagnostic requires the fixed 10000-step source")
        model.load_ssl_state_dict(payload["model"])
        model.eval()
        return model, {"kind": "ssl-init", "path": str(path),
                       "format": payload.get("format"),
                       "global_step": int(payload.get("global_step", 0))}
    model, config = load_pmcr_evaluation_model(
        path, processed=str(common["processed"]), volumes=volumes, device=device,
        fold=common["fold"], novel_class=common["novel_class"], setting=common["setting"])
    expected_arm = {"baseline_001": "baseline", "full_111": "both",
                    "pcm_101": "pcm", "crr_011": "crr"}[name]
    if (config["arm"] != expected_arm or config["global_step"] != 2000
            or config["seed"] != common["seed"] or config["shots"] != 1
            or config["checkpoint_config"].get("dice_enabled") is not True):
        raise ValueError(f"unexpected diagnostic checkpoint identity for {name}")
    model.eval()
    return model, {"kind": "pmcr-checkpoint", "path": str(path), "arm": config["arm"],
                   "seed": config["seed"], "global_step": config["global_step"]}


def _release(device):
    gc.collect()
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and device.type == "xpu" and xpu.is_available():
        xpu.empty_cache()


def _validate_spec(spec):
    common = spec.get("common")
    if not isinstance(common, dict):
        raise ValueError("experiment spec has no 'common' object")
    for key in ("processed", "ssl_init", "fold", "novel_class", "setting", "seed"):
        if key not in common:
            raise ValueError(f"experiment spec common is missing {key!r}")
    fixed = {"fold": 0, "novel_class": 2, "setting": 1, "seed": SEED,
             "shots": 1, "steps": 2000, "device": "xpu"}
    if any(common.get(key) != value for key, value in fixed.items()):
        raise ValueError(f"diagnostic authorization is restricted to {fixed}")
    for key in ("ssl_init_sha256", "dataset_manifest_sha256"):
        if not isinstance(common.get(key), str) or len(common[key]) != 64:
            raise ValueError(f"experiment spec is missing the pinned {key}")
    return common


def _validate_completion_reference(reference, common, spec_sha, checkpoints,
                                   checkpoint_shas, source_shas, specs):
    """Require paired inputs; only this diagnostic harness may have changed."""
    if (reference.get("kind") != "pmcr-frozen-readonly-xpu-diagnostic"
            or reference.get("common_config") != common
            or reference.get("experiment_spec_sha256") != spec_sha
            or reference.get("scope", {}).get("forwards") != list(MODES)
            or not reference.get("checks")
            or not all(value is True for value in reference["checks"].values())):
        raise ValueError("completion reference is not the successful original three-mode probe")
    if (reference["sampler"]["tensors_sha256"] != sampler_tensors_hash(specs)
            or reference["sampler"]["fingerprints"] != [s["fingerprint"] for s in specs]):
        raise ValueError("completion episode tensors/fingerprints differ from the original probe")
    for path, sha in source_shas.items():
        if Path(path).name != "diagnose.py" and reference["core_source_sha256"].get(path) != sha:
            raise ValueError(f"production source changed since the original probe: {path}")
    for name, path in checkpoints.items():
        if reference["checkpoints"][name]["sha256"] != checkpoint_shas[str(path)]:
            raise ValueError(f"checkpoint changed since the original probe: {name}")
        episodes = reference["models"][name]["result"]["episodes"]
        if ([episode["fingerprint"] for episode in episodes]
                != [spec["fingerprint"] for spec in specs]):
            raise ValueError(f"reference episode ordering mismatch: {name}")


def _completion_interactions(reference, models):
    """Paired Dice contrasts, descriptive only, never a deployment-mode choice."""
    comparison = {}
    for name, model in models.items():
        old = reference["models"][name]["result"]["episodes"]
        new = model["result"]["episodes"]
        paired = []
        for before, after in zip(old, new, strict=True):
            if before["fingerprint"] != after["fingerprint"]:
                raise ValueError("unpaired episode in mode interaction calculation")
            dice = {mode: before["modes"][mode]["metrics"]["dice"] for mode in MODES}
            dice[JOINT_MODE] = after["modes"][JOINT_MODE]["metrics"]["dice"]
            interaction = (dice[JOINT_MODE] - dice["bn_batch_stats"]
                           - dice["alp_train_pooling"] + dice["eval_bn_stored"])
            paired.append({"fingerprint": after["fingerprint"], "class_id": after["class_id"],
                           "dice_by_mode": dice, "interaction_dice": interaction})
        comparison[name] = {
            "episodes": paired,
            "mean_dice_by_mode": {
                mode: sum(p["dice_by_mode"][mode] for p in paired) / len(paired)
                for mode in (*MODES, JOINT_MODE)
            },
            "mean_interaction_dice": sum(p["interaction_dice"] for p in paired) / len(paired),
        }
    return comparison


def run_diagnostic(spec_path, output_dir, device_name, *, device_resolver=resolve_device,
                   completion_reference=None):
    """Execute the frozen read-only diagnostic and write one exclusive JSON report."""
    spec_file = Path(spec_path)
    spec_sha_before = _sha256_file(spec_file)
    reference_path = None if completion_reference is None else Path(completion_reference)
    reference_sha = None if reference_path is None else _sha256_file(reference_path)
    if reference_path is not None and reference_sha != ORIGINAL_PROBE_SHA256:
        raise ValueError("completion reference SHA does not match the authorized original probe")
    try:
        reference = (None if reference_path is None
                     else json.loads(reference_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read completion reference {reference_path}: {error}") from error
    modes = MODES if reference is None else (JOINT_MODE,)
    root = spec_file.resolve().parent
    try:
        common = _validate_spec(json.loads(spec_file.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read experiment spec {spec_file}: {error}") from error
    if device_name != "xpu":
        raise ValueError("this diagnostic requires explicit XPU execution; no CPU fallback")
    device = device_resolver(device_name)
    if device.type != "xpu":
        raise RuntimeError("device resolver did not return XPU; refusing CPU fallback")
    target_dir = check_output_dir(output_dir)

    checkpoints = {
        "initial_ssl": Path(common["ssl_init"]),
        "baseline_001": root / "cell-001" / CHECKPOINT_STEP,
        "full_111": root / "cell-111" / CHECKPOINT_STEP,
    }
    for name, path in checkpoints.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    manifest_path = Path(common["processed"]) / "manifest.json"
    core_paths = _core_source_paths()
    checkpoints_before = hash_paths(checkpoints.values())
    manifest_before = _sha256_file(manifest_path)
    source_before = hash_paths(core_paths)
    method_sha = _sha256_file(Path(__file__))
    if checkpoints_before[str(checkpoints["initial_ssl"])] != common["ssl_init_sha256"]:
        raise ValueError("initial SSL source SHA does not match the experiment specification")
    if manifest_before != common["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest SHA does not match the experiment specification")

    from .data import ChaosVolumes

    held_ids = HELD_QUERY_IDS + (HELD_SUPPORT_ID,)
    guard = _VolumeGuard(ChaosVolumes(common["processed"]), held_ids)
    _sampler, episodes = build_diagnostic_episodes(
        guard, fold=int(common["fold"]), novel_class=int(common["novel_class"]),
        setting=int(common["setting"]), seed=int(common["seed"]))
    specs = freeze_episodes(episodes)
    tensors_before = sampler_tensors_hash(specs)
    guard.assert_no_held()
    if reference is not None:
        _validate_completion_reference(reference, common, spec_sha_before, checkpoints,
                                       checkpoints_before, source_before, specs)

    models: dict = {}
    for name in ("initial_ssl", "baseline_001", "full_111"):
        model, provenance = load_diagnostic_model(name, checkpoints[name], common, guard, device)
        before = crr_state_hash(model)
        if reference is not None and before != reference["models"][name]["crr_state_hash"]:
            raise RuntimeError(f"CRR state differs from the original probe for {name}")
        result = evaluate_model(model, specs, device,
                                want_grad=reference is None and name != "initial_ssl",
                                modes=modes)
        after = crr_state_hash(model)
        if before != after:
            raise RuntimeError(f"CRR memory/validity/RNG changed during diagnostics for {name}")
        models[name] = {"provenance": provenance, "crr_state_hash": before,
                        "crr_state_unchanged": True, "result": result}
        del model
        _release(device)
    guard.assert_no_held()

    checks = {
        "experiment_spec_sha256_unchanged": _sha256_file(spec_file) == spec_sha_before,
        "checkpoint_sha256_unchanged": hash_paths(checkpoints.values()) == checkpoints_before,
        "dataset_manifest_sha256_unchanged": _sha256_file(manifest_path) == manifest_before,
        "core_source_sha256_unchanged": hash_paths(core_paths) == source_before,
        "held_volume_get_absent": not guard.held_get_calls,
        "output_dir_was_fresh": True,
        "frozen_episode_tensors_unchanged": sampler_tensors_hash(specs) == tensors_before,
        "bn_buffers_restored_after_every_forward": True,
    }
    if reference_path is not None:
        checks["original_report_sha256_unchanged"] = _sha256_file(reference_path) == reference_sha
        checks["paired_original_inputs_match"] = True
    if not all(value for value in checks.values()):
        raise RuntimeError(f"read-only diagnostic invariant failed: {checks}")

    report = {
        "kind": "pmcr-frozen-readonly-xpu-diagnostic",
        "claim": "diagnostic-only; no training, no checkpoint selection, no recipe change",
        "experiment_spec": str(spec_file),
        "experiment_spec_sha256": spec_sha_before,
        "resolved_device": str(device),
        "common_config": common,
        "method": {"path": str(Path(__file__)), "sha256": method_sha},
        "checkpoints": {
            name: {"path": str(path), "sha256": checkpoints_before[str(path)]}
            for name, path in checkpoints.items()
        },
        "dataset_manifest": {"path": str(manifest_path), "sha256": manifest_before},
        "core_source_sha256": source_before,
        "sampler": {
            "seed": int(common["seed"]),
            "classes": list(BASE_CLASSES),
            "episodes_per_class": EPISODES_PER_CLASS,
            "max_attempts": MAX_EPISODE_ATTEMPTS,
            "tensors_sha256": tensors_before,
            "training_patient_get_ids": sorted(set(guard.get_calls), key=int),
            "fingerprints": [spec["fingerprint"] for spec in specs],
        },
        "scope": {
            "episode_source": "fold training patients only (2 per base class 1/3/4)",
            "declared": ("diagnostic inputs, not a patient-disjoint validation set; "
                         "not usable for held-query hyperparameter selection"),
            "forwards": list(modes),
            "optimizer_steps": 0,
            "checkpoint_writes": 0,
            "bank_updates": 0,
            "held_query_access": False,
        },
        "known_counterexample": (
            "the constant-feature near-zero PCM-loss counterexample is a known degeneracy "
            "probe result, not asserted here as the cause of the factorial regression"),
        "models": models,
        "checks": checks,
    }
    if reference is not None:
        report["completion_reference"] = {"path": str(reference_path), "sha256": reference_sha}
        report["mode_factorial_comparison"] = _completion_interactions(reference, models)
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    try:
        with open(target_dir / REPORT_NAME, "x", encoding="utf-8") as handle:
            handle.write(serialized)
    except OSError as error:
        raise OSError(f"could not write exclusive diagnostic report: {error}") from error
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-spec", required=True,
                        help="factorial experiment_spec.json (defines the common source)")
    parser.add_argument("--output-dir", required=True,
                        help="fresh directory for the single exclusive JSON report")
    parser.add_argument("--complete-mode-factorial", metavar="ORIGINAL_REPORT",
                        help="run only the missing joint BN/pooling mode, paired to the original report")
    parser.add_argument("--device", default="xpu",
                        help="torch device; xpu is resolved strictly with no CPU fallback")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        report = run_diagnostic(args.experiment_spec, args.output_dir, args.device,
                                completion_reference=args.complete_mode_factorial)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"report_path": str(Path(args.output_dir) / REPORT_NAME),
                      "checks": report["checks"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
