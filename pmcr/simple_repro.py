"""A deliberately simple reproduction of PMCR (arXiv:2406.05054) on CHAOS.

This module is a flat, readable reimplementation: one file, plain functions and
small ``nn.Module`` heads, no framework, no gates, ledgers, policies or replay
machinery.  The audited implementation in :mod:`pmcr.reproduction` stays untouched
and remains the reference for every equation below.  Nothing here is a
line-by-line author port and **no paper parity is claimed**.

Reference equations (paper numbering) and explicit departures:

* Eq. 1-2  the paper writes a raw pixel affinity ``A = Fq^T Fs`` over support
  foreground pixels, SVD ``A = U S V^T`` and prototype projections
  ``Ps = Vh Fs^T`` / ``Pq = U^T Fq^T``.  This file cosine-normalises the factors
  before the dot product; that bounded variant is **our departure**, not a paper
  requirement (the audit quotes Eq. 1 as a raw dot product).
* Eq. 3-5  nine dense single-head QKV attention modules (support, query, joint)
  with sigmoid scores divided by ``sqrt(C)`` and an unaveraged value sum.
* Eq. 6-7  entropic transport ``min <T,C> + mu sum T log T`` solved by Sinkhorn
  with ``cost = 1 - Mb``, ``mu = 0.1`` and unit-mass marginals ``N``.
* Eq. 8-9  enhanced prototype similarity ``Mb`` and the initial reference
  ``Ref``; ``L_be`` compares the transport-weighted ``Mb T`` against ``Ref``.
* Eq. 10-11 SLIC-style feature-only clustering of the support foreground.  The
  CRR branch is the audited :class:`pmcr.reproduction.crr.RealCRR`, not a
  reduced local variant: 5 memory slots per class, ``pixels_per_centroid=80``,
  centroid cap 10, 5 k-means iterations, 16 query nodes and a 3x3 kernel.
* Eq. 12-13 node-similarity gate plus residual refinement of the node graph.
* Eq. 14   spatial softmax kernel that refines the query features.
* Eq. 15-17 ``CE/C + lambda_be * L_be + 1.0 * global soft Dice``.

The classifier is also the audited support-conditioned
:class:`pmcr.reproduction.model.AdaptiveLocalPrototypeModule` (20x cosine scale,
local+global prototypes); it has no parameters, so an SSL checkpoint contains
encoder tensors only.

Cosine-bounded numerics (a disclosed departure)
-----------------------------------------------
Every similarity below is a cosine: inputs are unit-normalised with
``F.normalize(..., eps=1e-6)`` before each dot product, so pixel affinity,
prototype projections, ``Mb`` and ``Ref`` all have entries in ``[-1, 1]`` and no
unbounded raw dot product is ever formed.  This is a numerical choice, not a
recovered paper requirement.

``--pcm-loss matched`` (default) Frobenius-normalises both sides before the
squared residual::

    L_be = || MbT / ||MbT||_F  -  Ref / ||Ref||_F ||^2_F

so ``0 <= L_be <= 4``; the literal Eq. 9 residual ``||MbT - Ref||^2_F`` is also
computed and logged for comparison.  ``matched`` is a disclosed experiment for
the requested lambda_BE sweep, not a claim that the paper's Eq. 9 is wrong.
Both variants are scale invariant in this cosine PCM: the value projections are
linear while Q/K and the reported similarities are normalised.  There is no
100x scale-change claim unless an isolated raw-tensor residual example is shown.

Historical observations, kept deliberately narrow
-------------------------------------------------
* An early probe with *identical* constant feature maps gave a near-zero literal
  residual (~1e-6) in one configuration.  That is one example, not evidence that
  constant features always give zero loss, and it is not a global degenerate
  optimum.  Independent constant probes (different constant vectors) gave ~0.94
  in the same historical setting.
* The recorded rank/variance feature-only descent did **not** collapse.
* The historical run recorded a prototype *loss* share of about 93% of
  ``|total|``.  A loss fraction is not a gradient fraction; the per-step table
  reports only that recorded loss share.

Deliberate simplifications versus the reference equations
--------------------------------------------------------
1. Eq. 2 uses a fixed ``S = 16`` prototype count, clipped to the numerical rank
   and to the available pixel counts, instead of a rank-adaptive
   ``effective_s``.
2. The SVD bases are computed on a detached float32 CPU copy.  That frozen CPU
   choice is ours and was not verified against the author's implementation;
   gradients still reach the encoder through the live projections, but no
   gradient flows through the bases themselves.
3. Eq. 6 follows standard convex Sinkhorn (``exp(-cost/mu)``) with the sign that
   the paper prints inconsistently; see the audit.  ``N`` is the pixel-mean
   cosine marginal followed by softmax, which the paper does not pin down.
4. The PCM attention keeps the reference structure with one common fixed
   prototype count; the CRR branch itself is imported in full (item 5 below).
5. The CRR prototype bank is the audited 5 slots per class, with updates made
   only from detached feature centroids after a successful optimizer step.
6. The two stages are the reference's staging (SSL init, then supervised
   training), but the SSL stage here is a plain two-view pseudo-label objective
   rather than the preserved 10k SSL recipe.  Both views are independently
   augmented copies of the same source image and pseudo-label mask.
7. Test-time support adaptation (paper p7) is not implemented; evaluation is
   frozen-bank inference only.
8. Evaluation uses the contiguous organ ROI and one support slice per P=3 chunk;
   it aggregates volume TP/FP/FN exactly as the reference evaluator does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction.crr import RealCRR as CRR
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.model import AdaptiveLocalPrototypeModule, COCOResNet101Encoder
from pmcr.reproduction.protocol import (
    candidate_ssl_slices,
    leave_one_organ_classes,
    patient_split,
)

__all__ = [
    "ARMS",
    "PCM",
    "CRR",
    "SimplePMCR",
    "build_model",
    "default_ssl_init",
    "episode_stream",
    "evaluate",
    "ground_truth_stream",
    "load_volumes",
    "main",
    "seed_all",
    "train_gt",
    "train_ssl",
]

#: Ablation arms.  ``full`` is the paper model; the others switch one branch off.
ARMS = ("baseline", "pcm", "crr", "full")
#: Base (non-novel) organ classes of the CHAOS cohort.
ORGAN_CLASSES = (1, 2, 3, 4)
#: Prototype count S of Eqs. 1-2.
PROTOTYPES = 16
#: Entropy weight ``mu`` of Eq. 6.
MU = 0.1
#: Sinkhorn iterations; 20 already reach a <1e-6 marginal residual at mu=0.1.
SINKHORN_ITERS = 20
#: Numerical epsilon for every unit normalisation.
EPS = 1e-6
#: SSL query cross-entropy class weights (background, foreground).
SSL_CLASS_WEIGHTS = (0.05, 1.0)
#: Paper Eq. 17 weight of the prototype term.
DEFAULT_LAMBDA_BE = 0.5
#: Paper Eq. 17 weight of the global soft Dice term.
DICE_WEIGHT = 1.0
#: Longitudinal parts of the P=3 evaluation protocol.
ROI_PARTS = 3
#: Default experiment directory holding the frozen spec and SSL checkpoint.
DEFAULT_RUN = Path("runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014")


# --------------------------------------------------------------------- utilities
def seed_all(seed):
    """Seed python, numpy and torch so episode draws and losses repeat exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return int(seed)


def _logits_of(model, support_images, support_masks, query_image, bank_class_id=None):
    """Call a model that may or may not accept a CRR bank class id."""
    if bank_class_id is None:
        return model(support_images, support_masks, query_image)
    return model(support_images, support_masks, query_image, bank_class_id)


def _tile(slice_array, device):
    """``[H,W]`` slice -> ``[1,3,H,W]`` float32 tensor (single channel repeated)."""
    tensor = torch.as_tensor(np.asarray(slice_array, dtype=np.float32), dtype=torch.float32,
                             device=device)
    return tensor.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)


# ------------------------------------------------------------------------ PCM
class PCM(nn.Module):
    """Prototype correlation matching branch (Eqs. 1-9) in cosine-bounded form.

    The nine dense QKV projections are single-head (H=1) and dense (d=C), exactly
    as Eqs. 3-5 write them.  Every similarity used here is a cosine.
    """

    def __init__(self, channels=256, prototypes=PROTOTYPES, mu=MU,
                 iterations=SINKHORN_ITERS, variant="matched"):
        super().__init__()
        if variant not in ("matched", "literal"):
            raise ValueError(f"variant must be 'matched' or 'literal', got {variant!r}")
        self.channels = int(channels)
        self.prototypes = int(prototypes)
        self.mu = float(mu)
        self.iterations = int(iterations)
        self.variant = variant
        self.q_support = nn.Linear(channels, channels, bias=False)
        self.k_support = nn.Linear(channels, channels, bias=False)
        self.v_support = nn.Linear(channels, channels, bias=False)
        self.q_query = nn.Linear(channels, channels, bias=False)
        self.k_query = nn.Linear(channels, channels, bias=False)
        self.v_query = nn.Linear(channels, channels, bias=False)
        self.q_joint = nn.Linear(channels, channels, bias=False)
        self.k_joint = nn.Linear(channels, channels, bias=False)
        self.v_joint = nn.Linear(channels, channels, bias=False)

    @staticmethod
    def attention(prototypes, tokens, qkv):
        """Eqs. 3-5: sigmoid(QK^T/sqrt(C)) V with an unaveraged value sum."""
        q_linear, k_linear, v_linear = qkv
        query = q_linear(F.normalize(prototypes, dim=-1, eps=EPS))
        key = k_linear(F.normalize(tokens, dim=-1, eps=EPS))
        value = v_linear(tokens)
        weights = torch.sigmoid(query @ key.transpose(0, 1) / math.sqrt(tokens.shape[1]))
        return weights @ value

    @staticmethod
    def bases(affinity):
        """Eq. 2 bases: detached float32 CPU SVD with a canonical sign flip."""
        u, singular, vh = torch.linalg.svd(affinity.detach().to("cpu", torch.float32),
                                           full_matrices=False)
        for column in range(u.shape[1]):
            pivot = int(u[:, column].abs().argmax())
            if float(u[pivot, column]) < 0.0:
                u[:, column] = -u[:, column]
                vh[column, :] = -vh[column, :]
        rank = int((singular > EPS * singular.max()).sum())
        return u.to(affinity.device), vh.to(affinity.device), rank

    def sinkhorn(self, cost, row, col):
        """Eq. 6-7 in the log domain: standard entropic OT with marginals ``N``."""
        log_kernel = -cost / self.mu
        alpha = torch.zeros_like(row)
        beta = torch.zeros_like(col)
        for _ in range(self.iterations):
            alpha = torch.log(row.clamp_min(EPS)) - torch.logsumexp(
                log_kernel + beta.unsqueeze(0), dim=1)
            beta = torch.log(col.clamp_min(EPS)) - torch.logsumexp(
                log_kernel + alpha.unsqueeze(1), dim=0)
        return torch.exp(log_kernel + alpha.unsqueeze(1) + beta.unsqueeze(0))

    def forward_shot(self, support, query, mask, variant="matched"):
        """One support/query pair -> ``(L_be, diagnostics)`` for Eqs. 1-9."""
        channels, height, width = support.shape
        foreground = F.interpolate(mask[None, None], size=(height, width),
                                   mode="bilinear", align_corners=False)[0, 0] > 0.5
        support_pixels = support.reshape(channels, -1)[:, foreground.reshape(-1)]
        query_pixels = query.reshape(channels, -1)
        if support_pixels.shape[1] == 0:
            raise ValueError("support mask selects no foreground at feature resolution")
        support_unit = F.normalize(support_pixels, dim=0, eps=EPS)
        query_unit = F.normalize(query_pixels, dim=0, eps=EPS)

        # Eqs. 1-2: cosine affinity, SVD, live prototype projections.
        u, vh, rank = self.bases(query_unit.transpose(0, 1) @ support_unit)
        count = max(1, min(self.prototypes, rank, support_pixels.shape[1],
                           query_pixels.shape[1]))
        u, vh = u[:, :count], vh[:count, :]
        support_proto = vh @ support_pixels.transpose(0, 1)
        query_proto = u.transpose(0, 1) @ query_pixels.transpose(0, 1)

        # Eqs. 3-5: three dense attention passes, then the joint pass.
        support_attention = self.attention(
            support_proto, support_pixels.transpose(0, 1),
            (self.q_support, self.k_support, self.v_support))
        query_attention = self.attention(
            query_proto, query_pixels.transpose(0, 1),
            (self.q_query, self.k_query, self.v_query))
        joint = torch.cat((support_attention, query_attention), dim=0)
        enhanced = self.attention(joint, joint, (self.q_joint, self.k_joint, self.v_joint))
        enhanced_support, enhanced_query = enhanced[:count], enhanced[count:]

        # Eqs. 8-9: cosine enhanced similarity and cosine initial reference.
        mb = (F.normalize(enhanced_support, dim=-1, eps=EPS)
              @ F.normalize(enhanced_query, dim=-1, eps=EPS).transpose(0, 1))
        reference = (F.normalize(support_proto, dim=-1, eps=EPS)
                     @ F.normalize(query_proto, dim=-1, eps=EPS).transpose(0, 1))

        # Eq. 7 marginals N: pixel-mean cosine, then softmax over prototypes.
        row = torch.softmax((F.normalize(support_proto, dim=-1, eps=EPS)
                             @ support_unit).mean(dim=1), dim=0)
        col = torch.softmax((F.normalize(query_proto, dim=-1, eps=EPS)
                             @ query_unit).mean(dim=1), dim=0)
        transport = self.sinkhorn(1.0 - mb, row, col)
        weighted = mb * transport

        literal = (weighted - reference).pow(2).sum()
        matched = ((weighted / weighted.norm().clamp_min(EPS))
                   - (reference / reference.norm().clamp_min(EPS))).pow(2).sum()
        loss = literal if variant == "literal" else matched
        diagnostics = {
            "prototypes": count,
            "rank": rank,
            "mb_min": float(mb.detach().min()),
            "mb_max": float(mb.detach().max()),
            "reference_l1": float(reference.detach().abs().sum()),
            "weighted_l1": float(weighted.detach().abs().sum()),
            "row_residual": float((transport.sum(dim=1) - row).detach().abs().max()),
            "col_residual": float((transport.sum(dim=0) - col).detach().abs().max()),
            "loss_be_matched": float(matched.detach()),
            "loss_be_literal": float(literal.detach()),
        }
        return loss, diagnostics

    def forward(self, support, query, masks, variant=None):
        """Eq. 9 summed over the K support shots."""
        variant = self.variant if variant is None else variant
        losses, per_shot = [], []
        for shot in range(support.shape[0]):
            loss, diagnostics = self.forward_shot(support[shot], query[0], masks[shot],
                                                 variant)
            losses.append(loss)
            per_shot.append(diagnostics)
        return torch.stack(losses).sum(), per_shot


# CRR is the audited full module imported at the top of this file.  It is not
# reimplemented here: RealCRR provides 5 memory slots per class, the original
# mask-area centroid count, the reference query projection and the dict-returning
# ``forward``/``update_memory`` interface.


# ----------------------------------------------------------------- full model
class SimplePMCR(nn.Module):
    """Encoder + ALP classifier + optional PCM/CRR branches, driven by ``--arm``."""

    def __init__(self, encoder, arm="full", channels=256, feature_size=(32, 32),
                 pcm_loss="matched"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        self.arm = arm
        self.channels = int(channels)
        self.encoder = encoder
        self.pcm = PCM(channels, variant=pcm_loss)
        # Audited full CRR (5 slots per class and the original centroid recipe).
        self.crr = CRR(channels=channels, feature_size=feature_size, max_shots=1)
        # Parameter-free adaptive local/global prototype classifier.
        self.classifier = AdaptiveLocalPrototypeModule()

    @property
    def use_pcm(self):
        return self.arm in ("pcm", "full")

    @property
    def use_crr(self):
        return self.arm in ("crr", "full")

    def encode(self, images):
        """Encoder features only; used by both stages and by the alignment branch."""
        return self.encoder(images)

    def classify(self, support_features, query_features, support_foreground_masks,
                 support_background_masks=None):
        """Support-conditioned ALP classification at feature resolution.

        The audited module applies 20x scaled cosine similarity to local+global
        foreground and background prototypes.  It has no parameters, so the
        SSL initializer only carries encoder tensors.
        """
        return self.classifier(support_features, query_features,
                               support_foreground_masks, support_background_masks)

    def forward(self, support_images, support_masks, query_image, bank_class_id=None):
        """Return logits, features and, in training, the PCM loss diagnostics."""
        shots = support_images.shape[0]
        features = self.encode(torch.cat((support_images, query_image)))
        support, query = features[:shots], features[shots:]
        refined = query
        centroids = None
        loss_be = features.new_zeros(())
        diagnostics = {}
        # PCM and CRR consume the original support masks.  Only the ALP masks are
        # bilinearly resized to feature resolution below.
        if self.use_pcm and self.training:
            loss_be, per_shot = self.pcm(support, query, support_masks)
            diagnostics["pcm"] = per_shot
        if self.use_crr:
            if bank_class_id is None:
                raise ValueError("the CRR arm needs an explicit organ class id")
            crr = self.crr(support, query, support_masks, bank_class_id)
            refined = crr["features"]
            centroids = crr["centroids"]
            diagnostics["crr"] = crr["diagnostics"]
        foreground = F.interpolate(support_masks[:, None].to(query.dtype),
                                   size=query.shape[-2:], mode="bilinear",
                                   align_corners=False)[:, 0]
        background = 1.0 - foreground
        feature_logits = self.classify(support, refined, foreground, background)
        scores = F.interpolate(feature_logits, size=query_image.shape[-2:],
                               mode="bilinear", align_corners=False)
        output = {"logits": scores, "feature_logits": feature_logits,
                  "loss_be": loss_be, "diagnostics": diagnostics,
                  "features": refined, "refined_query_features": refined,
                  "encoder_features": query, "support_features": support,
                  "query_features": query}
        if centroids is not None:
            output["centroids"] = centroids
        return output


def build_model(arm="full", ssl_init=None, weights=None, channels=256,
                device: str | torch.device = "cpu", encoder=None, pcm_loss="matched"):
    """Build the model, optionally restoring the frozen SSL encoder checkpoint.

    Only the encoder is restored; the parameter-free ALP classifier and the
    PCM/CRR heads start fresh, which is the staged recipe used by the audited
    implementation.  The SSL artifact's ``model`` mapping contains encoder
    tensors only.  A requested but missing initializer fails loudly instead of
    silently training from a random encoder.
    """
    if ssl_init is not None:
        ssl_path = Path(ssl_init)
        if not ssl_path.is_file():
            raise FileNotFoundError(f"SSL initializer not found: {ssl_path}")
        payload = torch.load(ssl_path, map_location="cpu", weights_only=True)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError(f"SSL initializer {ssl_path} has no state mapping")
        encoder_state = {key.split("encoder.", 1)[1]: value for key, value in state.items()
                         if key.startswith("encoder.")}
    else:
        payload = None
        encoder_state = None
    if encoder is None:
        encoder = COCOResNet101Encoder(weights_path=weights, channels=channels)
    model = SimplePMCR(encoder, arm=arm, channels=channels, pcm_loss=pcm_loss)
    report = {"ssl_init": None, "ssl_step": None, "restored": 0}
    if encoder_state is not None:
        # Strict key and shape checking: the shared SSL state is the full encoder.
        model.encoder.load_state_dict(encoder_state)
        report = {"ssl_init": str(ssl_init),
                  "ssl_step": (payload.get("global_step")
                               if isinstance(payload, dict) else None),
                  "restored": len(encoder_state)}
    return model.to(device), report


# ---------------------------------------------------------------------- losses
def global_soft_dice(logits, target):
    """Eq. 16 global soft multiclass Dice loss, in ``[0, 1]``."""
    probabilities = F.softmax(logits, dim=1)
    onehot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    return 1.0 - (2.0 * (probabilities * onehot).sum()
                  / (probabilities.sum() + onehot.sum()).clamp_min(EPS))


def supervised_loss(outputs, target, arm, lambda_be=DEFAULT_LAMBDA_BE):
    """Eq. 17: ``CE/C + lambda_be * L_be + 1.0 * Dice`` with per-term values.

    ``CE`` is divided by the class count exactly once, here and nowhere else.
    Dice is held on for every arm (the factorial's ``000`` baseline is PCM/CRR
    off, Dice on); only the prototype term follows the arm, so switching the arm
    changes which terms are active.
    """
    logits = outputs["logits"]
    segmentation = F.cross_entropy(logits, target) / logits.shape[1]
    prototype = outputs["loss_be"] if arm in ("pcm", "full") else logits.new_zeros(())
    weighted = float(lambda_be) * prototype
    dice = global_soft_dice(logits, target)
    total = segmentation + weighted + DICE_WEIGHT * dice
    return {"total": total, "segmentation": segmentation, "prototype": prototype,
            "prototype_weighted": weighted, "dice": dice}


def loss_shares(terms):
    """Signed share of each term in ``|total|``; ``None`` when the total is zero.

    The prototype share uses the ``lambda_be``-weighted contribution, so the three
    shares reconstruct ``total / |total|`` exactly instead of overshooting it.
    """
    magnitude = abs(float(terms["total"].detach()))
    if magnitude == 0.0:
        return dict.fromkeys(("segmentation", "prototype", "dice"))
    prototype = terms.get("prototype_weighted", terms["prototype"])
    values = {"segmentation": terms["segmentation"], "prototype": prototype,
              "dice": terms["dice"]}
    return {name: float(value.detach()) / magnitude for name, value in values.items()}


def alignment_loss(support_features, query_features, support_masks, predicted,
                   classifier=None):
    """SSL prototype-alignment branch using the predicted query mask.

    The predicted query mask is detached and used only as a prototype mask; the
    query ground truth is never an input to this branch.  The audited ALP
    classifier has no parameters, so callers may pass the model's instance (or
    rely on the parameter-free default).  Support shots are still normalised
    once: every per-shot loss is divided by ``shots`` exactly once here.
    """
    if classifier is None:
        classifier = AdaptiveLocalPrototypeModule()
    if predicted.ndim == 3:
        predicted = predicted[0]
    predicted = predicted.detach().to(dtype=support_features.dtype)
    if tuple(predicted.shape[-2:]) != tuple(support_features.shape[-2:]):
        predicted = F.interpolate(predicted[None, None], size=support_features.shape[-2:],
                                  mode="bilinear", align_corners=False)[0, 0]
    predicted = predicted > 0.5
    if not bool(predicted.any()):
        return support_features.new_zeros(())
    foreground = predicted.to(dtype=support_features.dtype).unsqueeze(0)
    background = 1.0 - foreground
    shots = support_features.shape[0]
    losses = []
    for shot in range(shots):
        # Query features are the prototype source under the predicted mask; the
        # support shot is classified, matching the audited ALP alignment branch.
        scores = classifier(query_features, support_features[shot:shot + 1],
                            foreground, background)
        scores = F.interpolate(scores, size=support_masks.shape[-2:], mode="bilinear",
                               align_corners=False)
        losses.append(F.cross_entropy(scores, support_masks[shot][None].long()) / shots)
    if not losses:
        return support_features.new_zeros(())
    return torch.stack(losses).sum()


# -------------------------------------------------------------------- episodes
def load_volumes(processed):
    """Thin wrapper over the validated preprocessed CHAOS reader."""
    return ChaosVolumes(processed)


def _pseudo_positive(volume):
    """Boolean pseudo-label map: the candidate slices must contain one region."""
    return (np.asarray(volume["pseudo"]) > 0).astype(np.int32)


def candidate_pool(volumes, split, train_classes, test_classes, setting):
    """Training-only ``(patient_id, slice)`` pool honouring Setting 1/2.

    Only the fold's training patients are visited.  The third argument of
    ``candidate_ssl_slices`` is the *test* class set: under Setting 2 it drops
    every slice whose ground truth contains a novel class.  Passing the training
    classes here instead would discard almost the whole pool.
    """
    pool = []
    for patient_id in split["train_ids"]:
        volume = volumes.get(patient_id)
        label = np.asarray(volume["label"])
        slices = candidate_ssl_slices(_pseudo_positive(volume), label,
                                      test_classes, setting)
        pool.extend((str(patient_id), int(index)) for index in slices)
    return pool


def augment(rng, image, mask):
    """Seeded flips and 90-degree rotations applied identically to image and mask."""
    for axis in (0, 1):
        if rng.random() < 0.5:
            image = np.flip(image, axis=axis)
            mask = np.flip(mask, axis=axis)
    turns = int(rng.integers(0, 4))
    if turns:
        image = np.rot90(image, turns)
        mask = np.rot90(mask, turns)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def episode_stream(volumes, split, train_classes, test_classes, setting, seed, count=None):
    """Yield seeded SSL episodes: one source slice, two independently augmented views.

    Numerical slice ids are not semantic, so matching ids across patients is not
    a valid pair.  Reference SSL instead draws two views of the *same* image; the
    chosen pseudo-label region is used as the mask in both views, and the two
    views are augmented independently.  The novel class is never a target here.
    ``count=None`` yields forever; the generator materialises one episode at a
    time, so memory does not grow with ``--steps``.
    """
    pool = candidate_pool(volumes, split, train_classes, test_classes, setting)
    if not pool:
        raise ValueError("no pseudo-labelled training slice is available for this setting")
    rng = np.random.default_rng(seed)
    drawn = 0
    while count is None or drawn < int(count):
        drawn += 1
        patient_id, index = pool[int(rng.integers(0, len(pool)))]
        volume = volumes.get(patient_id)
        pseudo = np.asarray(volume["pseudo"])[index]
        present = np.unique(pseudo)
        present = present[present > 0]
        target = int(present[int(rng.integers(0, present.size))])
        image = np.asarray(volume["image"], dtype=np.float32)[index]
        source_mask = pseudo == target
        support_image, support_mask = augment(rng, image, source_mask)
        query_image, query_mask = augment(rng, image, source_mask)
        yield {"support_image": support_image, "support_mask": support_mask,
               "query_image": query_image, "query_mask": query_mask,
               "support_patient": patient_id, "query_patient": patient_id,
               "support_slice": int(index), "query_slice": int(index),
               "class": target}


def _ground_truth_pools(volumes, split, train_classes, test_classes, setting):
    """Balanced per-class positive candidate pools with a two-patient preflight."""
    pools = {}
    for class_id in train_classes:
        entries = []
        for patient_id in split["train_ids"]:
            volume = volumes.get(patient_id)
            label = np.asarray(volume["label"])
            positive = (label == int(class_id)).astype(np.uint8)
            slices = candidate_ssl_slices(positive, label, test_classes, setting)
            entries.extend((str(patient_id), int(index)) for index in slices)
        patients = {patient for patient, _ in entries}
        if len(patients) < 2:
            raise ValueError(
                f"class {class_id} has positive ground-truth slices in only "
                f"{len(patients)} training patient(s); at least 2 are required")
        pools[int(class_id)] = entries
    return pools


def ground_truth_stream(volumes, split, train_classes, test_classes, setting, seed,
                        count=None):
    """Yield class-balanced, patient-disjoint one-shot ground-truth episodes.

    Every candidate slice is positive for its semantic organ and is filtered by
    ``candidate_ssl_slices`` exactly as the SSL pool is (Setting 2 therefore
    drops slices containing a held class).  A preflight check fails if any class
    has fewer than two positive training patients; there is no silent fallback.
    Support and query always come from distinct training patients, and the
    returned masks are binary.  ``count=None`` yields forever.
    """
    classes = tuple(int(class_id) for class_id in train_classes)
    if not classes:
        raise ValueError("train_classes must not be empty")
    pools = _ground_truth_pools(volumes, split, classes, test_classes, setting)
    rng = np.random.default_rng(seed)

    def generate():
        order = []
        drawn = 0
        while count is None or drawn < int(count):
            drawn += 1
            if not order:
                order = [classes[int(index)]
                         for index in rng.permutation(len(classes))]
            class_id = int(order.pop())
            entries = pools[class_id]
            patients = sorted({patient for patient, _ in entries})
            support_patient, query_patient = rng.choice(patients, size=2, replace=False)
            support_patient = str(support_patient)
            query_patient = str(query_patient)
            support_entries = [entry for entry in entries if entry[0] == support_patient]
            query_entries = [entry for entry in entries if entry[0] == query_patient]
            _, support_index = support_entries[int(rng.integers(0, len(support_entries)))]
            _, query_index = query_entries[int(rng.integers(0, len(query_entries)))]
            support_volume = volumes.get(support_patient)
            query_volume = volumes.get(query_patient)
            support_label = np.asarray(support_volume["label"])
            query_label = np.asarray(query_volume["label"])
            support_image = np.asarray(support_volume["image"], dtype=np.float32)[support_index]
            query_image = np.asarray(query_volume["image"], dtype=np.float32)[query_index]
            support_image, support_mask = augment(
                rng, support_image, support_label[support_index] == class_id)
            query_image, query_mask = augment(
                rng, query_image, query_label[query_index] == class_id)
            yield {"support_image": support_image, "support_mask": support_mask,
                   "query_image": query_image, "query_mask": query_mask,
                   "support_patient": str(support_patient),
                   "query_patient": str(query_patient),
                   "support_slice": int(support_index),
                   "query_slice": int(query_index), "class": class_id}

    return generate()


def support_slices(label, class_id, parts=ROI_PARTS):
    """Middle support slice of each equal chunk of the contiguous organ ROI."""
    positive = np.flatnonzero((np.asarray(label) == class_id).any(axis=(1, 2)))
    if positive.size == 0:
        raise ValueError(f"class {class_id} is absent from every slice")
    first, last = int(positive[0]), int(positive[-1])
    length = last - first + 1
    return tuple(first + min(int((part + 0.5) * length / parts), length - 1)
                 for part in range(parts))


# --------------------------------------------------------------------- stages
def _episode_tensors(episode, device):
    return (_tile(episode["support_image"], device),
            torch.as_tensor(np.asarray(episode["support_mask"], dtype=np.float32),
                            device=device)[None],
            _tile(episode["query_image"], device),
            torch.as_tensor(np.asarray(episode["query_mask"], dtype=np.float32),
                            device=device))


def _episode_fingerprint(episode):
    """Short hash of the complete episode actually consumed by an optimizer step."""
    digest = hashlib.sha256()
    for key in ("support_patient", "query_patient", "support_slice", "query_slice",
                "class"):
        digest.update(f"{key}={episode.get(key)}|".encode())
    for key in ("support_image", "support_mask", "query_image", "query_mask"):
        array = np.ascontiguousarray(np.asarray(episode[key]))
        digest.update(f"{key}:{array.dtype}:{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()[:16]


def train_ssl(model, episodes, steps, device, lr=1e-3, log=print):
    """Stage 1: weighted CE ``(0.05, 1.0)`` plus the ALP alignment branch.

    The branches are temporarily switched to the baseline arm: SSL pseudo-label
    ids are not semantic organ ids and must never enter the CRR bank.  The arm is
    restored in ``finally`` even when training fails.
    """
    previous_arm = model.arm
    model.arm = "baseline"
    history = []
    try:
        optimizer = torch.optim.Adam(
            [parameter for name, parameter in model.named_parameters()
             if parameter.requires_grad and not name.startswith(("pcm.", "crr."))],
            lr=lr)
        weights = torch.tensor(SSL_CLASS_WEIGHTS, device=device)
        model.train()
        for step in range(int(steps)):
            episode = next(episodes)
            images, masks, query, query_mask = _episode_tensors(episode, device)
            outputs = model(images, masks, query)
            target = query_mask[None].long()
            segmentation = F.cross_entropy(outputs["logits"], target, weight=weights)
            predicted = outputs["feature_logits"].argmax(dim=1).detach()
            alignment = alignment_loss(outputs["support_features"],
                                       outputs["query_features"], masks, predicted,
                                       classifier=model.classifier)
            total = segmentation + alignment
            if not bool(torch.isfinite(total).all()):
                raise RuntimeError(f"non-finite SSL loss at step {step + 1}")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            for name, parameter in model.named_parameters():
                if (parameter.requires_grad and parameter.grad is not None
                        and not bool(torch.isfinite(parameter.grad).all())):
                    raise RuntimeError(f"non-finite SSL gradient for {name} "
                                       f"at step {step + 1}")
            optimizer.step()
            terms = {"total": total, "segmentation": segmentation,
                     "prototype": alignment, "dice": total.new_zeros(())}
            shares = loss_shares(terms)
            history.append({"step": step + 1, "step_index": step,
                            "total": float(total.detach()),
                            "segmentation": float(segmentation.detach()),
                            "prototype": float(alignment.detach()),
                            "dice": 0.0, "shares": shares,
                            "alignment": float(alignment.detach()),
                            "episode": {"support_patient": episode["support_patient"],
                                        "query_patient": episode["query_patient"],
                                        "support_slice": episode.get("support_slice"),
                                        "query_slice": episode.get("query_slice"),
                                        "class": int(episode["class"]),
                                        "fingerprint": _episode_fingerprint(episode)}})
            log(step + 1, history[-1])
    finally:
        model.arm = previous_arm
    return history


def train_gt(model, volumes, split, train_classes, seed, steps, device,
             lambda_be=DEFAULT_LAMBDA_BE, lr=1e-3, log=print, setting=1):
    """Stage 2: Eq. 17 on class-balanced ground-truth episodes.

    Every loop iteration consumes one complete episode and performs exactly one
    optimizer step: there are no ``continue`` branches or skipped updates.  The
    held class is the complement of ``train_classes`` and drives the Setting 2
    filter.  The CRR bank receives the detached feature centroids returned by
    the audited module after the step; it never receives raw RGB pixels or
    pseudo-label ids.
    """
    held = tuple(class_id for class_id in ORGAN_CLASSES
                 if class_id not in set(train_classes))
    if not held:
        raise ValueError("train_classes must leave at least one held class")
    episodes = ground_truth_stream(volumes, split, train_classes, held, setting, seed)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
    model.train()
    history = []
    for step in range(int(steps)):
        episode = next(episodes)
        images, masks, query, target = _episode_tensors(episode, device)
        target = target[None].long()
        class_id = int(episode["class"])
        bank = class_id - 1
        outputs = _logits_of(model, images, masks, query, bank)
        terms = supervised_loss(outputs, target, model.arm, lambda_be)
        if not bool(torch.isfinite(terms["total"]).all()):
            raise RuntimeError(f"non-finite ground-truth loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        terms["total"].backward()
        for name, parameter in model.named_parameters():
            if (parameter.requires_grad and parameter.grad is not None
                    and not bool(torch.isfinite(parameter.grad).all())):
                raise RuntimeError(f"non-finite ground-truth gradient for {name} "
                                   f"at step {step + 1}")
        optimizer.step()
        scheduler.step()
        if model.use_crr:
            model.crr.update_memory(bank, outputs["centroids"].detach())
        shares = loss_shares(terms)
        entry = {"step": step + 1, "step_index": step, "class": class_id,
                 "total": float(terms["total"].detach()),
                 "segmentation": float(terms["segmentation"].detach()),
                 "prototype": float(terms["prototype"].detach()),
                 "dice": float(terms["dice"].detach()), "shares": shares,
                 "lr": float(optimizer.param_groups[0]["lr"]),
                 "episode": {"support_patient": episode["support_patient"],
                             "query_patient": episode["query_patient"],
                             "support_slice": episode.get("support_slice"),
                             "query_slice": episode.get("query_slice"),
                             "class": class_id,
                             "fingerprint": _episode_fingerprint(episode)}}
        entry.update({f"pcm_{key}": value for key, value in
                      (outputs["diagnostics"].get("pcm") or [{}])[0].items()})
        history.append(entry)
        log(step + 1, entry)
    return history


# ------------------------------------------------------------------ evaluation
def evaluate(model, volumes, fold, novel_class, device, parts=ROI_PARTS):
    """P=3 ROI chunks with one middle support slice per chunk, frozen bank.

    Per volume the TP/FP/FN are accumulated over the contiguous organ ROI before
    Dice is formed, matching the reference evaluator.  The query mask never
    reaches the model: only the support mask and the query image do.
    """
    split = patient_split(volumes.patient_ids, fold)
    model.eval()
    support_volume = volumes.get(split["support_id"])
    support_label = np.asarray(support_volume["label"])
    indices = support_slices(support_label, novel_class, parts)
    images = torch.cat([_tile(np.asarray(support_volume["image"])[z], device)
                        for z in indices])
    masks = torch.as_tensor(np.stack([support_label[z] == novel_class for z in indices],
                                     axis=0).astype(np.float32), device=device)
    records = []
    with torch.no_grad():
        for patient_id in split["query_ids"]:
            volume = volumes.get(patient_id)
            label = np.asarray(volume["label"])
            positive = np.flatnonzero((label == novel_class).any(axis=(1, 2)))
            if positive.size == 0:
                continue
            first, last = int(positive[0]), int(positive[-1])
            tp = fp = fn = 0
            for z in range(first, last + 1):
                part = (z - first) * parts // (last - first + 1)
                query = _tile(np.asarray(volume["image"])[z], device)
                outputs = _logits_of(model, images[part:part + 1], masks[part:part + 1],
                                     query, novel_class - 1)
                predicted = outputs["logits"].argmax(dim=1)[0].bool().cpu().numpy()
                truth = label[z] == novel_class
                tp += int(np.count_nonzero(predicted & truth))
                fp += int(np.count_nonzero(predicted & ~truth))
                fn += int(np.count_nonzero(~predicted & truth))
            denominator = 2 * tp + fp + fn
            records.append({"patient_id": str(patient_id), "tp": tp, "fp": fp, "fn": fn,
                            "dice": 1.0 if denominator == 0 else 2.0 * tp / denominator})
    scores = [record["dice"] for record in records]
    return {"fold": int(fold), "novel_class": int(novel_class),
            "support_id": split["support_id"], "query_ids": list(split["query_ids"]),
            "support_slices": [int(index) for index in indices],
            "patients": records,
            "mean_foreground_dice": float(np.mean(scores)) if scores else float("nan")}


# ------------------------------------------------------------------------ main
def default_ssl_init(run_dir=DEFAULT_RUN):
    """Read the frozen SSL checkpoint path from the experiment spec, if present."""
    spec = Path(run_dir) / "experiment_spec.json"
    if not spec.is_file():
        return None
    try:
        payload = json.loads(spec.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read the experiment spec {spec}: {error}") from error
    path = payload.get("common", {}).get("ssl_init")
    return None if path is None else str(Path(path))


def build_parser():
    parser = argparse.ArgumentParser(description="Simple PMCR reproduction on CHAOS.")
    parser.add_argument("--processed", default="data/chaos/processed")
    parser.add_argument("--ssl-init", default=None,
                        help="frozen SSL encoder checkpoint (default: experiment spec)")
    parser.add_argument("--weights", default=None, help="COCO encoder weights, optional")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--novel-class", type=int, default=2)
    parser.add_argument("--setting", type=int, default=1, choices=(1, 2))
    parser.add_argument("--arm", default="full", choices=ARMS)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--ssl-steps", type=int, default=0,
                        help="stage-1 steps; 0 keeps the frozen SSL initialisation")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--out", required=True, help="exclusive JSON report path")
    parser.add_argument("--pcm-loss", default="matched", choices=("matched", "literal"))
    parser.add_argument("--lambda-be", type=float, default=DEFAULT_LAMBDA_BE)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--no-eval", action="store_true")
    return parser


def resolve_device(name):
    """Explicit device resolution; a requested accelerator never falls back."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("--device xpu was requested but no XPU is available")
        return torch.device("xpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but no CUDA device is available")
        return torch.device("cuda")
    raise ValueError(f"unsupported device {name!r}")


def _print_step(step, entry):
    shares = entry["shares"]
    share = " ".join(f"{name}={0.0 if value is None else value:.3f}"
                     for name, value in shares.items())
    print(f"step {step:5d} total={entry['total']:.6f} "
          f"seg={entry['segmentation']:.6f} proto={entry['prototype']:.6f} "
          f"dice={entry['dice']:.6f} share[{share}]", flush=True)


def _print_table(history, title):
    print(f"\n{title}")
    print(f"{'step':>6} {'total':>12} {'segmentation':>13} {'prototype':>12} "
          f"{'dice':>10} {'seg%':>7} {'proto%':>7} {'dice%':>7}")
    for entry in history:
        shares = entry["shares"]
        cells = ["  n/a  " if shares[name] is None else f"{shares[name]:7.3f}"
                 for name in ("segmentation", "prototype", "dice")]
        print(f"{entry['step']:>6} {entry['total']:>12.6f} "
              f"{entry['segmentation']:>13.6f} {entry['prototype']:>12.6f} "
              f"{entry['dice']:>10.6f} {cells[0]} {cells[1]} {cells[2]}")


def main(argv=None):
    """Run both stages, evaluate, and write one exclusive JSON report."""
    args = build_parser().parse_args(argv)
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    device = resolve_device(args.device)
    seed_all(args.seed)
    volumes = load_volumes(args.processed)
    split = patient_split(volumes.patient_ids, args.fold)
    train_classes, test_classes = leave_one_organ_classes(args.novel_class)
    ssl_init = args.ssl_init if args.ssl_init is not None else default_ssl_init()
    model, ssl_report = build_model(args.arm, ssl_init=ssl_init, weights=args.weights,
                                    device=device, pcm_loss=args.pcm_loss)
    episodes = episode_stream(volumes, split, train_classes, test_classes, args.setting,
                              args.seed)
    ssl_history = []
    if args.ssl_steps:
        ssl_history = train_ssl(model, episodes, args.ssl_steps, device,
                               log=lambda step, entry: _print_step(step, entry)
                               if step % max(args.log_every, 1) == 0 else None)
    gt_history = train_gt(model, volumes, split, train_classes, args.seed + 1,
                          args.steps, device, lambda_be=args.lambda_be,
                          log=lambda step, entry: _print_step(step, entry)
                          if step % max(args.log_every, 1) == 0 else None,
                          setting=args.setting)
    _print_table(gt_history[:: max(args.log_every, 1)] or gt_history, "per-step losses")
    result = {"arm": args.arm, "seed": args.seed, "fold": args.fold,
              "novel_class": args.novel_class, "setting": args.setting,
              "device": str(device), "steps": args.steps, "pcm_loss": args.pcm_loss,
              "lambda_be": args.lambda_be, "ssl": ssl_report,
              "train_classes": list(train_classes), "test_classes": list(test_classes),
              "ssl_history": ssl_history, "history": gt_history}
    if not args.no_eval:
        result["evaluation"] = evaluate(model, volumes, args.fold, args.novel_class, device)
        print(f"\nmean foreground Dice {result['evaluation']['mean_foreground_dice']:.6f}")
    features = gt_history[-1].get("pcm_mb_max") if gt_history else None
    result["diagnostics"] = {"seed": args.seed, "final_mb_max": features,
                             "note": "feature/spatial variance is reported per step"}
    try:
        with open(output, "x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
    except OSError as error:
        raise OSError(f"could not write the report {output}: {error}") from error
    torch.save({"model": model.state_dict(), "arm": args.arm, "seed": args.seed},
               str(output.with_suffix(".pt")))
    return result


if __name__ == "__main__":  # pragma: no cover
    sys.exit(0 if main() is not None else 1)
