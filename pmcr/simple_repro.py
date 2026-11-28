"""A deliberately simple reproduction of PMCR (arXiv:2406.05054) on CHAOS.

This module is a flat, readable reimplementation: one file, plain functions and
small ``nn.Module`` heads, no framework, no gates, ledgers, policies or replay
machinery.  The audited implementation in :mod:`pmcr.reproduction` stays untouched
and remains the reference for every equation below.  Nothing here is a
line-by-line author port and **no paper parity is claimed**.

Reference equations (paper numbering) and explicit departures:

* Eq. 1-2  the paper writes a raw pixel affinity ``A = Fq^T Fs`` over support
  foreground pixels, SVD ``A = U S V^T`` and prototype projections
  ``Ps = Vh Fs^T`` / ``Pq = U^T Fq^T``.  The default ``historical`` PCM uses the
  audited :class:`pmcr.reproduction.pcm.RealPCM` ``rms_cosine`` numerics, which
  cosine-normalises the affinity factors; the local ``matched``/``literal``
  experiments normalise every similarity.  Both are disclosed numerical choices,
  not paper requirements (the audit quotes Eq. 1 as a raw dot product).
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

PCM modes (explicit, not interchangeable)
------------------------------------------
``--pcm-loss historical`` (the CLI and model default) is the method used by the
weight sweep: the imported audited ``RealPCM`` with ``numerics='rms_cosine'``,
all nine dense single-head QKV projections, RMS-normalised attention, unit
cosine ``Mb``/``Ref``, the literal Eq. 9 residual ``||MbT - Ref||^2_F`` and the
reference 100-iteration Sinkhorn solve.  It is called *historical* because it is
the preserved sweep path, not because it is author-identical.

``--pcm-loss matched`` and ``--pcm-loss literal`` are local experimental
alternatives.  They use the cosine-everywhere :class:`PCM` below.  ``matched``
Frobenius-normalises both sides before the squared residual::

    L_be = || MbT / ||MbT||_F  -  Ref / ||Ref||_F ||^2_F

so ``0 <= L_be <= 4``; ``literal`` uses the local cosine PCM's unnormalised
squared residual.  Neither experimental mode reproduces the historical sweep
objective, and neither is the default.

The default supervised loss is the audited canonical ablation objective
``CE/2 + lambda_be * L_be + 1.0 * Dice`` implemented by
:func:`pmcr.reproduction.losses.ablation_loss`, using its verified composite
log-softmax categorical CE.  ``--ce-implementation native`` remains available
for comparison, but the composite implementation is the default because native
categorical CE is not supported by strict XPU execution.  ``lambda_be`` keeps
the printed default ``0.5``; recipes that need another value (the full grid
uses ``0.05``) must pass it explicitly.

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
4. The local experimental PCM attention keeps one common fixed prototype count;
   the default ``historical`` PCM and the CRR branch are imported audited
   modules, not local variants.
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
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pmcr.reproduction.crr import RealCRR as CRR
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.execution import COMPOSITE_CE
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.model import AdaptiveLocalPrototypeModule, COCOResNet101Encoder
from pmcr.reproduction.pcm import RealPCM
from pmcr.reproduction.protocol import (
    ORGAN_CLASS_IDS,
    PatientSplit,
    candidate_ssl_slices,
    leave_one_organ_classes,
    patient_split,
)

__all__ = [
    "ARMS",
    "PCM",
    "PCM_MODES",
    "CRR",
    "SSLContext",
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
#: PCM implementations selectable from the CLI.  Only ``historical`` is the sweep path.
PCM_MODES = ("historical", "matched", "literal")
#: Default PCM mode: imported RealPCM with rms_cosine numerics.
DEFAULT_PCM = "historical"
#: Explicit local training-pair conventions; evaluation patients remain disjoint.
PAIR_POLICIES = ("strict", "single-source-views-v1")
#: Accepted supervised CE implementations (canonical composite is the default).
CE_IMPLEMENTATIONS = (COMPOSITE_CE, "native")
#: SSL checkpoint format produced by the preserved SSL training stage.
SSL_CHECKPOINT_FORMAT = "pmcr-reproduction-ssl-alp-v1"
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


def _setting_number(value):
    """Normalise the two protocol spellings to 1/2; reject anything else."""
    if isinstance(value, bool):
        raise ValueError(f"setting must be 1 or 2, got {value!r}")
    if value in (1, "setting1"):
        return 1
    if value in (2, "setting2"):
        return 2
    raise ValueError(f"setting must be 1 or 2, got {value!r}")


def _canonical_split(split):
    """The checkpoint list representation; mirrors fit._canonical_split."""
    if (not isinstance(split, dict)
            or set(split) != {"train_ids", "query_ids", "support_id"}
            or not isinstance(split["train_ids"], (tuple, list))
            or not isinstance(split["query_ids"], (tuple, list))):
        raise ValueError("expected patient split is malformed")
    return {"train_ids": list(split["train_ids"]),
            "query_ids": list(split["query_ids"]), "support_id": split["support_id"]}


def _sha256_file(path):
    """Hash a file exactly as the production provenance helpers do."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as error:
        raise FileNotFoundError(f"cannot read {path} for hashing: {error}") from error
    return digest.hexdigest()


def _dataset_manifest_sha256(processed):
    """Hash ``processed/manifest.json``; ``None`` when the manifest is absent."""
    manifest = Path(processed) / "manifest.json"
    return _sha256_file(manifest) if manifest.is_file() else None


@dataclass(frozen=True)
class SSLContext:
    """Explicit expected identity of an SSL initializer supplied by the caller.

    There is no default context.  A caller that passes ``ssl_init`` must also pass
    the fold, setting, novel class, patient split, dataset manifest hash and the
    actual checkpoint step it expects.  Setting 1 does not compare novel classes:
    its SSL candidate pool is independent of the held organ, so the same
    initializer is reusable across novel classes only under that condition.
    Setting 2 does compare the novel class exactly, because the candidate pool
    excluded that organ during SSL training.
    """

    fold: int
    setting: int
    novel_class: int
    split: PatientSplit
    dataset_manifest_sha256: str | None
    step: int
    sha256: str | None = None


def _validate_ssl_source(payload, context, path):
    """Validate an SSL payload against explicit context before any model mutation."""
    if not isinstance(context, SSLContext):
        raise ValueError("ssl_init requires an explicit SSLContext; no default is assumed")
    if not isinstance(payload, dict) or payload.get("format") != SSL_CHECKPOINT_FORMAT:
        got = payload.get("format") if isinstance(payload, dict) else None
        raise ValueError(f"ssl_init is not an old SSL checkpoint (format={got!r})")
    saved = payload.get("config")
    if not isinstance(saved, dict):
        raise ValueError("ssl_init checkpoint is missing its run configuration")
    try:
        saved_fold = int(saved.get("fold", -1))
    except (TypeError, ValueError) as error:
        raise ValueError("ssl_init fold is not an integer") from error
    if saved_fold != int(context.fold):
        raise ValueError("ssl_init fold does not match this run")
    saved_setting = 2 if saved.get("setting") in (2, "setting2") else 1
    context_setting = _setting_number(context.setting)
    if saved_setting != context_setting:
        raise ValueError("ssl_init setting does not match this run")
    if saved_setting == 2 and saved.get("novel_class") != context.novel_class:
        raise ValueError(
            "ssl_init Setting 2 checkpoint must declare the same novel_class")
    if _canonical_split(payload.get("split")) != _canonical_split(context.split):
        raise ValueError("ssl_init patient split does not match this run")
    if payload.get("dataset_manifest_sha256") != context.dataset_manifest_sha256:
        raise ValueError("ssl_init dataset manifest hash does not match this run")
    step = payload.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int):
        raise ValueError("ssl_init checkpoint has no integer global_step")
    if step != int(context.step):
        raise ValueError("ssl_init global_step does not match the expected step")
    classes = payload.get("classes")
    if isinstance(classes, dict):
        for group in ("train", "test"):
            for class_id in classes.get(group, ()):
                if int(class_id) not in ORGAN_CLASS_IDS:
                    raise ValueError(
                        f"ssl_init declared a non-semantic class {class_id!r}; "
                        "class 0 is inert and never a protocol class")
    actual_sha = _sha256_file(path)
    if context.sha256 is not None and actual_sha != context.sha256:
        raise ValueError("ssl_init file hash does not match the expected SHA-256")
    protocol = ("ssl-alp-setting2-exact-novel-class" if saved_setting == 2
                else "ssl-alp-setting1-novel-class-independent")
    return {"path": str(path), "sha256": actual_sha, "global_step": step,
            "setting": saved_setting, "novel_class": saved.get("novel_class"),
            "fold": saved_fold, "dataset_manifest_sha256":
            payload.get("dataset_manifest_sha256"), "source_protocol": protocol}


# ------------------------------------------------------------------------ PCM
class PCM(nn.Module):
    """Experimental local prototype correlation branch (Eqs. 1-9).

    This cosine-everywhere module is retained only for the explicitly labelled
    ``matched``/``literal`` experiments.  The default ``historical`` path is the
    imported audited :class:`pmcr.reproduction.pcm.RealPCM`, not this class.  The
    nine dense QKV projections are single-head (H=1) and dense (d=C), as Eqs. 3-5
    write them; every similarity used here is a cosine.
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
    """Encoder + ALP classifier + optional PCM/CRR branches, driven by ``--arm``.

    ``pcm_loss='historical'`` (default) builds the imported audited ``RealPCM``
    with ``rms_cosine`` numerics, exactly as in the weight sweep.  ``'matched'``
    and ``'literal'`` build the local experimental :class:`PCM`; they are kept
    available but are explicitly not the historical objective.
    """

    def __init__(self, encoder, arm="full", channels=256, feature_size=(32, 32),
                 pcm_loss=DEFAULT_PCM, seed=1234):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        if pcm_loss not in PCM_MODES:
            raise ValueError(f"pcm_loss must be one of {PCM_MODES}, got {pcm_loss!r}")
        self.arm = arm
        self.channels = int(channels)
        self.pcm_loss = pcm_loss
        self.seed = seed
        self.encoder = encoder
        if pcm_loss == "historical":
            # Imported audited sweep path: nine dense QKV projections, rms_cosine
            # numerics, literal Eq. 9 residual, reference Sinkhorn defaults.
            self.pcm = RealPCM(channels=channels, prototypes=PROTOTYPES,
                               numerics="rms_cosine")
        else:
            self.pcm = PCM(channels, variant=pcm_loss)
        # Audited full CRR (5 slots per class and the original centroid recipe).
        self.crr = CRR(channels=channels, feature_size=feature_size, seed=seed,
                      max_shots=1)
        # Parameter-free adaptive local/global prototype classifier.
        self.classifier = AdaptiveLocalPrototypeModule()

    @property
    def pcm_numerics(self):
        """Numerics identifier for report metadata (``None`` for local experiments)."""
        return "rms_cosine" if self.pcm_loss == "historical" else None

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
        pcm_diagnostics = None
        if self.use_pcm and self.training:
            pcm_output = self.pcm(support, query, support_masks)
            if isinstance(pcm_output, dict):
                # Imported RealPCM (historical): {"loss_be", "diagnostics"}.
                loss_be = pcm_output["loss_be"]
                pcm_diagnostics = pcm_output["diagnostics"]
                diagnostics["pcm"] = [pcm_diagnostics]
            else:
                # Local experimental PCM: (loss, per-shot diagnostics).
                loss_be, per_shot = pcm_output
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
        if pcm_diagnostics is not None:
            output["pcm_diagnostics"] = pcm_diagnostics
        if centroids is not None:
            output["centroids"] = centroids
        return output


def _validate_encoder_state(state, expected, path):
    """Check the complete SSL encoder state before any tensor is copied."""
    expected = {f"encoder.{key}": value for key, value in expected.items()}
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        raise ValueError(
            f"SSL initializer {path} keys do not match the encoder; "
            f"missing={missing}, unexpected={unexpected}")
    checked = {}
    for key, reference in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"SSL initializer tensor is not a tensor: {key}")
        if value.shape != reference.shape:
            raise ValueError(
                f"SSL initializer shape mismatch for {key}: "
                f"{tuple(value.shape)} != {tuple(reference.shape)}")
        if value.dtype != reference.dtype:
            raise ValueError(
                f"SSL initializer dtype mismatch for {key}: "
                f"{value.dtype} != {reference.dtype}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"SSL initializer contains non-finite values: {key}")
        checked[key.split("encoder.", 1)[1]] = value
    return checked


def build_model(arm="full", ssl_init=None, weights=None, channels=256,
                device: str | torch.device = "cpu", encoder=None,
                pcm_loss=DEFAULT_PCM, seed=1234, ssl_context=None):
    """Build the model, optionally restoring the frozen SSL encoder checkpoint.

    Only the encoder is restored; the parameter-free ALP classifier and the
    PCM/CRR heads start fresh, which is the staged recipe used by the audited
    implementation.  The SSL artifact's ``model`` mapping contains encoder
    tensors only.  A requested initializer requires an explicit
    :class:`SSLContext` and is validated before any model is built or moved, so a
    mismatch cannot partially mutate a caller-supplied encoder.  A requested but
    missing initializer fails loudly instead of silently training from a random
    encoder; passing no initializer keeps the fresh-encoder test path.
    """
    raw_state = None
    ssl_path = None
    if ssl_init is None:
        if ssl_context is not None:
            raise ValueError("ssl_context was supplied without an SSL initializer")
        report = {"kind": "fresh-encoder", "ssl_init": None,
                  "ssl_init_sha256": None, "ssl_step": None,
                  "source_protocol": "fresh-encoder-no-ssl", "restored": 0}
    else:
        ssl_path = Path(ssl_init)
        if not ssl_path.is_file():
            raise FileNotFoundError(f"SSL initializer not found: {ssl_path}")
        payload = torch.load(ssl_path, map_location="cpu", weights_only=True)
        provenance = _validate_ssl_source(payload, ssl_context, ssl_path)
        raw_state = payload.get("model")
        if not isinstance(raw_state, dict):
            raise ValueError(f"SSL initializer {ssl_path} has no state mapping")
        report = {**provenance, "kind": "ssl-init", "ssl_init": str(ssl_path),
                  "ssl_init_sha256": provenance["sha256"],
                  "ssl_step": provenance["global_step"],
                  "restored": len(raw_state)}
    if encoder is None:
        encoder = COCOResNet101Encoder(weights_path=weights, channels=channels)
    model = SimplePMCR(encoder, arm=arm, channels=channels, pcm_loss=pcm_loss,
                       seed=seed)
    if raw_state is not None:
        # Validate the complete shared state before load_state_dict can copy any
        # tensor into a caller-supplied encoder and then fail.
        encoder_state = _validate_encoder_state(raw_state, model.encoder.state_dict(),
                                                ssl_path)
        model.encoder.load_state_dict(encoder_state)
        report["restored"] = len(encoder_state)
    return model.to(device), report


# ---------------------------------------------------------------------- losses
def global_soft_dice(logits, target):
    """Eq. 16 global soft multiclass Dice loss, in ``[0, 1]``."""
    probabilities = F.softmax(logits, dim=1)
    onehot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    return 1.0 - (2.0 * (probabilities * onehot).sum()
                  / (probabilities.sum() + onehot.sum()).clamp_min(EPS))


def supervised_loss(outputs, target, arm, lambda_be=DEFAULT_LAMBDA_BE,
                    ce_implementation=COMPOSITE_CE):
    """Eq. 17: ``CE/C + lambda_be * L_be + 1.0 * Dice`` with per-term values.

    This delegates to the audited :func:`pmcr.reproduction.losses.ablation_loss`
    so the canonical composite categorical CE is used by default (native CE is
    not supported by strict XPU execution).  ``CE`` is divided by the class count
    exactly once.  Dice is held on for every arm (the factorial's ``000``
    baseline is PCM/CRR off, Dice on); only the prototype term follows the arm.
    """
    if ce_implementation not in CE_IMPLEMENTATIONS:
        raise ValueError(f"ce_implementation must be one of {CE_IMPLEMENTATIONS}, "
                         f"got {ce_implementation!r}")
    terms = ablation_loss(outputs, target,
                          pcm_enabled=arm in ("pcm", "full"), dice_enabled=True,
                          pcm_weight=lambda_be, dice_weight=DICE_WEIGHT,
                          ce_implementation=ce_implementation)
    prototype = terms["pcm"]
    return {"total": terms["total"], "segmentation": terms["segmentation"],
            "prototype": prototype, "prototype_weighted":
            float(lambda_be) * prototype, "dice": terms["dice"]}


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


def _ground_truth_pools(volumes, split, train_classes, test_classes, setting,
                        pair_policy="strict"):
    """Positive pools; an explicitly requested single-source exception is narrow."""
    if pair_policy not in PAIR_POLICIES:
        raise ValueError(f"unknown training pair policy: {pair_policy}")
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
        single_source = len(patients) == 1 and len(entries) == 1
        if len(patients) < 2 and not (
                pair_policy == "single-source-views-v1" and single_source):
            raise ValueError(
                f"class {class_id} has positive ground-truth slices in only "
                f"{len(patients)} training patient(s); at least 2 are required "
                "unless the explicit single-source view convention applies")
        pools[int(class_id)] = entries
    return pools


def ground_truth_stream(volumes, split, train_classes, test_classes, setting, seed,
                        count=None, pair_policy="strict", augmenter=None):
    """Class-balanced one-shot episodes, with distinct training patients by default.

    Setting 2 excludes novel-containing slices in both roles. Only the explicit
    ``single-source-views-v1`` convention permits independently augmented views
    of one training image when that class has exactly one eligible image. This
    is a local completion convention, not recovered author behavior. It never
    admits held patients or relaxes image exclusion. ``count=None`` is infinite.
    """
    classes = tuple(int(class_id) for class_id in train_classes)
    if not classes:
        raise ValueError("train_classes must not be empty")
    draw = augment if augmenter is None else augmenter
    pools = _ground_truth_pools(volumes, split, classes, test_classes, setting, pair_policy)
    rng = np.random.default_rng(seed)

    def generate():
        order = []
        drawn = 0
        while count is None or drawn < int(count):
            drawn += 1
            # With a supplied augmenter the augmentation draws come from their own
            # stream, so the episode selection (patients, slices, classes) stays
            # fixed across augmentation variants.  The default path is unchanged.
            view_rng = rng if augmenter is None else np.random.default_rng((seed, drawn))
            if not order:
                order = [classes[int(index)]
                         for index in rng.permutation(len(classes))]
            class_id = int(order.pop())
            entries = pools[class_id]
            patients = sorted({patient for patient, _ in entries})
            if len(patients) == 1:
                support_patient = query_patient = patients[0]
            else:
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
            support_image, support_mask = draw(
                view_rng, support_image, support_label[support_index] == class_id)
            query_image, query_mask = draw(
                view_rng, query_image, query_label[query_index] == class_id)
            yield {"support_image": support_image, "support_mask": support_mask,
                   "query_image": query_image, "query_mask": query_mask,
                   "support_patient": str(support_patient),
                   "query_patient": str(query_patient),
                   "support_slice": int(support_index),
                   "query_slice": int(query_index), "class": class_id,
                   "pair_policy": pair_policy,
                   "pair_origin": ("independent-views-single-source" if len(patients) == 1
                                   else "distinct-training-patients")}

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
    """SHA-256 of the complete episode actually consumed by an optimizer step."""
    digest = hashlib.sha256()
    for key in ("support_patient", "query_patient", "support_slice", "query_slice",
                "class"):
        digest.update(f"{key}={episode.get(key)}|".encode())
    for key in ("support_image", "support_mask", "query_image", "query_mask"):
        array = np.ascontiguousarray(np.asarray(episode[key]))
        digest.update(f"{key}:{array.dtype}:{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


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


def prefetch(iterator, depth=2, stop_requested=None):
    """Yield the same items in the same order, drawing ahead in a worker thread.

    Episode preparation (volume slicing plus affine/elastic augmentation) is CPU
    work that the accelerator waits on: measured at ~186 ms of a ~930 ms step.
    A single producer keeps the generator single-threaded, so the seeded episode
    stream and its order are unchanged; only *when* each item is built changes.
    """
    import queue
    import threading

    if depth < 1:
        raise ValueError(f"prefetch depth must be at least 1, got {depth}")
    items: queue.Queue = queue.Queue(maxsize=int(depth))
    finished = object()
    error: list[BaseException] = []

    def produce():
        try:
            for item in iterator:
                items.put(item)
                if stop_requested is not None and stop_requested():
                    break
        except BaseException as exception:  # noqa: BLE001 - re-raised in the consumer
            error.append(exception)
        finally:
            items.put(finished)

    worker = threading.Thread(target=produce, name="episode-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            item = items.get()
            if item is finished:
                break
            yield item
    finally:
        items.put(finished) if not items.full() else None
        worker.join(timeout=1.0)
    if error:
        raise error[0]


def train_gt(model, volumes, split, train_classes, seed, steps, device,
             lambda_be=DEFAULT_LAMBDA_BE, lr=1e-3, log=print, setting=1,
             ce_implementation=COMPOSITE_CE, pair_policy="strict",
             stop_requested=None, optimizer_observer=None, augmenter=None,
             step_observer=None, prefetch_depth=0):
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
    episodes = ground_truth_stream(volumes, split, train_classes, held, setting, seed,
                                   pair_policy=pair_policy, augmenter=augmenter)
    if int(prefetch_depth) > 0:
        episodes = prefetch(episodes, depth=int(prefetch_depth),
                            stop_requested=stop_requested)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=lr, momentum=0.9, weight_decay=5e-4)
    if optimizer_observer is not None:
        optimizer_observer(optimizer)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
    model.train()
    history = []
    for step in range(int(steps)):
        if stop_requested is not None and stop_requested():
            break
        episode = next(episodes)
        images, masks, query, target = _episode_tensors(episode, device)
        target = target[None].long()
        class_id = int(episode["class"])
        bank = class_id - 1
        outputs = _logits_of(model, images, masks, query, bank)
        terms = supervised_loss(outputs, target, model.arm, lambda_be,
                                ce_implementation=ce_implementation)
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
                 "pair_policy": pair_policy, "pair_origin": episode["pair_origin"],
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
        if step_observer is not None:
            step_observer(step + 1, entry, model)
        if stop_requested is not None and stop_requested():
            break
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
    """Read the spec's SSL path; a helper only, never an implicit main() default."""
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
                        help="explicit frozen SSL encoder checkpoint; no implicit default")
    parser.add_argument("--ssl-step", type=int, default=None,
                        help="expected global_step inside --ssl-init (required with it)")
    parser.add_argument("--ssl-sha256", default=None,
                        help="expected SHA-256 of --ssl-init (required with it)")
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
    parser.add_argument("--pcm-loss", default=DEFAULT_PCM, choices=PCM_MODES,
                        help="historical = audited RealPCM rms_cosine sweep path; "
                             "matched/literal = local experimental PCM")
    parser.add_argument("--ce-implementation", default=COMPOSITE_CE,
                        choices=CE_IMPLEMENTATIONS)
    parser.add_argument("--lambda-be", type=float, default=DEFAULT_LAMBDA_BE)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--pair-policy", choices=PAIR_POLICIES, default="strict")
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


def _publish_checkpoint(payload, path):
    """Publish a model-only checkpoint atomically without replacing a file."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing checkpoint {path}")
    temp_path = None
    try:
        descriptor, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        temp_path = Path(temp_name)
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_path, path)
    except BaseException as error:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError as cleanup_error:
                error.add_note(f"checkpoint temporary-file cleanup failed: {cleanup_error}")
        raise
    else:
        assert temp_path is not None
        temp_path.unlink()
    return path


def main(argv=None):
    """Train, publish the checkpoint, then write one exclusive JSON report."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ssl_init is not None:
        if args.ssl_step is None:
            parser.error("--ssl-step is required with --ssl-init")
        if args.ssl_sha256 is None:
            parser.error("--ssl-sha256 is required with --ssl-init")
    if args.ssl_init is None and args.weights is None:
        parser.error("refusing to run from random encoder weights; supply "
                     "--ssl-init (with --ssl-step/--ssl-sha256) or --weights")
    output = Path(args.out)
    checkpoint = output.with_suffix(".pt")
    if os.path.abspath(output) == os.path.abspath(checkpoint):
        raise ValueError("--out and checkpoint path collide; choose a different report path")
    for path, label in ((output, "report"), (checkpoint, "checkpoint")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing {label} {path}")
    device = resolve_device(args.device)
    seed_all(args.seed)
    volumes = load_volumes(args.processed)
    split = patient_split(volumes.patient_ids, args.fold)
    train_classes, test_classes = leave_one_organ_classes(args.novel_class)
    if args.ssl_init is None:
        ssl_context = None
    else:
        ssl_context = SSLContext(
            fold=args.fold, setting=args.setting, novel_class=args.novel_class,
            split=split,
            dataset_manifest_sha256=_dataset_manifest_sha256(args.processed),
            step=args.ssl_step, sha256=args.ssl_sha256)
    model, ssl_report = build_model(args.arm, ssl_init=args.ssl_init,
                                    weights=args.weights, device=device,
                                    pcm_loss=args.pcm_loss, seed=args.seed,
                                    ssl_context=ssl_context)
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
                          setting=args.setting,
                          ce_implementation=args.ce_implementation,
                          pair_policy=args.pair_policy)
    _print_table(gt_history[:: max(args.log_every, 1)] or gt_history, "per-step losses")
    historical = args.pcm_loss == DEFAULT_PCM
    result = {"arm": args.arm, "seed": args.seed, "fold": args.fold,
              "novel_class": args.novel_class, "setting": args.setting,
              "device": str(device), "steps": args.steps,
              "pcm_loss": args.pcm_loss, "pcm_mode": args.pcm_loss,
              "pcm_implementation": ("pmcr.reproduction.pcm.RealPCM" if historical
                                     else "pmcr.simple_repro.PCM"),
              "pcm_numerics": "rms_cosine" if historical else None,
              "pcm_experimental": not historical,
              "ce_implementation": args.ce_implementation,
              "lambda_be": args.lambda_be, "pair_policy": args.pair_policy,
              "ssl": ssl_report,
              "objective": {"segmentation": "CE/2",
                            "prototype": "lambda_be * loss_be",
                            "dice": DICE_WEIGHT,
                            "pcm_default": DEFAULT_PCM},
              "train_classes": list(train_classes), "test_classes": list(test_classes),
              "ssl_history": ssl_history, "history": gt_history}
    if not args.no_eval:
        result["evaluation"] = evaluate(model, volumes, args.fold, args.novel_class, device)
        print(f"\nmean foreground Dice {result['evaluation']['mean_foreground_dice']:.6f}")
    features = gt_history[-1].get("pcm_mb_max") if gt_history else None
    if isinstance(features, list):
        features = features[-1] if features else None
    result["diagnostics"] = {"seed": args.seed, "final_mb_max": features,
                             "note": "feature/spatial variance is reported per step"}
    _publish_checkpoint({"model": model.state_dict(), "arm": args.arm,
                         "seed": args.seed, "pcm_loss": args.pcm_loss,
                         "pcm_numerics": result["pcm_numerics"],
                         "ssl": ssl_report, "artifact": "model-only-no-resume",
                         "resume_supported": False,
                         "resume_note": "model-only artifact; no optimizer, scheduler "
                                        "or RNG state is stored, so resume is not supported"},
                        checkpoint)
    try:
        with open(output, "x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
    except OSError as error:
        raise OSError(f"could not write the report {output}: {error}") from error
    return result


if __name__ == "__main__":  # pragma: no cover
    sys.exit(0 if main() is not None else 1)
