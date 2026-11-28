"""Minimal stage-2 PMCR reconstruction on CHAOS T2SPIR from a validated SSL teacher.

This is a paper-constrained reconstruction, not an established faithful
implementation.  RealCRR and ALP remain audited independent reconstructions, and
the Eq. 7 normalizer and Eq. 6 convention are unresolved local choices.

Scope is deliberately narrow.  This is the supervised (ground-truth) stage only:
the existing ALP self-supervised checkpoint is reused read-only as the encoder
initializer.  There is no new SSL loop, no ablation menu, no parameter search and
no claim of a complete two-stage reproduction.

The model is the production :class:`PMCRALPNet` (COCO ResNet101, output stride 8,
256 channels, the audited ALP classifier and :class:`RealCRR`) with its historical
``RealPCM`` replaced by :class:`PaperPCM` after construction.  The PCM settings
are the paper-stated ``S=16``, ``H=1``, ``d=256``, ``mu=0.1``, raw
``dot_similarity``, ``identity_features``, unit marginals, a squared Frobenius
sum and no operand normalization by default.  ``--normalize-operands`` is an
explicit experimental Eq. 9 departure, ``--head-init`` selects the untouched
torch default or a metric-preserving local completion, and both default to the
previous behavior.  ``--marginal energy_n`` adds the raw-dot energy/log-energy
row-norm N used by the local 20-step experiment.  The Eq. 7 normalizer ``N`` and
the Eq. 6 entropy/cost convention are underdetermined; both must be selected
explicitly on the command line.  Neither selection is author-identical and
neither is a literal optimizer of the printed concave Eq. 6 objective.

Default invocation is plan-only: it prints the full recipe/reference/omission
record and performs no hardware query, tensor/checkpoint load or volume read.
``--execute`` is required to launch anything.  Execution requires a fresh
``--out`` directory, writes ``recipe.json`` and one JSON object per attempted
optimizer step to ``steps.jsonl``, and publishes a model-only checkpoint and a
summary without replacing existing artifacts.  There is no retry, resume or
queue.  Evaluation is opt-in (``--evaluate``) at the fixed endpoint only and uses
the audited production P=3 evaluator with a frozen bank and no test-time
adaptation.

References: DOI 10.1109/TMI.2024.3412420 (2024), arXiv:2406.05054; ALP
reference commit ``a3029d82768678982a57b3b09158f3ce3ded6b51``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from pmcr import simple_repro as simple
from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.episodes import SupervisedEpisodes
from pmcr.reproduction.evaluation import evaluate_fold
from pmcr.reproduction.execution import COMPOSITE_CE
from pmcr.reproduction.losses import full_pmcr_loss
from pmcr.reproduction.model import COCOResNet101Encoder
from pmcr.reproduction.paper_pcm import (
    PaperPCM,
    PaperPCMConfig,
    cpu64_svd,
    dot_similarity,
    fixed_transport_plan,
    gpu_svd,
    identity_features,
    identity_transport,
    l1_cosine_mean,
    l1_dot_mean,
    log_softmax_cosine_mean,
    log_softmax_dot_mean,
    noop_head_initializer,
    softmax_cosine_mean,
    softmax_dot_mean,
    squared_frobenius_sum,
)
from pmcr.reproduction.protocol import leave_one_organ_classes, patient_split
from pmcr.weight_sweep import TrainOnlyVolumes, require_finite_training_state

__all__ = [
    "HEAD_INITIALIZERS",
    "LOG_MARGINALS",
    "MARGINALS",
    "PAPER_CONSTANTS",
    "SVD_BACKENDS",
    "TRANSPORT_GRADIENTS",
    "build_parser",
    "build_recipe",
    "energy_n",
    "log_energy_n",
    "main",
    "metric_init",
    "train_steps",
]

# ------------------------------------------------------- unspecified N and heads
def log_energy_n(prototypes, pixels):
    """Stable exact log row-norm marginal: log||P_i|| - log(sum_j ||P_j||)."""
    p = prototypes @ pixels
    if not bool(torch.isfinite(p).all()):
        raise ValueError("Eq. 7 P must be finite")
    m = p.abs().amax(dim=1, keepdim=True).detach()
    if not bool((m > 0).all()):
        raise ValueError("Eq. 7 needs every P row to have nonzero mass")
    ell = torch.log(m.squeeze(1)) + 0.5 * torch.log((p / m).square().sum(dim=1))
    return ell - torch.logsumexp(ell, dim=0)


def energy_n(prototypes, pixels):
    """Probability unit-mass N, exponentiated from the same log normalizer."""
    return log_energy_n(prototypes, pixels).exp()


_METRIC_QK = ("w_s_q", "w_s_k", "w_q_q", "w_q_k")


def metric_init(layer, role):
    """Pixel-QK maps get I; the other five bias-free square maps get I/sqrt(C)."""
    if (not isinstance(layer, nn.Linear) or layer.bias is not None
            or layer.in_features != layer.out_features):
        raise ValueError("metric_init needs a square bias-free Linear")
    with torch.no_grad():
        nn.init.eye_(layer.weight)
        if role not in _METRIC_QK:
            layer.weight.div_(math.sqrt(layer.in_features))


#: Explicit Eq. 7 completions; energy_n is local, not an author-specified formula.
MARGINALS = {
    "l1_dot_mean": l1_dot_mean,
    "softmax_dot_mean": softmax_dot_mean,
    "l1_cosine_mean": l1_cosine_mean,
    "softmax_cosine_mean": softmax_cosine_mean,
    "energy_n": energy_n,
}
#: Log-form N choices use the matching logarithmic callable in the minimal driver.
LOG_MARGINALS = {
    "softmax_dot_mean": log_softmax_dot_mean,
    "softmax_cosine_mean": log_softmax_cosine_mean,
    "energy_n": log_energy_n,
}
TRANSPORT_CONVENTIONS = ("legacy_positive_cost", "standard_convex")
#: Eq. 8 gradient policy: the default unrolls solved T; fixed-plan detaches it.
TRANSPORT_GRADIENTS = {
    "unrolled": identity_transport,
    "fixed-plan": fixed_transport_plan,
}
#: Paper-silent head initialization.  The default is a no-op on torch's values.
HEAD_INITIALIZERS = {
    "torch-default": noop_head_initializer,
    "metric-preserving": metric_init,
}
#: Numerical SVD execution only; both retain the same leading S vectors.
SVD_BACKENDS = {"native": gpu_svd, "cpu64": cpu64_svd}

#: Values the paper states on p. 9 and Eq. 6.  Not tunable here.
PAPER_CONSTANTS = {
    "channels": 256,
    "prototypes": 16,
    "heads": 1,
    "head_dim": 256,
    "mu": 0.1,
    "lambda_be": 0.5,
    "dice_weight": 1.0,
    "marginal_mass": 1.0,
}
LR = 1e-3
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
STEP_SIZE = 1000
GAMMA = 0.95
#: Existing PaperPCM exp() underflow guard.  A run where it activates is rejected.
LOG_FLOOR = -80.0


# --------------------------------------------------------------------------- plan
def _pcm_config(args) -> PaperPCMConfig:
    """Construct paper-constrained PCM; log N uses its exact log form directly."""
    log_marginal = LOG_MARGINALS.get(args.marginal)
    transport_gradient = getattr(args, "transport_gradient", "unrolled")
    head_init = getattr(args, "head_init", "torch-default")
    normalize_operands = bool(getattr(args, "normalize_operands", False))
    return PaperPCMConfig(
        channels=PAPER_CONSTANTS["channels"],
        prototypes=PAPER_CONSTANTS["prototypes"],
        heads=PAPER_CONSTANTS["heads"],
        mu=PAPER_CONSTANTS["mu"],
        marginal=MARGINALS[args.marginal],
        log_marginal=log_marginal,
        reduction=squared_frobenius_sum,
        svd=SVD_BACKENDS[getattr(args, "svd_backend", "native")],
        similarity=dot_similarity,
        features=identity_features,
        iterations=args.sinkhorn_iterations,
        tolerance=args.sinkhorn_tolerance,
        log_floor=None if log_marginal is not None else LOG_FLOOR,
        marginal_mass=PAPER_CONSTANTS["marginal_mass"],
        normalize_operands=normalize_operands,
        transport_convention=args.transport_convention,
        kernel_shift="row",
        transport_for_loss=TRANSPORT_GRADIENTS[transport_gradient],
        head_initializer=HEAD_INITIALIZERS[head_init],
        transport_backend=getattr(args, "transport_backend", "native"),
        adaptive_sinkhorn=getattr(args, "adaptive_sinkhorn", False),
        sinkhorn_check_interval=getattr(args, "sinkhorn_check_interval", 25),
        epsilon_scaling=getattr(args, "epsilon_scaling", False),
        column_preconditioner=getattr(args, "column_preconditioner", False),
        column_policy=getattr(args, "column_policy", "single-column-once"),
    )


def build_recipe(args) -> dict:
    """Static recipe/reference/omission record; performs no I/O or hardware query."""
    config = _pcm_config(args)
    log_marginal = LOG_MARGINALS.get(args.marginal)
    log_mode = log_marginal is not None
    transport_gradient = getattr(args, "transport_gradient", "unrolled")
    head_init = getattr(args, "head_init", "torch-default")
    head_nondefault = config.head_initializer is not noop_head_initializer
    normalize_operands = bool(config.normalize_operands)
    energy_mode = args.marginal == "energy_n"
    raw_operand = energy_mode or "_dot_" in args.marginal
    method_variant = (
        "scale-invariant-improvement" if normalize_operands
        else "raw-paper-constrained"
    )
    log_arithmetic = (
        "explicit log N = log||P_i|| - logsumexp_j(log||P_j||) on the raw "
        "pre-transport dot-product P; one detached row max-abs gauge for stability, "
        "no epsilon, clamp, rank truncation or norm-feature operator; probability "
        "N = exp(log N)"
        if energy_mode else
        "softmax N is synthesized directly as log_softmax of the same unscaled mean "
        "scores and fed to Sinkhorn without exp/log roundtrip; raw unclipped "
        "log-space arithmetic, no epsilon; N and mu unchanged"
        if log_mode else
        "probability N with the existing optional -80 kernel guard"
    )
    lbe = (
        "sum_ij ((Mb*T)_ij / absL1(Mb*T) - Wr_ij / absL1(Wr))^2; Eq. 9 operand "
        "normalization is applied after transport, to the loss operands only"
        if normalize_operands else
        "sum_ij ((Mb*T)_ij - Wr_ij)^2 (raw Eq. 9 Frobenius sum, no operand "
        "normalization)"
    )
    lbe_stage = (
        "after transport: T is solved from the raw Eq. 7 P, then Mb*T and Wr are "
        "each divided by their live absolute L1 sums; a zero operand raises; no "
        "epsilon"
        if normalize_operands else
        "none: raw Mb*T and Wr are compared directly"
    )
    return {
        "schema": "pmcr-minimal-stage2-reconstruction-v1",
        "mode": "execute" if args.execute else "plan-only",
        "scope": {
            "stage": "stage2-supervised-ground-truth-only",
            "stage_numbering": "local reconstruction, not a paper-defined two-stage protocol",
            "design_goal": "paper-constrained reconstruction; fidelity not established",
            "method_variant": method_variant,
            "eq9_operand_normalization": normalize_operands,
            "eq9_operand_normalization_default": False,
            "initializer": "reused validated existing ALP SSL teacher (read-only)",
            "not_claimed": [
                "complete two-stage PMCR reproduction",
                "new or reproduced SSL training",
                "author-identical implementation",
                "paper score parity",
                "gradient-based test-time fine-tuning",
            ],
        },
        "data": {
            "processed": str(args.processed),
            "fold": int(args.fold),
            "novel_class": int(args.novel_class),
            "setting": int(args.setting),
            "seed": int(args.seed),
            "sampler": "pmcr.reproduction.episodes.SupervisedEpisodes",
            "pairing": "one-shot support/query from distinct training patients",
            "setting2": "novel-organ slices excluded from training candidates only",
            "foreground_raster_convention": (
                "PaperPCM adaptive_avg_pool2d(mask) > 0 at feature resolution; "
                "a local unspecified raster convention, not a paper mandate"
            ),
            "augmentation_provenance": (
                "SABS/independent views inherited from the SSL-reference recipe; "
                "not stated by the PMCR paper"
            ),
            "inherited_provenance": (
                "CHAOS preprocessing and SSL teacher provenance inherited from the "
                "validated manifest/context, not re-derived here"
            ),
            "split_validation": "patient_split on ChaosVolumes at execute; train reads guarded",
        },
        "model": {
            "encoder": "COCOResNet101Encoder, output stride 8, channels 256",
            "network": "PMCRALPNet with audited classifier and RealCRR",
            "reconstruction_status": (
                "RealCRR/ALP are audited independent reconstructions, not author code; "
                "structural local choices remain inherited"
            ),
            "pcm_integration": "PaperPCM replaces PMCRALPNet.pcm after construction",
        },
        "pcm": {
            **PAPER_CONSTANTS,
            "marginal": args.marginal,
            "marginal_operand": (
                "raw dot-product P before transport; not cosine-normalized and not "
                "a softmax"
                if energy_mode else
                "raw dot products retained" if raw_operand else
                "cosine-normalized rows; a printed Eq.7 operand departure"
            ),
            "marginal_rule": (
                "log||P_i|| - log(sum_j ||P_j||) with a detached row max-abs gauge; "
                "no epsilon, rank truncation or norm-feature operator; a zero row "
                "raises"
                if energy_mode else
                "selected local N completion; see log_marginal"
            ),
            "marginal_representation": "log" if log_mode else "probability",
            "log_marginal": None if log_marginal is None else log_marginal.__name__,
            "method_variant": method_variant,
            "transport_convention": args.transport_convention,
            "transport_gradient": transport_gradient,
            "transport_for_loss": config.transport_for_loss.__name__,
            "transport_backend": config.transport_backend,
            "transport_arithmetic": (
                "explicit CPU float64 Sinkhorn with live device/dtype copies; "
                "coupling returned to the original device/dtype and checked against "
                "the original marginals; no detached plan or accelerator fallback"
                if config.transport_backend == "cpu64" else
                "native input device/dtype; no explicit transport offload"
            ),
            "adaptive_sinkhorn": config.adaptive_sinkhorn,
            "sinkhorn_check_interval": config.sinkhorn_check_interval,
            "epsilon_scaling": config.epsilon_scaling,
            "column_preconditioner": config.column_preconditioner,
            "column_policy": config.column_policy,
            "transport_execution_variant": (
                "residual-block-preconditioned-numerical-homotopy"
                if config.column_policy == "residual-block-per-check" else
                "column-preconditioned-numerical-homotopy" if config.column_preconditioner else
                "numerical_homotopy" if config.epsilon_scaling else "single_target_kernel"
            ),
            "column_preconditioner_policy": (
                "a live residual-sign block correction after every failed 25-round check; "
                "full original plan, cost and marginals retained; group log-sums only "
                "evaluate the scalar dual line search, not model dimension reduction; "
                "52 bisections, one Newton and one row check count toward the same cap; "
                "initial valid bracket and unchanged full-coordinate residual budget; "
                "no clipping or detached duals; not strict finite-plan/gradient replay"
                if config.column_policy == "residual-block-per-check" else
                "fixed 25-round checks; one live semi-dual column correction per stage "
                "after its first failed check; one row re-elimination plus 52 bisections and "
                "one Newton update count toward the same global cap; initial valid "
                "bracket plus unchanged coordinate residual guard, no clipping; "
                "relative column duals only, never a physical cost-column shift; "
                "unreported numerical completion, not strict plan/gradient replay"
                if config.column_preconditioner else None
            ),
            "homotopy_policy": (
                "intermediate temperatures carry live warmed log duals only; "
                "halve kernel scale to exactly 1 and return only at the original "
                "target mu with unchanged mass/log gates; input marginals never "
                "rescaled; unrolled through all stages, not a fixed-trajectory replay"
                if config.epsilon_scaling else None
            ),
            "head_init_cli": head_init,
            "head_initializer": config.head_initializer.__name__,
            "head_initializer_nondefault": head_nondefault,
            "kernel_shift": "row",
            "kernel_shift_arithmetic": (
                "detached cost minimum subtracted per row only; the per-row "
                "log-kernel constant is absorbed by the first Sinkhorn row "
                "scaling for any finite iteration, leaving transport, Mb, W*, "
                "Eq. 9 and gradients mathematically unchanged; Mb/reference/loss "
                "are never shifted; no column shift, epsilon or extra normalization"
            ),
            "similarity": "dot_similarity",
            "features": "identity_features",
            "reduction": "squared_frobenius_sum",
            "normalize_operands": normalize_operands,
            "operand_normalization": lbe_stage,
            "svd_backend": getattr(args, "svd_backend", "native"),
            "svd": (
                "torch.linalg.svd via cpu64_svd (live CPU64 leading-S bases, returned to original device/dtype)"
                if config.svd is cpu64_svd else
                "torch.linalg.svd via gpu_svd (differentiable bases)"
            ),
            "svd_fallback": (
                "explicit CPU float64 SVD; no detached bases, epsilon, rank filter, "
                "sigma rescaling or sign canonicalization; CPU64 native paired "
                "signs may differ from float32; not strict replay or author-verified"
                if config.svd is cpu64_svd else
                "implicit PyTorch CPU fallback may occur for unsupported XPU SVD; "
                "SVD bases remain differentiable; explicit detached CPU SVD is not used"
            ),
            "sinkhorn_iterations": args.sinkhorn_iterations,
            "sinkhorn_iterations_kind": (
                "global maximum of ordinary rounds, row checks and scalar-root updates"
                if config.column_preconditioner else
                "global maximum across all homotopy stages" if config.epsilon_scaling else
                "maximum" if config.adaptive_sinkhorn else "fixed"
            ),
            "sinkhorn_tolerance": float(args.sinkhorn_tolerance),
            "convergence_metric": (
                "absolute marginal-mass L1 plus the same L1 recomputed stably "
                "in log space; unweighted sum of log-marginal errors is a "
                "diagnostic only, not a convergence gate"
            ),
            "log_floor": None if log_mode else LOG_FLOOR,
            "log_floor_rule": (
                "no kernel clamp in log mode; reject before optimizer step if "
                "diagnostics report the guard active"
            ),
            "log_arithmetic": log_arithmetic,
        },
        "underdetermined_choices": {
            "training_lifecycle": {
                "value": "validated ALP SSL encoder followed by GT episodes with fresh PCM/CRR",
                "paper_status": (
                    "PMCR states GT episodic training and Eq.17, and combining SSL [18]; "
                    "no integration schedule or head-transfer policy is given"
                ),
                "reference_ssl": (
                    "[18] trains ALPNet with superpixel SSL only and explicitly requires "
                    "no subsequent or test-time fine-tuning"
                ),
                "status": "inferred integration schedule, not a recovered author protocol",
            },
            "test_time_parameter_updates": {
                "value": "support-conditioned ALP/CRR forward; no optimizer or bank updates",
                "paper_status": (
                    "PMCR p.7 says finetune once but specifies no testing optimizer, "
                    "loss, steps or updated parameter set"
                ),
                "interpretation": (
                    "the phrase may refer to Eq.14 support-conditioned kernel refinement; "
                    "gradient fine-tuning is neither implemented nor established as required"
                ),
                "status": "testing update policy unresolved, not author-verified",
            },
            "marginal_normalizer_N": {
                "value": args.marginal,
                "representation": "log" if log_mode else "probability",
                "paper_status": "Eq. 7 prints raw dot products; unit-mass N is unspecified",
                "printed_operand": (
                    "raw dot products retained" if raw_operand else
                    "cosine vector normalization changes the printed Eq.7 operand"
                ),
                "rule": (
                    "log||P_i|| - logsumexp_j(log||P_j||) on raw P; detached row "
                    "max-abs gauge; no epsilon; a zero row raises"
                    if energy_mode else "see marginal_rule"
                ),
                "status": (
                    "explicit local N completion, not author-identical"
                    if raw_operand else
                    "explicit Eq.7 operand departure, not a literal N-only completion"
                ),
            },
            "transport_convention": {
                "value": args.transport_convention,
                "paper_status": "Eq. 6 prints concave positive entropy; Sinkhorn is prescribed",
                "status": "neither convention is a literal Eq. 6 optimizer",
            },
            "transport_gradient": {
                "value": transport_gradient,
                "function": config.transport_for_loss.__name__,
                "paper_status": (
                    "Eq. 8 does not state whether the solved T is differentiated"
                ),
                "status": (
                    "default unrolled keeps the solved-T gradient; fixed-plan "
                    "detaches only the Eq. 8 loss junction"
                ),
            },
            "cost_shift_gauge": {
                "value": "row",
                "paper_status": "Eq. 6 specifies no numerical kernel gauge",
                "status": (
                    "exact invariance: detached per-row cost offset is absorbed "
                    "by the first Sinkhorn row scaling; not a changed method"
                ),
            },
            "svd_orientation": {
                "value": (
                    "native CPU64 PyTorch paired signs/basis; may differ from float32; no canonicalization"
                    if config.svd is cpu64_svd else
                    "native PyTorch paired signs/basis; no canonicalization"
                ),
                "paper_status": "Eq.1 gives no paired-sign or repeated-spectrum basis convention",
                "downstream": "sigmoid attention can depend on the chosen prototype signs",
                "status": "local numerical convention, not author-verified",
            },
            "sinkhorn_budget": {
                "iterations": int(args.sinkhorn_iterations),
                "tolerance": float(args.sinkhorn_tolerance),
                "backend": config.transport_backend,
                "adaptive": config.adaptive_sinkhorn,
                "check_interval": config.sinkhorn_check_interval,
                "epsilon_scaling": config.epsilon_scaling,
                "column_preconditioner": config.column_preconditioner,
                "column_policy": config.column_policy,
                "group_root_coordinate_rule": (
                    "private tolerance=global_tolerance*2/original_columns; "
                    "internal two-group root divides by 4, retaining "
                    "global_tolerance/(2*original_columns)"
                    if config.column_policy == "residual-block-per-check" else None
                ),
                "column_root_updates": 53 if config.column_preconditioner else 0,
                "row_check_updates": 1 if config.column_preconditioner else 0,
                "unit_semantics": (
                    "conservative heterogeneous budget, not identical work per unit: "
                    "ordinary row/column round=1, row-only check=1, scalar bisection=1, Newton=1"
                    if config.column_preconditioner else "ordinary row/column round"
                ),
                "target_mu": config.mu,
                "exhaustion": "raise; never use an unconverged coupling",
                "status": (
                    "training-only convergence/precision controls; not held-out "
                    "tuned or author-verified"
                    if config.adaptive_sinkhorn or config.transport_backend != "native"
                    else "local numerical settings, not tuned"
                ),
            },
            "attention_projection_initialization": {
                "value": (
                    "nine fresh independent nn.Linear(256, 256, bias=False) in "
                    "PaperPCM.__init__ in construction order w_s_q, w_s_k, w_s_v, "
                    "w_q_q, w_q_k, w_q_v, w_b_q, w_b_k, w_b_v; torch "
                    "reset_parameters runs at construction, then "
                    f"head_initializer={config.head_initializer.__name__} is "
                    "invoked once per map under no_grad"
                ),
                "head_initializer": config.head_initializer.__name__,
                "head_initializer_nondefault": head_nondefault,
                "provenance": (
                    "paper is silent; not loaded from the SSL head and not tuned; "
                    + ("the default no-op leaves reset_parameters "
                       "(weight kaiming_uniform_ with a=sqrt(5); no bias) untouched"
                       if not head_nondefault else
                       "the metric-preserving selection writes the four pixel-QK "
                       "maps to I and the other five to I/sqrt(C)=I/16 with no RNG "
                       "draw; this is an unreported local completion, not a "
                       "held-out or selected result")
                ),
                "status": "local, not author-verified",
            },
            "inherited_crr_conventions": {
                "scope": "RealCRR remains the audited reconstruction, unchanged here",
                "centroids": (
                    "Ns=min(10,max(1,area//80),latent_fg) from input mask area before latent resizing; "
                    "farthest-point seeds starting closest to mask mean"
                ),
                "query_nodes": "16 fixed spatial linear, not the paper PCM S=16",
                "graph_kernel": "graph channels 256, kernel_size 3",
                "softmax_axes": "Eq.13 over node axis 0; Eq.14 over the k*k spatial axis",
                "initialization": "Dirac Q_base, identity Wc, std 1e-3 Wc1/Wc2",
                "capacity": (
                    "fixed capacity zero padding with valid masks; every valid "
                    "other-class bank slot is read"
                ),
                "memory_update": (
                    "explicit private-generator replacement of 5 slots after SGD, "
                    "with replacement if fewer than 5"
                ),
                "paper_defined": "nu=5 (p.6); G=80, Nsmax=10 and 5 iterations (p.9)",
                "provenance": "the remaining listed choices are local/ambiguous",
                "status": "local completion, not author-verified",
            },
            "fold_construction": {
                "value": (
                    "deterministic 5 folds on the 20 CHAOS patients: 4 consecutive "
                    "query patients, cyclic next patient support, remaining 15 train"
                ),
                "paper_status": (
                    "paper states 5-fold CV and patient separation, not exact ids"
                ),
                "evaluation": "unchanged canonical novel_class partition_support P=3",
                "status": "local, not author-verified",
            },
        },
        "objective": {
            "formula": "CE/2 + lambda_be * L_be + dice_weight * global_soft_dice",
            "lbe": lbe,
            "lbe_normalization": (
                "abs_l1_operands_after_transport" if normalize_operands else "raw"
            ),
            "lbe_stage": lbe_stage,
            "lambda_be": PAPER_CONSTANTS["lambda_be"],
            "lambda_be_source": "paper value, fixed; no calibration",
            "lambda_be_applies_to": (
                "modified scale-invariant L_be; paper coefficient 0.5 retained "
                "(experimental Eq. 9 departure)"
                if normalize_operands else "raw printed L_be"
            ),
            "dice_weight": PAPER_CONSTANTS["dice_weight"],
            "ce": "unweighted categorical CE, divided by C=2",
            "ce_implementation": COMPOSITE_CE,
            "implementation": "pmcr.reproduction.losses.full_pmcr_loss",
        },
        "optimizer": {
            "name": "SGD",
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "StepLR",
            "step_size": STEP_SIZE,
            "gamma": GAMMA,
            "provenance": (
                "SGD, lr and the StepLR recipe are paper-stated; momentum 0.9 and "
                "weight_decay 0.0005 are inherited reference settings, not both stated"
            ),
        },
        "ssl_teacher": {
            "path": str(args.ssl_init),
            "step": int(args.ssl_step),
            "sha256": str(args.ssl_sha256),
            "validation": "simple_repro.SSLContext before model construction",
            "weights_only": True,
        },
        "execution": {
            "execute_required": True,
            "device": str(args.device),
            "cpu_fallback": (
                "none for encoder/attention/CRR/loss; selected CPU64 SVD and/or transport offload is explicit"
                if config.svd is cpu64_svd else
                "none for encoder/attention/CRR/loss; CPU64 transport offload is explicit"
                if config.transport_backend == "cpu64" else
                "none for the requested accelerator"
            ),
            "out": None if not args.out else str(args.out),
            "steps": None if args.steps is None else int(args.steps),
            "fresh_out_required": True,
            "artifacts": ["recipe.json", "steps.jsonl", "final-model.pt", "summary.json",
                          "evaluation/ (only with --evaluate)"],
            "resume": "unsupported; no automatic retry or queue",
            "prefetch": int(args.prefetch),
        },
        "evaluation": {
            "enabled": bool(args.evaluate),
            "flag": "--evaluate",
            "endpoint": "fixed final step only; no intermediate selection",
            "protocol": "audited production evaluate_fold, P=3 partition-matched one-shot",
            "inference": (
                "frozen semantic bank and parameters; support-conditioned forward refinement; "
                "gradient-based testing updates are unspecified and not implemented"
            ),
        },
        "references": {
            "doi": "10.1109/TMI.2024.3412420",
            "arxiv": "2406.05054",
            "year": 2024,
            "alp_commit": "a3029d82768678982a57b3b09158f3ce3ded6b51",
            "ssl_arxiv": "2007.09886v2",
            "paper_version": "arXiv:2406.05054v1; final journal text not verified",
        },
        "omissions": [
            "stage-1 SSL training, scheduler, optimizer and RNG replay",
            "author Sinkhorn backend, Eq. 7 normalizer and Eq. 6 convention",
            "gradient-based support fine-tuning (whether required is unspecified)",
            "ablation arms, coefficient search and checkpoint selection",
        ],
    }


# ------------------------------------------------------------------------ execute
def _prepare_out(args) -> Path:
    if not args.out:
        raise ValueError("--out is required with --execute")
    out = Path(args.out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing --out path (even empty): {out}")
    return out


def _ssl_context(args, split) -> simple.SSLContext:
    return simple.SSLContext(
        fold=args.fold,
        setting=args.setting,
        novel_class=args.novel_class,
        split=split,
        dataset_manifest_sha256=simple._dataset_manifest_sha256(args.processed),
        step=args.ssl_step,
        sha256=args.ssl_sha256,
    )


def _load_teacher_payload(path: Path, context) -> tuple[dict, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"SSL teacher checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    provenance = simple._validate_ssl_source(payload, context, path)
    if not isinstance(payload.get("model"), dict):
        raise ValueError(f"SSL teacher {path} has no model state mapping")
    return payload, provenance


def _build_pmcr_model(args, payload, ssl_path: Path, device) -> PMCRALPNet:
    encoder = COCOResNet101Encoder(weights_path=None, channels=PAPER_CONSTANTS["channels"])
    model = PMCRALPNet(encoder, arm="both", channels=PAPER_CONSTANTS["channels"],
                       seed=args.seed, shots=1)
    checked = simple._validate_encoder_state(payload["model"], model.encoder.state_dict(),
                                             ssl_path)
    model.encoder.load_state_dict(checked)
    model.pcm = PaperPCM(_pcm_config(args))  # type: ignore[assignment]
    model.pcm.requires_grad_(True)
    return model.to(device)


def _pcm_diagnostics(outputs) -> dict:
    diagnostics = outputs.get("pcm_diagnostics")
    return dict(diagnostics) if isinstance(diagnostics, Mapping) else {}


def _require_safe_pcm(diagnostics, step: int) -> None:
    shots = diagnostics.get("shots", ()) if isinstance(diagnostics, Mapping) else ()
    for shot in shots:
        if isinstance(shot, Mapping) and bool(shot.get("log_floor_active")):
            raise RuntimeError(
                f"step {step}: PCM log_floor={LOG_FLOOR:g} is active; the selected "
                "transport convention is no longer exact, so no optimizer update is taken"
            )


def _check_finite_gradients(model, step: int) -> None:
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        gradient = parameter.grad
        if gradient is None:
            if name.startswith("pcm."):
                raise RuntimeError(f"step {step}: PCM parameter {name} has no gradient")
            continue
        if not bool(torch.isfinite(gradient).all()):
            raise RuntimeError(f"step {step}: non-finite gradient for {name}")


_PROVENANCE_FIELDS = (
    "class_id", "support_patient_id", "support_slice", "query_patient_id",
    "query_slice", "support_area", "query_area", "support_patient_ids",
    "support_slices", "support_areas",
)


def _episode_record(episode) -> dict:
    provenance = episode.provenance
    if isinstance(provenance, Mapping):
        record = dict(provenance)
    else:
        record = {name: getattr(provenance, name) for name in _PROVENANCE_FIELDS
                  if hasattr(provenance, name)}
    return {
        "class_id": int(episode.class_id),
        "bank_class_id": int(episode.bank_class_id),
        "provenance": record,
    }


def _append_jsonl(stream, value: dict) -> None:
    stream.write(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def train_steps(model, episodes, steps: int, device, stream, *, log_every=10,
                print_fn=print) -> list[dict]:
    """Plain SGD schedule with finite guards; the bank updates only after a step."""
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE,
                                                gamma=GAMMA)
    model.train()
    records: list[dict] = []
    for index in range(int(steps)):
        step = index + 1
        diagnostics = {}
        try:
            episode = next(episodes)
            support_images = episode.support_images.to(device)
            support_masks = episode.support_masks.to(device)
            query_image = episode.query_image.to(device)
            query_mask = episode.query_mask.to(device)
            bank = int(episode.bank_class_id)
            outputs = model(support_images, support_masks, query_image,
                            bank_class_id=bank)
            diagnostics = _pcm_diagnostics(outputs)
            terms = full_pmcr_loss(outputs, query_mask,
                                   ce_implementation=COMPOSITE_CE)
            loss_be = outputs.get("loss_be")
            if not isinstance(loss_be, torch.Tensor) or not bool(torch.isfinite(loss_be)):
                raise RuntimeError(f"step {step}: non-finite PCM loss")
            _require_safe_pcm(diagnostics, step)
            if not bool(torch.isfinite(terms["total"])):
                raise RuntimeError(f"step {step}: non-finite total loss")
            optimizer.zero_grad(set_to_none=True)
            terms["total"].backward()
            _check_finite_gradients(model, step)
            optimizer.step()
            scheduler.step()
            model.update_memory(bank, outputs)
            require_finite_training_state(model, optimizer)
            entry = {
                "step": step,
                "status": "ok",
                "optimizer_steps_completed": step,
                "bank_updated": True,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "lambda_be": PAPER_CONSTANTS["lambda_be"],
                "loss": {name: float(value.detach()) for name, value in terms.items()},
                "loss_be": float(loss_be.detach()),
                "pcm_diagnostics": diagnostics,
                **_episode_record(episode),
            }
            _append_jsonl(stream, entry)
            records.append(entry)
            if step % max(int(log_every), 1) == 0 or step == int(steps):
                print_fn(f"step {step:5d} total={entry['loss']['total']:.6f} "
                         f"ce={entry['loss']['segmentation']:.6f} "
                         f"pcm={entry['loss']['pcm']:.6f} "
                         f"dice={entry['loss']['dice']:.6f} bank={bank}", flush=True)
        except BaseException as error:
            try:
                _append_jsonl(stream, {
                    "step": step,
                    "status": "error",
                    "error": str(error),
                    "diagnostics_repr": repr(diagnostics),
                })
            except BaseException as journal_error:
                error.add_note(f"error evidence write failed: {journal_error}")
            raise
    return records


def _publish_json(path: Path, payload: dict) -> Path:
    """Atomic no-replace JSON publication (same-directory temp + hard link)."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing JSON {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
        suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def _run_execute(args):
    out = _prepare_out(args)
    if args.steps is None or args.steps < 1:
        raise ValueError("--steps must be an explicit positive integer with --execute")
    device = simple.resolve_device(args.device)
    volumes = ChaosVolumes(args.processed)
    split = patient_split(volumes.patient_ids, args.fold)
    context = _ssl_context(args, split)
    ssl_path = Path(args.ssl_init)
    payload, ssl_provenance = _load_teacher_payload(ssl_path, context)
    simple.seed_all(args.seed)
    model = _build_pmcr_model(args, payload, ssl_path, device)
    guarded = TrainOnlyVolumes(volumes, args.fold)
    sampler = SupervisedEpisodes(guarded, fold=args.fold, setting=args.setting,
                                 seed=args.seed, novel_class=args.novel_class, shots=1)
    episodes = (sampler.sample() for _ in range(int(args.steps)))
    if int(args.prefetch) > 0:
        episodes = simple.prefetch(episodes, depth=int(args.prefetch))
    out.mkdir(parents=True, exist_ok=False)
    recipe = build_recipe(args)
    recipe["teacher_validation"] = ssl_provenance
    recipe_path = _publish_json(out / "recipe.json", recipe)
    try:
        with open(out / "steps.jsonl", "x", encoding="utf-8") as stream:
            records = train_steps(model, episodes, args.steps, device, stream,
                                  log_every=args.log_every)
    except BaseException as error:
        error.add_note(f"partial evidence preserved in {out}")
        raise
    checkpoint = out / "final-model.pt"
    checkpoint_payload = {
        "format": "pmcr-minimal-stage2-model-v1",
        "stage": "stage2-supervised-from-validated-ssl-teacher",
        "model": model.state_dict(),
        "recipe": recipe,
        "ssl": ssl_provenance,
        "completed_steps": len(records),
        "artifact": "model-only-no-resume",
        "resume_supported": False,
    }
    simple._publish_checkpoint(checkpoint_payload, checkpoint)
    evaluation = None
    if args.evaluate:
        evaluation = evaluate_fold(
            model, volumes, args.fold, device=str(device),
            output_dir=out / "evaluation", novel_class=args.novel_class,
            semantic_classes=True,
        )
        evaluation["inference_claim"] = (
            "frozen semantic bank, P=3 partition-matched one-shot, no test-time "
            "adaptation; deferred, not full-paper inference")
    summary = {
        "format": "pmcr-minimal-stage2-summary-v1",
        "stage": "stage2-supervised-ground-truth-only",
        "recipe_path": str(recipe_path),
        "steps_path": str(out / "steps.jsonl"),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": simple._sha256_file(checkpoint),
        "completed_steps": len(records),
        "steps_requested": int(args.steps),
        "ssl": ssl_provenance,
        "split": {key: (list(value) if isinstance(value, tuple) else value)
                  for key, value in split.items()},
        "train_classes": list(leave_one_organ_classes(args.novel_class)[0]),
        "held_out_classes": list(leave_one_organ_classes(args.novel_class)[1]),
        "read_train_ids": sorted(guarded.read_ids),
        "evaluation": evaluation,
        "resume_supported": False,
    }
    _publish_json(out / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal stage-2 PMCR from a validated SSL teacher (plan-only "
                    "default; --execute required).",
        epilog="This reuses an existing ALP SSL teacher and trains only the "
               "supervised GT stage. It is not a complete two-stage reproduction. "
               "The Eq. 7 normalizer and Eq. 6 convention are underdetermined and "
               "must be selected explicitly.",
    )
    parser.add_argument("--processed", default="data/chaos/processed")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--novel-class", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--setting", type=int, default=1, choices=(1, 2))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="xpu",
                        help="requested accelerator; no silent CPU fallback")
    parser.add_argument("--marginal", required=True, choices=tuple(MARGINALS),
                        help="explicit Eq. 7 N completion; the paper does not specify it")
    parser.add_argument("--transport-convention", required=True,
                        choices=TRANSPORT_CONVENTIONS,
                        help="explicit Eq. 6 kernel; neither is a literal optimizer")
    parser.add_argument("--transport-gradient", default="unrolled",
                        choices=tuple(TRANSPORT_GRADIENTS),
                        help="Eq. 8 gradient policy; default unrolled")
    parser.add_argument("--svd-backend", default="native", choices=tuple(SVD_BACKENDS),
                        help="explicit live SVD arithmetic; leading-S selection unchanged")
    parser.add_argument("--transport-backend", default="native", choices=("native", "cpu64"),
                        help="explicit Sinkhorn arithmetic only; encoder stays on requested device")
    parser.add_argument("--adaptive-sinkhorn", action="store_true",
                        help="stop at the unchanged convergence gate; iterations becomes a cap")
    parser.add_argument("--epsilon-scaling", action="store_true",
                        help="opt-in fixed-target OT homotopy; requires adaptive stopping and no log floor")
    parser.add_argument("--column-preconditioner", action="store_true",
                        help="opt-in live column-root homotopy correction; requires cpu64, epsilon scaling, adaptive stopping and 25-round checks")
    parser.add_argument("--column-policy", default="single-column-once",
                        choices=("single-column-once", "residual-block-per-check"),
                        help="explicit numerical correction policy; block mode requires --column-preconditioner")
    parser.add_argument("--sinkhorn-check-interval", type=int, default=25,
                        help="convergence check interval when adaptive stopping is enabled")
    parser.add_argument("--head-init", default="torch-default",
                        choices=tuple(HEAD_INITIALIZERS),
                        help="paper-silent PCM head initialization; default torch")
    parser.add_argument("--normalize-operands", action="store_true",
                        default=False,
                        help="opt-in Eq. 9 absolute-L1 operand normalization (departure)")
    parser.add_argument("--sinkhorn-iterations", type=int, required=True,
                        help="fixed count, or maximum count with --adaptive-sinkhorn")
    parser.add_argument("--sinkhorn-tolerance", type=float, required=True)
    parser.add_argument("--ssl-init", required=True,
                        help="validated existing SSL teacher checkpoint (required)")
    parser.add_argument("--ssl-step", type=int, required=True)
    parser.add_argument("--ssl-sha256", required=True)
    parser.add_argument("--prefetch", type=int, default=0,
                        help="optional existing prefetch depth; default 0 disables it")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--steps", type=int, default=None,
                        help="required with --execute; no scientific default horizon")
    parser.add_argument("--out", default=None,
                        help="fresh run directory required with --execute")
    parser.add_argument("--evaluate", action="store_true",
                        help="opt-in fixed-endpoint frozen-bank P=3 evaluation")
    parser.add_argument("--execute", action="store_true",
                        help="launch training; without it only the plan is printed")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.execute:
        recipe = build_recipe(args)
        print(json.dumps(recipe, indent=2, sort_keys=True, allow_nan=False))
        return recipe
    return _run_execute(args)


if __name__ == "__main__":
    main()
