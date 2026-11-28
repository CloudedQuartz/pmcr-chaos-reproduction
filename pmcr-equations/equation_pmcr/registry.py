"""Finite, explicit interpretation registry; no model/data imports or execution.

A candidate is a local completion, not an assertion of author intent. This registry
is an initial declared set, NOT proof that every reasonable reading is covered.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from typing import Mapping

UPSTREAM_URL = "https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation.git"
UPSTREAM_COMMIT = "a3029d82768678982a57b3b09158f3ce3ded6b51"
PAPER_URL = "https://arxiv.org/html/2406.05054v1"

FIXED_EQUATIONS = {
    "pcm_channels": 256,
    "prototypes": 16,
    "attention_heads": 1,
    "attention_activation": "sigmoid",
    "attention_scaling": "1/sqrt(d), no division by context count",
    "similarity": "raw dot product",
    "transport_mass": 1.0,
    "mu": 0.1,
    "reference": "original Eq.2 prototype raw cross-product",
    "prototype_loss": "sum of squared Frobenius differences over shots",
    "operand_normalization": False,
    "segmentation_loss": "categorical spatial mean cross entropy / number of classes (Eq.15)",
    "dice_loss": "Eq.16 all-class global soft Dice, DCL-enabled cells only",
    "lambda_be": 0.5,
    "lambda_dice": 1.0,
}


@dataclass(frozen=True)
class Candidate:
    name: str
    equation: str
    definition: str
    justification: str


def _c(name: str, equation: str, definition: str, justification: str) -> Candidate:
    return Candidate(name, equation, definition, justification)


AXES: dict[str, tuple[Candidate, ...]] = {
    "normalizer": (
        _c("softmax-dot-mean", "7", "softmax over prototypes of mean raw prototype/pixel similarity", "N is a normalization of the printed dot similarities; spatial reduction is not specified."),
        _c("l1-dot-mean", "7", "mean raw scores divided by their sum; reject negative or zero-total scores", "Direct unit-sum normalization; invalid inputs are recorded, not repaired."),
        _c("squared-score-energy", "7", "sum squared raw scores per prototype divided by total", "Explicit alternative nonnegative completion of N, not a printed operation."),
    ),
    "head_init": (
        _c("torch-default", "3-5", "independent bias-free Linear initializers from PyTorch", "Projection initializer is unreported."),
        _c("xavier-uniform", "3-5", "independent Xavier-uniform weights", "Conventional independent linear initializer; no tuned gain."),
    ),
    "crr_linear_init": (
        _c("torch-default", "12-14", "fan-in uniform initialization of independent CRR projection matrices", "CRR projection initialization is unreported; separate from the base kernel and PCM heads."),
        _c("xavier-uniform", "12-14", "independent Xavier-uniform CRR projection matrices", "Explicit conventional alternative, with no fitted gain."),
    ),
    "svd_convention": (
        _c("native", "1-2", "paired U/Vh from live torch.linalg.svd", "Native paired signs are a valid SVD."),
        _c("paired-sign-canonical", "1-2", "flip each paired singular vector so its largest-magnitude U entry is nonnegative", "SVD signs are mathematically unspecified; preserve factorization."),
    ),
    "svd_gradient": (
        _c("live", "1-2", "differentiate through SVD factors and feature projections", "End-to-end differentiation completion."),
        _c("fixed-bases", "1-2", "detach the SVD factors only; feature projections remain live", "Alternative interpretation of SVD prototype initialization; forward equations are unchanged."),
    ),
    "transport": (
        _c("printed-positive", "6", "global minimum of cost + mu*H", "Literal objective; exact solvers currently cover 2x2 and square uniform marginals only. Other cases are unsupported, NOT failures."),
        _c("standard-sinkhorn", "6", "converged minimizer of cost - mu*H", "Prescribed algorithm track; explicitly contradicts the printed entropy sign."),
    ),
    "transport_gradient": (
        _c("unrolled", "6-9", "differentiate through the solver operations", "Differentiation policy is unreported; only supported where solver has this contract."),
        _c("fixed-plan", "6-9", "detach only the plan at Eq.8; keep similarity live", "Alternating solved-plan interpretation; not envelope differentiation of Eq.9."),
    ),
    "graph_softmax": (
        _c("nodes", "13", "softmax over descriptors for each channel", "The graph-gate softmax axis is not specified."),
        _c("channels", "13", "softmax over channels for each descriptor", "Alternative explicit axis for the graph gate."),
    ),
    "crr_softmax": (
        _c("spatial-per-pair", "14", "normalize spatial kernel entries per output/input channel pair", "Softmax axis in delta is not fully specified."),
        _c("all-entries", "14", "normalize over all channel/spatial kernel entries", "Alternative explicit reading of an unqualified softmax."),
    ),
    "kernel_init": (
        _c("dirac", "14", "Dirac base convolution kernel", "Kernel initialization is unreported; identity convolution is a local completion."),
        _c("torch-default", "14", "standard independent Conv2d initialization", "Conventional initialization, not tuned against held scores."),
    ),
    "centroid_init": (
        _c("uniform-random-masked", "10-11", "uniform random selection among masked foreground locations", "The paper explicitly says uniformly initialize within masked foregrounds; the exact procedure is not specified."),
        _c("uniform-spatial-masked", "10-11", "deterministic spatially distributed foreground locations", "Explicit spatial-coverage completion of uniform masked initialization, not author-identical MaskSLIC."),
    ),
    "memory_selection": (
        _c("random-with-replacement", "memory protocol", "draw five newly generated centroids uniformly with replacement", "The paper specifies random storage of five centroids per class; replacement for small sets is not specified."),
        _c("random-without-replacement", "memory protocol", "draw up to five distinct current centroids; unfilled slots remain invalid", "Alternative explicit warm-up/replacement completion; never pads with fabricated features."),
    ),
    "centroid_count_space": (
        _c("latent-foreground", "10-11", "N_i counts masked feature-grid pixels", "Follows the latent feature definition; floor(N_i/80)=0 is rejected, not silently floored to one."),
        _c("input-mask", "10-11", "N_i counts original input-mask foreground pixels", "Alternative resolution completion for the stated superpixel-size rule; no hidden change."),
    ),
    "mask_projection": (
        _c("nearest", "protocol", "nearest-neighbor mask projection to the feature grid", "The PCM/CRR mask-to-feature-grid rule is not specified."),
        _c("bilinear-positive", "protocol", "bilinear projection followed by positive-support selection", "Alternative explicit feature-mask boundary convention; upstream classifier masks remain upstream-defined."),
    ),
    "lifecycle": (
        _c("coco-to-gt", "protocol", "COCO initialization followed by ground-truth episodes, no SSL", "Paper's no-SSL baseline track; not the full SSL-enabled method."),
        _c("ssl-to-gt", "protocol", "upstream SSL objective, then declared ground-truth stage", "Declared integration completion; the paper does not give a unique lifecycle/budget."),
    ),
}

# These are not quietly promoted to readings of explicitly specified equations.
EXCLUDED_ADAPTATIONS = {
    "cosine-Mb": "Eq.8 specifies the raw cross-product.",
    "live-L1-operand-normalization": "Changes Eq.9; retain previous results as adaptations only.",
    "CE-instead-of-CE/C": "Eq.15 explicitly divides by C.",
    "softmax-attention-instead-of-sigmoid": "Eqs.3-5 explicitly specify sigmoid.",
    "mean-Frobenius-instead-of-sum": "Eq.9 specifies the squared Frobenius sum.",
    "tuned-lambda-or-learning-rate": "Not an ambiguity resolution of stated hyperparameters.",
    "farthest-feature-centroid-seeds": "Not the paper's stated uniform initialization within masked foregrounds.",
}

UNRESOLVED_SCOPE = [
    "This finite candidate set is provisional, not all conceivable reasonable readings.",
    "A general nonuniform 16x16 global solver for printed-positive entropy is not implemented.",
    "Joint SSL+PMCR lifecycle, test-time finetuning, five-slot memory sampling, variable-bag linear-layer policy and fold conventions require separately registered protocols; they are not excluded by this matrix.",
    "Native SVD backward may be undefined at repeated singular values; numerical failure is not proof of failure of the real-valued equations.",
    "Training and held evaluation require a separately frozen data/sampling/budget protocol.",
]


def validate_choices(choices: Mapping[str, str]) -> dict[str, str]:
    if set(choices) != set(AXES):
        raise ValueError(f"Exactly these choices are required: {sorted(AXES)}")
    result = dict(choices)
    for axis, value in result.items():
        if value not in {c.name for c in AXES[axis]}:
            raise ValueError(f"Unknown {axis}: {value!r}")
    return result


def interpretation_id(choices: Mapping[str, str]) -> str:
    clean = validate_choices(choices)
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:16]


def interpretation_matrix():
    names = tuple(AXES)
    for values in itertools.product(*(tuple(c.name for c in AXES[n]) for n in names)):
        choices = dict(zip(names, values))
        yield {"id": interpretation_id(choices), "choices": choices, "status": "unexecuted"}


def registry_document() -> dict:
    return {
        "schema": "pmcr-equation-interpretations-v1",
        "paper": PAPER_URL,
        "upstream": {"url": UPSTREAM_URL, "commit": UPSTREAM_COMMIT},
        "fixed_equations": FIXED_EQUATIONS,
        "axes": {k: [asdict(c) for c in v] for k, v in AXES.items()},
        "excluded_adaptations": EXCLUDED_ADAPTATIONS,
        "unresolved_scope": UNRESOLVED_SCOPE,
        "matrix_size": __import__("math").prod(len(v) for v in AXES.values()),
        "evidence_policy": "No existing run is counted unless equation functions, initialization, data, optimizer, protocol and source provenance match. Unsupported/unexecuted cases are never failures.",
    }
