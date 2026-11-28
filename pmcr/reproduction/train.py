"""SSL-ALPNet reproduction controller over the real CHAOS T2SPIR patients.

Reference recipe (pinned):
https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/
tree/a3029d82768678982a57b3b09158f3ce3ded6b51

This module owns the training loop only: one-way/one-shot episodes are built
from a single pseudo object of one *training* slice, two independent joint
augmented views (support/query) are produced by :mod:`pmcr.reproduction.augment`,
and the model agent's ``ssl_loss`` (weighted query cross-entropy + prototype
alignment cross-entropy, no Dice) is optimised with the reference SGD schedule.
It runs on the real preprocessed patients; nothing here fabricates episodes.

Sampling -- documented change from the reference (not claimed as source parity)
-----------------------------------------------------------------------------
The reference ``SuperpixelDataset`` loads every training slice, lets the
shuffling ``DataLoader`` pick a slice uniformly, then draws the pseudo object as
``torch.randint(1, sup_max_cls)`` -- a *uniform* draw over ``1..max-1`` that can
name an absent object, which the reference then rejects by recursing, and with
``scan_per_load=-1`` it never uses ``reload_buffer``.  This controller instead:

* precomputes the candidate slices with the protocol helper
  :func:`pmcr.reproduction.protocol.candidate_ssl_slices` (pseudo-non-empty, and
  Ground-truth test-class slices removed for Setting 2), and draws one candidate
  uniformly; and
* draws the pseudo id uniformly from the objects actually present in that slice.

Both changes remove the reference's empty-mask retry path while keeping the
"uniform over training data" property; the dataset Ground truth is used *only*
for the Setting 2 exclusion, never as an SSL target.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import signal
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import augment as _augment
from .protocol import (
    candidate_ssl_slices,
    group_classes,
    leave_one_organ_classes,
    patient_split,
)
from .ssl_execution import (
    LEGACY_SSL_EXECUTION_POLICY,
    SSL_MODEL_RECIPE_KIND,
    STRICT_SSL_EXECUTION_POLICY,
    configure_ssl_model,
    require_ssl_execution_policy,
    ssl_cross_entropy,
    ssl_execution_context,
    ssl_execution_policy_metadata,
    validate_ssl_checkpoint_execution_policy,
    validate_ssl_execution_policy,
    validate_ssl_model_state,
    validate_ssl_scheduler_state,
)

__all__ = [
    "CHECKPOINT_FORMAT",
    "DEFAULT_CLASS_WEIGHTS",
    "SSLController",
    "TrainConfig",
    "build_model",
    "build_optimizer",
    "build_scheduler",
    "capture_rng_state",
    "reference_ssl_loss",
    "resolve_device",
    "restore_rng_state",
    "train",
]

#: Reference ``compose_wt_simple`` weights for CHAOS T2SPIR: (background, foreground).
DEFAULT_CLASS_WEIGHTS = (0.05, 1.0)
CHECKPOINT_FORMAT = "pmcr-reproduction-ssl-alp-v1"
#: Reference SGD schedule: ``StepLR(step_size=1000, gamma=0.95)`` (see ``pmcr/cli.py``).
SCHEDULER_RECIPE = {"name": "StepLR", "step_size": 1000, "gamma": 0.95}
INPUT_CHANNELS = 3
MANIFEST_NAME = "manifest.json"


# ---------------------------------------------------------------------------
# device / seeding / hashing
# ---------------------------------------------------------------------------


def resolve_device(name):
    """Resolve a torch device, refusing every silent CPU fallback.

    ``xpu`` is the baseline's default and raises :class:`RuntimeError` when
    ``torch.xpu`` is unavailable.  ``cpu`` is accepted only because the tests and
    parity controls pass it explicitly.
    """
    text = str(name)
    lowered = text.lower()
    if lowered.startswith("xpu"):
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise RuntimeError(
                "device 'xpu' requested but torch.xpu is unavailable; the SSL-ALPNet "
                "baseline requires Intel XPU and refuses to fall back to CPU. Pass "
                "--device cpu explicitly only for tests or parity controls."
            )
        return torch.device(text)
    if lowered.startswith("cuda"):
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            raise RuntimeError(f"device {text!r} requested but CUDA is unavailable")
        return torch.device(text)
    if lowered == "cpu":
        return torch.device("cpu")
    raise ValueError(f"device must be 'xpu', 'cuda', 'cpu' (optionally with an index), got {name!r}")


def _numpy_rng_payload(state):
    """Encode a :meth:`numpy.random.RandomState.get_state` tuple as JSON-safe primitives."""
    return {
        "name": str(state[0]),
        "keys": [int(value) for value in state[1].tolist()],
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def _restore_numpy_rng(rng, payload):
    """Restore a ``RandomState`` from :func:`_numpy_rng_payload` output."""
    rng.set_state(
        (
            str(payload["name"]),
            np.array([int(value) for value in payload["keys"]], dtype=np.uint32),
            int(payload["pos"]),
            int(payload["has_gauss"]),
            float(payload["cached_gaussian"]),
        )
    )


def capture_rng_state():
    """Capture all RNG state as primitives, JSON-safe lists, and tensors.

    NumPy's ``get_state`` ndarray is converted to a builtin ``list`` and the torch
    version is stored as an explicit ``str`` so the payload survives
    ``torch.save`` / ``torch.load(weights_only=True)`` without object pickles.
    """
    numpy_state = np.random.get_state()
    state = {
        "python": [int(numpy_state_version_getter()) if False else random.getstate()[0],
                   tuple(int(v) for v in random.getstate()[1]),
                   random.getstate()[2]],
        "numpy": {
            "name": str(numpy_state[0]),
            "keys": [int(value) for value in numpy_state[1].tolist()],
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_version": str(torch.__version__),
    }
    xpu = getattr(torch, "xpu", None)
    state["torch_xpu"] = (
        list(xpu.get_rng_state_all()) if xpu is not None and xpu.is_available() else []
    )
    cuda = getattr(torch, "cuda", None)
    state["torch_cuda"] = (
        list(cuda.get_rng_state_all()) if cuda is not None and cuda.is_available() else []
    )
    return state


def numpy_state_version_getter():  # pragma: no cover - placeholder removed below
    return 3


def restore_rng_state(state):
    """Restore a state produced by :func:`capture_rng_state`."""
    python_state = state["python"]
    random.setstate((int(python_state[0]), tuple(int(v) for v in python_state[1]), python_state[2]))
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            str(numpy_state["name"]),
            np.array([int(v) for v in numpy_state["keys"]], dtype=np.uint32),
            int(numpy_state["pos"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu"].to("cpu"))
    xpu = getattr(torch, "xpu", None)
    xpu_states = state.get("torch_xpu") or []
    if xpu_states and xpu is not None and xpu.is_available():
        xpu.set_rng_state_all([tensor.to("cpu") for tensor in xpu_states])
    cuda = getattr(torch, "cuda", None)
    cuda_states = state.get("torch_cuda") or []
    if cuda_states and cuda is not None and cuda.is_available():
        cuda.set_rng_state_all([tensor.to("cpu") for tensor in cuda_states])


def _sha256_file(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as error:
        raise FileNotFoundError(f"cannot read {path} for hashing: {error}") from error
    return digest.hexdigest()


def _dataset_sha256(processed_dir):
    manifest = Path(processed_dir) / MANIFEST_NAME
    return _sha256_file(manifest) if manifest.is_file() else None


def _library_versions():
    versions: dict[str, str | None] = {
        "python": str(sys.version.split()[0]),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
    }
    try:
        import torchvision

        versions["torchvision"] = str(torchvision.__version__)
    except Exception:  # pragma: no cover - torchvision is present in the approved env
        versions["torchvision"] = None
    return versions


def _device_properties(device):
    if device.type == "xpu":
        index = device.index if device.index is not None else 0
        properties = torch.xpu.get_device_properties(index)
        return {
            "type": "xpu",
            "index": index,
            "name": str(properties.name),
            "total_memory_bytes": int(getattr(properties, "total_memory", 0)),
            "device_count": int(torch.xpu.device_count()),
        }
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        properties = torch.cuda.get_device_properties(index)
        return {
            "type": "cuda",
            "index": index,
            "name": str(properties.name),
            "total_memory_bytes": int(properties.total_memory),
            "device_count": int(torch.cuda.device_count()),
        }
    return {"type": "cpu", "index": None, "name": "cpu", "device_count": 1}


def _memory_bytes(device):
    try:
        if device.type == "xpu":
            return int(torch.xpu.memory_allocated(device))
        if device.type == "cuda":
            return int(torch.cuda.memory_allocated(device))
    except Exception:  # pragma: no cover - optional diagnostic
        return None
    return None


# ---------------------------------------------------------------------------
# model / optimisation
# ---------------------------------------------------------------------------


def build_model(weights_path, device):
    """Build the reference COCO-ResNet101 encoder + SSL-ALPNet.

    ``weights_path=None`` builds the encoder architecture without any COCO
    checkpoint (used only to restore a full ``state_dict`` at evaluation time);
    a real training run always passes the approved COCO checkpoint path.
    """
    # Imported locally to keep the package import light (the encoder needs torchvision).
    from .model import COCOResNet101Encoder, SSLALPNet

    encoder = COCOResNet101Encoder(weights_path=weights_path)
    model = SSLALPNet(encoder)
    return model.to(device)


def build_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)


def build_scheduler(optimizer, steps) -> torch.optim.lr_scheduler.StepLR:
    """Reference SGD learning-rate schedule.

    The reference always decays with ``StepLR(step_size=1000, gamma=0.95)`` (see
    ``pmcr/cli.py``); the requested ``steps`` horizon is accepted for API
    compatibility but deliberately unused, so the milestone is independent of
    the run length.  A 100-step pilot and the full 100100 steps decay on the same
    absolute step 1000, and resuming across it reproduces the uninterrupted LR.
    """
    return torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=SCHEDULER_RECIPE["step_size"],
        gamma=SCHEDULER_RECIPE["gamma"],
    )


def reference_ssl_loss(outputs, query_mask, ce_implementation="native"):
    """The model agent's reference objective (weighted CE + alignment, no Dice)."""
    from .model import ssl_loss  # local import: mirrors build_model

    return ssl_loss(outputs, query_mask, ce_implementation=ce_implementation)


def _require_ssl_strict_model(model):
    """Strict SSL requires the verified reference forward and alignment methods.

    A subclass that overrides ``forward`` (for example the supervised PMCR ALPNet,
    whose forward never computes the alignment branch) or replaces the alignment
    loss would silently bypass the strict routing, flag and precision guards, so
    it is rejected instead of being accepted on an untested code path.
    """
    from .model import SSLALPNet  # local import: mirrors build_model

    if (not isinstance(model, SSLALPNet) or type(model).forward is not SSLALPNet.forward
            or type(model).alignment_loss is not SSLALPNet.alignment_loss):
        raise ValueError(
            "strict SSL execution requires the reference SSLALPNet forward and alignment "
            "implementation; custom forwards or alignment overrides are unsupported"
        )


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """One training (or benchmark) run over the real preprocessed volumes."""

    processed: str
    run_dir: str
    weights: str | None = None
    fold: int = 0
    group: int = 0
    setting: int = 1
    steps: int = 100100
    seed: int = 1234
    device: str = "xpu"
    resume: str | None = None
    snapshot_every: int = 25000
    log_every: int = 100
    num_workers: int = 0
    novel_class: int | None = None
    execution_policy: str = LEGACY_SSL_EXECUTION_POLICY
    max_source_attempts: int = 8

    def __post_init__(self):
        if self.fold < 0:
            raise ValueError("fold must be >= 0")
        if self.group not in (0, 1):
            raise ValueError("group must be 0 or 1")
        if self.novel_class is not None:
            leave_one_organ_classes(self.novel_class)
        if self.setting not in (1, 2, "setting1", "setting2"):
            raise ValueError("setting must be 1/2 (or 'setting1'/'setting2')")
        if self.steps < 0:
            raise ValueError("steps must be >= 0")
        if self.max_source_attempts < 1:
            raise ValueError("max_source_attempts must be >= 1")
        if self.num_workers != 0:
            raise ValueError(
                "the minimal CPU implementation requires num_workers=0 so the XPU "
                "driver is never forked into worker processes"
            )
        if self.snapshot_every < 0 or self.log_every < 0:
            raise ValueError("snapshot_every/log_every must be >= 0")
        # SSL policy names only: the supervised PMCR strict name is not accepted here.
        validate_ssl_execution_policy(self.execution_policy)

    @property
    def strict_execution(self) -> bool:
        """True when this run records and verifies the strict SSL profile."""
        return self.execution_policy == STRICT_SSL_EXECUTION_POLICY

    @property
    def ce_implementation(self) -> str:
        """CE implementation selected by the configured SSL execution policy."""
        return ssl_execution_policy_metadata(self.execution_policy)["ce_implementation"]


# ---------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------


class SSLController:
    """Deterministic, resumable SSL-ALPNet training loop.

    The controller builds its optimizer/scheduler from the injected model, and
    accepts injected ``optimizer``/``scheduler``/``loss_fn`` so tests can use a
    tiny CPU encoder without touching the COCO weights.
    """

    def __init__(self, config, model, volumes, *, split, train_classes, test_classes,
                 optimizer=None, scheduler=None, loss_fn=None, device=None,
                 augmenter=None, max_aug_attempts=10):
        self.config = config
        self.model = model
        self.volumes = volumes
        self.split = {
            "train_ids": [str(pid) for pid in split["train_ids"]],
            "query_ids": [str(pid) for pid in split["query_ids"]],
            "support_id": str(split["support_id"]),
        }
        self.train_classes = tuple(int(value) for value in train_classes)
        self.test_classes = tuple(int(value) for value in test_classes)
        self.device = torch.device(config.device) if device is None else torch.device(device)
        self._configure_execution(model, loss_fn)
        self.optimizer = optimizer if optimizer is not None else build_optimizer(model)
        self.scheduler = scheduler if scheduler is not None else build_scheduler(
            self.optimizer, config.steps
        )
        if loss_fn is not None:
            self.loss_fn = loss_fn
        elif self.config.strict_execution:
            self.loss_fn = partial(reference_ssl_loss,
                                   ce_implementation=self.config.ce_implementation)
        else:
            self.loss_fn = reference_ssl_loss
        self.augmenter = augmenter if augmenter is not None else _augment.JointViewAugmenter()
        self.max_aug_attempts = int(max_aug_attempts)
        self.max_source_attempts = int(config.max_source_attempts)
        self.source_rejections: list[dict] = []
        self.setting = 2 if config.setting in (2, "setting2") else 1
        self.setting_name = "setting2" if self.setting == 2 else "setting1"
        self.rng = np.random.RandomState(int(config.seed))
        self.step = 0
        self._interrupted = False
        self._checkpoints = []
        self.candidate_slices = self._build_candidate_slices()
        if not self.candidate_slices:
            raise ValueError("no SSL training slice candidates for the configured split/setting")

    # -- execution policy --------------------------------------------------

    def _configure_execution(self, model, loss_fn):
        """Validate the SSL execution policy and configure the model CE routing.

        Runs before the optimizer, scheduler, RNG and sampler are created, so a
        rejected strict configuration leaves no partial controller state behind.
        """
        validate_ssl_execution_policy(self.config.execution_policy)
        if self.config.strict_execution:
            if loss_fn is not None:
                raise ValueError(
                    "strict SSL execution does not accept an injected loss_fn; the declared "
                    "weighted query CE plus alignment objective is fixed"
                )
            _require_ssl_strict_model(model)
        configure_ssl_model(model, self.config.execution_policy)
        self._require_execution()

    def _actual_device(self):
        parameters = list(self.model.parameters())
        return parameters[0].device if parameters else self.device

    def _require_execution(self):
        """Re-verify the SSL runtime contract; cheap, mutation-free and fail-closed."""
        require_ssl_execution_policy(self.config.execution_policy, self._actual_device())
        if not self.config.strict_execution:
            return
        if getattr(self.model, "ssl_ce_implementation", None) != self.config.ce_implementation:
            raise RuntimeError(
                "strict SSL execution requires the model CE implementation to match the policy"
            )
        for parameter in self.model.parameters():
            if parameter.dtype not in (torch.float32, torch.float64):
                raise RuntimeError(
                    "strict SSL execution supports only float32/float64 parameters"
                )

    # -- sampling ----------------------------------------------------------

    def _build_candidate_slices(self):
        candidates = []
        for patient_id in self.split["train_ids"]:
            volume = self.volumes.get(patient_id)
            slices = candidate_ssl_slices(
                volume["pseudo"], volume["label"], self.test_classes, self.setting_name
            )
            candidates.extend((patient_id, int(index)) for index in slices)
        return candidates

    def sample_source(self):
        """Pick one (train patient, slice, present pseudo object) source mask."""
        index = int(self.rng.randint(len(self.candidate_slices)))
        patient_id, slice_index = self.candidate_slices[index]
        volume = self.volumes.get(patient_id)
        pseudo = np.asarray(volume["pseudo"])[slice_index]
        present = np.unique(pseudo)
        present = present[present > 0]
        if present.size == 0:  # pragma: no cover - candidates guarantee pseudo > 0
            raise RuntimeError(f"slice {slice_index} of patient {patient_id} has no pseudo object")
        pseudo_id = int(present[int(self.rng.randint(present.size))])
        image = np.asarray(volume["image"], dtype=np.float32)[slice_index]
        mask = pseudo == pseudo_id
        return str(patient_id), int(slice_index), pseudo_id, image, mask

    def sample_episode(self):
        """Two independent augmented views of one pseudo object at full slice size.

        Mirrors :meth:`SupervisedEpisodes.sample`: a candidate whose views all fail
        the bounded rejection loop is discarded and another candidate is drawn.  A
        pseudo object of a few pixels can genuinely vanish under the affine and
        elastic resampling, so exhausting ten view attempts is a property of that
        object, not a reason to abort a run that has already trained for hours.

        Only rejected candidates consume extra RNG draws, so an episode that
        succeeds on its first candidate is bit-identical to the stream produced
        before this fallback existed.
        """
        rejected: list[dict] = []
        last: dict | None = None
        for _ in range(self.max_source_attempts):
            patient_id, slice_index, pseudo_id, image, mask = self.sample_source()
            try:
                support_image, support_mask = self.augmenter.view(
                    self.rng, image, mask, max_attempts=self.max_aug_attempts
                )
                query_image, query_mask = self.augmenter.view(
                    self.rng, image, mask, max_attempts=self.max_aug_attempts
                )
            except _augment.AugmentationError as error:
                last = {
                    "patient_id": str(patient_id),
                    "slice": int(slice_index),
                    "pseudo_id": int(pseudo_id),
                    "source_area": int(mask.sum()),
                    "error": str(error),
                }
                rejected.append(last)
                continue
            self.source_rejections.extend(rejected)
            return {
                "support_image": self._tile(support_image),
                "support_mask": self._mask_tensor(support_mask),
                "query_image": self._tile(query_image),
                "query_mask": self._mask_tensor(query_mask),
                "support_area": int(support_mask.sum()),
                "query_area": int(query_mask.sum()),
                "source_rejections": list(rejected),
                "provenance": {
                    "patient_id": patient_id,
                    "slice": slice_index,
                    "pseudo_id": pseudo_id,
                },
            }
        self.source_rejections.extend(rejected)
        if last is None:  # pragma: no cover - rejected stays empty only with <1 attempt
            detail = "no candidate drawn"
        else:
            detail = (
                f"last: patient {last['patient_id']} slice {last['slice']} "
                f"pseudo {last['pseudo_id']} area {last['source_area']}; {last['error']}"
            )
        raise _augment.AugmentationError(
            f"no usable source after {self.max_source_attempts} bounded candidates ({detail})"
        )

    @staticmethod
    def _tile(image):
        array = np.asarray(image, dtype=np.float32)
        return torch.from_numpy(array).unsqueeze(0).unsqueeze(0).repeat(1, INPUT_CHANNELS, 1, 1)

    @staticmethod
    def _mask_tensor(mask):
        return torch.from_numpy(np.asarray(mask, dtype=np.float32)).unsqueeze(0)

    # -- optimisation ------------------------------------------------------

    def _query_ce(self, logits, query_mask):
        """Logging-only weighted query CE; it must follow the selected implementation.

        Subclasses that add logging (for example a ``LoggingSSLController``) inherit
        this routing, so the second CE call never bypasses the strict operator or
        fails after an otherwise valid strict forward.
        """
        weight = torch.as_tensor(DEFAULT_CLASS_WEIGHTS, dtype=logits.dtype, device=logits.device)
        return ssl_cross_entropy(logits, query_mask.long(),
                                 implementation=self.config.ce_implementation, weight=weight)

    def train_step(self):
        self._require_execution()
        episode = self.sample_episode()
        device = self.device
        support_image = episode["support_image"].to(device)
        support_mask = episode["support_mask"].to(device)
        query_image = episode["query_image"].to(device)
        query_mask = episode["query_mask"].to(device)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(
            support_image, support_mask, query_image, compute_alignment=True
        )
        logits = outputs["logits"]
        total = self.loss_fn(outputs, query_mask)
        if not torch.isfinite(total):
            raise RuntimeError(f"non-finite SSL loss at step {self.step}")
        query_ce = self._query_ce(logits, query_mask)
        alignment = outputs.get("alignment_loss")
        alignment_value = 0.0 if alignment is None else float(alignment.detach())
        total.backward()
        for parameter in self.model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"non-finite gradient at step {self.step}")
        self.optimizer.step()
        self.scheduler.step()
        lr = float(self.optimizer.param_groups[0]["lr"])
        return {
            "step": int(self.step),
            "query_ce": float(query_ce.detach()),
            "alignment": alignment_value,
            "total": float(total.detach()),
            "lr": lr,
            "provenance": episode["provenance"],
            "support_area": int(episode["support_area"]),
            "query_area": int(episode["query_area"]),
            "source_rejections": len(episode["source_rejections"]),
            "device_memory_bytes": _memory_bytes(device),
        }

    # -- run directory, manifest, metrics ---------------------------------

    def _prepare_run_dir(self, run_dir):
        if self.config.resume is not None:
            if not run_dir.is_dir():
                raise FileNotFoundError(f"cannot resume: run directory {run_dir} does not exist")
            return
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"refusing to write into existing non-empty run directory {run_dir}; "
                "pass --resume to continue an existing run or choose a new --run-dir"
            )
        run_dir.mkdir(parents=True, exist_ok=True)

    def _manifest_payload(self, state, elapsed=None, resumed_from=None):
        checkpoint_names = [path.name for path in self._checkpoints]
        return {
            "format": CHECKPOINT_FORMAT,
            "state": state,
            "config": asdict(self.config),
            "settings": {
                "fold": self.config.fold,
                "group": self.config.group,
                "setting": self.setting,
                "seed": int(self.config.seed),
                "num_workers": int(self.config.num_workers),
                "dtype": "float32",
                "amp": False,
                "xpu_hard_executed": self.device.type == "xpu" and self.step > 0,
            },
            "classes": {"train": list(self.train_classes), "test": list(self.test_classes)},
            "split": self.split,
            "versions": _library_versions(),
            "coco_sha256": self._coco_sha256(),
            "dataset_manifest_sha256": _dataset_sha256(self.config.processed),
            "device_properties": _device_properties(self.device),
            "device": str(self.device),
            "steps_requested": int(self.config.steps),
            "steps_executed": int(self.step),
            "resumed_from_step": resumed_from,
            "elapsed_seconds": None if elapsed is None else float(elapsed),
            "steps_per_second": (
                None if elapsed in (None, 0.0) else float(self.step / elapsed)
            ),
            "checkpoints": checkpoint_names,
            "metrics_path": "metrics.jsonl",
            "rng": "captured per checkpoint (python/numpy/torch cpu+xpu)",
            "source": {
                "repository": "cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation",
                "commit": "a3029d82768678982a57b3b09158f3ce3ded6b51",
            },
        }

    def _coco_sha256(self):
        if self.config.weights is None:
            return None
        path = Path(self.config.weights)
        return _sha256_file(path) if path.is_file() else None

    def _write_manifest(self, run_dir, state, elapsed=None, resumed_from=None):
        payload = self._manifest_payload(state, elapsed=elapsed, resumed_from=resumed_from)
        _write_json_atomic(run_dir / MANIFEST_NAME, payload)
        return payload

    def _log_metrics(self, run_dir, record):
        path = run_dir / "metrics.jsonl"
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError as error:
            raise RuntimeError(f"cannot append metrics to {path}: {error}") from error

    # -- checkpoints -------------------------------------------------------

    def _checkpoint_payload(self):
        self._require_execution()
        payload = {
            "format": CHECKPOINT_FORMAT,
            "global_step": int(self.step),
            "config": asdict(self.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler_last_epoch": int(self.scheduler.last_epoch),
            "scheduler_recipe": dict(SCHEDULER_RECIPE),
            "rng": capture_rng_state(),
            # The controller's own sampler RNG is separate from the global RNGs, so it
            # must be checkpointed too or a resumed run would redraw the first episode.
            "controller_rng": _numpy_rng_payload(self.rng.get_state()),
            "split": self.split,
            "classes": {"train": list(self.train_classes), "test": list(self.test_classes)},
            "seed": int(self.config.seed),
            "dataset_manifest_sha256": _dataset_sha256(self.config.processed),
            "coco_sha256": self._coco_sha256(),
            "torch_version": str(torch.__version__),
            "device": str(self.device),
        }
        if self.config.strict_execution:
            # Strict checkpoints additionally record their complete execution identity
            # and the whole StepLR state; the legacy payload keys stay unchanged.
            metadata = ssl_execution_policy_metadata(self.config.execution_policy)
            payload["execution_policy"] = metadata
            payload["model_recipe"] = {"kind": SSL_MODEL_RECIPE_KIND,
                                       "execution_policy": metadata}
            payload["scheduler"] = self.scheduler.state_dict()
        return payload

    def _snapshot(self, run_dir):
        path = run_dir / f"checkpoint-{self.step:08d}.pt"
        if path.exists():
            return path
        if self.config.strict_execution:
            # The payload observer is deliberately excluded: transient gradients are
            # cleared at the save boundary only, after the runtime contract check.
            self._require_execution()
            self.model.zero_grad(set_to_none=True)
        _atomic_publish(self._checkpoint_payload(), path)
        self._checkpoints.append(path)
        return path

    def _validate_resume(self, payload):
        self._require_execution()
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"unsupported checkpoint format {payload.get('format')!r}")
        saved = payload.get("config")
        if not isinstance(saved, dict):
            raise ValueError("checkpoint is missing its run configuration")
        validate_ssl_checkpoint_execution_policy(payload, self.config.execution_policy)
        if self.config.strict_execution:
            # Whole-state schema and identity are validated here, before any load can
            # mutate the model, optimizer, scheduler or RNG.
            progress = payload.get("global_step")
            if type(progress) is not int or progress < 0 or progress > self.config.steps:
                raise ValueError(
                    "cannot resume: strict checkpoint progress is invalid or beyond the "
                    f"requested {self.config.steps} steps"
                )
            validate_ssl_model_state(payload, self.model)
            validate_ssl_scheduler_state(payload, self.scheduler, self.optimizer)
        for key in ("fold", "group", "seed"):
            if int(saved.get(key, -1)) != int(getattr(self.config, key)):
                raise ValueError(
                    f"cannot resume: checkpoint {key}={saved.get(key)!r} but this run requests "
                    f"{getattr(self.config, key)!r}"
                )
        if saved.get("novel_class") != self.config.novel_class:
            raise ValueError("cannot resume: checkpoint novel organ differs from this run")
        saved_setting = saved.get("setting")
        saved_setting = 2 if saved_setting in (2, "setting2") else 1
        if saved_setting != self.setting:
            raise ValueError("cannot resume: checkpoint setting does not match this run")
        if payload.get("split") != self.split:
            raise ValueError("cannot resume: checkpoint patient split does not match this run")
        classes = payload.get("classes")
        expected_classes = {"train": list(self.train_classes), "test": list(self.test_classes)}
        if classes != expected_classes:
            raise ValueError("cannot resume: checkpoint class groups do not match this run")
        if payload.get("dataset_manifest_sha256") != _dataset_sha256(self.config.processed):
            raise ValueError("cannot resume: dataset manifest hash differs from the checkpoint")
        if payload.get("coco_sha256") != self._coco_sha256():
            raise ValueError(
                "cannot resume: checkpoint COCO encoder hash differs from the configured --weights"
            )
        if payload.get("scheduler_recipe") != SCHEDULER_RECIPE:
            raise ValueError(
                "cannot resume: checkpoint scheduler recipe "
                f"{payload.get('scheduler_recipe')!r} is not the reference {SCHEDULER_RECIPE!r}"
            )
        return payload

    def _restore(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self._validate_resume(payload)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.config.strict_execution:
            # Strict restoration loads the whole validated scheduler state; the
            # legacy path keeps restoring only ``last_epoch``.
            self.scheduler.load_state_dict(payload["scheduler"])
        else:
            self.scheduler.last_epoch = int(payload["scheduler_last_epoch"])
        restore_rng_state(payload["rng"])
        controller_rng = payload.get("controller_rng")
        if isinstance(controller_rng, dict):
            _restore_numpy_rng(self.rng, controller_rng)
        self.step = int(payload["global_step"])
        if self.step > self.config.steps:
            raise ValueError(
                f"checkpoint step {self.step} is beyond the requested {self.config.steps} steps"
            )
        return self.step

    # -- run ---------------------------------------------------------------

    @contextmanager
    def _sigint_guard(self):
        previous = signal.getsignal(signal.SIGINT)

        def handler(signum, frame):  # pragma: no cover - exercised via signal in real runs
            self._interrupted = True

        signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)

    def run(self):
        self._require_execution()
        run_dir = Path(self.config.run_dir)
        self._prepare_run_dir(run_dir)
        resumed_from = None
        if self.config.resume is not None:
            resumed_from = self._restore(Path(self.config.resume))
        else:
            _augment.reseed(self.config.seed)
            self._write_manifest(run_dir, state="running")
        start = time.monotonic()
        with self._sigint_guard():
            while self.step < self.config.steps:
                self._require_execution()
                self.step += 1
                record = self.train_step()
                if self.config.log_every and self.step % self.config.log_every == 0:
                    self._log_metrics(run_dir, record)
                if self.config.snapshot_every and self.step % self.config.snapshot_every == 0:
                    self._snapshot(run_dir)
                if self._interrupted:
                    self._snapshot(run_dir)
                    break
        elapsed = time.monotonic() - start
        self._snapshot(run_dir)
        state = "interrupted" if self._interrupted else "finished"
        manifest = self._write_manifest(run_dir, state=state, elapsed=elapsed,
                                        resumed_from=resumed_from)
        summary = {
            "run_dir": str(run_dir),
            "state": state,
            "fold": int(self.config.fold),
            "group": int(self.config.group),
            "setting": int(self.setting),
            "seed": int(self.config.seed),
            "device": str(self.device),
            "device_properties": manifest["device_properties"],
            "train_classes": list(self.train_classes),
            "test_classes": list(self.test_classes),
            "train_ids": list(self.split["train_ids"]),
            "query_ids": list(self.split["query_ids"]),
            "support_id": self.split["support_id"],
            "steps_requested": int(self.config.steps),
            "steps_executed": int(self.step),
            "resumed_from_step": resumed_from,
            "elapsed_seconds": float(elapsed),
            "steps_per_second": (float(self.step / elapsed) if elapsed > 0 else None),
            "checkpoints": [path.name for path in self._checkpoints],
            "manifest_path": str(run_dir / MANIFEST_NAME),
            "metrics_path": str(run_dir / "metrics.jsonl"),
            "max_source_attempts": self.max_source_attempts,
            "source_rejections": len(self.source_rejections),
        }
        return summary


# ---------------------------------------------------------------------------
# atomic artifact helpers (independent implementation of the prototype's idea)
# ---------------------------------------------------------------------------


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def _atomic_publish(payload, destination):
    """Serialise to a same-directory temp file, then hard-link into place.

    The hard link never replaces an existing file, so a failed or interrupted
    serialisation leaves no partial final checkpoint and an existing numbered
    checkpoint (or any user artifact) is never overwritten.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=destination.name + ".", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# top-level entry point
# ---------------------------------------------------------------------------


def train(config):
    """Run one real-patient SSL-ALPNet training (or benchmark) job."""
    with ssl_execution_context(config.execution_policy):
        return _train_locked(config)


def _train_locked(config):
    """Body of :func:`train`, already inside the scoped SSL execution policy."""
    from .data import ChaosVolumes  # local import keeps module import light

    if config.weights is None:
        raise ValueError("--weights is required for a real training run (COCO checkpoint path)")
    weights = Path(config.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"COCO checkpoint not found: {weights}")

    device = resolve_device(config.device)
    # Runtime checks precede source initialization and RNG reseeding.
    require_ssl_execution_policy(config.execution_policy, device)
    # Seed before the encoder factory runs so the reference model's random
    # initialisation is reproducible from ``--seed`` alone; ``run()`` reseeds again
    # for a non-resumed run and restores the checkpoint RNG on resume.
    _augment.reseed(config.seed)
    torch.set_num_threads(1)
    volumes = ChaosVolumes(config.processed)
    split = patient_split(volumes.patient_ids, config.fold)
    train_classes, test_classes = (group_classes(config.group) if config.novel_class is None
                                   else leave_one_organ_classes(config.novel_class))
    model = build_model(str(weights), device)
    controller = SSLController(
        config, model, volumes, split=split, train_classes=train_classes,
        test_classes=test_classes, device=device,
    )
    return controller.run()
