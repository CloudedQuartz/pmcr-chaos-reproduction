"""Ground-truth PMCR fine-tuning stage (full reconstruction).

This module owns the *supervised* stage that follows SSL pre-training: real
support/query ground-truth episodes are drawn by
:class:`pmcr.reproduction.episodes.SupervisedEpisodes`, the shared ALPNet encoder
and classifier are fine-tuned with the reconstruction objective
(``CE/2 + 0.5 * L_be + 1.0 * Dice`` for the full arm), and class-relation memory
is updated only through the model's explicit ``update_memory`` hook after the
optimizer step.

Scope / ownership
-----------------

* The model factory, CLI wiring and the real PCM/CRR modules live elsewhere;
  this module only consumes the documented model contract
  (``forward(..., bank_class_id=..., compute_auxiliary=True)``,
  ``update_memory``, ``load_ssl_state_dict``, ``pcm_enabled``/``crr_enabled``)
  and imports the parent builder lazily.
* Deterministic, resumable state is captured as a full reconstruction
  checkpoint: model state (including CRR extra state), optimizer, scheduler,
  global and sampler RNG, the rolling augmented-episode hash and the immutable
  initial-source metadata.

Reconstruction departures (declared, not author ports)
------------------------------------------------------

* Legacy runs retain ``'rms_cosine'`` and their unclipped SGD convention.
  The separately versioned experimental recipe uses raw dots, cosine marginals,
  fresh-only value fan-in initialization and guarded globally clipped SGD.
* The new stage starts a *fresh* SGD + ``StepLR(1000, 0.95)`` optimiser at step
  0.  The SSL checkpoint's optimizer and RNG are deliberately not restored; only
  the shared encoder/classifier weights are transferred, and the teacher file is
  never modified.
* The rolling data hash chains the previous hex digest with a per-episode
  fingerprint that covers the CPU bytes of the support/query tensors, so a
  resumed run verifies the augmentation stream and not merely episode ids.
"""

from __future__ import annotations

import hashlib
import json
import math
import signal
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import augment as _augment
from .execution import (
    LEGACY_EXECUTION_POLICY,
    STRICT_EXECUTION_POLICY,
    execution_context,
    execution_policy_metadata,
    require_execution_policy,
    validate_checkpoint_execution_policy,
    validate_execution_policy,
)
from .losses import ablation_loss, full_pmcr_loss
from .protocol import ORGAN_CLASS_IDS, leave_one_organ_classes, patient_split
from .train import CHECKPOINT_FORMAT as SSL_CHECKPOINT_FORMAT
from .train import (
    MANIFEST_NAME,
    SCHEDULER_RECIPE,
    _atomic_publish,
    _dataset_sha256,
    _device_properties,
    _library_versions,
    _memory_bytes,
    _numpy_rng_payload,
    _restore_numpy_rng,
    _sha256_file,
    _write_json_atomic,
    build_optimizer,
    build_scheduler,
    capture_rng_state,
    resolve_device,
    restore_rng_state,
)

__all__ = [
    "PCM_NUMERICS",
    "LEGACY_RECIPE",
    "EXPERIMENTAL_RECIPE",
    "PMCR_CHECKPOINT_FORMAT",
    "PMCRConfig",
    "PMCRController",
    "model_recipe",
    "read_checkpoint",
    "train",
]

#: New-stage checkpoint format. ``train.CHECKPOINT_FORMAT`` is the *old* SSL format.
PMCR_CHECKPOINT_FORMAT = "pmcr-full-reconstruction-v1"
#: Pinned PCM numerics; the old ``'stabilized'`` mode is not selectable here.
PCM_NUMERICS = "rms_cosine"
#: Seed material of the rolling episode hash chain.
EPISODE_HASH_PREFIX = "pmcr-gt-episodes-v1"
#: Declared gradient convention recorded in (and checked by) every checkpoint.
GRADIENT_CONVENTION = "finite-check-before-step-no-clip"
LEGACY_RECIPE = "historical-rms-v1"
EXPERIMENTAL_RECIPE = "experimental-raw-cos-marginal-fanin-clip1-v1"
EXPERIMENTAL_PCM_NUMERICS = "raw_cosine_marginals"
EXPERIMENTAL_GRADIENT_CONVENTION = "finite-check-global-l2-clip1-before-sgd-step-guard0.1-v1"
CHECKPOINT_PREFIX = "checkpoint-"
METRICS_NAME = "metrics.jsonl"
ARMS = ("baseline", "pcm", "crr", "both")


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PMCRConfig:
    """One supervised PMCR reconstruction run over the real preprocessed volumes."""

    processed: str
    run_dir: str
    ssl_init: str | None = None
    weights: str | None = None
    fold: int = 0
    novel_class: int = 2
    setting: int = 1
    steps: int = 2000
    seed: int = 1234
    device: str = "xpu"
    arm: str = "both"
    dice_enabled: bool = True
    shots: int = 1
    resume: str | None = None
    snapshot_every: int = 100
    log_every: int = 100
    recipe: str = LEGACY_RECIPE
    execution_policy: str = LEGACY_EXECUTION_POLICY

    def __post_init__(self):
        validate_execution_policy(self.execution_policy)
        if self.recipe not in (LEGACY_RECIPE, EXPERIMENTAL_RECIPE):
            raise ValueError(f"unsupported PMCR recipe {self.recipe!r}")
        if (self.ssl_init is None) == (self.weights is None):
            raise ValueError(
                "exactly one of ssl_init (old SSL checkpoint) or weights (COCO "
                "encoder checkpoint) must be given; the initial source is always "
                "explicit, including when resuming"
            )
        if isinstance(self.fold, bool) or not isinstance(self.fold, int) or self.fold < 0:
            raise ValueError(f"fold must be a non-negative int, got {self.fold!r}")
        if isinstance(self.novel_class, bool) or self.novel_class not in ORGAN_CLASS_IDS:
            raise ValueError(
                f"novel_class must be one of {ORGAN_CLASS_IDS}, got {self.novel_class!r}"
            )
        if self.setting not in (1, 2, "setting1", "setting2"):
            raise ValueError(f"setting must be 1/2 (or 'setting1'/'setting2'), got {self.setting!r}")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 0:
            raise ValueError(f"steps must be a non-negative int, got {self.steps!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if not isinstance(self.dice_enabled, bool):
            raise TypeError(f"dice_enabled must be a bool, got {type(self.dice_enabled).__name__}")
        if isinstance(self.shots, bool) or not isinstance(self.shots, int) or self.shots < 1:
            raise ValueError(f"shots must be a positive int, got {self.shots!r}")
        if self.snapshot_every < 0 or self.log_every < 0:
            raise ValueError("snapshot_every/log_every must be >= 0")

    @property
    def setting_number(self) -> int:
        return 2 if self.setting in (2, "setting2") else 1

    @property
    def experimental(self) -> bool:
        return self.recipe == EXPERIMENTAL_RECIPE

    @property
    def pcm_numerics(self) -> str:
        return EXPERIMENTAL_PCM_NUMERICS if self.experimental else PCM_NUMERICS

    @property
    def gradient_convention(self) -> str:
        return EXPERIMENTAL_GRADIENT_CONVENTION if self.experimental else GRADIENT_CONVENTION

    @property
    def strict_execution(self) -> bool:
        return self.execution_policy == STRICT_EXECUTION_POLICY

    @property
    def ce_implementation(self) -> str:
        return execution_policy_metadata(self.execution_policy)["ce_implementation"]


# ---------------------------------------------------------------------------
# deterministic helpers
# ---------------------------------------------------------------------------


def _initial_episode_hash() -> str:
    return hashlib.sha256(EPISODE_HASH_PREFIX.encode("utf-8")).hexdigest()


def _sha256_tensor(tensor: torch.Tensor) -> str:
    array = tensor.detach().to("cpu").contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _episode_fingerprint(episode) -> str:
    """Content hash of one episode's *augmented* CPU tensors plus its provenance."""
    provenance = asdict(episode.provenance)
    payload = {
        "class_id": int(episode.class_id),
        "provenance": {key: provenance[key] for key in sorted(provenance)},
        "support_images": _sha256_tensor(episode.support_images),
        "support_masks": _sha256_tensor(episode.support_masks),
        "query_image": _sha256_tensor(episode.query_image),
        "query_mask": _sha256_tensor(episode.query_mask),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _roll_episode_hash(previous: str, fingerprint: str) -> str:
    return hashlib.sha256((previous + fingerprint).encode("utf-8")).hexdigest()


def _sampler_rng_sha256(rng) -> str:
    payload = _numpy_rng_payload(rng.get_state())
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _parent_model_recipe() -> dict:
    """Require the complete, JSON-serializable declared reconstruction recipe."""
    from .ablation_model import MODEL_RECIPE

    try:
        return json.loads(json.dumps(MODEL_RECIPE))
    except (TypeError, ValueError) as error:
        raise ValueError("the declared reconstruction recipe must be JSON-serializable") from error


def model_recipe(config: PMCRConfig) -> dict:
    """Pure declared recipe, shared by training and checkpoint evaluation."""
    recipe = _parent_model_recipe()
    recipe.update({
        "channels": 256, "pcm_numerics": config.pcm_numerics, "arm": config.arm,
        "pcm_enabled": config.arm in ("pcm", "both"),
        "crr_enabled": config.arm in ("crr", "both"),
        "dice_enabled": bool(config.dice_enabled), "shots": int(config.shots),
    })
    if config.experimental:
        recipe.update({
            "version": EXPERIMENTAL_RECIPE,
            "claim": "experimental-stabilization-not-author-implementation",
            "pcm_representation_policy": "raw-affinity-attention-enhancement-and-reference-dots",
            "pcm_marginals": "pixel-mean-channel-cosine-log-softmax-epsilon1e-6",
            "value_initialization": {"policy": "context-fanin-v1", "grid_tokens": 1024,
                                     "joint_tokens": 32, "fresh_only": True},
            "gradient_convention": config.gradient_convention,
            "gradient_max_norm": 1.0, "maximum_relative_sgd_update": 0.1,
        })
    if config.strict_execution:
        recipe["execution_policy"] = execution_policy_metadata(config.execution_policy)
    return recipe


def _build_sampler(config: PMCRConfig, volumes):
    """Construct the full GT sampler with an explicit support-shot count."""
    from .episodes import SupervisedEpisodes

    return SupervisedEpisodes(volumes, fold=config.fold, setting=config.setting,
                              seed=config.seed, novel_class=config.novel_class,
                              shots=config.shots)


def _default_model_factory(config: PMCRConfig, device: torch.device):
    """Build the real PMCR ALPNet for the configured initialisation source."""
    from .ablation_model import build_ablation_model
    from .model import COCOResNet101Encoder

    encoder = None
    if config.ssl_init is None:
        # NoSSL / COCO initialisation: the approved local COCO checkpoint feeds the
        # encoder; when ssl_init is used the encoder is architecture-only and the
        # shared weights are restored from the SSL checkpoint instead.
        encoder = COCOResNet101Encoder(weights_path=config.weights)
    return build_ablation_model(arm=config.arm, pcm_numerics=config.pcm_numerics,
                                device=device, encoder=encoder, seed=config.seed,
                                shots=config.shots)


def read_checkpoint(path):
    """Load a new-format PMCR checkpoint on the CPU; reject every other format."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != PMCR_CHECKPOINT_FORMAT:
        raise ValueError(
            f"unsupported checkpoint format {payload.get('format') if isinstance(payload, dict) else None!r}; "
            f"expected {PMCR_CHECKPOINT_FORMAT!r}"
        )
    if not isinstance(payload.get("model"), dict) or not payload["model"]:
        raise ValueError("PMCR checkpoint has no full model state_dict")
    if not isinstance(payload.get("config"), dict):
        raise ValueError("PMCR checkpoint has no run configuration")
    return payload


# ---------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------


def _canonical_split(split: object) -> dict:
    """Use the SSL/checkpoint list representation without changing patient IDs."""
    if (not isinstance(split, dict)
            or set(split) != {"train_ids", "query_ids", "support_id"}
            or not isinstance(split["train_ids"], (tuple, list))
            or not isinstance(split["query_ids"], (tuple, list))):
        raise ValueError("checkpoint patient split is malformed")
    return {"train_ids": list(split["train_ids"]),
            "query_ids": list(split["query_ids"]), "support_id": split["support_id"]}


class PMCRController:
    """Deterministic, resumable supervised PMCR training loop."""

    def __init__(self, config: PMCRConfig, model, volumes, sampler=None):
        self.config = config
        self.volumes = volumes
        self.device = resolve_device(config.device)
        require_execution_policy(config.execution_policy, self.device)
        self.model = model.to(self.device)
        self._require_execution()
        train_classes, test_classes = leave_one_organ_classes(config.novel_class)
        self.train_classes = tuple(int(value) for value in train_classes)
        self.test_classes = tuple(int(value) for value in test_classes)
        self.split = _canonical_split(patient_split(volumes.patient_ids, config.fold))
        self.sampler = sampler if sampler is not None else _build_sampler(config, volumes)
        self.optimizer = build_optimizer(self.model)
        self.scheduler = build_scheduler(self.optimizer, config.steps)
        self.step = 0
        self.episode_hash = _initial_episode_hash()
        self.source: dict | None = None
        self._interrupted = False
        self._checkpoints: list[Path] = []

    # -- protocol / recipes -------------------------------------------------

    @property
    def setting_number(self) -> int:
        return 2 if self.config.setting in (2, "setting2") else 1

    def _protocol_payload(self) -> dict:
        return {
            "fold": int(self.config.fold),
            "novel_class": int(self.config.novel_class),
            "setting": int(self.setting_number),
            "train_classes": list(self.train_classes),
            "test_classes": list(self.test_classes),
            "split": self.split,
        }

    def _require_execution(self) -> None:
        require_execution_policy(self.config.execution_policy, self.device)
        if self.config.strict_execution and any(
            parameter.dtype not in (torch.float32, torch.float64)
            for parameter in self.model.parameters()
        ):
            raise RuntimeError("strict PMCR execution supports only float32/float64 parameters")

    def _model_recipe(self) -> dict:
        self._require_execution()
        return model_recipe(self.config)

    def _source_path(self) -> Path:
        value = self.config.ssl_init if self.config.ssl_init is not None else self.config.weights
        if value is None:  # __post_init__ guarantees a source; keep the type total
            raise ValueError("a PMCR run always has exactly one initial source")
        return Path(value)

    def _source_sha(self) -> str:
        return _sha256_file(self._source_path())

    # -- initial source -----------------------------------------------------

    def _validate_ssl_source(self, payload: dict) -> None:
        if payload.get("format") != SSL_CHECKPOINT_FORMAT:
            raise ValueError(
                f"ssl_init is not an old SSL checkpoint ({payload.get('format')!r})"
            )
        saved = payload.get("config")
        if not isinstance(saved, dict):
            raise ValueError("ssl_init checkpoint is missing its run configuration")
        if int(saved.get("fold", -1)) != int(self.config.fold):
            raise ValueError("ssl_init fold does not match this run")
        saved_setting = 2 if saved.get("setting") in (2, "setting2") else 1
        if saved_setting != self.setting_number:
            raise ValueError("ssl_init setting does not match this run")
        if saved_setting == 2 and saved.get("novel_class") != self.config.novel_class:
            # Setting 2 SSL training excluded exactly the held-out organ; a legacy
            # group-based Setting 2 checkpoint cannot prove that and is rejected.
            raise ValueError(
                "ssl_init Setting 2 checkpoint must declare the same novel_class "
                "(legacy group-only Setting 2 checkpoints are rejected)"
            )
        if _canonical_split(payload.get("split")) != self.split:
            raise ValueError("ssl_init patient split does not match this run")
        if payload.get("dataset_manifest_sha256") != _dataset_sha256(self.config.processed):
            raise ValueError("ssl_init dataset manifest hash does not match this run")
        classes = payload.get("classes")
        if isinstance(classes, dict):
            for group in ("train", "test"):
                for class_id in classes.get(group, ()):
                    if int(class_id) not in ORGAN_CLASS_IDS:
                        raise ValueError(
                            f"ssl_init declared a non-semantic class {class_id!r}; "
                            "class 0 is inert and never a protocol class"
                        )
        # Setting 1 SSL pools all train labels, so its group/classes are not
        # constrained here beyond being semantic.

    def _initialize_source(self) -> None:
        self._require_execution()
        if self.config.ssl_init is not None:
            path = Path(self.config.ssl_init)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self._validate_ssl_source(payload)
            self.model.load_ssl_state_dict(payload["model"])
            saved = payload.get("config", {})
            self.source = {
                "kind": "ssl-init",
                "path": str(path),
                "sha256": _sha256_file(path),
                "global_step": int(payload.get("global_step", 0)),
                "setting": 2 if saved.get("setting") in (2, "setting2") else 1,
                "novel_class": saved.get("novel_class"),
                "coco_sha256": payload.get("coco_sha256"),
                "dataset_manifest_sha256": payload.get("dataset_manifest_sha256"),
            }
        else:
            if self.config.weights is None:  # __post_init__ guarantees a source
                raise ValueError("coco-init requires a weights path")
            path = Path(self.config.weights)
            digest = _sha256_file(path)
            self.source = {
                "kind": "coco-init",
                "path": str(path),
                "sha256": digest,
                "global_step": 0,
                "setting": self.setting_number,
                "novel_class": self.config.novel_class,
                "coco_sha256": digest,
                "dataset_manifest_sha256": _dataset_sha256(self.config.processed),
            }
        if self.config.experimental:
            from .pcm import RealPCM

            pcm = self.model.pcm
            if not isinstance(pcm, RealPCM) or pcm.numerics != self.config.pcm_numerics:
                raise ValueError("experimental initialization requires the declared real PCM mode")
            pcm.initialize_value_fanin_(grid_tokens=1024)

    # -- training step ------------------------------------------------------

    def train_step(self) -> dict:
        self._require_execution()
        episode = self.sampler.sample()
        fingerprint = _episode_fingerprint(episode)
        bank_class_id = int(episode.bank_class_id)
        device = self.device
        support = episode.support_images.to(device)
        support_mask = episode.support_masks.to(device)
        query = episode.query_image.to(device)
        query_mask = episode.query_mask.to(device)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(
            support, support_mask, query,
            bank_class_id=bank_class_id, compute_auxiliary=True,
        )
        if self.config.arm == "both" and self.config.dice_enabled:
            losses = full_pmcr_loss(outputs, query_mask,
                                    ce_implementation=self.config.ce_implementation)
        else:
            losses = ablation_loss(
                outputs, query_mask,
                pcm_enabled=bool(self.model.pcm_enabled),
                dice_enabled=bool(self.config.dice_enabled),
                ce_implementation=self.config.ce_implementation,
            )
        total = losses["total"]
        if not torch.isfinite(total):
            raise RuntimeError(f"non-finite PMCR loss at step {self.step + 1}")

        total.backward()
        optimization = None
        if self.config.experimental:
            from .optimization import clip_global_gradients, guard_sgd_step

            clipping = clip_global_gradients(self.model.parameters(), max_norm=1.0)
            if clipping["raw_norm"] <= 0:
                raise RuntimeError("experimental step has no nonzero gradient; no step taken")
            proposed = guard_sgd_step(self.optimizer, self.model.named_parameters(),
                                      max_relative_update=0.1)
            optimization = {"clipping": clipping, "proposed_sgd": proposed}
            grad_norm = clipping["raw_norm"]
        else:
            grad_norm_squared = 0.0
            for parameter in self.model.parameters():
                if parameter.grad is None:
                    continue
                if not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(
                        f"non-finite gradient at step {self.step + 1}; no step taken"
                    )
                grad_norm_squared += float(parameter.grad.detach().float().pow(2).sum())
            grad_norm = float(grad_norm_squared ** 0.5)

        self.optimizer.step()
        self.model.update_memory(bank_class_id, outputs)
        self.scheduler.step()
        self.step += 1
        self.episode_hash = _roll_episode_hash(self.episode_hash, fingerprint)

        record = {
            "step": int(self.step),
            "arm": self.config.arm,
            "total": float(total.detach()),
            "segmentation": float(losses["segmentation"].detach()),
            "pcm": float(losses["pcm"].detach()),
            "dice": float(losses["dice"].detach()),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "grad_norm": grad_norm,
            "bank_class_id": bank_class_id,
            "episode_hash": self.episode_hash,
            "provenance": asdict(episode.provenance),
            "device_memory_bytes": _memory_bytes(device),
        }
        if optimization is not None:
            record["optimization"] = optimization
        return record

    # -- run directory / manifest / metrics ---------------------------------

    def _prepare_run_dir(self, run_dir: Path) -> None:
        if run_dir.is_symlink():
            raise ValueError(f"run directory {run_dir} must not be a symlink")
        if self.config.resume is not None:
            if not run_dir.is_dir():
                raise FileNotFoundError(f"cannot resume: run directory {run_dir} does not exist")
            resume_path = Path(self.config.resume)
            if resume_path.is_symlink():
                raise ValueError(f"resume checkpoint {resume_path} must not be a symlink")
            return
        if run_dir.exists():
            if not run_dir.is_dir():
                raise FileExistsError(f"run path {run_dir} exists and is not a directory")
            if any(run_dir.iterdir()):
                raise FileExistsError(
                    f"refusing to write into existing non-empty run directory {run_dir}; "
                    "pass resume= to continue an existing run or choose a new run_dir"
                )
        run_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_metrics(self, run_dir: Path) -> None:
        path = run_dir / METRICS_NAME
        try:
            if self.config.resume is None:
                # Exclusive creation: a fresh owned run must not inherit a metrics file.
                with open(path, "x", encoding="utf-8"):
                    pass
            elif not path.exists():
                with open(path, "a", encoding="utf-8"):
                    pass
        except OSError as error:
            raise RuntimeError(f"cannot prepare metrics file {path}: {error}") from error

    def _manifest_payload(self, state, elapsed=None, resumed_from=None) -> dict:
        return {
            "kind": "pmcr-gt-reconstruction",
            "format": PMCR_CHECKPOINT_FORMAT,
            "state": state,
            "config": asdict(self.config),
            "source": self.source,
            "source_sha256": self._source_sha(),
            "protocol": self._protocol_payload(),
            "pcm_numerics": self.config.pcm_numerics,
            "model_recipe": self._model_recipe(),
            "gradient_convention": self.config.gradient_convention,
            "dataset_manifest_sha256": _dataset_sha256(self.config.processed),
            "versions": _library_versions(),
            "device": str(self.device),
            "device_properties": _device_properties(self.device),
            "steps_requested": int(self.config.steps),
            "steps_executed": int(self.step),
            "resumed_from_step": resumed_from,
            "elapsed_seconds": None if elapsed is None else float(elapsed),
            "steps_per_second": (
                None if elapsed in (None, 0.0)
                else float((self.step - (resumed_from or 0)) / elapsed)
            ),
            "episode_hash": self.episode_hash,
            "checkpoints": [path.name for path in self._checkpoints],
            "metrics_path": METRICS_NAME,
        }

    def _write_manifest(self, run_dir: Path, state, elapsed=None, resumed_from=None) -> dict:
        payload = self._manifest_payload(state, elapsed=elapsed, resumed_from=resumed_from)
        _write_json_atomic(run_dir / MANIFEST_NAME, payload)
        return payload

    def _log_metrics(self, run_dir: Path, record: dict) -> None:
        path = run_dir / METRICS_NAME
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError as error:
            raise RuntimeError(f"cannot append metrics to {path}: {error}") from error

    # -- checkpoints --------------------------------------------------------

    def _checkpoint_payload(self) -> dict:
        self._require_execution()
        payload: dict = {
            "kind": "pmcr-gt-reconstruction",
            "format": PMCR_CHECKPOINT_FORMAT,
            "global_step": int(self.step),
            "config": asdict(self.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler_last_epoch": int(self.scheduler.last_epoch),
            "scheduler_recipe": dict(SCHEDULER_RECIPE),
            "gradient_convention": self.config.gradient_convention,
            "rng": capture_rng_state(),
            "sampler_rng": _numpy_rng_payload(self.sampler.rng.get_state()),
            "episode_hash": self.episode_hash,
            "protocol": self._protocol_payload(),
            "model_recipe": self._model_recipe(),
            "pcm_numerics": self.config.pcm_numerics,
            "source": self.source,
            "source_sha256": self._source_sha(),
            "dataset_manifest_sha256": _dataset_sha256(self.config.processed),
            "torch_version": str(torch.__version__),
            "device": str(self.device),
            "device_properties": _device_properties(self.device),
        }
        if self.config.experimental:
            payload["scheduler"] = self.scheduler.state_dict()
        if self.config.strict_execution:
            payload["execution_policy"] = execution_policy_metadata(self.config.execution_policy)
        return payload

    def _snapshot(self, run_dir: Path) -> Path:
        path = run_dir / f"{CHECKPOINT_PREFIX}{self.step:08d}.pt"
        if path.exists():
            return path
        _atomic_publish(self._checkpoint_payload(), path)
        self._checkpoints.append(path)
        return path

    def _validate_experimental_scheduler(self, payload: dict) -> None:
        state = payload.get("scheduler")
        if not isinstance(state, dict) or set(state) != set(self.scheduler.state_dict()):
            raise ValueError("cannot resume: experimental scheduler state is missing or has a different schema")
        epoch, count = state["last_epoch"], state["_step_count"]
        if (type(epoch) is not int or type(count) is not int or count != epoch + 1
                or epoch != payload.get("scheduler_last_epoch") or epoch != payload.get("global_step")):
            raise ValueError("cannot resume: experimental scheduler progress differs")
        if state["step_size"] != 1000 or state["gamma"] != 0.95:
            raise ValueError("cannot resume: experimental scheduler recipe differs")
        for key in ("_is_initial", "_get_lr_called_within_step"):
            if type(state[key]) is not bool or state[key]:
                raise ValueError("cannot resume: scheduler was not saved between completed steps")
        optimizer = payload.get("optimizer")
        groups = optimizer.get("param_groups") if isinstance(optimizer, dict) else None
        if not isinstance(groups, list) or len(groups) != len(self.optimizer.param_groups):
            raise ValueError("cannot resume: optimizer group schema differs")
        for key in ("base_lrs", "_last_lr"):
            rates = state[key]
            if not isinstance(rates, list) or len(rates) != len(groups):
                raise ValueError("cannot resume: scheduler rate schema differs")
            for index, value in enumerate(rates):
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError("cannot resume: scheduler rate is invalid")
                field = "initial_lr" if key == "base_lrs" else "lr"
                if value != groups[index].get(field):
                    raise ValueError("cannot resume: scheduler and optimizer rates differ")
        # StepLR multiplies the previous Python-float rate at each milestone.
        # A closed-form power can differ by an ULP and reject a valid checkpoint.
        expected_lr = 0.001
        for _ in range(epoch // 1000):
            expected_lr *= 0.95
        for group in groups:
            if (group.get("initial_lr") != 0.001 or group.get("lr") != expected_lr
                    or group.get("momentum") != 0.9 or group.get("weight_decay") != 0.0005
                    or group.get("dampening") != 0 or group.get("nesterov")
                    or group.get("maximize")):
                raise ValueError("cannot resume: experimental SGD policy differs")

    def _validate_resume(self, payload: dict) -> None:
        saved = payload.get("config")
        if not isinstance(saved, dict):
            raise ValueError("checkpoint is missing its run configuration")
        self._require_execution()
        validate_checkpoint_execution_policy(payload, self.config.execution_policy)
        expected = {
            "processed": self.config.processed,
            "fold": self.config.fold,
            "novel_class": self.config.novel_class,
            "seed": self.config.seed,
            "arm": self.config.arm,
            "dice_enabled": self.config.dice_enabled,
            "shots": self.config.shots,
            "ssl_init": self.config.ssl_init,
            "weights": self.config.weights,
            "setting": self.config.setting,
        }
        if saved.get("recipe", LEGACY_RECIPE) != self.config.recipe:
            raise ValueError("cannot resume: checkpoint experimental recipe differs")
        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(
                    f"cannot resume: checkpoint {key}={saved.get(key)!r} but this run "
                    f"requests {value!r}"
                )
        if payload.get("protocol") != self._protocol_payload():
            raise ValueError("cannot resume: checkpoint protocol classes/split do not match")
        if payload.get("dataset_manifest_sha256") != _dataset_sha256(self.config.processed):
            raise ValueError("cannot resume: dataset manifest hash differs from the checkpoint")
        if payload.get("source_sha256") != self._source_sha():
            raise ValueError("cannot resume: initial source hash differs from the checkpoint")
        if payload.get("scheduler_recipe") != SCHEDULER_RECIPE:
            raise ValueError("cannot resume: checkpoint scheduler recipe is not the pinned one")
        if payload.get("gradient_convention") != self.config.gradient_convention:
            raise ValueError("cannot resume: checkpoint gradient convention differs")
        if payload.get("pcm_numerics") != self.config.pcm_numerics:
            raise ValueError("cannot resume: checkpoint PCM numerics differ")
        if payload.get("model_recipe") != self._model_recipe():
            raise ValueError("cannot resume: checkpoint model recipe differs")
        if self.config.experimental:
            self._validate_experimental_scheduler(payload)
        if payload.get("episode_hash") is None:
            raise ValueError("cannot resume: checkpoint has no rolling episode hash")
        step = int(payload.get("global_step", -1))
        if step < 0 or step > self.config.steps:
            raise ValueError(
                f"cannot resume: checkpoint step {step} is outside [0, {self.config.steps}]"
            )

    def _restore(self, path: Path) -> int:
        payload = read_checkpoint(path)
        self._validate_resume(payload)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.config.experimental:
            self.scheduler.load_state_dict(payload["scheduler"])
        else:
            self.scheduler.last_epoch = int(payload["scheduler_last_epoch"])
        restore_rng_state(payload["rng"])
        _restore_numpy_rng(self.sampler.rng, payload["sampler_rng"])
        self.episode_hash = str(payload["episode_hash"])
        self.source = payload.get("source")
        self.step = int(payload["global_step"])
        return self.step

    # -- interruption -------------------------------------------------------

    @contextmanager
    def _sigint_guard(self):
        previous = signal.getsignal(signal.SIGINT)

        def handler(signum, frame):  # pragma: no cover - exercised via a real SIGINT
            self._interrupted = True

        signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)

    # -- run ----------------------------------------------------------------

    def run(self) -> dict:
        run_dir = Path(self.config.run_dir)
        self._prepare_run_dir(run_dir)
        self._prepare_metrics(run_dir)
        resumed_from = None
        if self.config.resume is None:
            self._initialize_source()
            self._write_manifest(run_dir, state="running")
            self._snapshot(run_dir)
        else:
            resumed_from = self._restore(Path(self.config.resume))

        start = time.monotonic()
        with self._sigint_guard():
            while self.step < self.config.steps:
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
        manifest = self._write_manifest(
            run_dir, state=state, elapsed=elapsed, resumed_from=resumed_from
        )
        return {
            "run_dir": str(run_dir),
            "state": state,
            "arm": self.config.arm,
            "dice_enabled": bool(self.config.dice_enabled),
            "shots": int(self.config.shots),
            "pcm_numerics": self.config.pcm_numerics,
            "fold": int(self.config.fold),
            "novel_class": int(self.config.novel_class),
            "setting": int(self.setting_number),
            "seed": int(self.config.seed),
            "device": str(self.device),
            "device_properties": manifest["device_properties"],
            "xpu_hard_executed": self.device.type == "xpu" and self.step > 0,
            "train_classes": list(self.train_classes),
            "test_classes": list(self.test_classes),
            "train_ids": list(self.split["train_ids"]),
            "query_ids": list(self.split["query_ids"]),
            "support_id": self.split["support_id"],
            "steps_requested": int(self.config.steps),
            "steps_executed": int(self.step),
            "resumed_from_step": resumed_from,
            "elapsed_seconds": float(elapsed),
            "steps_per_second": (
                float((self.step - (resumed_from or 0)) / elapsed) if elapsed > 0 else None
            ),
            "episode_hash": self.episode_hash,
            "sampler_rng_sha256": _sampler_rng_sha256(self.sampler.rng),
            "source_sha256": self._source_sha(),
            "source_kind": None if self.source is None else self.source.get("kind"),
            "checkpoints": [path.name for path in self._checkpoints],
            "manifest_path": str(run_dir / MANIFEST_NAME),
            "metrics_path": str(run_dir / METRICS_NAME),
        }


# ---------------------------------------------------------------------------
# top-level entry point
# ---------------------------------------------------------------------------


def train(config: PMCRConfig, *, model_factory=None, volumes=None, sampler=None) -> dict:
    """Run one supervised PMCR reconstruction stage.

    ``model_factory``/``volumes``/``sampler`` are injectable so CPU unit tests can
    use a tiny deterministic model without importing the real builder.
    """
    with execution_context(config.execution_policy):
        for name in ("ssl_init", "weights"):
            value = getattr(config, name)
            if value is not None and not Path(value).is_file():
                raise FileNotFoundError(f"{name} source not found: {value}")

        device = resolve_device(config.device)
        # Seed before the factory; resumed runs restore checkpoint RNG afterwards.
        _augment.reseed(config.seed)

        if volumes is None:
            from .data import ChaosVolumes

            volumes = ChaosVolumes(config.processed)
        if sampler is None:
            sampler = _build_sampler(config, volumes)
        if model_factory is None:
            model_factory = _default_model_factory

        model = model_factory(config, device)
        controller = PMCRController(config, model, volumes, sampler=sampler)
        return controller.run()
