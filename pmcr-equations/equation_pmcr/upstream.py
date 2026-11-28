"""Load the pinned author SSL-ALPNet code without vendoring or editing it.

Provenance
----------
Upstream: ``pmcr-equations/upstream/ssl-alpnet`` at commit
``a3029d82768678982a57b3b09158f3ce3ded6b51``.  The files that matter here are
``models/grid_proto_fewshot.py`` (author ``FewShotSeg`` and alignment loss),
``models/alpmodule.py`` (author ``MultiProtoAsConv`` grid/global prototypes),
and ``models/backbone/torchvision_backbones.py`` (author DeepLab encoder).

The source is executed in the isolated package ``_pmcr_ssl_alpnet``.  Nothing
in ``sys.modules['torch']`` or ``sys.modules['torchvision']`` is replaced.  The
three source transforms are exact, count-guarded, and recorded in the manifest
returned with every load:

1. ``alpmodule.py``: remove the unused ``import matplotlib.pyplot as plt``
   (matplotlib is not installed and the module never uses it).
2. ``alpmodule.py``: replace ``torch.ones_like(x_norm).cuda()`` with
   ``torch.ones_like(x_norm)``.  ``ones_like`` already follows the input device;
   the clamp and epsilon are unchanged.
3. ``torchvision_backbones.py``: replace the removed legacy
   ``deeplabv3_resnet101(pretrained=...)`` line with ``_pmcr_build_deeplab``.
   The local builder always constructs with ``weights=None`` and
   ``weights_backbone=None`` (never downloads), ``num_classes=21`` and
   ``aux_loss=True`` so the COCO ``classifier``/``aux_classifier`` keys can be
   loaded strictly.  COCO initialization requires an explicit local checkpoint
   and SHA-256; a missing file, hash mismatch, or load failure is an error, with
   no download or random fallback.  ``coco_init=False`` is explicitly random.
"""

from __future__ import annotations

import hashlib
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

__all__ = [
    "PIN",
    "UPSTREAM_ROOT",
    "EXPECTED_SHA256",
    "SOURCE_TRANSFORMS",
    "UpstreamSource",
    "load_upstream",
    "_build_deeplab",
    "_upstream_baseline",
]

PIN = "a3029d82768678982a57b3b09158f3ce3ded6b51"
UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream" / "ssl-alpnet"
PACKAGE = "_pmcr_ssl_alpnet"

EXPECTED_SHA256 = {
    "models/grid_proto_fewshot.py": "91617fab056a8d184843cf735bd240198ac2cc02865ae318895e168ebf3f5708",
    "models/alpmodule.py": "d4af49543cedc737aff74f95f4fcf4a4edde4c1fce543058a2c03ffc38f447ec",
    "models/backbone/torchvision_backbones.py": "59cd057a05493c9ab738ded68d74cea1cbe5b74d0c379bea4a5b478b7b36b882",
}

SOURCE_TRANSFORMS: dict[str, tuple[tuple[str, str], ...]] = {
    "models/alpmodule.py": (
        ("import matplotlib.pyplot as plt\n", ""),
        ("torch.ones_like(x_norm).cuda()", "torch.ones_like(x_norm)"),
    ),
    "models/backbone/torchvision_backbones.py": (
        (
            "        _model = torchvision.models.segmentation.deeplabv3_resnet101(pretrained=use_coco_init, progress=True, num_classes=21, aux_loss=None)",
            "        _model = _pmcr_build_deeplab(use_coco_init)",
        ),
    ),
    "models/grid_proto_fewshot.py": (),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> bytes:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.PIPE
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"cannot verify upstream git state at {root}: {exc}") from exc


def _verify_sources(root: Path) -> dict[str, Any]:
    head = _git(root, "rev-parse", "HEAD").decode().strip()
    if head != PIN:
        raise RuntimeError(f"upstream HEAD is {head}, expected pinned {PIN}")
    status = _git(root, "status", "--porcelain").decode()
    if status.strip():
        raise RuntimeError(f"upstream checkout is dirty; refusing to load:\n{status}")

    files: dict[str, Any] = {}
    for rel, expected in EXPECTED_SHA256.items():
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"missing upstream source file: {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"upstream source hash mismatch for {rel}: {actual} != {expected}"
            )
        blob = _git(root, "show", f"{PIN}:{rel}")
        blob_hash = _sha256_bytes(blob)
        if blob_hash != expected:
            raise RuntimeError(
                f"git blob at pinned commit hashes to {blob_hash}, expected {expected}"
            )
        adapted = _apply_transforms(rel, path.read_text())
        files[rel] = {
            "sha256": actual,
            "expected_sha256": expected,
            "git_blob_sha256": blob_hash,
            "adapted_sha256": _sha256_bytes(adapted.encode()),
            "transforms": [
                {"old": old, "new": new} for old, new in SOURCE_TRANSFORMS[rel]
            ],
        }
    return {
        "pin": PIN,
        "root": str(root),
        "git_head": head,
        "git_status_clean": True,
        "files": files,
        "semantic_parity": {
            "author_forward": "unaltered",
            "author_classifier": "unaltered",
            "author_alignment": "unaltered",
            "alpmodule_cuda_clamp": "device-preserving port; CPU-equivalent, not source-identical on CUDA",
            "matplotlib_import": "explicit source-line removal in isolated namespace; no global stub",
            "deeplab_constructor": "local no-download builder replacing removed legacy call",
        },
    }


def _apply_transforms(rel: str, raw: str) -> str:
    text = raw
    for old, new in SOURCE_TRANSFORMS[rel]:
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"source transform for {rel} matched {count} times, expected exactly 1: {old!r}"
            )
        text = text.replace(old, new)
    return text


def _unconfigured_builder(use_coco_init: bool):
    raise RuntimeError(
        "the isolated upstream DeepLab builder was not configured; use "
        "_upstream_baseline(coco_weights=..., sha=...) or an explicit test factory"
    )


def _build_deeplab(
    use_coco_init: bool,
    weights_path: str | Path | None = None,
    expected_sha256: str | None = None,
    *,
    model_factory: Callable[..., Any] | None = None,
):
    """Construct the author's DeepLab without any download.

    ``model_factory`` exists only for contract tests; production calls use
    ``torchvision.models.segmentation.deeplabv3_resnet101``.  The returned model
    always has the 21-class classifier and the auxiliary classifier (aux_loss
    True), which is required for strict loading of canonical COCO weights.
    """
    if not isinstance(use_coco_init, bool):
        raise TypeError("use_coco_init must be a bool")
    if model_factory is None:
        from torchvision.models.segmentation import deeplabv3_resnet101

        model_factory = deeplabv3_resnet101
    model = model_factory(
        weights=None,
        weights_backbone=None,
        num_classes=21,
        aux_loss=True,
        progress=False,
    )
    if not use_coco_init:
        return model

    if weights_path is None or expected_sha256 is None:
        raise RuntimeError(
            "COCO initialization requires an explicit local weights path and SHA-256"
        )
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"COCO weights not found: {path}")
    actual = _sha256_file(path)
    if actual.lower() != str(expected_sha256).lower():
        raise RuntimeError(
            f"COCO weights SHA-256 mismatch for {path}: {actual} != {expected_sha256}"
        )
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "torch.load(weights_only=True) is required; refusing unsafe unpickle fallback"
        ) from exc
    if isinstance(loaded, dict):
        state = loaded.get("state_dict", loaded.get("model", loaded))
    else:
        state = loaded
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise RuntimeError(
            "strict canonical COCO state load failed (classifier/aux included); "
            "refusing to fall back to random initialization"
        ) from exc
    return model


@dataclass
class UpstreamSource:
    package: types.ModuleType
    models: types.ModuleType
    alpmodule: types.ModuleType
    backbones: types.ModuleType
    grid: types.ModuleType
    manifest: dict[str, Any]
    transformed_sources: dict[str, str] = field(repr=False)

    @property
    def FewShotSeg(self):
        return self.grid.FewShotSeg

    @property
    def MultiProtoAsConv(self):
        return self.alpmodule.MultiProtoAsConv

    @property
    def TVDeeplabRes101Encoder(self):
        return self.backbones.TVDeeplabRes101Encoder


def load_upstream(
    upstream_root: str | Path | None = None,
    *,
    verify_git: bool = True,
    builder: Callable[[bool], Any] | None = None,
) -> UpstreamSource:
    """Return a fresh isolated author package with hashes verified.

    A fresh namespace per call avoids sharing the builder function between
    models constructed with different weight files.  ``builder`` is captured by
    this namespace's ``_pmcr_build_deeplab`` global only.
    """
    root = Path(upstream_root) if upstream_root is not None else UPSTREAM_ROOT
    root = root.resolve()

    manifest = _verify_sources(root) if verify_git else {
        "pin": PIN,
        "root": str(root),
        "git_head": None,
        "git_status_clean": None,
        "files": {},
        "semantic_parity": {
            "author_forward": "unaltered",
            "author_classifier": "unaltered",
            "author_alignment": "unaltered",
        },
    }

    pkg = types.ModuleType(PACKAGE)
    pkg.__path__ = [str(root)]  # type: ignore[attr-defined]
    pkg.__package__ = PACKAGE
    pkg.__file__ = str(root)
    sys.modules[PACKAGE] = pkg

    models = types.ModuleType(f"{PACKAGE}.models")
    models.__path__ = [str(root / "models")]  # type: ignore[attr-defined]
    models.__package__ = f"{PACKAGE}.models"
    models.__file__ = str(root / "models" / "__init__.py")
    sys.modules[models.__name__] = models

    backbone = types.ModuleType(f"{PACKAGE}.models.backbone")
    backbone.__path__ = [str(root / "models" / "backbone")]  # type: ignore[attr-defined]
    backbone.__package__ = f"{PACKAGE}.models.backbone"
    backbone.__file__ = str(root / "models" / "backbone" / "__init__.py")
    sys.modules[backbone.__name__] = backbone

    backbone_module = types.ModuleType(
        f"{PACKAGE}.models.backbone.torchvision_backbones"
    )
    backbone_module.__package__ = backbone.__name__
    backbone_module.__file__ = str(
        root / "models" / "backbone" / "torchvision_backbones.py"
    )
    sys.modules[backbone_module.__name__] = backbone_module
    backbone.__dict__["torchvision_backbones"] = backbone_module

    transformed: dict[str, str] = {}

    def execute(module: types.ModuleType, rel: str, extra: dict[str, Any] | None = None):
        path = root / rel
        text = _apply_transforms(rel, path.read_text())
        transformed[rel] = text
        namespace = module.__dict__
        if extra:
            namespace.update(extra)
        exec(compile(text, str(path), "exec"), namespace)

    alpmodule = types.ModuleType(f"{PACKAGE}.models.alpmodule")
    alpmodule.__package__ = models.__name__
    alpmodule.__file__ = str(root / "models" / "alpmodule.py")
    sys.modules[alpmodule.__name__] = alpmodule
    execute(alpmodule, "models/alpmodule.py")

    backbone_module.__dict__["_pmcr_build_deeplab"] = builder or _unconfigured_builder
    execute(backbone_module, "models/backbone/torchvision_backbones.py")
    backbone.__dict__["TVDeeplabRes101Encoder"] = backbone_module.TVDeeplabRes101Encoder

    grid = types.ModuleType(f"{PACKAGE}.models.grid_proto_fewshot")
    grid.__package__ = models.__name__
    grid.__file__ = str(root / "models" / "grid_proto_fewshot.py")
    sys.modules[grid.__name__] = grid
    execute(grid, "models/grid_proto_fewshot.py")

    source = UpstreamSource(
        package=pkg,
        models=models,
        alpmodule=alpmodule,
        backbones=backbone_module,
        grid=grid,
        manifest=manifest,
        transformed_sources=transformed,
    )
    return source


def _safe_load_author_state(model: nn.Module, path: str | Path) -> None:
    """Strictly load a canonical author state dict with weights_only=True."""
    weights = Path(path)
    if not weights.is_file():
        raise FileNotFoundError(f"author state not found: {weights}")
    try:
        loaded = torch.load(weights, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "torch.load(weights_only=True) is required; refusing unsafe unpickle fallback"
        ) from exc
    state = (
        loaded.get("state_dict", loaded.get("model", loaded))
        if isinstance(loaded, dict)
        else loaded
    )
    model.load_state_dict(state, strict=True)


def _upstream_baseline(
    coco_weights: str | Path | None = None,
    sha: str | None = None,
    align: bool = False,
    coco_init: bool = True,
    *,
    encoder_factory: Callable[[], nn.Module] | None = None,
    upstream_root: str | Path | None = None,
    proto_grid_size: int = 8,
    feature_hw: int = 32,
    pretrained_path: str | Path | None = None,
    use_coco_init: bool | None = None,
):
    """Build an author ``FewShotSeg`` with the author encoder and classifier.

    ``encoder_factory`` is testing-only: it skips construction of the large
    DeepLab encoder and injects a tiny encoder while still using the author
    ``FewShotSeg.forward`` and author ``MultiProtoAsConv`` classifier.  It must
    never be used for a real COCO run.
    """
    if use_coco_init is not None:
        coco_init = use_coco_init
    if not isinstance(coco_init, bool):
        raise TypeError("coco_init must be a bool")
    source = load_upstream(upstream_root)
    if isinstance(feature_hw, (tuple, list)):
        if len(feature_hw) != 2:
            raise ValueError("feature_hw must be an int or a pair")
        feature_hw_pair = [int(feature_hw[0]), int(feature_hw[1])]
    else:
        feature_hw_pair = [int(feature_hw), int(feature_hw)]
    config = {
        "which_model": "dlfcn_res101",
        "use_coco_init": coco_init,
        "proto_grid_size": int(proto_grid_size),
        "feature_hw": feature_hw_pair,
        "cls_name": "grid_proto",
        "align": bool(align),
    }

    if encoder_factory is not None:
        model = object.__new__(source.FewShotSeg)
        nn.Module.__init__(model)
        model.pretrained_path = None
        model.config = config
        model.encoder = encoder_factory()
        model.get_cls()
        model.test_encoder_injected = True
    else:
        builder = lambda use_coco_init: _build_deeplab(use_coco_init, coco_weights, sha)
        source = load_upstream(upstream_root, builder=builder)
        model = source.FewShotSeg(
            in_channels=3, pretrained_path=None, cfg=config
        )

    if pretrained_path is not None:
        _safe_load_author_state(model, pretrained_path)
        model.pretrained_path = str(pretrained_path)

    model.upstream_manifest = source.manifest
    model.upstream_config = dict(config)
    return model
