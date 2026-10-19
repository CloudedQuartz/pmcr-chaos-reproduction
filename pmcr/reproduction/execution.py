"""Explicit, scoped numerical execution policy for supervised PMCR.

Legacy behavior remains unrecorded with respect to process-global flags. Strict
execution is opt-in, not an author-equivalence or cross-mode bitwise claim.
Contexts assume the harness's single-owner/no-concurrent-training discipline.
"""
from contextlib import contextmanager

import torch

LEGACY_EXECUTION_POLICY = "legacy-unrecorded-flags-v1"
STRICT_EXECUTION_POLICY = "strict-deterministic-composite-ce-v1"
COMPOSITE_CE = "composite-log-softmax-where-v1"
EXECUTION_POLICIES = (LEGACY_EXECUTION_POLICY, STRICT_EXECUTION_POLICY)


def validate_execution_policy(name: str) -> str:
    if name not in EXECUTION_POLICIES:
        raise ValueError(f"unsupported PMCR execution policy {name!r}")
    return name


def execution_policy_metadata(name: str) -> dict:
    validate_execution_policy(name)
    if name == LEGACY_EXECUTION_POLICY:
        return {"name": name, "ce_implementation": "native"}
    return {"name": name, "deterministic_algorithms": True, "warn_only": False,
            "ce_implementation": COMPOSITE_CE, "precision": "float32-float64-no-autocast"}


def validate_checkpoint_execution_policy(payload: dict, name: str) -> None:
    """Validate all execution identities without changing tensors or flags."""
    validate_execution_policy(name)
    saved = payload.get("config")
    if not isinstance(saved, dict):
        raise ValueError("checkpoint is missing its run configuration")
    if saved.get("execution_policy", LEGACY_EXECUTION_POLICY) != name:
        raise ValueError("checkpoint execution policy differs")
    recipe = payload.get("model_recipe")
    recipe = recipe if isinstance(recipe, dict) else {}
    if name == STRICT_EXECUTION_POLICY:
        expected = execution_policy_metadata(name)
        if payload.get("execution_policy") != expected or recipe.get("execution_policy") != expected:
            raise ValueError("strict execution-policy metadata missing or different")
    elif "execution_policy" in payload or "execution_policy" in recipe:
        raise ValueError("legacy configuration cannot consume strict execution metadata")


def require_execution_policy(name: str, device=None) -> None:
    validate_execution_policy(name)
    if name == LEGACY_EXECUTION_POLICY:
        return
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()):
        raise RuntimeError("strict PMCR execution requires deterministic algorithms with warn_only=False")
    if device is not None and torch.is_autocast_enabled(torch.device(device).type):
        raise RuntimeError("strict PMCR execution excludes autocast")


@contextmanager
def execution_context(name: str):
    """Scope opt-in flags; direct controllers verify rather than switch them."""
    validate_execution_policy(name)
    if name == LEGACY_EXECUTION_POLICY:
        yield
        return
    previous = (torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())
    primary = None
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        require_execution_policy(name)
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note(f"execution-policy restoration failed: {type(error).__name__}: {error}")
