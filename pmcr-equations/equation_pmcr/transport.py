"""Entropic optimal transport for PMCR Eqs. (6)-(8).

Two objective conventions are exposed explicitly:

``entropy_sign="printed-positive"``
    The literal paper display::

        <C, T> + mu * phi(T),      phi(T) = -sum_ij T_ij log T_ij.

    On the transport polytope this objective is concave in ``T``.  A concave
    function attains its global minimum at an extreme point.  For 2x2 problems
    the feasible set is a one-dimensional segment, so its extreme points are
    exactly the two interval endpoints.  ``exact_literal_2x2`` evaluates both
    endpoints and returns the lower objective (ties deterministically choose
    the lower endpoint).  This is endpoint enumeration, *not* linear
    programming: an LP does not solve a concave objective.

``entropy_sign="standard-negative"``
    The conventional convex entropic-OT objective::

        <C, T> - mu * phi(T) = <C, T> + mu * sum_ij T_ij log T_ij.

    ``log_sinkhorn`` minimizes this objective with log-domain Sinkhorn
    scalings.  The kernel is ``exp(-C / mu)``; ``mu`` is used exactly as
    supplied (no annealing and no hidden rescaling).

The literal full-size (16x16) exact problem is deliberately unsupported for
non-uniform marginals.  The assignment theorem (vertices are permutations)
applies only to the *exactly uniform* case, i.e. the Birkhoff polytope.  For
non-uniform marginals the polytope has different vertices, so there is no
uniform assignment shortcut and no LP for the concave objective.  Callers that
need the literal printed objective at S=16 with non-uniform marginals must use
an external certified solver; callers that want standard entropic OT should
use ``log_sinkhorn``.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

__all__ = [
    "entropy_transport_objective",
    "log_sinkhorn",
    "exact_literal_2x2",
    "exact_literal_transport",
    "literal_uniform_assignment",
    "printed_positive_transport",
    "transport_capabilities",
    "require_transport_capability",
    "transport_identity",
    "transport_fixed_detach",
]

EntropySign = Literal["printed-positive", "standard-negative"]


def _validate_marginal(
    marginal: Tensor,
    *,
    name: str,
    length: int,
    strict_positive: bool,
    sum_atol: float | None = None,
) -> None:
    if not isinstance(marginal, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(marginal).__name__}")
    if marginal.dim() != 1 or marginal.shape[0] != length:
        raise ValueError(
            f"{name} must be 1-D with shape [{length}], got {tuple(marginal.shape)}"
        )
    if not torch.is_floating_point(marginal):
        raise ValueError(f"{name} must be a floating point tensor")
    if not bool(torch.isfinite(marginal).all()):
        raise ValueError(f"{name} contains non-finite values")
    if bool((marginal < 0).any()):
        raise ValueError(f"{name} must be non-negative")
    if strict_positive and not bool((marginal > 0).all()):
        raise ValueError(f"{name} must be strictly positive")
    total = marginal.detach().to(torch.float64).sum().item()
    if sum_atol is None:
        # Legitimate float32 softmax sums can drift by ~1e-7.  This is only a
        # validation allowance; the actual row/col values are never
        # renormalized, so a genuine row/col mass mismatch still fails the
        # solver's explicit convergence gate.
        if marginal.dtype == torch.float64:
            sum_atol = 1e-8
        elif marginal.dtype == torch.float32:
            sum_atol = 1e-6
        else:
            sum_atol = 1e-3
    if abs(total - 1.0) > sum_atol:
        raise ValueError(f"{name} must sum to 1, got {total!r}")


def _validate_cost_and_plan(cost: Tensor, transport: Tensor) -> None:
    for name, tensor in (("cost", cost), ("transport", transport)):
        if not isinstance(tensor, Tensor):
            raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dim() != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}")
        if tensor.shape[0] == 0 or tensor.shape[1] == 0:
            raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}")
        if not torch.is_floating_point(tensor):
            raise ValueError(f"{name} must be a floating point tensor")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values")
    if cost.shape != transport.shape:
        raise ValueError(
            f"cost and transport must have the same shape, got "
            f"{tuple(cost.shape)} and {tuple(transport.shape)}"
        )
    if cost.dtype != transport.dtype or cost.device != transport.device:
        raise ValueError("cost and transport must share dtype and device")


def entropy_transport_objective(
    cost: Tensor,
    transport: Tensor,
    mu: float,
    *,
    entropy_sign: EntropySign = "printed-positive",
) -> Tensor:
    """Evaluate Eq. (6) with an explicit entropy sign convention.

    ``printed-positive`` is the literal display:
    ``<cost, T> + mu * (-sum T log T)``.
    ``standard-negative`` is the standard convex convention:
    ``<cost, T> - mu * (-sum T log T)``.

    ``0 log 0`` contributes zero via ``torch.special.xlogy``.  No marginal
    constraints are enforced here; this is only the scalar objective.
    """
    _validate_cost_and_plan(cost, transport)
    if bool((transport < 0).any()):
        raise ValueError("transport must be non-negative")
    if entropy_sign not in ("printed-positive", "standard-negative"):
        raise ValueError(
            "entropy_sign must be 'printed-positive' or 'standard-negative', "
            f"got {entropy_sign!r}"
        )
    try:
        mu_value = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mu must be a finite non-negative number, got {mu!r}") from exc
    if not math.isfinite(mu_value) or mu_value < 0.0:
        raise ValueError(f"mu must be finite and >= 0, got {mu!r}")

    linear = (cost * transport).sum()
    # xlogy(0, 0) == 0, which is the entropic 0 log 0 convention.
    entropy = -torch.special.xlogy(transport, transport).sum()
    if entropy_sign == "printed-positive":
        return linear + mu_value * entropy
    return linear - mu_value * entropy


def log_sinkhorn(
    cost: Tensor,
    row: Tensor,
    col: Tensor,
    mu: float,
    *,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> Tensor:
    """Minimize the standard-negative entropic OT objective (Eq. 6 corrected).

    The plan is computed by unrolled log-domain Sinkhorn iterations::

        f = log(row) - logsumexp_j((g_j - C_ij) / mu)
        g = log(col) - logsumexp_i((f_i - C_ij) / mu)
        T = exp(f_i + g_j - C_ij / mu)

    ``mu`` is used exactly as given.  Convergence is judged *only* by the
    absolute L1 marginal residuals, separately for rows and columns.  If both
    are <= ``tol`` the converged plan is returned; otherwise a ``RuntimeError``
    is raised.  There is no relative tolerance and no fallback rescaling.

    Args:
        cost: ``[m, n]`` finite floating cost matrix.
        row: ``[m]`` strictly positive probabilities summing to 1.
        col: ``[n]`` strictly positive probabilities summing to 1.
        mu: finite positive entropy regularization strength.
        max_iter: explicit iteration budget (>= 1).
        tol: explicit absolute L1 convergence gate (> 0).

    Returns:
        ``[m, n]`` transport plan in the dtype/device of ``cost``.  The
        computation is differentiable (unrolled) with respect to ``cost``,
        ``row``, and ``col``.
    """
    if not isinstance(cost, Tensor):
        raise ValueError(f"cost must be a torch.Tensor, got {type(cost).__name__}")
    if cost.dim() != 2 or cost.shape[0] == 0 or cost.shape[1] == 0:
        raise ValueError(f"cost must be a non-empty 2-D tensor, got {tuple(cost.shape)}")
    if not torch.is_floating_point(cost):
        raise ValueError("cost must be a floating point tensor")
    if not bool(torch.isfinite(cost).all()):
        raise ValueError("cost contains non-finite values")
    rows, cols = cost.shape
    _validate_marginal(row, name="row", length=rows, strict_positive=True)
    _validate_marginal(col, name="col", length=cols, strict_positive=True)
    try:
        mu_value = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mu must be a finite positive number, got {mu!r}") from exc
    if not math.isfinite(mu_value) or mu_value <= 0.0:
        raise ValueError(f"mu must be finite and > 0, got {mu!r}")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError(f"max_iter must be an int >= 1, got {max_iter!r}")
    try:
        tol_value = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tol must be a finite positive number, got {tol!r}") from exc
    if not math.isfinite(tol_value) or tol_value <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")

    work_cost = cost.to(torch.float64)
    device = work_cost.device
    row64 = row.to(device=device, dtype=torch.float64)
    col64 = col.to(device=device, dtype=torch.float64)
    log_kernel = -work_cost / mu_value
    if not bool(torch.isfinite(log_kernel).all()):
        raise ValueError("cost / mu is not representable as finite float64")

    log_row = torch.log(row64)
    log_col = torch.log(col64)
    f = torch.zeros(rows, dtype=torch.float64, device=device)
    g = torch.zeros(cols, dtype=torch.float64, device=device)

    last_row_l1 = math.inf
    last_col_l1 = math.inf
    for _ in range(max_iter):
        f = log_row - torch.logsumexp(log_kernel + g.unsqueeze(0), dim=1)
        g = log_col - torch.logsumexp(log_kernel + f.unsqueeze(1), dim=0)
        log_plan = f.unsqueeze(1) + g.unsqueeze(0) + log_kernel
        plan = torch.exp(log_plan)
        if not bool(torch.isfinite(plan).all()):
            raise ValueError("Sinkhorn produced a non-finite transport plan")
        row_l1 = (plan.sum(dim=1) - row64).abs().sum()
        col_l1 = (plan.sum(dim=0) - col64).abs().sum()
        last_row_l1 = row_l1.detach().item()
        last_col_l1 = col_l1.detach().item()
        if last_row_l1 <= tol_value and last_col_l1 <= tol_value:
            returned = plan.to(dtype=cost.dtype, device=cost.device)
            # The gate applies to the plan the caller actually receives.  A
            # float32 cast can lose the float64 convergence achieved above.
            returned64 = returned.to(torch.float64)
            cast_row_l1 = (returned64.sum(dim=1) - row64).abs().sum().detach().item()
            cast_col_l1 = (returned64.sum(dim=0) - col64).abs().sum().detach().item()
            if cast_row_l1 <= tol_value and cast_col_l1 <= tol_value:
                return returned
            raise RuntimeError(
                "Sinkhorn converged in float64 but the returned plan failed the "
                "explicit post-cast absolute L1 gate: "
                f"max_iter={max_iter}, tol={tol_value}, mu={mu_value}, "
                f"row L1 residual={cast_row_l1:.6g}, "
                f"col L1 residual={cast_col_l1:.6g}, dtype={cost.dtype}"
            )

    raise RuntimeError(
        "Sinkhorn did not converge within the explicit iteration budget: "
        f"max_iter={max_iter}, tol={tol_value}, mu={mu_value}, "
        f"row L1 residual={last_row_l1:.6g}, "
        f"col L1 residual={last_col_l1:.6g}"
    )


def _plan_2x2(row: Tensor, col: Tensor, t: Tensor) -> Tensor:
    r0 = row[0]
    c0 = col[0]
    top = torch.stack((t, r0 - t))
    bottom = torch.stack((c0 - t, 1.0 - r0 - c0 + t))
    return torch.stack((top, bottom))


def exact_literal_2x2(
    cost: Tensor,
    row: Tensor,
    col: Tensor,
    mu: float,
    *,
    entropy_sign: EntropySign = "printed-positive",
) -> Tensor:
    """Globally minimize the literal printed Eq. (6) for a 2x2 problem.

    With ``phi(T) = -sum T log T``, the printed objective
    ``<C,T> + mu*phi(T)`` is concave on the feasible segment.  Its global
    minimum therefore lies at one of the two endpoints of that segment.  Both
    endpoints are evaluated with ``entropy_transport_objective``; exact ties
    deterministically choose the lower endpoint (smaller ``T[0,0]``).

    This routine intentionally supports only the 2x2 case.  It does not claim
    that an LP solves the concave objective, and it does not support the full
    S=16 literal problem (see ``exact_literal_transport``).

    Differentiability: the returned plan is assembled from the selected
    endpoint's closed form, so gradients with respect to ``row`` and ``col``
    are piecewise differentiable (and are subgradients at active-set kinks).
    The endpoint *selection* is piecewise constant; the value at a tie is not
    differentiated through the branch.  If the plan is deliberately detached
    by ``transport_fixed_detach``, gradients through the plan are zero by
    design (the "fixed plan" derivative issue).
    """
    _validate_cost_and_plan(cost, cost)
    if tuple(cost.shape) != (2, 2):
        raise ValueError(
            f"exact_literal_2x2 requires a 2x2 cost, got {tuple(cost.shape)}"
        )
    _validate_marginal(row, name="row", length=2, strict_positive=True)
    _validate_marginal(col, name="col", length=2, strict_positive=True)
    try:
        mu_value = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mu must be a finite non-negative number, got {mu!r}") from exc
    if not math.isfinite(mu_value) or mu_value < 0.0:
        raise ValueError(f"mu must be finite and >= 0, got {mu!r}")
    if entropy_sign != "printed-positive":
        raise ValueError(
            "exact_literal_2x2 only implements the literal printed-positive "
            "concave objective; use log_sinkhorn for standard-negative"
        )

    row = row.to(dtype=cost.dtype, device=cost.device)
    col = col.to(dtype=cost.dtype, device=cost.device)
    r0 = row[0]
    c0 = col[0]
    lower = torch.maximum(torch.zeros_like(r0), r0 + c0 - 1.0)
    upper = torch.minimum(r0, c0)
    if bool((lower > upper).item()):
        raise ValueError("marginals admit no feasible 2x2 transport plan")

    plan_lower = _plan_2x2(row, col, lower).clamp_min(0.0)
    plan_upper = _plan_2x2(row, col, upper).clamp_min(0.0)
    objective_lower = entropy_transport_objective(
        cost, plan_lower, mu_value, entropy_sign="printed-positive"
    )
    objective_upper = entropy_transport_objective(
        cost, plan_upper, mu_value, entropy_sign="printed-positive"
    )

    # Strict less-than means exact ties choose the lower endpoint.
    if bool((objective_upper < objective_lower).item()):
        plan = plan_upper
    else:
        plan = plan_lower

    if not bool(torch.isfinite(plan).all()) or bool((plan < 0).any()):
        raise ValueError("exact 2x2 endpoint plan is not a finite non-negative plan")
    row_residual = (plan.sum(dim=1) - row).abs().sum().item()
    col_residual = (plan.sum(dim=0) - col).abs().sum().item()
    if row_residual > 1e-10 or col_residual > 1e-10:
        raise RuntimeError(
            "exact 2x2 endpoint plan failed absolute L1 marginals: "
            f"row={row_residual:.3g}, col={col_residual:.3g}"
        )
    return plan


def exact_literal_transport(
    cost: Tensor,
    row: Tensor,
    col: Tensor,
    mu: float,
    *,
    entropy_sign: EntropySign = "printed-positive",
) -> Tensor:
    """Solver-protocol wrapper for the literal Eq. (6) exact 2x2 oracle.

    The literal printed objective is concave in ``T``.  A full S=16 problem
    with non-uniform marginals would require minimizing a concave function
    over the non-Birkhoff transport polytope; that is not an assignment
    problem and is explicitly unsupported here.  The Birkhoff/assignment
    shortcut applies only to exactly uniform marginals.  Only the 2x2
    one-dimensional feasible segment is handled by endpoint enumeration.
    """
    if not isinstance(cost, Tensor):
        raise ValueError(f"cost must be a torch.Tensor, got {type(cost).__name__}")
    if tuple(cost.shape) != (2, 2):
        raise NotImplementedError(
            "The literal printed Eq. (6) objective is concave in T; only the "
            "2x2 endpoint-enumeration oracle is supported.  The full S=16 "
            "non-uniform literal problem is unsupported and is not solved by "
            "an LP or by the uniform Birkhoff assignment theorem.  Use "
            "log_sinkhorn for the standard-negative 16x16 problem, or supply "
            "an external certified solver."
        )
    return exact_literal_2x2(cost, row, col, mu, entropy_sign=entropy_sign)


def _is_exact_uniform(row: Tensor, col: Tensor, size: int) -> bool:
    expected_row = torch.full_like(row, 1.0 / size)
    expected_col = torch.full_like(col, 1.0 / size)
    return torch.equal(row, expected_row) and torch.equal(col, expected_col)


def literal_uniform_assignment(
    cost: Tensor,
    row: Tensor,
    col: Tensor,
    mu: float,
) -> Tensor:
    """Certified literal Eq. (6) minimum for exactly uniform marginals.

    If ``row == col == 1/S`` exactly, every vertex of the transport polytope
    is a permutation matrix divided by ``S``.  For every such vertex the
    printed entropy is constant::

        phi(P/S) = -sum_{i} (1/S) log(1/S) = log(S).

    Hence the printed objective reduces to ``<C, P/S> + mu*log(S)``, and
    ``scipy.optimize.linear_sum_assignment`` certifies the global minimum by
    solving the assignment problem on ``cost``.  This is the **only** general
    literal printed case supported here; it is not a claim that an LP solves
    the non-uniform concave problem.

    Uniformity is checked with ``torch.equal`` against ``torch.full_like``.
    No approximate check and no automatic normalization/fallback is used.  A
    non-uniform or non-square problem is rejected explicitly (the router
    ``printed_positive_transport`` raises ``NotImplementedError`` for the
    unsupported non-uniform S>2 case).

    Derivative semantics: the assignment is a piecewise-constant function of
    ``cost`` (and the marginals are fixed), so the returned plan is detached
    and has no gradient.  This is a fixed-plan oracle; do not advertise an
    unrolled gradient for it.  If multiple permutations are optimal, scipy's
    deterministic implementation selects one, but no lexicographic tie-break
    is promised here.
    """
    _validate_cost_and_plan(cost, cost)
    if cost.shape[0] != cost.shape[1]:
        raise ValueError(
            f"literal_uniform_assignment requires a square cost, got {tuple(cost.shape)}"
        )
    size = cost.shape[0]
    _validate_marginal(row, name="row", length=size, strict_positive=True)
    _validate_marginal(col, name="col", length=size, strict_positive=True)
    if not _is_exact_uniform(row, col, size):
        raise ValueError(
            "literal_uniform_assignment requires exactly uniform marginals "
            f"row == col == 1/{size} (torch.equal); refusing to normalize or "
            "fall back to a uniform problem"
        )
    try:
        mu_value = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mu must be a finite non-negative number, got {mu!r}") from exc
    if not math.isfinite(mu_value) or mu_value < 0.0:
        raise ValueError(f"mu must be finite and >= 0, got {mu!r}")

    cost_np = cost.detach().to(torch.float64).cpu().numpy()
    _rows, cols = linear_sum_assignment(cost_np)
    plan = torch.zeros(
        (size, size), dtype=cost.dtype, device=cost.device
    )
    row_index = torch.arange(size, device=cost.device)
    col_index = torch.as_tensor(cols, dtype=torch.long, device=cost.device)
    plan[row_index, col_index] = 1.0 / size
    if not bool(torch.isfinite(plan).all()) or bool((plan < 0).any()):
        raise RuntimeError("assignment produced a non-finite or negative plan")
    # Explicitly detached: fixed-plan semantics, no unrolled solver gradient.
    return plan.detach()


def printed_positive_transport(
    cost: Tensor,
    row: Tensor,
    col: Tensor,
    mu: float,
) -> Tensor:
    """Registry-facing adapter for the supported literal printed cases.

    Supported geometries are (a) exactly uniform square marginals, handled by
    ``literal_uniform_assignment``, and (b) any 2x2 unit marginals, handled by
    ``exact_literal_2x2`` endpoint enumeration.  Every other geometry raises
    ``NotImplementedError``.  In particular, non-uniform S>2 marginals are
    never normalized into a uniform problem and never silently delegated.
    """
    _validate_cost_and_plan(cost, cost)
    size = cost.shape[0]
    if cost.shape[1] != size:
        raise NotImplementedError(
            "literal printed Eq. (6) requires a square problem; "
            f"got {tuple(cost.shape)}.  No normalization to square/uniform is performed."
        )
    _validate_marginal(row, name="row", length=size, strict_positive=True)
    _validate_marginal(col, name="col", length=size, strict_positive=True)
    if size == 2:
        return exact_literal_2x2(cost, row, col, mu)
    if _is_exact_uniform(row, col, size):
        return literal_uniform_assignment(cost, row, col, mu)
    raise NotImplementedError(
        "The literal printed Eq. (6) objective is concave in T. Exact support "
        "is limited to exactly uniform square marginals (assignment) and 2x2 "
        "endpoint enumeration. Non-uniform S>2 problems are unsupported; no "
        "LP solves this concave objective and no uniform fallback is applied."
    )


_TRANSPORT_CAPABILITIES = {
    "standard-sinkhorn": {
        "supported": True,
        "gradient_modes": ("unrolled", "fixed-plan"),
        "notes": (
            "General rectangular/square strictly positive unit marginals. "
            "log_sinkhorn is fully unrolled; fixed-plan means the loss-side "
            "hook detaches the plan."
        ),
    },
    "printed-positive": {
        "supported": True,
        "gradient_modes": ("fixed-plan",),
        "notes": (
            "Exactly uniform square marginals (assignment oracle) or 2x2 "
            "non-uniform endpoint oracle only. Fixed-plan only: no unrolled "
            "gradient claim. Non-uniform S>2 is unsupported."
        ),
    },
    "printed-positive-uniform-assignment": {
        "supported": True,
        "gradient_modes": ("fixed-plan",),
        "notes": "Exactly uniform SxS marginals only; scipy assignment; detached plan.",
    },
    "printed-positive-2x2": {
        "supported": True,
        "gradient_modes": ("fixed-plan",),
        "notes": "Non-uniform 2x2 endpoint enumeration; selected endpoint is piecewise.",
    },
    "printed-positive-general": {
        "supported": False,
        "gradient_modes": (),
        "notes": (
            "Non-uniform S>2 literal printed Eq. (6) is concave over the "
            "non-Birkhoff transport polytope; unsupported and not an LP. The "
            "Birkhoff/assignment theorem covers only exactly uniform "
            "marginals. No fallback to uniform marginals."
        ),
    },
}


def transport_capabilities() -> dict:
    """Report supported solver/gradient combinations for the main registry."""
    return {
        name: {
            "supported": entry["supported"],
            "gradient_modes": tuple(entry["gradient_modes"]),
            "notes": entry["notes"],
        }
        for name, entry in _TRANSPORT_CAPABILITIES.items()
    }


def require_transport_capability(solver: str, gradient_mode: str) -> None:
    """Fail closed unless ``solver`` supports ``gradient_mode``.

    In particular, requesting ``unrolled`` for any printed-positive solver "
    "raises immediately instead of returning a zero-gradient fixed plan while "
    "claiming an unrolled capability.
    """
    if solver not in _TRANSPORT_CAPABILITIES:
        raise ValueError(
            f"unknown transport solver {solver!r}; supported names are "
            f"{sorted(_TRANSPORT_CAPABILITIES)}"
        )
    entry = _TRANSPORT_CAPABILITIES[solver]
    if not entry["supported"]:
        raise NotImplementedError(
            f"transport solver {solver!r} is unsupported: {entry['notes']}"
        )
    if gradient_mode not in entry["gradient_modes"]:
        raise ValueError(
            f"transport solver {solver!r} does not support gradient_mode "
            f"{gradient_mode!r}; supported modes are {entry['gradient_modes']}"
        )


def transport_identity(plan: Tensor) -> Tensor:
    """Loss-side transport hook: use the solver plan unchanged."""
    if not isinstance(plan, Tensor):
        raise ValueError(f"plan must be a torch.Tensor, got {type(plan).__name__}")
    return plan


def transport_fixed_detach(plan: Tensor) -> Tensor:
    """Loss-side transport hook: treat the plan as a fixed (detached) target."""
    if not isinstance(plan, Tensor):
        raise ValueError(f"plan must be a torch.Tensor, got {type(plan).__name__}")
    return plan.detach()
