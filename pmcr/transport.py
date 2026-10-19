"""Entropic optimal transport (log-domain Sinkhorn) for the PMCR prototype.

Pure torch, stdlib-only, CPU-first.  This module implements the transport plan
``T`` used by the prototype-level correlation match of the PMCR paper
(IEEE TMI 2024, Section III-B, Eqs. 6-8).

Problem solved
--------------
::

    T* = argmin_T  <T, cost> + epsilon * sum_ij T_ij * (log T_ij - 1)
         subject to  T @ 1 = row_marginal,  T.T @ 1 = col_marginal,  T >= 0

Choice (objective sign): the paper prints
``min <T, C> + mu * phi(T)`` with ``phi(T) = -sum T log T``, which as written
*penalizes* entropy and does not admit the standard scaling solution.  We
implement the conventional entropic optimal-transport objective
``<T, C> + epsilon * sum T (log T - 1)`` instead — this is the fix for the
printed sign inconsistency.  The extra ``-epsilon * sum T`` term is constant
under the marginal constraints (``sum T == 1``), so the optimality conditions
are exactly the familiar Sinkhorn scalings
``T_ij = exp(f_i + g_j - cost_ij / epsilon)``.

Method: subtract OT-invariant row/column cost potentials, then alternate
log-domain scalings with ``torch.logsumexp`` in float64.  This reduces overflow
and cancellation but cannot guarantee representability for arbitrary finite
inputs.  Every operation is a regular torch op (no in-place updates on the
graph), so the result is differentiable with respect to ``cost`` and to both
marginals; the returned plan uses the cost dtype.

Validation (raises ``ValueError``): ``cost`` must be a non-empty, finite,
2-D floating tensor; both marginals must be 1-D floating tensors of matching
length, finite, strictly positive and summing to 1 (within 1e-4);
``epsilon`` must be finite and > 0; ``iterations`` must be >= 1.

Nonfinite intermediates raise ``ValueError``.  Finite plans failing either
marginal check (atol=1e-4, rtol=1e-3, after output casting) raise ``RuntimeError``
for failure to converge within the iteration budget, not an arithmetic error.
Mathematically the optimum is strictly positive; floating-point exponentiation
or output casting can underflow entries to zero.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = ["log_sinkhorn"]

# Tolerance used when checking that a marginal really is a probability vector
# (float32 softmax sums drift by ~1e-6/1e-7).
_MARGINAL_SUM_TOL = 1e-4
_PLAN_ATOL = 1e-4
_PLAN_RTOL = 1e-3


def _check_marginal(name: str, marginal: Tensor, length: int) -> None:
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
    if not bool((marginal > 0).all()):
        raise ValueError(f"{name} must be strictly positive")
    total = marginal.sum().item()
    if abs(total - 1.0) > _MARGINAL_SUM_TOL:
        raise ValueError(f"{name} must sum to 1, got {total}")


def log_sinkhorn(
    cost: Tensor,
    row_marginal: Tensor,
    col_marginal: Tensor,
    epsilon: float = 0.1,
    iterations: int = 100,
) -> Tensor:
    """Compute an entropic optimal transport plan with log-domain Sinkhorn.

    Args:
        cost: ``Tensor[m, n]`` finite non-negative-or-negative real cost.
        row_marginal: ``Tensor[m]`` strictly positive probabilities summing to 1.
        col_marginal: ``Tensor[n]`` strictly positive probabilities summing to 1.
        epsilon: entropy regularization strength, must be > 0.  Smaller values
            give sharper (more deterministic) plans and need more iterations.
        iterations: number of alternating log-domain scaling updates (>= 1).

    Returns:
        ``Tensor[m, n]`` nonnegative transport plan in the cost dtype.  Row
        and column sums match the supplied marginals within atol=1e-4 and
        rtol=1e-3.  Entries may underflow to zero.

    Raises:
        ValueError: on validation failure or nonfinite numerical intermediates.
        RuntimeError: if the finite plan fails the marginal tolerances after
            the fixed iteration budget; increase iterations or epsilon.

    Differentiable w.r.t. ``cost`` and both marginals.
    """
    if not isinstance(cost, Tensor):
        raise ValueError(f"cost must be a torch.Tensor, got {type(cost).__name__}")
    if cost.dim() != 2:
        raise ValueError(f"cost must be 2-D [m, n], got shape {tuple(cost.shape)}")
    if not torch.is_floating_point(cost):
        raise ValueError("cost must be a floating point tensor")
    if not bool(torch.isfinite(cost).all()):
        raise ValueError("cost contains non-finite values")
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        raise ValueError(f"cost must be non-empty, got shape {tuple(cost.shape)}")

    _check_marginal("row_marginal", row_marginal, rows)
    _check_marginal("col_marginal", col_marginal, cols)

    try:
        eps = float(epsilon)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"epsilon must be a finite positive number, got {epsilon!r}") from exc
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"epsilon must be finite and > 0, got {epsilon!r}")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError(f"iterations must be an int >= 1, got {iterations!r}")

    # Row/column offsets add only constants to the constrained OT objective.
    # Promote BEFORE subtraction: finite float32 extremes can overflow even
    # before division, and sharp kernels lose log-mass corrections in float32.
    work_cost = cost.to(torch.float64)
    centered = work_cost - work_cost.amin(dim=1, keepdim=True)
    centered = centered - centered.amin(dim=0, keepdim=True)
    if not bool(torch.isfinite(centered).all()):
        raise ValueError("centered cost is not representable in float64")
    log_kernel = -centered / eps
    if not bool(torch.isfinite(log_kernel).all()):
        raise ValueError("scaled cost is not representable in float64")
    row = row_marginal.to(torch.float64)
    col = col_marginal.to(torch.float64)
    log_row = torch.log(row)
    log_col = torch.log(col)
    f = torch.zeros(rows, dtype=work_cost.dtype, device=cost.device)
    g = torch.zeros(cols, dtype=work_cost.dtype, device=cost.device)
    for _ in range(iterations):
        # Row-normalize exactly, then column-normalize exactly (alternating
        # projections converge to the unique optimum for epsilon > 0).
        f = log_row - torch.logsumexp(log_kernel + g.unsqueeze(0), dim=1)
        g = log_col - torch.logsumexp(log_kernel + f.unsqueeze(1), dim=0)
    log_transport = f.unsqueeze(1) + g.unsqueeze(0) + log_kernel
    if not bool(torch.isfinite(log_transport).all()):
        raise ValueError("Sinkhorn produced non-finite log transport")
    transport = torch.exp(log_transport).to(cost.dtype)
    if not bool(torch.isfinite(transport).all()):
        raise ValueError("Sinkhorn produced non-finite transport")
    # Check the actual returned values, including loss of precision on casting.
    returned = transport.to(torch.float64)
    row_sum, col_sum = returned.sum(dim=1), returned.sum(dim=0)
    if not (bool(torch.isfinite(row_sum).all()) and
            bool(torch.isfinite(col_sum).all())):
        raise ValueError("Sinkhorn produced non-finite marginal sums")
    if not (torch.allclose(row_sum, row, atol=_PLAN_ATOL, rtol=_PLAN_RTOL) and
            torch.allclose(col_sum, col, atol=_PLAN_ATOL, rtol=_PLAN_RTOL)):
        residual = max((row_sum - row).abs().max().item(),
                       (col_sum - col).abs().max().item())
        raise RuntimeError(
            f"Sinkhorn did not converge within {iterations} iterations "
            f"(maximum marginal residual {residual:.6g}; "
            f"atol={_PLAN_ATOL}, rtol={_PLAN_RTOL}); "
            "increase iterations or epsilon"
        )
    return transport
