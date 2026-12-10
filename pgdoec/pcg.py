from __future__ import annotations
from collections.abc import Callable
from typing import Any
import numpy as np
import torch
def _domain_axes(value: torch.Tensor, batch_dims: int) -> tuple[int, ...]:
    if (
        not isinstance(batch_dims, int)
        or isinstance(batch_dims, bool)
        or not 0 <= batch_dims < value.ndim
    ):
        raise ValueError("batch_dims must leave at least one vector/domain dimension")
    return tuple(range(batch_dims, value.ndim))
PCG_STATUS = {
    0: "converged",
    1: "maximum_iterations",
    2: "nonpositive_preconditioner",
    3: "nonpositive_curvature",
    4: "nonhermitian_inner_product",
    5: "nonfinite_operator_or_preconditioner",
    6: "true_residual_stagnation",
}

def complex_pcg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    x0: torch.Tensor | None = None,
    *,
    preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
    rtol: float = 1e-6,
    atol: float = 0.0,
    maxiter: int = 64,
    batch_dims: int = 1,
    hermitian_rtol: float | None = None,
    return_history: bool = False,
    residual_gap_threshold: float = 0.1,
    max_stagnant_restarts: int = 8,
) -> tuple[torch.Tensor, dict[str, Any]]:

    if (
        not isinstance(rhs, torch.Tensor)
        or rhs.dtype not in (torch.complex64, torch.complex128)
        or rhs.ndim < 1
        or not torch.isfinite(rhs).all()
        or any(n < 1 for n in rhs.shape)
    ):
        raise ValueError("rhs must be a nonempty finite complex64/complex128 tensor")
    axes = _domain_axes(rhs, batch_dims)
    batch_shape = rhs.shape[:batch_dims]
    expansion = batch_shape + (1,) * len(axes)
    if (
        not np.isfinite(rtol)
        or rtol < 0
        or not np.isfinite(atol)
        or atol < 0
        or not isinstance(maxiter, int)
        or isinstance(maxiter, bool)
        or maxiter < 0
    ):
        raise ValueError("rtol/atol must be finite nonnegative; maxiter a nonnegative integer")
    epsilon = torch.finfo(rhs.real.dtype).eps
    if hermitian_rtol is None:
        hermitian_rtol = 100 * epsilon
    if not np.isfinite(hermitian_rtol) or hermitian_rtol < 0:
        raise ValueError("hermitian_rtol must be finite and nonnegative")
    if not np.isfinite(residual_gap_threshold) or residual_gap_threshold <= 0:
        raise ValueError("residual_gap_threshold must be finite and strictly positive")
    if (
        not isinstance(max_stagnant_restarts, int)
        or isinstance(max_stagnant_restarts, bool)
        or max_stagnant_restarts < 1
    ):
        raise ValueError("max_stagnant_restarts must be a positive integer")
    if x0 is None:
        x = torch.zeros_like(rhs)
    else:
        if (
            x0.shape != rhs.shape
            or x0.dtype != rhs.dtype
            or x0.device != rhs.device
            or not torch.isfinite(x0).all()
        ):
            raise ValueError("x0 must be finite and match rhs shape, dtype and device")
        x = x0.clone()

    def expand(value):
        return value.reshape(expansion)

    def norm(value):
        return torch.linalg.vector_norm(value.reshape(batch_shape + (-1,)), dim=-1)

    def inner(left, right):
        return torch.sum(left.conj() * right, dim=axes)

    def call(operation, value, label):
        result = operation(value)
        if (
            not isinstance(result, torch.Tensor)
            or result.shape != rhs.shape
            or result.dtype != rhs.dtype
            or result.device != rhs.device
        ):
            raise ValueError(f"{label} must return a tensor matching rhs shape/dtype/device")
        return result

    def finite(value):
        return torch.all(torch.isfinite(value), dim=axes)

    def positive_product(left, right):
        value = inner(left, right)
        bound = norm(left) * norm(right)
        imaginary_bad = torch.abs(value.imag) > hermitian_rtol * bound.clamp_min(
            torch.finfo(rhs.real.dtype).tiny
        )
        return value.real, imaginary_bad

    status = torch.ones(batch_shape, dtype=torch.int64, device=rhs.device)
    iterations = torch.zeros(batch_shape, dtype=torch.int64, device=rhs.device)
    rhs_norm = norm(rhs)
    tolerance = torch.maximum(rhs_norm * rtol, torch.full_like(rhs_norm, atol))
    ax = call(matvec, x, "matvec")
    valid_initial = finite(ax)
    residual = torch.where(expand(valid_initial), rhs - ax, torch.zeros_like(rhs))
    residual_norm = norm(residual)
    converged = valid_initial & (residual_norm <= tolerance)
    status = torch.where(converged, torch.zeros_like(status), status)
    status = torch.where(~valid_initial, torch.full_like(status, 5), status)
    active = status == 1
    history = [
        torch.where(
            valid_initial, residual_norm, torch.full_like(residual_norm, float("inf"))
        ).detach()
    ]
    best_x = x.clone()
    best_norm = history[0].clone()
    best_iteration = torch.zeros_like(iterations)
    restart_count = torch.zeros_like(iterations)
    stagnant_restarts = torch.zeros_like(iterations)
    maximum_residual_gap = torch.zeros_like(rhs_norm)
    z = torch.zeros_like(rhs)
    rho = torch.ones_like(rhs_norm)
    direction = torch.zeros_like(rhs)

    def prepare(current, mask):
        candidate = (
            current if preconditioner is None else call(preconditioner, current, "preconditioner")
        )
        ok = finite(candidate)
        candidate = torch.where(expand(ok), candidate, torch.zeros_like(candidate))
        product, nonhermitian = positive_product(current, candidate)
        reason = torch.zeros_like(status)
        reason = torch.where(
            mask & (~ok | ~torch.isfinite(product)), torch.full_like(reason, 5), reason
        )
        reason = torch.where(
            mask & ok & nonhermitian & (reason == 0), torch.full_like(reason, 4), reason
        )
        reason = torch.where(
            mask & (product <= 0) & (reason == 0), torch.full_like(reason, 2), reason
        )
        return candidate, product, reason

    if bool(torch.any(active)) and maxiter > 0:
        z, rho, reason = prepare(residual, active)
        status = torch.where(reason != 0, reason, status)
        active = status == 1
        direction = torch.where(expand(active), z, torch.zeros_like(z))
    for step in range(1, maxiter + 1):
        if not bool(torch.any(active)):
            break
        applied = call(matvec, direction, "matvec")
        applied_finite = finite(applied)
        applied = torch.where(expand(applied_finite), applied, torch.zeros_like(applied))
        curvature, imaginary_bad = positive_product(direction, applied)
        nonfinite = active & (~applied_finite | ~torch.isfinite(curvature) | ~torch.isfinite(rho))
        status = torch.where(nonfinite, torch.full_like(status, 5), status)
        status = torch.where(
            active & imaginary_bad & (status == 1), torch.full_like(status, 4), status
        )
        status = torch.where(
            active & (curvature <= 0) & (status == 1), torch.full_like(status, 3), status
        )
        good = status == 1
        safe_curvature = torch.where(good, curvature, torch.ones_like(curvature))
        alpha = torch.where(good, rho / safe_curvature, torch.zeros_like(rho))
        proposed = x + expand(alpha) * direction
        recursive_residual = residual - expand(alpha) * applied
        ax_new = call(matvec, proposed, "matvec")
        new_finite = finite(ax_new) & finite(proposed) & finite(recursive_residual)
        status = torch.where(good & ~new_finite, torch.full_like(status, 5), status)
        accepted = good & new_finite
        x = torch.where(expand(accepted), proposed, x)
        new_residual = torch.where(expand(new_finite), rhs - ax_new, torch.zeros_like(rhs))
        iterations = torch.where(accepted, torch.full_like(iterations, step), iterations)
        residual_norm = torch.where(accepted, norm(new_residual), best_norm)
        converged = accepted & (residual_norm <= tolerance)
        status = torch.where(converged, torch.zeros_like(status), status)
        active = status == 1
        gap_norm = norm(recursive_residual - new_residual)
        gap_ratio = gap_norm / residual_norm.clamp_min(torch.finfo(rhs.real.dtype).tiny)
        maximum_residual_gap = torch.maximum(
            maximum_residual_gap, torch.where(accepted, gap_ratio, torch.zeros_like(gap_ratio))
        )
        restart = active & (gap_norm > residual_gap_threshold * residual_norm)
        restart_count += restart.to(restart_count.dtype)
        meaningful_progress = accepted & (residual_norm < (1 - 1e-3) * best_norm)
        stagnant_restarts = torch.where(
            meaningful_progress,
            torch.zeros_like(stagnant_restarts),
            stagnant_restarts + restart.to(stagnant_restarts.dtype),
        )
        improved = accepted & (residual_norm < best_norm)
        best_x = torch.where(expand(improved), x, best_x)
        best_norm = torch.where(improved, residual_norm, best_norm)
        best_iteration = torch.where(improved, iterations, best_iteration)
        stagnated = active & (stagnant_restarts >= max_stagnant_restarts)
        status = torch.where(stagnated, torch.full_like(status, 6), status)
        active = status == 1
        # Retain the CG residual recurrence between reliable restarts. A true
        # residual replacement MUST reset p=z below, rather than use the old
        # Fletcher-Reeves direction with a numerically unrelated residual.
        next_residual = torch.where(expand(restart), new_residual, recursive_residual)
        residual = torch.where(expand(accepted), next_residual, residual)
        if return_history:
            history.append(residual_norm.detach())
        if not bool(torch.any(active)) or step == maxiter:
            break
        new_z, new_rho, reason = prepare(residual, active)
        status = torch.where(reason != 0, reason, status)
        active = status == 1
        safe_rho = torch.where(active, rho, torch.ones_like(rho))
        beta = torch.where(active, new_rho / safe_rho, torch.zeros_like(new_rho))
        beta = torch.where(restart, torch.zeros_like(beta), beta)
        direction = torch.where(
            expand(active), new_z + expand(beta) * direction, torch.zeros_like(direction)
        )
        z, rho = new_z, new_rho
    returned_best = status != 0
    x = torch.where(expand(returned_best), best_x, x)
    # Final independent true-residual certification, also for maxiter=0/breakdown.
    ax_final = call(matvec, x, "matvec")
    final_finite = finite(ax_final)
    true_residual = torch.where(expand(final_finite), rhs - ax_final, torch.zeros_like(rhs))
    final_norm = torch.where(
        final_finite, norm(true_residual), torch.full_like(rhs_norm, float("inf"))
    )
    status = torch.where(~final_finite, torch.full_like(status, 5), status)
    # Never upgrade a numerical breakdown to convergence on a coincidental norm.
    status = torch.where(
        ((status == 0) | (status == 1)) & (final_norm <= tolerance),
        torch.zeros_like(status),
        status,
    )
    status = torch.where((status == 0) & (final_norm > tolerance), torch.ones_like(status), status)
    relative = final_norm / torch.where(rhs_norm > 0, rhs_norm, torch.ones_like(rhs_norm))
    info = {
        "converged": (status == 0).detach(),
        "breakdown": ((status >= 2) & (status <= 5)).detach(),
        "stagnated": (status == 6).detach(),
        "status_code": status.detach(),
        "status": [PCG_STATUS[int(code)] for code in status.detach().cpu().reshape(-1)],
        "iterations": iterations.detach(),
        "returned_iteration": torch.where(returned_best, best_iteration, iterations).detach(),
        "returned_best_iterate": returned_best.detach(),
        "reliable_restart_count": restart_count.detach(),
        "stagnant_restart_count": stagnant_restarts.detach(),
        "maximum_relative_residual_gap": maximum_residual_gap.detach(),
        "true_residual_norm": final_norm.detach(),
        "true_relative_residual": relative.detach(),
        "rhs_norm": rhs_norm.detach(),
        "tolerance": tolerance.detach(),
        "rtol": float(rtol),
        "atol": float(atol),
        "maxiter": maxiter,
        "batch_dims": batch_dims,
        "hermitian_rtol": float(hermitian_rtol),
        "true_residual_checked": True,
        "algorithm": "complex PCG recurrence; true-residual certification and gap-triggered reliable replacement/restart",
        "residual_gap_threshold": float(residual_gap_threshold),
        "max_stagnant_restarts": max_stagnant_restarts,
        "residual_monotonicity_guaranteed": False,
    }
    if return_history:
        info["true_residual_norm_history"] = torch.stack(history)
    return x, info
