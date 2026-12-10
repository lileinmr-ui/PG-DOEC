from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
def _check_pair(value, name="value"):
    if value.ndim != 4 or value.shape[1] != 2 or not value.is_complex():
        raise ValueError(f"{name} must be a complex [batch, 2, height, width] tensor")
class CrossCoilAnnihilator(nn.Module):
    def __init__(self, coefficients, normalize_rows=True):
        super().__init__()
        coefficients = torch.as_tensor(coefficients).detach().clone()
        if (
            coefficients.ndim != 4
            or tuple(coefficients.shape[:2]) != (2, 1)
            or any(size % 2 != 1 for size in coefficients.shape[-2:])
            or not coefficients.is_complex()
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError("Finite complex coefficients [2, 1, odd Kh, odd Kw] required")
        self.register_buffer("coefficients", coefficients)
        energy = coefficients.abs().square().sum(dim=(1, 2, 3))
        scale = (1 + energy).rsqrt() if normalize_rows else torch.ones_like(energy)
        self.register_buffer("row_scale", scale)
        self.padding = tuple(int(size // 2) for size in coefficients.shape[-2:])
    def _weights(self, value):
        return self.coefficients.to(device=value.device, dtype=value.dtype)
    def forward(self, value):
        _check_pair(value)
        weights = self._weights(value)
        cross = torch.cat(
            (
                F.conv2d(value[:, 1:2], weights[0:1], padding=self.padding),
                F.conv2d(value[:, 0:1], weights[1:2], padding=self.padding),
            ),
            dim=1,
        )
        scale = self.row_scale.to(device=value.device, dtype=value.real.dtype)[None, :, None, None]
        return (value - cross) * scale
    def adjoint(self, value):
        _check_pair(value)
        weights = self._weights(value).conj()
        scale = self.row_scale.to(device=value.device, dtype=value.real.dtype)[None, :, None, None]
        weighted = value * scale
        cross = torch.cat(
            (
                F.conv_transpose2d(weighted[:, 1:2], weights[1:2], padding=self.padding),
                F.conv_transpose2d(weighted[:, 0:1], weights[0:1], padding=self.padding),
            ),
            dim=1,
        )
        return weighted - cross
    def gram(self, value):
        return self.adjoint(self(value))

def _batch_inner(left, right):
    return (left.conj() * right).real.flatten(1).sum(dim=1)
def _expand_batch(value, ndim):
    return value.reshape((value.shape[0],) + (1,) * (ndim - 1))
def complex_cg(matvec, b, x0=None, iterations=6):
    if not b.is_complex() or b.ndim < 2 or iterations < 0:
        raise ValueError(
            "A complex batched right-hand side and nonnegative iterations are required"
        )
    x = torch.zeros_like(b) if x0 is None else x0
    if x.shape != b.shape:
        raise ValueError("Initial estimate and right-hand side shapes must match")
    residual = b - matvec(x)
    direction = residual
    norm_sq = _batch_inner(residual, residual)
    # These are numerical divide-by-zero safeguards, not stopping tolerances.
    tiny = 1e-30 if b.real.dtype == torch.float32 else 1e-60
    for _ in range(int(iterations)):
        applied = matvec(direction)
        denominator = _batch_inner(direction, applied)
        active = (norm_sq > tiny) & (denominator > tiny)
        alpha = torch.where(
            active, norm_sq / denominator.clamp_min(tiny), torch.zeros_like(norm_sq)
        )
        x = x + _expand_batch(alpha, b.ndim) * direction
        residual = residual - _expand_batch(alpha, b.ndim) * applied
        next_norm_sq = _batch_inner(residual, residual)
        beta = torch.where(
            active, next_norm_sq / norm_sq.clamp_min(tiny), torch.zeros_like(norm_sq)
        )
        direction = residual + _expand_batch(beta, b.ndim) * direction
        norm_sq = next_norm_sq
    true_residual = b - matvec(x)
    true_residual_sq = _batch_inner(true_residual, true_residual).clamp_min(0)
    b_norm_sq = _batch_inner(b, b).clamp_min(0)
    # Add a finite floor before sqrt: avoids the infinite derivative of sqrt(0).
    relative = torch.sqrt(true_residual_sq + tiny) / torch.sqrt(b_norm_sq + tiny)
    relative = torch.where(true_residual_sq == 0, torch.zeros_like(relative), relative)
    return x, relative
def _normalized_covariance(value):
    _check_pair(value)
    flat = value.flatten(2)
    covariance = flat @ flat.conj().transpose(-1, -2) / flat.shape[-1]
    trace = covariance.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
    tiny = 1e-20 if value.real.dtype == torch.float32 else 1e-40
    return covariance / trace.clamp_min(tiny)[:, None, None]
def _nnls_covariance(covariance, mri_covariance, emi_covariance):

    def inner(left, right):
        return (left.conj() * right).real.sum(dim=(-2, -1))
    a = inner(mri_covariance, mri_covariance)
    d = inner(emi_covariance, emi_covariance)
    cross = inner(mri_covariance, emi_covariance)
    q0 = inner(covariance, mri_covariance)
    q1 = inner(covariance, emi_covariance)
    det = a * d - cross.square()
    eps = 1e-10 if covariance.real.dtype == torch.float32 else 1e-16
    unconstrained = torch.stack(
        ((d * q0 - cross * q1) / det.clamp_min(eps), (a * q1 - cross * q0) / det.clamp_min(eps)),
        dim=-1,
    )
    valid = (unconstrained >= 0).all(dim=-1) & (det > eps)
    candidates = torch.stack(
        (
            unconstrained.clamp_min(0),
            torch.stack((q0.clamp_min(0) / a.clamp_min(eps), torch.zeros_like(q0)), -1),
            torch.stack((torch.zeros_like(q1), q1.clamp_min(0) / d.clamp_min(eps)), -1),
            torch.zeros_like(unconstrained),
        ),
        dim=1,
    )
    fitted = (
        candidates[..., 0, None, None] * mri_covariance
        + candidates[..., 1, None, None] * emi_covariance
    )
    objective = (covariance[:, None] - fitted).abs().square().sum(dim=(-2, -1))
    objective = (
        objective
        + torch.stack(
            (~valid, torch.zeros_like(valid), torch.zeros_like(valid), torch.zeros_like(valid)),
            dim=1,
        )
        * 1e20
    )
    best = objective.argmin(dim=1)
    coefficients = candidates[torch.arange(covariance.shape[0], device=covariance.device), best]
    ratio = coefficients[:, 1] / coefficients[:, 0].clamp_min(eps)
    return coefficients, ratio.clamp(max=1e8)
