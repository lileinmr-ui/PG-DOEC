from __future__ import annotations
import math
import torch
from torch import nn
from .operators import CrossCoilAnnihilator, _nnls_covariance, _normalized_covariance
from .pcg import complex_pcg
from .spectral import apply_relative_band_gain

def _batchscalar(x, value):
    return x.reshape((-1,) + (1,) * (value.ndim - 1))
class SpectralRelation:
    def __init__(self, transfer):
        if transfer.ndim == 2:
            transfer = transfer[None]
        if transfer.ndim != 3 or transfer.shape[1] != 2 or not transfer.is_complex():
            raise ValueError("Transfer must be complex [B,2,W] or [2,W]")
        self.h = transfer
        self.s = (1 + transfer.abs().square()).rsqrt()
    def forward(self, value):
        v = torch.fft.fft(value, dim=-1, norm="ortho")
        z = self.s[:, :, None, :] * (v - self.h[:, :, None, :] * v.flip(1))
        return torch.fft.ifft(z, dim=-1, norm="ortho")
    def adjoint(self, value):
        v = torch.fft.fft(value, dim=-1, norm="ortho") * self.s[:, :, None, :]
        z = v - (self.h.conj()[:, :, None, :] * v).flip(1)
        return torch.fft.ifft(z, dim=-1, norm="ortho")
    def gram(self, value):
        return self.adjoint(self.forward(value))
    def gram_diagonals(self):
        a = self.s.square()
        h = self.h
        d = a + (a * h.abs().square()).flip(1)
        off = -a[:, 0] * h[:, 0] - a[:, 1] * h[:, 1].conj()
        return d[:, 0], d[:, 1], off
def normal_parts(observed, transfer, lm, rho, mri_operator):
    er = SpectralRelation(transfer)
    lam = _batchscalar(lm, observed)
    prox = _batchscalar(rho, observed)
    def matvec(v):
        return lam * mri_operator.gram(v) + er.gram(v) + prox * v
    rhs = er.gram(observed)
    w = mri_operator.coefficients.to(observed)
    s = mri_operator.row_scale.to(observed.real)
    d_m = s.square() + (s.square() * w.abs().square().sum((1, 2, 3))).flip(0)
    d0, d1, off = er.gram_diagonals()
    d0 = d0 + lm[:, None] * d_m[0] + rho[:, None]
    d1 = d1 + lm[:, None] * d_m[1] + rho[:, None]
    det = d0 * d1 - off.abs().square()
    def preconditioner(v):
        f = torch.fft.fft(v, dim=-1, norm="ortho")
        z0 = (d1[:, None, :] * f[:, 0] - off[:, None, :] * f[:, 1]) / det[:, None, :]
        z1 = (d0[:, None, :] * f[:, 1] - off.conj()[:, None, :] * f[:, 0]) / det[:, None, :]
        return torch.fft.ifft(torch.stack((z0, z1), 1), dim=-1, norm="ortho")
    return rhs, matvec, preconditioner
class _ImplicitQuadratic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, observed, transfer, lm, rho, mri_operator, rtol, maxiter):
        x, diagnostic, retried = checked_quadratic_solve(
            observed, transfer, lm, rho, mri_operator, rtol, maxiter
        )
        ctx.save_for_backward(observed, transfer, lm, rho, x)
        ctx.mri_operator, ctx.rtol, ctx.maxiter = mri_operator, rtol, maxiter
        residual = diagnostic["true_relative_residual"]
        iterations = diagnostic["iterations"]
        retry = torch.full_like(iterations, retried, dtype=torch.bool)
        ctx.mark_non_differentiable(residual, iterations, retry)
        return x, residual, iterations, retry
    @staticmethod
    def backward(ctx, grad_output, grad_residual, grad_iterations, grad_retry):
        observed, transfer, lm, rho, x = ctx.saved_tensors
        originals = (observed, transfer, lm, rho)
        working = tuple(a.to(x.dtype if a.is_complex() else x.real.dtype) for a in originals)
        with torch.no_grad():
            v, _, _ = checked_quadratic_solve(
                *working, ctx.mri_operator, ctx.rtol, ctx.maxiter, rhs_override=grad_output
            )
        with torch.enable_grad():
            inputs = [
                a.detach().to(v.dtype if a.is_complex() else v.real.dtype).requires_grad_(True)
                for a in working
            ]
            rhs, mv, _ = normal_parts(*inputs, ctx.mri_operator)
            objective = (v.conj() * (rhs - mv(x.to(v.dtype)))).real.sum()
            grads = torch.autograd.grad(objective, inputs)
        return (*(g.to(a.dtype) for g, a in zip(grads, originals)), None, None, None)

def checked_quadratic_solve(
    observed, transfer, lm, rho, mri_operator, rtol, maxiter, rhs_override=None
):
    for retried in (False, True):
        dtype = torch.complex128 if retried else observed.dtype
        real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        y, h = observed.to(dtype), transfer.to(dtype)
        a, p = lm.to(real_dtype), rho.to(real_dtype)
        rhs, mv, pc = normal_parts(y, h, a, p, mri_operator)
        if rhs_override is not None:
            rhs = rhs_override.to(dtype)
        x, info = complex_pcg(mv, rhs, preconditioner=pc, rtol=rtol, maxiter=maxiter)
        valid = (
            torch.isfinite(info["true_relative_residual"]).all()
            and bool(info["converged"].all())
            and not bool(info["breakdown"].any())
        )
        if valid:
            return x, info, retried
        if dtype == torch.complex128:
            break
    raise RuntimeError(
        "PCG failed certified convergence even after complex128 retry: " + str(info["status"])
    )


class CalibrationGate(nn.Module):
    def __init__(self, state):
        super().__init__()
        for k in ("mri_covariance", "emi_covariance"):
            self.register_buffer(k, torch.as_tensor(state[k], dtype=torch.complex128))
        self.floor = float(state["ratio_floor"])
        self.transition = float(state["transition"])

    def forward(self, observed):
        _, ratio = _nnls_covariance(
            _normalized_covariance(observed),
            self.mri_covariance.to(observed),
            self.emi_covariance.to(observed),
        )
        excess = (ratio - self.floor).clamp_min(0)
        return excess / (excess + self.transition)

class CalibrationRelation(nn.Module):

    def __init__(
        self,
        mri_coefficients,
        band_response,
        calibration_guard,
        gain_network=None,
        mri_weight=100.0,
        proximal_weight=0.1,
        learn_weights=True,
        rtol=1e-5,
        maxiter=256,
    ):
        super().__init__()
        if min(mri_weight, proximal_weight, rtol, maxiter) <= 0:
            raise ValueError("Positive settings required")
        self.mri_operator = CrossCoilAnnihilator(mri_coefficients)
        band_response = torch.as_tensor(band_response, dtype=torch.complex128)
        if band_response.ndim != 3 or band_response.shape[0] != 2:
            raise ValueError("Band response [2,K,W] required")
        self.register_buffer("band_response", band_response)
        self.gain_network = gain_network
        self.gate = CalibrationGate(calibration_guard)
        self.log_mri = nn.Parameter(
            torch.tensor(math.log(mri_weight), dtype=torch.float32), requires_grad=learn_weights
        )
        self.log_prox = nn.Parameter(
            torch.tensor(math.log(proximal_weight), dtype=torch.float32),
            requires_grad=learn_weights,
        )
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)

    def effective_transfer(self, observed):
        base = self.band_response.to(observed)
        if self.gain_network is None:
            return base.sum(1)[None].expand(len(observed), -1, -1)
        delta = self.gain_network(observed)["coefficient_delta"]
        return apply_relative_band_gain(base, delta, relative_transfer_bound=0.25)

    def forward(self, observed):
        transfer = self.effective_transfer(observed)
        lm = self.log_mri.clamp(-6, 9).exp().to(observed.real).expand(len(observed))
        rho = self.log_prox.clamp(-12, 3).exp().to(observed.real).expand(len(observed))
        if torch.is_grad_enabled() and (
            transfer.requires_grad or lm.requires_grad or rho.requires_grad
        ):
            proposed, residual, iterations, retry = _ImplicitQuadratic.apply(
                observed, transfer, lm, rho, self.mri_operator, self.rtol, self.maxiter
            )
        else:
            proposed, diagnostic, retried = checked_quadratic_solve(
                observed, transfer, lm, rho, self.mri_operator, self.rtol, self.maxiter
            )
            residual = diagnostic["true_relative_residual"]
            iterations = diagnostic["iterations"]
            retry = torch.full_like(iterations, retried, dtype=torch.bool)
        gate = self.gate(observed)
        cleaned = observed + gate[:, None, None, None] * (proposed - observed)
        return dict(
            cleaned=cleaned,
            emi_prediction=observed - cleaned,
            gate=gate,
            solver_relative_residual=residual,
            solver_iterations=iterations,
            solver_double_retry=retry,
            solver_converged=torch.ones_like(retry),
            mri_weight=lm,
            proximal_weight=rho,
            transfer=transfer,
        )
