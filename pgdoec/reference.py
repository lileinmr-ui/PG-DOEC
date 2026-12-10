from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .operators import (
    CrossCoilAnnihilator,
    _check_pair,
    _expand_batch,
    _nnls_covariance,
    _normalized_covariance,
    complex_cg,
)
def _complex_conv(value, weight_real, weight_imag, padding=0, dilation=1):
    real = F.conv2d(value.real, weight_real, padding=padding, dilation=dilation) - F.conv2d(
        value.imag, weight_imag, padding=padding, dilation=dilation
    )
    imag = F.conv2d(value.real, weight_imag, padding=padding, dilation=dilation) + F.conv2d(
        value.imag, weight_real, padding=padding, dilation=dilation
    )
    return torch.complex(real, imag)
def _rms(value, dims=(-2, -1), keepdim=True):
    """True zero RMS with finite derivatives at exactly zero."""
    power = value.abs().square().mean(dim=dims, keepdim=keepdim)
    return power.clamp_min(1e-20).sqrt() * (power > 0).to(power.dtype)
class MRICrossCoilPredictor(nn.Module):
    def __init__(self, coefficients):
        super().__init__()
        array = np.asarray(coefficients, dtype=np.complex64)
        if (
            array.ndim != 4
            or array.shape[:2] != (2, 1)
            or array.shape[-2] != array.shape[-1]
            or array.shape[-1] % 2 != 1
            or not np.isfinite(array).all()
        ):
            raise ValueError("Coefficients must be finite complex [2,1,K,K], odd K")
        self.padding = array.shape[-1] // 2
        self.register_buffer("weight_real", torch.from_numpy(array.real.copy()))
        self.register_buffer("weight_imag", torch.from_numpy(array.imag.copy()))
    def forward(self, value):
        if value.ndim != 4 or value.shape[1] != 2 or not value.is_complex():
            raise ValueError("MRI prior expects complex [B,2,H,W]")
        predictions = []
        for target in range(2):
            predictions.append(
                _complex_conv(
                    value[:, 1 - target : 2 - target],
                    self.weight_real[target : target + 1],
                    self.weight_imag[target : target + 1],
                    padding=self.padding,
                )
            )
        return torch.cat(predictions, dim=1)


class ComplexConv2d(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size=3, dilation=1, zero=False):
        super().__init__()
        shape = (output_channels, input_channels, kernel_size, kernel_size)
        self.weight_real = nn.Parameter(torch.empty(shape))
        self.weight_imag = nn.Parameter(torch.empty(shape))
        self.dilation = int(dilation)
        self.padding = self.dilation * (kernel_size // 2)
        if zero:
            nn.init.zeros_(self.weight_real)
            nn.init.zeros_(self.weight_imag)
        else:
            nn.init.kaiming_normal_(self.weight_real, nonlinearity="linear")
            nn.init.kaiming_normal_(self.weight_imag, nonlinearity="linear")
            with torch.no_grad():
                self.weight_real.mul_(2**-0.5)
                self.weight_imag.mul_(2**-0.5)

    def forward(self, value):
        return _complex_conv(value, self.weight_real, self.weight_imag, self.padding, self.dilation)


class ComplexModReLU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, value):
        magnitude = value.abs()
        factor = F.relu(magnitude + self.bias) / magnitude.clamp_min(1e-8)
        return value * factor


class _ComplexResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.first = ComplexConv2d(channels, channels, dilation=dilation)
        self.second = ComplexConv2d(channels, channels, dilation=dilation)
        self.first_activation = ComplexModReLU(channels)
        self.second_activation = ComplexModReLU(channels)

    def forward(self, value):
        residual = self.second(self.first_activation(self.first(value)))
        return self.second_activation(value + 0.2 * residual)


class JointMRPrior(nn.Module):
    def __init__(self, coefficients, coil_scales, hidden=12, depth=4):
        super().__init__()
        scales = np.asarray(coil_scales, dtype=np.float32).reshape(-1)
        if scales.shape != (2,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Two finite positive calibration MRI coil scales required")
        if int(hidden) < 1 or int(depth) < 1:
            raise ValueError("Positive hidden width and depth are required")
        self.hidden = int(hidden)
        self.depth = int(depth)
        self.prior = MRICrossCoilPredictor(coefficients)
        self.register_buffer("coil_scales", torch.from_numpy(scales).view(1, 2, 1, 1))
        self.input_layer = ComplexConv2d(6, self.hidden)
        self.input_activation = ComplexModReLU(self.hidden)
        dilations = (1, 2, 4, 1)
        self.blocks = nn.ModuleList(
            _ComplexResidualBlock(self.hidden, dilations[position % len(dilations)])
            for position in range(self.depth)
        )
        self.head = ComplexConv2d(self.hidden, 2, zero=True)

    def consistency(self, value):
        return value - self.prior(value)

    def forward(self, observed, baseline):
        if (
            observed.ndim != 4
            or observed.shape[1] != 2
            or observed.dtype != torch.complex64
            or baseline.shape != observed.shape
            or baseline.dtype != observed.dtype
        ):
            raise ValueError("Inputs must be matching complex64 [B,2,H,W]")
        standardized_raw = observed / self.coil_scales
        standardized_base = baseline / self.coil_scales
        sample_scale = _rms(
            torch.cat((standardized_raw, standardized_base), dim=1), dims=(1, 2, 3)
        ).clamp_min(1e-6)
        baseline_consistency = self.consistency(baseline)
        features = [standardized_raw / sample_scale, standardized_base / sample_scale]
        features.append(baseline_consistency / self.coil_scales / sample_scale)
        latent = self.input_activation(self.input_layer(torch.cat(features, dim=1)))
        for block in self.blocks:
            latent = block(latent)
        unbounded = self.head(latent) * sample_scale * self.coil_scales
        correction_raw_rms = _rms(unbounded)
        bound_rms = 2 * _rms(baseline) + 0.5 * _rms(observed)
        correction = unbounded * (bound_rms / (bound_rms + correction_raw_rms + 1e-12))
        return baseline + correction


class UnrolledRefinement(nn.Module):
    feature_count = 12
    def __init__(self, mri_coeff, emi_coeff, guard_state, stages=3, cg_iterations=5):
        super().__init__()
        if int(stages) < 1 or int(cg_iterations) < 1:
            raise ValueError("Positive stage and CG-iteration counts required")
        self.stages, self.cg_iterations = int(stages), int(cg_iterations)
        self.mri_operator = CrossCoilAnnihilator(mri_coeff)
        self.emi_operator = CrossCoilAnnihilator(emi_coeff)
        for name in ("mri_covariance", "emi_covariance"):
            value = torch.as_tensor(guard_state[name], dtype=torch.complex128)
            if value.shape != (2, 2) or not torch.isfinite(value).all():
                raise ValueError("Guard covariance prototypes must be finite complex 2x2")
            self.register_buffer(name, value)
        for name in ("ratio_floor", "transition"):
            value = float(guard_state[name])
            if not math.isfinite(value) or value < 0 or (name == "transition" and value == 0):
                raise ValueError("A finite nonnegative floor and positive transition are required")
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))
        self.hypernetwork = nn.Sequential(
            nn.Linear(self.feature_count, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, self.stages * 4),
        )
        nn.init.zeros_(self.hypernetwork[-1].weight)
        normalized = [(0.1 - 0.01) / 9.99, (0.1 - 0.01) / 9.99, (2.0 - 0.05) / 9.95, 0.8]
        with torch.no_grad():
            self.hypernetwork[-1].bias.copy_(
                torch.tensor([math.log(value / (1 - value)) for value in normalized] * self.stages)
            )

    def guard(self, observed):
        _check_pair(observed, "observed")
        covariance = _normalized_covariance(observed)
        cm = self.mri_covariance.to(device=observed.device, dtype=observed.dtype)
        ce = self.emi_covariance.to(device=observed.device, dtype=observed.dtype)
        _, ratio = _nnls_covariance(covariance, cm, ce)
        floor = self.ratio_floor.to(device=observed.device, dtype=observed.real.dtype)
        transition = self.transition.to(device=observed.device, dtype=observed.real.dtype)
        excess = (ratio - floor).clamp_min(0)
        gate = excess / (excess + transition)
        return gate, ratio

    def observable_features(self, observed, baseline, learned_prior):
        for name, value in (
            ("observed", observed),
            ("baseline", baseline),
            ("learned_prior", learned_prior),
        ):
            _check_pair(value, name)
            if value.shape != observed.shape:
                raise ValueError("Observed, baseline and prior shapes must agree")
        power = observed.abs().square().mean(dim=(-2, -1))
        total = power.sum(dim=1).clamp_min(1e-20)
        cross = (observed[:, 0] * observed[:, 1].conj()).mean(dim=(-2, -1))
        coherence = cross / (power[:, 0] * power[:, 1]).clamp_min(1e-40).sqrt()
        mri_energy = self.mri_operator(observed).abs().square().mean(dim=(-2, -1)) / total[:, None]
        emi_energy = self.emi_operator(observed).abs().square().mean(dim=(-2, -1)) / total[:, None]
        baseline_energy = (observed - baseline).abs().square().mean(dim=(1, 2, 3)) / total
        prior_energy = (observed - learned_prior).abs().square().mean(dim=(1, 2, 3)) / total
        gate, ratio = self.guard(observed)
        features = torch.cat(
            (
                torch.log10(power.clamp_min(1e-12)).clamp(-12, 12),
                coherence.real[:, None],
                coherence.imag[:, None],
                torch.log1p(mri_energy),
                torch.log1p(emi_energy),
                torch.log1p(baseline_energy)[:, None],
                torch.log1p(prior_energy)[:, None],
                torch.log1p(ratio)[:, None],
                gate[:, None],
            ),
            dim=1,
        )
        return features, gate, ratio

    def _parameters_for(self, features):
        dtype = self.hypernetwork[0].weight.dtype
        raw = self.hypernetwork(features.to(dtype)).to(features.dtype).reshape(-1, self.stages, 4)
        probability = raw.sigmoid()
        lower = probability.new_tensor([0.01, 0.01, 0.05, 0.0])
        span = probability.new_tensor([9.99, 9.99, 9.95, 1.0])
        return lower + span * probability

    def forward(self, observed, baseline, learned_prior):
        features, gate, ratio = self.observable_features(observed, baseline, learned_prior)
        parameters = self._parameters_for(features)
        emi = observed - baseline
        prior_emi = observed - learned_prior
        mri_normal_observed = self.mri_operator.gram(observed)
        residuals = []
        for stage in range(self.stages):
            lm, le, rho, omega = (parameters[:, stage, index] for index in range(4))
            lm_, le_, rho_, omega_ = (
                _expand_batch(value, observed.ndim) for value in (lm, le, rho, omega)
            )
            proximal_prior = (1 - omega_) * emi + omega_ * prior_emi
            rhs = lm_ * mri_normal_observed + rho_ * proximal_prior

            def matvec(value):
                return (
                    lm_ * self.mri_operator.gram(value)
                    + le_ * self.emi_operator.gram(value)
                    + rho_ * value
                )

            emi, residual = complex_cg(matvec, rhs, emi, self.cg_iterations)
            residuals.append(residual)
        proposed = observed - emi
        cleaned = baseline + _expand_batch(gate, observed.ndim) * (proposed - baseline)
        return {
            "cleaned": cleaned,
            "emi_prediction": observed - cleaned,
            "gate": gate,
            "estimated_ratio": ratio,
            "cg_residual": torch.stack(residuals, dim=1),
            "stage_parameters": parameters,
        }
