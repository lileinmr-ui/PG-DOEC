from __future__ import annotations
import math
from typing import Dict, Sequence, Tuple
import torch
import torch.nn.functional as F
from torch import nn
Tensor = torch.Tensor
def complex_power(x: Tensor) -> Tensor:
    return x[..., 0].float().square() + x[..., 1].float().square()


def complex_multiply(x: Tensor, scalar: Tensor) -> Tensor:
    """
    Multiply real/imaginary pairs by a broadcast complex scalar.
    """
    xr, xi = x[..., 0], x[..., 1]
    sr, si = scalar[..., 0], scalar[..., 1]
    while sr.ndim < xr.ndim:
        sr = sr.unsqueeze(-1)
        si = si.unsqueeze(-1)
    return torch.stack(
        (xr * sr - xi * si, xr * si + xi * sr),
        dim=-1,
    )

def shift_readout_zero(x: Tensor, offset: int) -> Tensor:
    """Output n reads input n + offset, extending each readout row with zeros."""
    output = torch.zeros_like(x)
    length = x.shape[-2]
    if offset == 0:
        return x
    if abs(offset) >= length:
        return output
    if offset > 0:
        output[..., : length - offset, :] = x[..., offset:, :]
    else:
        shift = -offset
        output[..., shift:, :] = x[..., : length - shift, :]
    return output

class ComplexFIR(nn.Module):
    def __init__(self, coefficients_2ch: Tensor, trainable: bool):
        super().__init__()
        coefficients = torch.as_tensor(coefficients_2ch).float()
        if coefficients.ndim != 2 or coefficients.shape[1] != 2:
            raise ValueError(f"Expected [tap, 2] FIR coefficients, got {tuple(coefficients.shape)}")
        if coefficients.shape[0] % 2 != 1:
            raise ValueError("The FIR tap count must be odd")
        self.tap_count = int(coefficients.shape[0])
        if trainable:
            self.coefficients_2ch = nn.Parameter(coefficients.clone())
        else:
            self.register_buffer("coefficients_2ch", coefficients.clone())
    @property
    def offsets(self) -> Tuple[int, ...]:
        radius = self.tap_count // 2
        return tuple(range(-radius, radius + 1))

    def forward(self, x: Tensor) -> Tensor:
        output = torch.zeros_like(x)
        for tap, offset in enumerate(self.offsets):
            shifted = shift_readout_zero(x, offset)
            coefficient = self.coefficients_2ch[tap]
            output = output + complex_multiply(shifted, coefficient)
        return output
class SoftOuterCalibration(nn.Module):
    """
    Fit a complex gain for each integer delay on the outer stored rows.
    Combine predictions using a soft minimum over the residual powers.
    """

    def __init__(
        self,
        ky_size: int,
        outer_ranges: Sequence[Tuple[int, int]],
        delay_candidates: Sequence[int],
        temperature: float,
        gain_min: float,
        gain_max: float,
        eps: float,
    ):
        super().__init__()
        mask = torch.zeros(ky_size, dtype=torch.bool)
        for start, stop in outer_ranges:
            if not 0 <= start < stop <= ky_size:
                raise ValueError(f"Invalid row interval {(start, stop)}")
            mask[start:stop] = True
        if not bool(mask.any()):
            raise ValueError("At least one calibration row must be selected")
        self.register_buffer("outer_mask", mask)
        self.delay_candidates = tuple(int(x) for x in delay_candidates)
        self.temperature = float(temperature)
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)
        self.eps = float(eps)

    def _fit_scalar(self, prediction: Tensor, target: Tensor) -> Tensor:
        # prediction/target [B,outer_ky,kx,2]
        pr, pi = prediction[..., 0].float(), prediction[..., 1].float()
        tr, ti = target[..., 0].float(), target[..., 1].float()
        reduce_dims = tuple(range(1, pr.ndim))
        denominator = (pr.square() + pi.square()).sum(dim=reduce_dims).clamp_min(self.eps)
        alpha_real = (pr * tr + pi * ti).sum(dim=reduce_dims) / denominator
        alpha_imag = (pr * ti - pi * tr).sum(dim=reduce_dims) / denominator

        magnitude = torch.sqrt(alpha_real.square() + alpha_imag.square() + self.eps)
        clipped = magnitude.clamp(self.gain_min, self.gain_max)
        factor = clipped / magnitude.clamp_min(self.eps)
        return torch.stack(
            (alpha_real * factor, alpha_imag * factor),
            dim=-1,
        )
    def forward(
        self,
        base_prediction: Tensor,
        target_mixed: Tensor,
    ) -> Dict[str, Tensor]:
        calibrated_candidates = []
        alphas = []
        residual_scores = []
        target_outer = target_mixed[:, self.outer_mask]
        target_power = complex_power(target_outer).sum(dim=(1, 2)).clamp_min(self.eps)

        for delay in self.delay_candidates:
            shifted = shift_readout_zero(base_prediction, delay)
            shifted_outer = shifted[:, self.outer_mask]
            alpha = self._fit_scalar(shifted_outer, target_outer)
            calibrated = complex_multiply(shifted, alpha)
            residual = target_outer - calibrated[:, self.outer_mask]
            score = complex_power(residual).sum(dim=(1, 2)) / target_power
            calibrated_candidates.append(calibrated)
            alphas.append(alpha)
            residual_scores.append(score)

        score_tensor = torch.stack(residual_scores, dim=-1)
        weights = torch.softmax(
            -score_tensor / max(self.temperature, self.eps),
            dim=-1,
        )
        prediction_stack = torch.stack(calibrated_candidates, dim=1)
        calibrated = (prediction_stack * weights[:, :, None, None, None]).sum(dim=1)
        alpha_stack = torch.stack(alphas, dim=1)
        weighted_alpha = (alpha_stack * weights[:, :, None]).sum(dim=1)

        return {
            "prediction": calibrated,
            "delay_weights": weights,
            "alpha_2ch": weighted_alpha,
        }
class ComplexConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.real = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.imag = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
    def forward(self, x: Tensor) -> Tensor:
        # x [N,C,T,2]
        xr, xi = x[..., 0], x[..., 1]
        yr = self.real(xr) - self.imag(xi)
        yi = self.real(xi) + self.imag(xr)
        return torch.stack((yr, yi), dim=-1)
class ComplexChannelRMSNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)
    def forward(self, x: Tensor) -> Tensor:
        rms = torch.sqrt(
            x.float().square().sum(dim=-1).mean(dim=1, keepdim=True) + self.eps
        ).unsqueeze(-1)
        scale = torch.exp(self.log_scale).to(dtype=x.dtype)
        return x / rms.to(dtype=x.dtype) * scale
class ModReLU(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        self.eps = float(eps)
    def forward(self, x: Tensor) -> Tensor:
        magnitude = torch.sqrt(x[..., 0].float().square() + x[..., 1].float().square() + self.eps)
        activated = F.relu(magnitude + self.bias)
        factor = activated / magnitude.clamp_min(self.eps)
        return x * factor.to(dtype=x.dtype).unsqueeze(-1)
class ComplexDropout(nn.Module):
    def __init__(self, probability: float):
        super().__init__()
        self.probability = float(probability)
    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability <= 0:
            return x
        keep = 1.0 - self.probability
        mask = (
            torch.rand(
                x.shape[0],
                x.shape[1],
                x.shape[2],
                1,
                device=x.device,
                dtype=x.dtype,
            )
            < keep
        )
        return x * mask / keep
class ComplexTCNBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        self.norm1 = ComplexChannelRMSNorm(channels)
        self.conv1 = ComplexConv1d(channels, channels, kernel_size, dilation)
        self.act1 = ModReLU(channels)
        self.drop1 = ComplexDropout(dropout)
        self.norm2 = ComplexChannelRMSNorm(channels)
        self.conv2 = ComplexConv1d(channels, channels, kernel_size, dilation)
        self.act2 = ModReLU(channels)
        self.drop2 = ComplexDropout(dropout)
    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.drop1(self.act1(self.conv1(self.norm1(x))))
        x = self.drop2(self.act2(self.conv2(self.norm2(x))))
        return residual + x / math.sqrt(2.0)
class ComplexResidualTCN(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        dilations: Sequence[int],
        kernel_size: int,
        dropout: float,
        residual_limit: float,
        eps: float,
    ):
        super().__init__()
        self.stem = ComplexConv1d(2, hidden_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            ComplexTCNBlock(
                hidden_channels,
                kernel_size,
                int(dilation),
                dropout,
            )
            for dilation in dilations
        )
        self.head = ComplexConv1d(hidden_channels, 1, kernel_size=1)
        # A zero head initializes the residual correction at zero.
        nn.init.zeros_(self.head.real.weight)
        nn.init.zeros_(self.head.imag.weight)
        self.residual_limit = float(residual_limit)
        self.eps = float(eps)

    def forward(
        self,
        reference: Tensor,
        calibrated_fir: Tensor,
    ) -> Tensor:
        batch, ky, kx, _ = reference.shape
        # [B*ky, complex_channel=2, kx, 2]
        x = torch.stack((reference, calibrated_fir), dim=2).reshape(batch * ky, 2, kx, 2)
        input_scale = torch.sqrt(
            x.float().square().sum(dim=-1).mean(dim=(1, 2), keepdim=True) + self.eps
        ).unsqueeze(-1)
        normalized = x / input_scale.to(dtype=x.dtype)
        hidden = self.stem(normalized)
        for block in self.blocks:
            hidden = block(hidden)
        raw = self.head(hidden)[:, 0] * input_scale[:, 0]
        raw = raw.reshape(batch, ky, kx, 2)

        raw_rms = torch.sqrt(complex_power(raw).mean(dim=(1, 2)) + self.eps)
        base_rms = torch.sqrt(complex_power(calibrated_fir).mean(dim=(1, 2)) + self.eps)
        limit = self.residual_limit * base_rms
        # Bound the correction RMS relative to the calibrated FIR estimate.
        ratio = raw_rms / limit.clamp_min(self.eps)
        factor = torch.tanh(ratio) / ratio.clamp_min(self.eps)
        return raw * factor[:, None, None, None].to(dtype=raw.dtype)
def band_masks(ky_size: int, device: torch.device) -> Tensor:
    """Split 128 stored rows into groups of 16, 16, 32 and 64 from center out."""
    indices = torch.arange(ky_size, device=device)
    central_width = max(2, ky_size // 8)
    if central_width % 2 != 0:
        central_width += 1
    inner_side = max(1, ky_size // 16)
    middle_side = max(1, ky_size // 8)
    central_start = (ky_size - central_width) // 2
    central_stop = central_start + central_width
    inner_start = max(0, central_start - inner_side)
    inner_stop = min(ky_size, central_stop + inner_side)
    middle_start = max(0, inner_start - middle_side)
    middle_stop = min(ky_size, inner_stop + middle_side)

    central = (indices >= central_start) & (indices < central_stop)
    inner = ((indices >= inner_start) & (indices < central_start)) | (
        (indices >= central_stop) & (indices < inner_stop)
    )
    middle = ((indices >= middle_start) & (indices < inner_start)) | (
        (indices >= inner_stop) & (indices < middle_stop)
    )
    outer = ~(central | inner | middle)
    return torch.stack((central, inner, middle, outer), dim=0)

class ObservableMonotonicGate(nn.Module):
    def __init__(
        self,
        ky_size: int,
        delay_count: int,
        hidden: int,
        dropout: float,
        eps: float,
    ):
        super().__init__()
        self.ky_size = int(ky_size)
        self.delay_count = int(delay_count)
        self.eps = float(eps)
        # Seven features per region, three power ratios, the gain and the delay weights.
        self.feature_dim = 4 * 7 + 3 + 3 + self.delay_count
        self.network = nn.Sequential(
            nn.Linear(self.feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4),
        )
        final = self.network[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, -1.5)
    def _region_features(
        self,
        mix0: Tensor,
        mix1: Tensor,
        prediction: Tensor,
        mask: Tensor,
        total_mix1: Tensor,
        total_prediction: Tensor,
    ) -> Tensor:
        x0 = mix0[:, mask]
        x1 = mix1[:, mask]
        pred = prediction[:, mask]
        residual = x1 - pred

        p0 = complex_power(x0).mean(dim=(1, 2)).clamp_min(self.eps)
        p1 = complex_power(x1).mean(dim=(1, 2)).clamp_min(self.eps)
        pp = complex_power(pred).mean(dim=(1, 2)).clamp_min(self.eps)
        pr = complex_power(residual).mean(dim=(1, 2)).clamp_min(self.eps)

        xr, xi = pred[..., 0].float(), pred[..., 1].float()
        yr, yi = x1[..., 0].float(), x1[..., 1].float()
        cross_r = (xr * yr + xi * yi).sum(dim=(1, 2))
        cross_i = (xr * yi - xi * yr).sum(dim=(1, 2))
        coherence = torch.sqrt(cross_r.square() + cross_i.square() + self.eps) / torch.sqrt(
            complex_power(pred).sum(dim=(1, 2)) * complex_power(x1).sum(dim=(1, 2)) + self.eps
        )
        def log(value):
            return torch.log10(value.clamp_min(self.eps))
        return torch.stack(
            (
                log(p0 / p1),
                log(pp / p1),
                log(pr / p1),
                coherence.clamp(0.0, 1.0),
                (10.0 * log(p1 / pr) / 20.0).clamp(-5.0, 5.0),
                log(p1 / total_mix1),
                log(pp / total_prediction),
            ),
            dim=-1,
        )

    def observable_features(
        self,
        mix0: Tensor,
        mix1: Tensor,
        prediction: Tensor,
        alpha_2ch: Tensor,
        delay_weights: Tensor,
    ) -> Tensor:
        masks = band_masks(self.ky_size, mix0.device)
        total_mix1 = complex_power(mix1).mean(dim=(1, 2)).clamp_min(self.eps)
        total_prediction = complex_power(prediction).mean(dim=(1, 2)).clamp_min(self.eps)

        region_features = [
            self._region_features(
                mix0,
                mix1,
                prediction,
                masks[index],
                total_mix1,
                total_prediction,
            )
            for index in range(4)
        ]
        p1_regions = torch.stack(
            [complex_power(mix1[:, masks[index]]).mean(dim=(1, 2)) for index in range(4)],
            dim=-1,
        ).clamp_min(self.eps)
        global_ratios = torch.log10(p1_regions[:, 1:] / p1_regions[:, :1]).clamp(-8.0, 8.0)
        alpha_magnitude = torch.sqrt(alpha_2ch.square().sum(dim=-1, keepdim=True) + self.eps)
        features = torch.cat(
            (
                *region_features,
                global_ratios,
                alpha_2ch,
                alpha_magnitude,
                delay_weights,
            ),
            dim=-1,
        )
        return torch.nan_to_num(features, nan=0.0, posinf=8.0, neginf=-8.0).clamp(-8.0, 8.0)

    @staticmethod
    def monotonic_gates(logits: Tensor) -> Tensor:
        increments = torch.sigmoid(logits)
        gates = []
        current = increments[:, 0]
        gates.append(current)
        for index in range(1, 4):
            current = current + (1.0 - current) * increments[:, index]
            gates.append(current)
        return torch.stack(gates, dim=-1)

    def expand_to_ky(self, gates: Tensor, device: torch.device) -> Tensor:
        masks = band_masks(self.ky_size, device)
        output = torch.zeros(
            gates.shape[0],
            self.ky_size,
            device=device,
            dtype=gates.dtype,
        )
        for index in range(4):
            output[:, masks[index]] = gates[:, index : index + 1]
        return output[:, :, None, None]
    def forward(
        self,
        mix0: Tensor,
        mix1: Tensor,
        prediction: Tensor,
        alpha_2ch: Tensor,
        delay_weights: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        features = self.observable_features(mix0, mix1, prediction, alpha_2ch, delay_weights)
        gates = self.monotonic_gates(self.network(features))
        gate_map = self.expand_to_ky(gates, mix0.device)
        return gates, gate_map, features

class DirectionalPredictor(nn.Module):
    """Initial complex MR estimate for one target coil."""

    def __init__(self, coefficients):
        super().__init__()
        delays = (-2, -1, 0, 1, 2)
        pairs = torch.view_as_real(torch.as_tensor(coefficients, dtype=torch.complex64))
        self.fir = ComplexFIR(pairs, trainable=False)
        self.calibration = SoftOuterCalibration(
            ky_size=128,
            outer_ranges=((0, 32), (96, 128)),
            delay_candidates=delays,
            temperature=0.03,
            gain_min=0.4,
            gain_max=2.5,
            eps=1e-8,
        )
        self.residual_tcn = ComplexResidualTCN(
            hidden_channels=32,
            dilations=(1, 2, 4, 8, 16),
            kernel_size=3,
            dropout=0.05,
            residual_limit=0.35,
            eps=1e-8,
        )
        self.gate = ObservableMonotonicGate(
            ky_size=128,
            delay_count=len(delays),
            hidden=96,
            dropout=0.1,
            eps=1e-8,
        )
    def forward(self, reference, target):
        base = self.calibration(self.fir(reference), target)
        estimate = base["prediction"] + self.residual_tcn(reference, base["prediction"])
        _, weights, _ = self.gate(
            reference, target, estimate, base["alpha_2ch"], base["delay_weights"]
        )
        return torch.view_as_complex((target - weights * estimate).contiguous())
