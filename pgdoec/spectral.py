from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
SUPPORTED_BANDS = (1, 2, 4, 8)
def smooth_partition_windows(width: int, bands: int) -> np.ndarray:
    if not isinstance(width, (int, np.integer)) or isinstance(width, bool) or width < 1:
        raise ValueError("width must be a positive integer")
    if bands not in SUPPORTED_BANDS or isinstance(bands, bool):
        raise ValueError("bands must be one of 1, 2, 4, 8")
    if width < bands:
        raise ValueError("readout width must be at least the band count")
    if bands == 1:
        return np.ones((1, width), dtype=np.float64)
    frequencies = np.fft.fftfreq(width)
    centers = np.arange(bands, dtype=np.float64)[:, None] / bands
    distance = np.abs((frequencies[None, :] - centers + 0.5) % 1.0 - 0.5)
    normalized_distance = distance * bands
    windows = np.where(
        normalized_distance < 1.0, 0.5 * (1.0 + np.cos(np.pi * normalized_distance)), 0.0
    )
    windows = np.maximum(windows, 0.0)
    total = windows.sum(axis=0)
    if not np.all(total > 0):
        raise ArithmeticError("frequency partition does not cover all readout bins")
    return windows / total
def _validate_pair(value, name="value"):
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 4
        or value.shape[1] != 2
        or not value.is_complex()
        or not torch.isfinite(value).all()
        or min(value.shape) <= 0
    ):
        raise ValueError(f"{name} must be finite complex [batch,2,rows,readout]")
    return value
def _validate_bands(bands, width):
    if isinstance(bands, bool) or bands not in SUPPORTED_BANDS or width < bands:
        raise ValueError("bands must be one of 1, 2, 4 or 8 and not exceed readout width")
    return int(bands)
def _windows(width, bands, reference):
    _validate_bands(bands, width)
    return torch.as_tensor(
        smooth_partition_windows(width, bands), device=reference.device, dtype=reference.real.dtype
    )
def _second_moments(observed, bands, pool=False):
    _validate_pair(observed, "observed")
    windows = _windows(observed.shape[-1], bands, observed)
    if pool:
        scale = observed.abs().amax().reshape(1, 1, 1, 1)
    else:
        scale = observed.abs().amax(dim=(1, 2, 3), keepdim=True)
    denominator = torch.where(scale > 0, scale, torch.ones_like(scale))
    spectrum = torch.fft.fft(observed / denominator, dim=-1, norm="ortho")
    frequency_power = spectrum.abs().square().sum(dim=-2)
    powers = torch.einsum("bcw,kw->bck", frequency_power, windows)
    frequency_cross = (spectrum[:, 0] * spectrum[:, 1].conj()).sum(dim=-2)
    cross = torch.einsum("bw,kw->bk", frequency_cross, windows.to(spectrum.dtype))
    if pool:
        powers, cross = powers.sum(dim=0, keepdim=True), cross.sum(dim=0, keepdim=True)
    return powers, cross

def _features_from_moments(powers, cross):
    total = powers.sum(dim=(1, 2), keepdim=True)
    denominator = torch.where(total > 0, total, torch.ones_like(total))
    relative_power = powers / denominator
    relative_cross = cross / denominator[:, 0]
    coherence_power = relative_power[:, 0] * relative_power[:, 1]
    positive = coherence_power > 0
    safe_denominator = torch.where(
        positive, coherence_power, torch.ones_like(coherence_power)
    ).sqrt()
    coherence = relative_cross / safe_denominator
    coherence = torch.where(positive, coherence, torch.zeros_like(coherence))
    return torch.cat((relative_power.flatten(1), coherence.real, coherence.imag), dim=1)
def band_statistics(observed, bands=4):
    """Return relative powers and complex cross-coil coherence for each band.

    Pool stored rows within a slice and use the same unshifted FFT windows
    as the EMI calibration.
    """
    return _features_from_moments(*_second_moments(observed, bands, pool=False))
def _calibration_tensor(record):
    if isinstance(record, torch.Tensor):
        value = record.detach()
        if value.ndim == 3 and value.shape[0] == 2:
            value = value[None]
        return _validate_pair(value, "calibration tensor")
    value = np.asarray(record)
    if value.ndim == 3 and value.shape[0] == 2:
        value = value[None]
    elif value.ndim == 4 and value.shape[0] == 2:
        value = np.moveaxis(value, 1, 0)
    else:
        raise ValueError("NumPy calibration must be native complex [2,H,W] or [2,Z,H,W]")
    return _validate_pair(torch.as_tensor(np.ascontiguousarray(value)), "calibration array")

@torch.no_grad()
def calibration_band_statistics(records, bands=4):
    collection = [records] if isinstance(records, (torch.Tensor, np.ndarray)) else list(records)
    if not collection:
        raise ValueError("A nonempty independent calibration pool is required")
    values = [_calibration_tensor(x).to(device="cpu", dtype=torch.complex128) for x in collection]
    try:
        pooled = torch.cat(values, dim=0)
    except RuntimeError as error:
        raise ValueError("Calibration records must share row/readout dimensions") from error
    return _features_from_moments(*_second_moments(pooled, bands, pool=True))[0].detach()
def _radial_coefficient_bound(raw, maximum):
    rms = torch.linalg.vector_norm(raw, dim=-1, keepdim=True) / math.sqrt(raw.shape[-1])
    safe = torch.where(rms > 0, rms, torch.ones_like(rms))
    factor = maximum * torch.tanh(rms) / safe
    factor = torch.where(rms > 0, factor, torch.full_like(factor, maximum))
    return raw * factor

class BandTransferGainNet(nn.Module):
    def __init__(
        self,
        mri_statistics,
        emi_statistics,
        bands=4,
        hidden=32,
        max_relative_delta=0.25,
        dtype=torch.float32,
    ):
        super().__init__()
        _validate_bands(bands, bands)
        if (
            isinstance(hidden, bool)
            or int(hidden) < 1
            or not math.isfinite(float(max_relative_delta))
            or max_relative_delta <= 0
        ):
            raise ValueError("Positive hidden size and finite positive relative bound required")
        self.bands, self.max_relative_delta = int(bands), float(max_relative_delta)
        for name, supplied in (
            ("mri_statistics", mri_statistics),
            ("emi_statistics", emi_statistics),
        ):
            value = torch.as_tensor(supplied, dtype=dtype).detach().clone()
            if value.shape != (4 * self.bands,) or not torch.isfinite(value).all():
                raise ValueError("Each frozen calibration feature vector must have shape [4K]")
            self.register_buffer(name, value)
        self.network = nn.Sequential(
            nn.Linear(12 * self.bands, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 4 * self.bands),
        ).to(dtype=dtype)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, observed):
        observable = band_statistics(observed, self.bands)
        batch = observed.shape[0]
        calibration = torch.cat((self.mri_statistics, self.emi_statistics)).to(observable)
        features = torch.cat((observable, calibration[None].expand(batch, -1)), dim=1)
        raw = self.network(features.to(self.network[0].weight.dtype)).to(observed.real.dtype)
        raw = raw.reshape(batch, 2, self.bands, 2)
        raw_complex = torch.complex(raw[..., 0], raw[..., 1])
        delta = _radial_coefficient_bound(raw_complex, self.max_relative_delta)
        active = observed.abs().amax(dim=(1, 2, 3)) > 0
        delta = torch.where(active[:, None, None], delta, torch.zeros_like(delta))
        return {
            "coefficient_delta": delta,
            "relative_gain": 1 + delta,
            "features": features,
            "coefficient_relative_rms": torch.linalg.vector_norm(delta, dim=-1)
            / math.sqrt(self.bands),
        }
def apply_relative_band_gain(base_band_transfer, coefficient_delta, relative_transfer_bound=0.25):
    if (
        not isinstance(coefficient_delta, torch.Tensor)
        or coefficient_delta.ndim != 3
        or coefficient_delta.shape[1] != 2
        or not coefficient_delta.is_complex()
        or not torch.isfinite(coefficient_delta).all()
    ):
        raise ValueError("coefficient_delta must be finite complex [B,2,K]")
    base = torch.as_tensor(
        base_band_transfer, device=coefficient_delta.device, dtype=coefficient_delta.dtype
    )
    if base.ndim == 3:
        base = base[None]
    if (
        base.ndim != 4
        or base.shape[1:3] != coefficient_delta.shape[1:]
        or base.shape[0] not in (1, coefficient_delta.shape[0])
        or base.shape[-1] <= 0
        or not torch.isfinite(base).all()
    ):
        raise ValueError("Expected windowed expert transfer [2,K,W] or [B,2,K,W]")
    original = base.sum(dim=-2)
    increment = (base * coefficient_delta[..., None]).sum(dim=-2)
    if relative_transfer_bound is not None:
        rho = float(relative_transfer_bound)
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError("A frequency-transfer bound must be finite positive or None")
        radius = torch.linalg.vector_norm(increment, dim=-1, keepdim=True)
        target_radius = rho * torch.linalg.vector_norm(original, dim=-1, keepdim=True)
        safe_target = torch.where(target_radius > 0, target_radius, torch.ones_like(target_radius))
        safe_radius = torch.where(radius > 0, radius, torch.ones_like(radius))
        factor = target_radius * torch.tanh(radius / safe_target) / safe_radius
        factor = torch.where(radius > 0, factor, torch.ones_like(factor))
        factor = torch.where(target_radius > 0, factor, torch.zeros_like(factor))
        increment = increment * factor
    return original + increment
