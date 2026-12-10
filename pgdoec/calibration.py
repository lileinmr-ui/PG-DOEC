from __future__ import annotations
import numpy as np
import torch
from .operators import _nnls_covariance, _normalized_covariance
from .spectral import calibration_band_statistics, smooth_partition_windows

def complex_pair(data, label):
    """Validate the public channel-first convention and promote to complex128."""
    array = np.asarray(data)
    if (
        array.ndim != 4
        or array.shape[0] != 2
        or array.shape[1] == 0
        or array.shape[-2:] != (128, 128)
        or not np.iscomplexobj(array)
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{label} must be a finite complex array [2, slices, 128, 128]")
    return np.ascontiguousarray(array, dtype=np.complex128)

def _covariance(records):
    gram = np.zeros((2, 2), dtype=np.complex128)
    for record in records:
        samples = record.reshape(2, -1)
        gram += samples @ samples.conj().T
    if not np.isfinite(gram).all() or np.any(gram.diagonal().real <= 0):
        raise ValueError("Calibration requires positive finite power in both coils")
    return gram / np.trace(gram).real

def _guard(mr, emi_covariance):
    """Fit a conservative ratio threshold from the MR-only slice variations."""
    covariance = _covariance([mr])
    slices = torch.from_numpy(mr.transpose(1, 0, 2, 3).copy())
    _, ratios = _nnls_covariance(
        _normalized_covariance(slices),
        torch.from_numpy(covariance),
        torch.as_tensor(emi_covariance),
    )
    floor = 1.5 * float(ratios.max()) + 1e-4
    return dict(
        mri_covariance=covariance,
        emi_covariance=emi_covariance,
        ratio_floor=floor,
        transition=max(floor, 0.01),
    )

def _solve_filter(gram, rhs, ridge):
    gram = (gram + gram.conj().T) * 0.5
    scale = np.trace(gram).real / len(rhs)
    if scale <= 0:
        return np.zeros_like(rhs)
    return np.linalg.solve(gram + ridge * scale * np.eye(len(rhs)), rhs)

def _readout_kernels(records):
    """Estimate the two zero-padded 13-tap FIR filters used in the reference branch."""
    kernels = np.empty((2, 13), dtype=np.complex64)
    for target in (0, 1):
        gram = np.zeros((13, 13), dtype=np.complex128)
        rhs = np.zeros(13, dtype=np.complex128)
        for record in records:
            reference = np.pad(record[1 - target], ((0, 0), (0, 0), (6, 6)))
            windows = np.lib.stride_tricks.sliding_window_view(reference, 13, axis=-1)
            design = np.ascontiguousarray(windows).reshape(-1, 13)
            gram += design.conj().T @ design
            rhs += design.conj().T @ record[target].reshape(-1)
        kernels[target] = _solve_filter(gram, rhs, ridge=1e-6)
    return kernels

def _band_responses(records):
    """Fit weighted FIRs in eight periodic readout bands for the relation branch."""
    width = records[0].shape[-1]
    windows = smooth_partition_windows(width, 8)
    offsets = np.arange(-6, 7)
    phase = np.exp(2j * np.pi * np.fft.fftfreq(width)[:, None] * offsets[None, :])
    power = np.zeros((2, width), dtype=np.float64)
    cross = np.zeros((2, width), dtype=np.complex128)
    for record in records:
        spectrum = np.fft.fft(record, axis=-1, norm="ortho").reshape(2, -1, width)
        power += np.sum(abs(spectrum) ** 2, axis=1)
        for target in (0, 1):
            cross[target] += np.sum(spectrum[1 - target].conj() * spectrum[target], axis=0)

    coefficients = np.zeros((2, 8, 13), dtype=np.complex128)
    for target in (0, 1):
        for band, weight in enumerate(windows):
            gram = phase.conj().T @ ((weight * power[1 - target])[:, None] * phase)
            rhs = phase.conj().T @ (weight * cross[target])
            coefficients[target, band] = _solve_filter(gram, rhs, ridge=1e-3)
    return np.einsum("ckt,nt->ckn", coefficients, phase) * windows[None, :, :]

def fit_emi(emi, conditional):
    """Pool pure EMI scans before fitting the covariance and the two filter banks."""
    if isinstance(emi, np.ndarray) and emi.ndim == 4:
        emi = [emi]
    records = [complex_pair(x, "EMI calibration") for x in emi]
    if not records:
        raise ValueError("At least one EMI-only acquisition is required")
    covariance = _covariance(records)
    fit = {
        "fir": _readout_kernels(records),
        "reference_covariance": covariance,
        "relation_covariance": covariance,
        "band_response": _band_responses(records),
    }
    if conditional:
        fit["band_statistics"] = calibration_band_statistics(records, bands=8).numpy()
    return fit

def fit_mri_predictor(cal_mri, ridge=1e-3, kernel_size=3):
    """Fit target0<-coil1 and target1<-coil0 on calibration slices only.

    The coefficients use the same non-conjugating cross-correlation convention
    as ``torch.conv2d``.  Zero padding is included in the least-squares design,
    rather than circularly wrapping the acquired k-space boundaries.  Ridge is
    dimensionless: lambda = ridge * mean diagonal energy of X^H X.
    """
    signal = np.asarray(cal_mri, dtype=np.complex128)
    size = int(kernel_size)
    if signal.ndim != 4 or signal.shape[0] != 2 or not np.isfinite(signal).all():
        raise ValueError("Calibration MRI must be finite complex [2,Z,H,W]")
    if size < 1 or size % 2 != 1 or size != kernel_size:
        raise ValueError("kernel_size must be a positive odd integer")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("A finite positive normalized ridge is required")
    count = size * size
    coefficients = np.zeros((2, 1, size, size), dtype=np.complex128)
    for target in range(2):
        reference = signal[1 - target]
        padded = np.pad(
            reference, ((0, 0), (size // 2, size // 2), (size // 2, size // 2)), mode="constant"
        )
        windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(-2, -1))
        design = windows.reshape(-1, count)
        response = signal[target].reshape(-1)
        gram = design.conj().T @ design
        scale = float(np.trace(gram).real / count)
        if scale <= np.finfo(float).tiny:
            continue
        solution = np.linalg.solve(gram + ridge * scale * np.eye(count), design.conj().T @ response)
        coefficients[target, 0] = solution.reshape(size, size)
    return coefficients

def fit_mr(mr, emi):
    """Fit both MR constraints, the shared RMS scale, and the readout power prior."""
    mr = complex_pair(mr, "MR calibration")
    scale = float(np.sqrt(np.mean(abs(mr) ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("MR calibration requires a positive finite RMS amplitude")
    normalized = mr / scale
    # Retain the calibrated signal units of each fit. Relative ridge regularization
    # makes the two predictor fits scale-invariant up to numerical roundoff.
    fit = {
        "scale": scale,
        "coil_scales": np.sqrt(np.mean(abs(normalized) ** 2, axis=(1, 2, 3))).astype(np.float32),
        "power": np.mean(abs(np.fft.fft(mr, axis=-1, norm="ortho")) ** 2, axis=(1, 2)),
        "reference_guard": _guard(normalized, emi["reference_covariance"]),
        "relation_guard": _guard(mr, emi["relation_covariance"]),
        "reference_kernel": fit_mri_predictor(normalized),
        "relation_kernel": fit_mri_predictor(mr),
    }
    if "band_statistics" in emi:
        fit["band_statistics"] = calibration_band_statistics(mr, bands=8)
    return fit
