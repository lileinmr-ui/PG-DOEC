from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .calibration import complex_pair, fit_emi, fit_mr
from .directional import DirectionalPredictor
from .operators import _nnls_covariance, _normalized_covariance
from .reference import JointMRPrior, UnrolledRefinement
from .relation import CalibrationRelation
from .spectral import BandTransferGainNet
def _concentration(removed):
    spectrum = np.fft.fft(removed, axis=-1, norm="ortho")
    power = np.mean(abs(spectrum) ** 2, axis=(0, 2))
    window = sum(np.roll(power, shift, axis=-1) for shift in range(-4, 5))
    total = power.sum(axis=-1)
    fraction = np.divide(window.max(axis=-1), total, out=np.zeros_like(total), where=total > 0)
    return fraction, window.argmax(axis=-1), power

def _spectral_refinement(observed, estimate, gates, prior, strength):
    """Shrink narrow residuals in F using the MR-only readout power spectrum."""
    fraction, centers, power = _concentration(observed - estimate)
    output = estimate.copy()
    for index in np.flatnonzero((gates > 0.5) & (fraction >= 0.5)):
        band = (centers[index] + np.arange(-4, 5)) % power.shape[-1]
        selected = power[index, band] >= 0.03 * power[index, band].max()
        band = band[selected]
        spectrum = np.fft.fft(estimate[:, index], axis=-1, norm="ortho")
        excess = np.maximum(np.mean(abs(spectrum) ** 2, axis=1) - prior, 0.0)
        denominator = prior + strength * excess
        gain = np.divide(prior, denominator, out=np.ones_like(prior), where=denominator > 0)
        spectrum[:, :, band] *= gain[:, None, band]
        output[:, index] = np.fft.ifft(spectrum, axis=-1, norm="ortho")
    return output

def _outer_gate(observed, reference, guard, threshold):
    """Return one weight per slice shared by both coils."""
    batch = torch.from_numpy(observed.transpose(1, 0, 2, 3))
    _, ratio = _nnls_covariance(
        _normalized_covariance(batch),
        torch.as_tensor(guard["mri_covariance"]),
        torch.as_tensor(guard["emi_covariance"]),
    )
    ratio = ratio.numpy()
    concentration, _, _ = _concentration(observed - reference)
    ramp = (np.log1p(ratio) - np.log1p(threshold)) / (np.log1p(3 * threshold) - np.log1p(threshold))
    weight = np.where(concentration >= 0.5, 0.0, np.clip(ramp, 0.0, 1.0))
    return dict(weight=weight, ratio=ratio, concentration=concentration)

class PGDOECNetwork(nn.Module):
    def __init__(self, mr, emi):
        super().__init__()
        self.directional = nn.ModuleList(DirectionalPredictor(h) for h in emi["fir"])
        self.joint_prior = JointMRPrior(mr["reference_kernel"], mr["coil_scales"])
        self.unroll = UnrolledRefinement(
            mr["reference_kernel"], emi["fir"].reshape(2, 1, 1, 13), mr["reference_guard"]
        )
        gain = None
        if "band_statistics" in emi:
            gain = BandTransferGainNet(mr["band_statistics"], emi["band_statistics"], bands=8)
        self.relation = CalibrationRelation(
            mr["relation_kernel"],
            emi["band_response"],
            mr["relation_guard"],
            gain,
            mri_weight=300.0,
            proximal_weight=0.1,
            learn_weights=False,
        )
    def reference(self, observed):
        """Form two directional estimates, then refine the pair jointly."""
        pair = torch.view_as_real(observed).contiguous()
        initial = torch.stack(
            [predictor(pair[:, 1 - c], pair[:, c]) for c, predictor in enumerate(self.directional)],
            dim=1,
        )
        prior = self.joint_prior(observed, initial)
        return self.unroll(observed, initial, prior)
def _restore_parameters(network, parameters):
    target = dict(network.named_parameters())
    if target.keys() != parameters.keys():
        missing = sorted(target.keys() - parameters.keys())
        unexpected = sorted(parameters.keys() - target.keys())
        raise ValueError(f"Checkpoint mismatch. Missing {missing}, unexpected {unexpected}")
    with torch.no_grad():
        for name, parameter in target.items():
            value = torch.from_numpy(parameters[name])
            if value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError(f"Incompatible parameter {name}")
            parameter.copy_(value)
def _native(tensor, scale):
    return tensor.detach().cpu().numpy().transpose(1, 0, 2, 3).astype(np.complex128) * scale

class PGDOEC:
    def __init__(self, state, device):
        self.device = torch.device(device)
        self.network = None
        self.threshold = float(state.pop("outer_threshold"))
        self.strength = float(state.pop("spectrum_shrinkage"))
        if self.threshold <= 0 or self.strength < 0:
            raise ValueError("Invalid outer threshold or spectral shrinkage")
        self.emi = {key[4:]: value for key, value in state.items() if key.startswith("emi.")}
        self.parameters = {key: value for key, value in state.items() if not key.startswith("emi.")}
        shapes = {
            "fir": (2, 13),
            "band_response": (2, 8, 128),
            "reference_covariance": (2, 2),
            "relation_covariance": (2, 2),
        }
        if "band_statistics" in self.emi:
            shapes["band_statistics"] = (32,)
        if {name: value.shape for name, value in self.emi.items()} != shapes:
            raise ValueError("Unexpected EMI calibration fields or shapes")

    @classmethod
    def from_pretrained(cls, path, device="cpu"):
        """Read a numeric NumPy archive without deserializing Python objects."""
        with np.load(path, allow_pickle=False) as archive:
            state = {name: archive[name] for name in archive.files}
        for key, value in state.items():
            if value.dtype.kind not in "fci" or not np.isfinite(value).all():
                raise ValueError(f"Expected finite numeric data for {key}")
        return cls(state, device)

    def calibrate(self, mr, emi=None):
        """Fit MR calibration and optionally replace the saved EMI fit.

        Pass a pure EMI array or sequence of arrays in the same coil order as
        the MR acquisition. Leaving EMI unspecified uses the checkpoint fit.
        """
        fit = self.emi if emi is None else fit_emi(emi, conditional="band_statistics" in self.emi)
        matched = fit_mr(mr, fit)
        network = PGDOECNetwork(matched, fit)
        _restore_parameters(network, self.parameters)
        network.to(self.device).eval()
        self.network = network
        self.scale = matched["scale"]
        self.prior = matched["power"]
        self.guard = matched["relation_guard"]
        return self

    @torch.no_grad()
    def predict(self, observed, return_diagnostics=False):
        if self.network is None:
            raise RuntimeError("Call calibrate with independent MR data before prediction")
        observed = complex_pair(observed, "Observed k-space")
        normalized = torch.as_tensor(
            observed.transpose(1, 0, 2, 3) / self.scale, dtype=torch.complex64, device=self.device
        )
        branch = self.network.reference(normalized)
        reference = _spectral_refinement(
            observed,
            _native(branch["cleaned"], self.scale),
            branch["gate"].cpu().numpy(),
            self.prior,
            self.strength,
        )
        diagnostics = _outer_gate(observed, reference, self.guard, self.threshold)
        weight = diagnostics["weight"]
        active = weight > 0
        result = reference.copy()
        if np.any(active):
            relation = self.network.relation(
                normalized[torch.as_tensor(active, device=self.device)]
            )
            candidate = _native(relation["cleaned"], self.scale)
            result[:, active] += weight[None, active, None, None] * (
                candidate - reference[:, active]
            )
            diagnostics["solver_relative_residual"] = (
                relation["solver_relative_residual"].cpu().numpy()
            )
            diagnostics["inner_weight"] = relation["gate"].cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("The reconstructed MR estimate contains nonfinite values")
        return (result, diagnostics) if return_diagnostics else result
