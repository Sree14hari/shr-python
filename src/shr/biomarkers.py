"""Biomarker-Conditioned Spectral Routing (SHR v0.2.0).

Maps physical frequency biomarkers (F0, harmonics, formants, spectral noise,
temporal features) onto a model's 2D token grid and computes the
biomarker-by-layer attribution matrix:

    R_{k, l} = sum_{p, d} B_{k, p} * |A_{l, p, d} * d z_q / d A_{l, p, d}|
"""

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .analyzer import UniversalSHRAnalyzer

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def _hz_to_mel(hz: np.ndarray, htk: bool = True) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    # Slaney-style piecewise formula
    f_sp = 200.0 / 3.0
    mels = hz / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, mels)


def _mel_to_hz(mel: np.ndarray, htk: bool = True) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    f_sp = 200.0 / 3.0
    hz = f_sp * mel
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(mel >= min_log_mel, min_log_hz * np.exp(logstep * (mel - min_log_mel)), hz)


def mel_bins_to_hz(
    num_bins: int,
    fmin: float = 20.0,
    fmax: float = 8000.0,
    htk: bool = True,
) -> np.ndarray:
    """Returns center frequencies (Hz) for `num_bins` uniformly spaced Mel bins."""
    if num_bins <= 0:
        raise ValueError("num_bins must be positive.")
    mel_min = _hz_to_mel(np.asarray([fmin]), htk=htk)[0]
    mel_max = _hz_to_mel(np.asarray([fmax]), htk=htk)[0]
    mel_centers = np.linspace(mel_min, mel_max, num_bins)
    return _mel_to_hz(mel_centers, htk=htk)


def build_frequency_band_masks(
    grid_shape: Tuple[int, int],
    freq_bands_hz: Mapping[str, Sequence[Tuple[float, float]]],
    fmin: float = 20.0,
    fmax: float = 8000.0,
    mel_scale: bool = True,
    htk: bool = True,
    freq_axis: int = 0,
    low_freq_at_bottom: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Constructs flattened time-frequency membership masks B_{k, p} in {0, 1} aligned
    to a model's 2D token grid (H, W) with P = H * W patches.

    Parameters
    ----------
    grid_shape : (H, W)
        Patch grid dimensions matching the Transformer spatial tokens.
    freq_bands_hz : dict
        Maps biomarker name `k` to a list of (low_hz, high_hz) intervals.
    freq_axis : int
        0 if rows (H) correspond to frequency, 1 if columns (W) correspond to frequency.
    low_freq_at_bottom : bool
        Set True for spectrogram images where row 0 is high frequency (fmax) and
        row H-1 is low frequency (fmin).
    """
    h, w = int(grid_shape[0]), int(grid_shape[1])
    n_freq = h if freq_axis == 0 else w

    if mel_scale:
        bin_freqs = mel_bins_to_hz(n_freq, fmin=fmin, fmax=fmax, htk=htk)
    else:
        bin_freqs = np.linspace(fmin, fmax, n_freq)

    if low_freq_at_bottom:
        bin_freqs = bin_freqs[::-1]

    masks: Dict[str, np.ndarray] = {}
    for name, intervals in freq_bands_hz.items():
        mask_2d = np.zeros((h, w), dtype=np.float64)
        active = np.zeros(n_freq, dtype=bool)
        for lo, hi in intervals:
            active |= (bin_freqs >= float(lo)) & (bin_freqs <= float(hi))
        if freq_axis == 0:
            mask_2d[active, :] = 1.0
        else:
            mask_2d[:, active] = 1.0
        masks[str(name)] = mask_2d.reshape(-1)
    return masks


def build_biomarker_masks_from_f0(
    grid_shape: Tuple[int, int],
    f0_hz: float,
    num_harmonics: int = 5,
    harmonic_bw_hz: float = 40.0,
    formant_bands_hz: Optional[Sequence[Tuple[float, float]]] = None,
    noise_band_hz: Tuple[float, float] = (4000.0, 8000.0),
    fmin: float = 20.0,
    fmax: float = 8000.0,
    mel_scale: bool = True,
    htk: bool = True,
    freq_axis: int = 0,
    low_freq_at_bottom: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Helper to construct default membership masks B_{k, p} for F0, harmonic overtones,
    formants, and high-frequency spectral noise bands.
    """
    f0 = float(f0_hz)
    bw = float(harmonic_bw_hz)
    bands: Dict[str, List[Tuple[float, float]]] = {
        "F0": [(max(fmin, f0 - bw), min(fmax, f0 + bw))],
        "harmonics": [
            (max(fmin, n * f0 - bw), min(fmax, n * f0 + bw))
            for n in range(2, num_harmonics + 2)
            if n * f0 - bw <= fmax
        ],
        "noise": [(float(noise_band_hz[0]), float(noise_band_hz[1]))],
    }
    if formant_bands_hz is None:
        formant_bands_hz = [(300.0, 900.0), (900.0, 2500.0), (2500.0, 3800.0)]
    bands["formants"] = [(float(lo), float(hi)) for lo, hi in formant_bands_hz]

    return build_frequency_band_masks(
        grid_shape=grid_shape,
        freq_bands_hz=bands,
        fmin=fmin,
        fmax=fmax,
        mel_scale=mel_scale,
        htk=htk,
        freq_axis=freq_axis,
        low_freq_at_bottom=low_freq_at_bottom,
    )


def compute_biomarker_routing_matrix(
    analyzer: UniversalSHRAnalyzer,
    dataloader,
    biomarker_masks: Mapping[str, np.ndarray],
    num_samples: Optional[int] = 50,
    target_class: Optional[int] = None,
    routing_mode: str = "residual",
    show_progress: bool = False,
    eps: float = 1e-12,
) -> Dict[str, object]:
    """
    Computes the biomarker-by-layer attribution matrix:

        R_{k, l} = sum_{p, d} B_{k, p} * |A_{l, p, d} * d z_q / d A_{l, p, d}|

    where B_{k, p} is the time-frequency membership mask for biomarker k mapped
    to the model's patch grid p.
    """
    biomarker_names = list(biomarker_masks.keys())
    num_biomarkers = len(biomarker_names)
    num_layers = analyzer.num_layers
    matrix_sum = np.zeros((num_biomarkers, num_layers), dtype=np.float64)

    mask_tensors: List[torch.Tensor] = [
        torch.as_tensor(np.asarray(biomarker_masks[name], dtype=np.float32).reshape(-1), device=analyzer.device)
        for name in biomarker_names
    ]
    expected_p = mask_tensors[0].numel() if mask_tensors else 0
    for name, mt in zip(biomarker_names, mask_tensors):
        if mt.numel() != expected_p:
            raise ValueError(f"Biomarker mask '{name}' has length {mt.numel()}, expected {expected_p}.")

    analyzer.model.eval()
    iterator = tqdm(dataloader, desc="Biomarker SHR") if show_progress else dataloader
    count = 0

    for batch in iterator:
        if num_samples is not None and count >= num_samples:
            break
        images, labels = batch[0], batch[1].view(-1).to(analyzer.device)
        if target_class is not None:
            keep = labels == int(target_class)
            if not keep.any():
                continue
            images = images[keep.to(images.device)]
            labels = labels[keep]

        analyzer.model.zero_grad()
        acts: Dict[int, torch.Tensor] = {}
        grads: Dict[int, torch.Tensor] = {}
        hooks = analyzer._register_layer_hooks(
            range(num_layers), acts, grads, routing_mode=routing_mode
        )
        try:
            images = images.to(analyzer.device).detach().requires_grad_(True)
            logits = analyzer.extract_tensor(analyzer.model(images))
            if logits is None:
                continue
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            q_idx = (
                torch.full((logits.shape[0],), int(target_class), dtype=torch.long, device=analyzer.device)
                if target_class is not None
                else labels.long()
            )
            z_q = logits.gather(1, q_idx.unsqueeze(1)).squeeze(1)
            z_q.sum().backward()
        finally:
            for h in hooks:
                h.remove()

        bsz = int(images.shape[0])
        for l_idx in range(num_layers):
            if l_idx not in acts or l_idx not in grads:
                continue
            a_norm, ok = analyzer._to_batch_tokens_channel(acts[l_idx])
            g_norm, _ = analyzer._to_batch_tokens_channel(grads[l_idx])
            if not ok or a_norm is None or g_norm is None:
                continue
            off = analyzer._infer_cls_offset(a_norm.shape[1])
            a_sp = a_norm[:, off:, :]
            g_sp = g_norm[:, off:, :]

            # Sum |A_{l,p,d} * dz_q/dA_{l,p,d}| over feature dimension d -> (B, P)
            patch_attr = (a_sp * g_sp).abs().sum(dim=-1)
            if expected_p > 0 and patch_attr.shape[1] != expected_p:
                patch_attr = F.adaptive_avg_pool1d(patch_attr.unsqueeze(1), expected_p).squeeze(1)

            for k_idx, m_t in enumerate(mask_tensors):
                masked_sum = (patch_attr * m_t.unsqueeze(0)).sum(dim=-1).sum().item()
                matrix_sum[k_idx, l_idx] += float(masked_sum)

        count += bsz

    matrix = matrix_sum / max(count, 1)
    total = float(matrix.sum())
    norm_matrix = matrix / total if total > eps else np.zeros_like(matrix)

    mask_counts = np.asarray([float(mt.sum().item()) for mt in mask_tensors], dtype=np.float64)
    safe_counts = np.where(mask_counts > eps, mask_counts, 1.0)[:, None]
    mean_per_patch = np.where(mask_counts[:, None] > eps, matrix / safe_counts, 0.0)
    mpp_total = float(mean_per_patch.sum())
    mean_per_patch_norm = mean_per_patch / mpp_total if mpp_total > eps else np.zeros_like(mean_per_patch)

    return {
        "biomarker_names": biomarker_names,
        "matrix": matrix,
        "normalized_matrix": norm_matrix,
        "mask_patch_counts": mask_counts,
        "mean_per_patch_matrix": mean_per_patch,
        "mean_per_patch_normalized": mean_per_patch_norm,
        "num_samples": count,
        "zero_denominator": total <= eps,
    }


def perturb_spectrogram_mask(
    x: torch.Tensor,
    mask_2d: np.ndarray,
    mode: str = "zero",
    noise_std: Optional[float] = None,
    seed: int = 42,
) -> torch.Tensor:
    """
    Applies a controlled perturbation inside `mask_2d` for biomarker specificity validation
    or matched-energy noise control.

    Supported modes:
      - "zero": zeros out the masked region (e.g., harmonic removal).
      - "matched_energy_noise": replaces the masked region with Gaussian noise scaled to
        match the original L2 energy of the masked region.
      - "gaussian_noise": adds Gaussian noise with `noise_std` inside the masked region.
    """
    out = x.clone()
    m = torch.as_tensor(np.asarray(mask_2d, dtype=np.float32), device=out.device, dtype=out.dtype)
    while m.dim() < out.dim():
        m = m.unsqueeze(0)
    if m.shape[-2:] != out.shape[-2:]:
        m = F.interpolate(m.float().view(1, 1, *m.shape[-2:]), size=out.shape[-2:], mode="nearest").to(out.dtype)
        while m.dim() > out.dim():
            m = m.squeeze(0)

    gen = torch.Generator(device=out.device)
    gen.manual_seed(int(seed))

    if mode == "zero":
        return out * (1.0 - m)
    if mode == "matched_energy_noise":
        noise = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype) * m
        orig_energy = torch.norm(out * m)
        noise_energy = torch.norm(noise)
        if float(noise_energy.item()) > 1e-12:
            noise = noise * (orig_energy / noise_energy)
        return out * (1.0 - m) + noise
    if mode == "gaussian_noise":
        std = float(noise_std) if noise_std is not None else float((out * m).std().item() + 1e-6)
        noise = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype) * std
        return out + noise * m

    raise ValueError(f"Unknown perturbation mode '{mode}'. Use 'zero', 'matched_energy_noise', or 'gaussian_noise'.")
