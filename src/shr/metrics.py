"""Information-theoretic routing metrics for Spectral Harmonic Routing (SHR)."""

from typing import Dict, Mapping, Sequence, Union

import numpy as np

ScoreInput = Union[Mapping[int, float], Sequence[float], np.ndarray]


def _to_prob_vector(scores: ScoreInput, eps: float = 1e-12) -> np.ndarray:
    """Converts layer scores (dict, sequence, or array) into a normalized probability vector."""
    if isinstance(scores, Mapping):
        keys = sorted(scores.keys())
        arr = np.asarray([float(scores[k]) for k in keys], dtype=np.float64)
    else:
        arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if total <= eps:
        return np.zeros_like(arr)
    return arr / total


def routing_entropy(layer_scores: ScoreInput, eps: float = 1e-12) -> float:
    """
    Raw Shannon routing entropy (bits):

        H = -sum_{l=1}^L S_l * log2(S_l)
    """
    p = _to_prob_vector(layer_scores, eps=eps)
    nz = p[p > eps]
    if nz.size == 0:
        return 0.0
    return float(-np.sum(nz * np.log2(nz)))


def depth_normalized_entropy(layer_scores: ScoreInput, eps: float = 1e-12) -> float:
    """
    Depth-normalized routing entropy in [0, 1]:

        H_norm = (-sum_{l=1}^L S_l * log2(S_l)) / log2(L)

    Returns 0.0 when L <= 1 or when all scores are zero.
    """
    p = _to_prob_vector(layer_scores, eps=eps)
    num_layers = int(p.size)
    if num_layers <= 1:
        return 0.0
    h = routing_entropy(p, eps=eps)
    return float(np.clip(h / np.log2(num_layers), 0.0, 1.0))


def effective_routing_depth(layer_scores: ScoreInput, eps: float = 1e-12) -> float:
    """
    Effective routing depth (equivalent number of equally contributing layers):

        D_eff = 2^H

    For 12 equally weighted layers, H_norm = 1 and D_eff = 12; for attribution
    concentrated in one layer, H_norm = 0 and D_eff = 1.
    """
    h = routing_entropy(layer_scores, eps=eps)
    return float(2.0 ** h)


def compute_routing_entropy_metrics(layer_scores: ScoreInput, eps: float = 1e-12) -> Dict[str, float]:
    """Returns raw Shannon entropy, depth-normalized entropy, effective depth, and layer count."""
    p = _to_prob_vector(layer_scores, eps=eps)
    num_layers = int(p.size)
    h = routing_entropy(p, eps=eps)
    h_norm = float(np.clip(h / np.log2(num_layers), 0.0, 1.0)) if num_layers > 1 else 0.0
    return {
        "entropy": h,
        "normalized_entropy": h_norm,
        "effective_depth": float(2.0 ** h),
        "num_layers": float(num_layers),
    }


def jensen_shannon_divergence(p: ScoreInput, q: ScoreInput, eps: float = 1e-12) -> float:
    """
    Jensen-Shannon divergence (base-2, bounded in [0, 1]) between two routing distributions.
    """
    pv = _to_prob_vector(p, eps=eps)
    qv = _to_prob_vector(q, eps=eps)
    if pv.shape != qv.shape:
        raise ValueError(f"Distribution shape mismatch: {pv.shape} vs {qv.shape}")
    if pv.sum() <= eps and qv.sum() <= eps:
        return 0.0
    m = 0.5 * (pv + qv)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > eps) & (b > eps)
        if not np.any(mask):
            return 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    jsd = 0.5 * _kl(pv, m) + 0.5 * _kl(qv, m)
    return float(np.clip(jsd, 0.0, 1.0))
