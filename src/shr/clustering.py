"""Outlier separation, silhouette-based k selection, and functional patch clustering."""

from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def separate_outlier_patches(
    patch_scores_norm: np.ndarray,
    z_thresh: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Separates sink/outlier patches via per-layer modified Z-score (MAD)."""
    n_patches, n_layers = patch_scores_norm.shape
    modified_z = np.zeros_like(patch_scores_norm, dtype=np.float64)

    for j in range(n_layers):
        col = patch_scores_norm[:, j]
        median = np.median(col)
        mad = np.median(np.abs(col - median))
        if mad > 1e-12:
            modified_z[:, j] = 0.6745 * (col - median) / mad

    per_patch_max_abs_z = np.max(np.abs(modified_z), axis=1)
    outlier_mask = per_patch_max_abs_z > z_thresh
    outlier_indices = np.where(outlier_mask)[0]
    inlier_mask = ~outlier_mask

    return inlier_mask, outlier_indices, {"per_patch_max_abs_z": per_patch_max_abs_z}


def select_optimal_k(
    patch_scores_norm: np.ndarray,
    k_range: Sequence[int] = range(2, 7),
    random_state: int = 42,
    low_support_min: int = 3,
) -> Tuple[int, Dict[int, float], Dict[str, Any]]:
    """Selects optimal cluster count k via silhouette score while avoiding degenerate clusters."""
    total_patches = patch_scores_norm.shape[0]
    scores: Dict[int, float] = {}
    min_cluster_sizes: Dict[int, int] = {}

    for k in k_range:
        if k >= total_patches or k < 2:
            continue
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(patch_scores_norm)
        if len(set(labels)) < 2:
            continue
        scores[k] = float(silhouette_score(patch_scores_norm, labels))
        min_cluster_sizes[k] = int(np.bincount(labels).min())

    if not scores:
        return min(4, max(1, total_patches)), scores, {"degenerate": True}

    healthy_ks = {k: s for k, s in scores.items() if min_cluster_sizes[k] >= low_support_min}
    if healthy_ks:
        best_k = max(healthy_ks, key=healthy_ks.get)
        return best_k, scores, {"degenerate": False, "min_cluster_sizes": min_cluster_sizes}

    best_k = max(min_cluster_sizes, key=min_cluster_sizes.get)
    return best_k, scores, {"degenerate": True, "min_cluster_sizes": min_cluster_sizes}


def discover_acoustic_clusters(
    patch_scores_norm: np.ndarray,
    patch_energy_norm: np.ndarray,
    n_clusters: int = 4,
    inlier_mask: Optional[np.ndarray] = None,
    outlier_indices: Optional[np.ndarray] = None,
    freq_range_hz: Optional[Tuple[float, float]] = None,
    random_state: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """
    Clusters patches by layer-wise routing profiles and computes empirical
    activation energy, routing entropy, dominant layer, and optional Hz centroid.
    """
    total_patches_all = patch_scores_norm.shape[0]
    if inlier_mask is None:
        inlier_mask = np.ones(total_patches_all, dtype=bool)
    if outlier_indices is None:
        outlier_indices = np.array([], dtype=int)

    fit_scores = patch_scores_norm[inlier_mask]
    fit_energy = patch_energy_norm[inlier_mask]
    fit_original_indices = np.where(inlier_mask)[0]

    n_clusters = min(n_clusters, max(1, fit_scores.shape[0]))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(fit_scores)

    grid_size = max(1, int(round(np.sqrt(total_patches_all))))
    row_indices_all = np.arange(total_patches_all) // grid_size
    row_indices_fit = row_indices_all[fit_original_indices]

    def _row_to_hz(row_val: float) -> Optional[float]:
        if freq_range_hz is None:
            return None
        f_min, f_max = freq_range_hz
        # Row 0 is top of spectrogram (high freq), row grid_size-1 is bottom (low freq)
        frac = 1.0 - (row_val / max(grid_size - 1, 1))
        return float(f_min + frac * (f_max - f_min))

    cluster_info: Dict[str, Dict[str, Any]] = {}
    color_cycle = plt.cm.tab10

    for i in range(n_clusters):
        mask = labels == i
        n_in_cluster = int(mask.sum())
        layer_totals = fit_scores[mask].sum(axis=0)
        centroid_row = float(row_indices_fit[mask].mean()) if n_in_cluster > 0 else 0.0
        activation_energy = float(fit_energy[mask].sum())

        layer_dist = layer_totals / (layer_totals.sum() + 1e-8)
        routing_entropy = float(-np.sum(layer_dist * np.log2(layer_dist + 1e-8)))
        dominant_layer = int(np.argmax(layer_totals))

        entry: Dict[str, Any] = {
            "scores": layer_totals,
            "centroid_row": centroid_row,
            "activation_energy": activation_energy,
            "routing_entropy": routing_entropy,
            "dominant_layer": dominant_layer,
            "patch_count": n_in_cluster,
            "patch_indices": fit_original_indices[mask],
            "low_support": n_in_cluster < 3,
            "color": color_cycle(i / max(n_clusters, 1)),
        }
        hz = _row_to_hz(centroid_row)
        if hz is not None:
            entry["centroid_hz"] = hz

        cluster_info[f"Functional Cluster {i + 1}"] = entry

    if len(outlier_indices) > 0:
        outlier_scores = patch_scores_norm[outlier_indices]
        outlier_energy = patch_energy_norm[outlier_indices]
        outlier_layer_totals = outlier_scores.sum(axis=0)
        outlier_layer_dist = outlier_layer_totals / (outlier_layer_totals.sum() + 1e-8)
        centroid_row = float(row_indices_all[outlier_indices].mean())

        entry = {
            "scores": outlier_layer_totals,
            "centroid_row": centroid_row,
            "patch_indices": np.asarray(outlier_indices, dtype=int),
            "activation_energy": float(outlier_energy.sum()),
            "routing_entropy": float(-np.sum(outlier_layer_dist * np.log2(outlier_layer_dist + 1e-8))),
            "dominant_layer": int(np.argmax(outlier_layer_totals)),
            "patch_count": int(len(outlier_indices)),
            "low_support": True,
            "is_outlier_group": True,
            "color": (0.35, 0.35, 0.35, 1.0),
        }
        hz = _row_to_hz(centroid_row)
        if hz is not None:
            entry["centroid_hz"] = hz

        cluster_info["Outlier Patches"] = entry

    return cluster_info
