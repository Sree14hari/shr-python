"""Fusion-Aware Spectral Routing utilities for multi-branch ensembles (SHR v0.2.0)."""

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .ablation import LayerAblator, _eval_accuracy
from .metrics import jensen_shannon_divergence


def compute_joint_routing_distribution(
    branch_layer_scores: Mapping[str, Mapping[int, float]],
    eps: float = 1e-12,
) -> Dict[str, object]:
    """
    Computes the joint branch-layer routing distribution and branch-level mass:

        P_{b, l} = r_{b, l} / sum_{b', j} r_{b', j}
        M_b      = sum_l P_{b, l}
    """
    total = 0.0
    for scores in branch_layer_scores.values():
        for val in scores.values():
            total += max(0.0, float(val))

    zero_denominator = total <= eps
    joint: Dict[str, Dict[int, float]] = {}
    branch_mass: Dict[str, float] = {}

    for branch, scores in branch_layer_scores.items():
        if zero_denominator:
            b_dist = {int(l): 0.0 for l in sorted(scores.keys())}
        else:
            b_dist = {int(l): max(0.0, float(v)) / total for l, v in sorted(scores.items())}
        joint[str(branch)] = b_dist
        branch_mass[str(branch)] = float(sum(b_dist.values()))

    return {
        "joint_distribution": joint,
        "branch_mass": branch_mass,
        "zero_denominator": zero_denominator,
    }


def _flatten_joint(joint: Mapping[str, Mapping[int, float]]) -> np.ndarray:
    vals: List[float] = []
    for branch in sorted(joint.keys()):
        scores = joint[branch]
        for layer_idx in sorted(scores.keys()):
            vals.append(max(0.0, float(scores[layer_idx])))
    return np.asarray(vals, dtype=np.float64)


def compare_fusion_distributions(
    pre_fusion: Mapping[str, Mapping[int, float]],
    post_fusion: Mapping[str, Mapping[int, float]],
    eps: float = 1e-12,
) -> Dict[str, object]:
    """
    Compares pre-fusion and post-fusion joint branch-layer routing distributions using
    Jensen-Shannon divergence (base-2, in [0, 1]) and branch mass deltas.
    """
    pre_out = compute_joint_routing_distribution(pre_fusion, eps=eps)
    post_out = compute_joint_routing_distribution(post_fusion, eps=eps)

    pre_joint = pre_out["joint_distribution"]
    post_joint = post_out["joint_distribution"]
    branches = sorted(set(pre_joint.keys()) | set(post_joint.keys()))

    pre_vec: List[float] = []
    post_vec: List[float] = []
    for b in branches:
        pre_s = pre_joint.get(b, {})
        post_s = post_joint.get(b, {})
        layers = sorted(set(pre_s.keys()) | set(post_s.keys()))
        for l in layers:
            pre_vec.append(float(pre_s.get(l, 0.0)))
            post_vec.append(float(post_s.get(l, 0.0)))

    jsd = jensen_shannon_divergence(np.asarray(pre_vec), np.asarray(post_vec), eps=eps)
    branch_delta = {
        b: float(post_out["branch_mass"].get(b, 0.0) - pre_out["branch_mass"].get(b, 0.0))
        for b in branches
    }

    return {
        "js_divergence": jsd,
        "pre_branch_mass": pre_out["branch_mass"],
        "post_branch_mass": post_out["branch_mass"],
        "branch_mass_delta": branch_delta,
    }


def expected_branch_share(
    baseline_masses: Mapping[str, float],
    weights: Mapping[str, float],
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Computes expected branch attribution share under simple scalar fusion weights
    (chain-rule gradient rescaling control):

        M_b(w) = (M_{b,0} * w_b) / sum_{b'} (M_{b',0} * w_{b'})

    For two branches with baseline masses (0.5348, 0.4652) and weights (w, 1 - w),
    this yields:

        M_V(w) = (0.5348 * w) / (0.5348 * w + 0.4652 * (1 - w))
    """
    branches = sorted(baseline_masses.keys())
    scaled = {b: max(0.0, float(baseline_masses[b])) * max(0.0, float(weights.get(b, 0.0))) for b in branches}
    denom = float(sum(scaled.values()))
    if denom <= eps:
        return {b: 0.0 for b in branches}
    return {b: val / denom for b, val in scaled.items()}


def sweep_fusion_weights(
    branch_a: str,
    branch_b: str,
    baseline_masses: Mapping[str, float],
    weights: Sequence[float],
    observed_shares: Optional[Sequence[Mapping[str, float]]] = None,
) -> List[Dict[str, float]]:
    """
    Sweeps scalar weight w in [0, 1] for branch_a (with 1 - w for branch_b) and
    compares expected chain-rule attribution shares against optional observed shares.
    """
    rows: List[Dict[str, float]] = []
    for idx, w in enumerate(weights):
        w_f = float(w)
        exp = expected_branch_share(baseline_masses, {branch_a: w_f, branch_b: 1.0 - w_f})
        row: Dict[str, float] = {
            "weight_a": w_f,
            "weight_b": 1.0 - w_f,
            f"expected_{branch_a}": float(exp.get(branch_a, 0.0)),
            f"expected_{branch_b}": float(exp.get(branch_b, 0.0)),
        }
        if observed_shares is not None and idx < len(observed_shares):
            obs = observed_shares[idx]
            obs_a = float(obs.get(branch_a, 0.0))
            obs_b = float(obs.get(branch_b, 0.0))
            row[f"observed_{branch_a}"] = obs_a
            row[f"observed_{branch_b}"] = obs_b
            row[f"residual_{branch_a}"] = obs_a - row[f"expected_{branch_a}"]
            row[f"residual_{branch_b}"] = obs_b - row[f"expected_{branch_b}"]
        rows.append(row)
    return rows


def evaluate_branch_removal(
    model: nn.Module,
    dataloader,
    branch_modules: Mapping[str, nn.Module],
    device: torch.device,
    max_samples: Optional[int] = None,
    mode: str = "zero",
) -> Dict[str, object]:
    """
    Evaluates predictive dependence on each branch by ablating one branch module at a time.
    """
    baseline_acc = _eval_accuracy(model, dataloader, device, max_samples=max_samples)
    branch_results: Dict[str, Dict[str, float]] = {}

    for name, mod in branch_modules.items():
        with LayerAblator([mod], [0], mode=mode):
            abl_acc = _eval_accuracy(model, dataloader, device, max_samples=max_samples)
        branch_results[str(name)] = {
            "ablated_accuracy": float(abl_acc),
            "accuracy_drop": float(baseline_acc - abl_acc),
        }

    return {
        "baseline_accuracy": float(baseline_acc),
        "branches": branch_results,
    }
