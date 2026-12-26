"""Intervention-Validated Spectral Routing (IVSR) for SHR v0.2.0."""

from typing import Dict, Mapping, Optional

import numpy as np
import torch

from .ablation import LayerAblator
from .analyzer import UniversalSHRAnalyzer
from .metrics import compute_routing_entropy_metrics


def compute_layer_intervention_effects(
    analyzer: UniversalSHRAnalyzer,
    dataloader,
    target_class: Optional[int] = None,
    max_samples: Optional[int] = None,
    mode: str = "bypass",
) -> Dict[int, float]:
    """
    Computes mean per-layer causal intervention effect on the target-class logit:

        C_l(x) = |z_q(x) - z_q^{(-l)}(x)|

    where z_q^{(-l)}(x) is the target-class logit after applying a controlled
    layer intervention (`LayerAblator(..., mode=mode)`) to layer l.
    """
    analyzer.model.eval()
    effects_sum = {i: 0.0 for i in range(analyzer.num_layers)}
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            if max_samples is not None and total_samples >= max_samples:
                break
            images = batch[0].to(analyzer.device)
            labels = batch[1].view(-1).to(analyzer.device)

            if target_class is not None:
                mask = labels == int(target_class)
                if not mask.any():
                    continue
                images = images[mask]
                labels = labels[mask]

            base_logits = UniversalSHRAnalyzer.extract_tensor(analyzer.model(images))
            if base_logits is None:
                continue
            if base_logits.dim() == 1:
                base_logits = base_logits.unsqueeze(0)
            q_idx = (
                torch.full((base_logits.shape[0],), int(target_class), dtype=torch.long, device=analyzer.device)
                if target_class is not None
                else labels.long()
            )
            z_base = base_logits.gather(1, q_idx.unsqueeze(1)).squeeze(1)

            bsz = int(images.shape[0])
            for layer_idx in range(analyzer.num_layers):
                with LayerAblator(analyzer.layers, [layer_idx], mode=mode):
                    abl_logits = UniversalSHRAnalyzer.extract_tensor(analyzer.model(images))
                    if abl_logits is None:
                        continue
                    if abl_logits.dim() == 1:
                        abl_logits = abl_logits.unsqueeze(0)
                    z_abl = abl_logits.gather(1, q_idx.unsqueeze(1)).squeeze(1)
                    effects_sum[layer_idx] += float((z_base - z_abl).abs().sum().item())

            total_samples += bsz

    if total_samples == 0:
        return {i: 0.0 for i in range(analyzer.num_layers)}
    return {i: effects_sum[i] / total_samples for i in range(analyzer.num_layers)}


def compute_ivsr_scores(
    layer_attribution: Mapping[int, float],
    intervention_effects: Mapping[int, float],
    combination: str = "product",
    eps: float = 1e-12,
) -> Dict[str, object]:
    """
    Combines normalized attribution scores S_l with measured intervention effects C_l.

    Supported `combination` modes:
      - "product" (default): R_l* = (S_l * C_l) / sum_j (S_j * C_j)
      - "geometric":         R_l* = sqrt(S_l * C_l) / sum_j sqrt(S_j * C_j)
      - "sum":               R_l* = (S_l_norm + C_l_norm) / sum_j (S_j_norm + C_j_norm)

    Explicitly handles zero denominators without producing NaN/Inf.
    """
    keys = sorted(set(layer_attribution.keys()) | set(intervention_effects.keys()))
    s = np.asarray([max(0.0, float(layer_attribution.get(k, 0.0))) for k in keys], dtype=np.float64)
    c = np.asarray([max(0.0, float(intervention_effects.get(k, 0.0))) for k in keys], dtype=np.float64)

    s_sum = float(s.sum())
    c_sum = float(c.sum())
    s_norm = s / s_sum if s_sum > eps else np.zeros_like(s)
    c_norm = c / c_sum if c_sum > eps else np.zeros_like(c)

    if combination == "product":
        raw = s_norm * c_norm
    elif combination == "geometric":
        raw = np.sqrt(s_norm * c_norm)
    elif combination == "sum":
        raw = s_norm + c_norm
    else:
        raise ValueError(f"Unknown combination mode '{combination}'. Use 'product', 'geometric', or 'sum'.")

    denom = float(raw.sum())
    zero_denominator = denom <= eps
    if zero_denominator:
        norm = np.zeros_like(raw)
    else:
        norm = raw / denom

    scores_dict = {int(k): float(v) for k, v in zip(keys, norm)}
    return {
        "scores": scores_dict,
        "combination": combination,
        "zero_denominator": zero_denominator,
        "entropy_metrics": compute_routing_entropy_metrics(scores_dict, eps=eps),
    }


def compute_ivsr(
    analyzer: UniversalSHRAnalyzer,
    dataloader,
    num_samples: Optional[int] = 50,
    target_class: Optional[int] = None,
    mode: str = "bypass",
    combination: str = "product",
    routing_mode: str = "residual",
    show_progress: bool = False,
) -> Dict[str, object]:
    """
    End-to-end Intervention-Validated Spectral Routing (IVSR) pipeline:
    computes S_l, C_l, and R_l* together with entropy diagnostics.
    """
    layer_scores, _, _ = analyzer.compute_patch_routing_scores(
        dataloader,
        num_samples=num_samples,
        target_class=target_class,
        routing_mode=routing_mode,
        show_progress=show_progress,
    )
    intervention_effects = compute_layer_intervention_effects(
        analyzer,
        dataloader,
        target_class=target_class,
        max_samples=num_samples,
        mode=mode,
    )
    ivsr_out = compute_ivsr_scores(layer_scores, intervention_effects, combination=combination)
    return {
        "layer_scores": layer_scores,
        "intervention_effects": intervention_effects,
        "ivsr_scores": ivsr_out["scores"],
        "combination": combination,
        "zero_denominator": ivsr_out["zero_denominator"],
        "attribution_entropy": compute_routing_entropy_metrics(layer_scores),
        "ivsr_entropy": ivsr_out["entropy_metrics"],
    }
