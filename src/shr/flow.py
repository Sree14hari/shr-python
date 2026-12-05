"""Signal flow analysis and directed ACFG visualization for SHR."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .analyzer import UniversalSHRAnalyzer
from .faithfulness import _disable_fused_attn, _restore_fused_attn

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def _build_cluster_groups(cluster_info: Dict[Any, Any], num_patches: int):
    """Extracts ordered cluster labels and patch index arrays from cluster_info."""
    groups: List[tuple] = []
    for key, info in cluster_info.items():
        idx = np.asarray(info.get("patch_indices", []), dtype=int)
        idx = idx[(idx >= 0) & (idx < num_patches)]
        if len(idx) == 0:
            continue
        freq = info.get("centroid_hz", info.get("peak_freq_hz", None))
        short_k = str(key).replace("Functional Cluster ", "C").replace("Outlier Patches", "Outliers")
        label = f"{short_k} (~{freq:.0f} Hz)" if freq is not None else short_k
        groups.append((label, idx))
    return groups


def compute_signal_flow(
    analyzer: UniversalSHRAnalyzer,
    dataloader,
    cluster_info: Dict[Any, Any],
    num_samples: Optional[int] = None,
    target_class: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """
    Computes layer-to-layer causal signal propagation, Attention vs. MLP stream
    decomposition, and cross-frequency cluster attention transitions.
    """
    num_layers = analyzer.num_layers
    canonical_n = None
    for k, info in cluster_info.items():
        if isinstance(info, dict) and "patch_indices" in info:
            arr = np.asarray(info.get("patch_indices", []), dtype=int)
            if len(arr) > 0:
                canonical_n = max(canonical_n or 0, int(arr.max()) + 1)

    layer_to_layer_sum = np.zeros(max(1, num_layers - 1), dtype=np.float64)
    attn_flow_sum = np.zeros(num_layers, dtype=np.float64)
    mlp_flow_sum = np.zeros(num_layers, dtype=np.float64)
    cluster_groups = _build_cluster_groups(cluster_info, canonical_n) if canonical_n else []
    num_clusters = len(cluster_groups)
    cluster_layer_flow_sum = np.zeros((max(1, num_clusters), max(1, num_layers - 1)), dtype=np.float64)
    transition_sum = np.zeros((num_layers, max(1, num_clusters), max(1, num_clusters)), dtype=np.float64)
    attn_layer_counts = np.zeros(num_layers, dtype=np.float64)

    analyzer.model.eval()
    iterator = tqdm(dataloader, desc="Signal Flow") if show_progress else dataloader
    count = 0
    saved_fused = _disable_fused_attn(analyzer.base_model)

    try:
        for batch in iterator:
            if num_samples is not None and count >= num_samples:
                break
            images, labels = batch[0], batch[1].view(-1).to(analyzer.device)
            if target_class is not None:
                mask = labels == int(target_class)
                if not mask.any():
                    continue
                images = images[mask.to(images.device)]
                labels = labels[mask]

            analyzer.model.zero_grad()
            acts: Dict[int, torch.Tensor] = {}
            grads: Dict[int, torch.Tensor] = {}
            sub_acts: Dict[tuple, torch.Tensor] = {}
            sub_grads: Dict[tuple, torch.Tensor] = {}
            attn_mats: Dict[int, torch.Tensor] = {}

            hooks = analyzer._register_layer_hooks(range(num_layers), acts, grads, routing_mode="residual")
            for idx, layer in enumerate(analyzer.layers):
                attn_mod, mlp_mod = analyzer._find_submodules(layer)
                for kind, mod in (("attn", attn_mod), ("mlp", mlp_mod)):
                    if mod is None:
                        continue
                    def make_sub_hook(l_idx: int, k_name: str):
                        def hook(_m, _inp, out):
                            t_out = analyzer.extract_tensor(out)
                            if t_out is None or not t_out.is_floating_point():
                                return
                            sub_acts[(l_idx, k_name)] = t_out.detach()
                            if not t_out.requires_grad:
                                t_out.requires_grad_(True)
                            t_out.retain_grad()
                            t_out.register_hook(lambda g, ii=l_idx, kk=k_name: sub_grads.update({(ii, kk): g.detach()}))
                        return hook
                    hooks.append(mod.register_forward_hook(make_sub_hook(idx, kind)))

                if attn_mod is not None:
                    for name, sub in attn_mod.named_modules():
                        if name.endswith("attn_drop"):
                            def make_attn_hook(l_idx: int):
                                def hook(_m, inp, _out):
                                    if len(inp) > 0 and torch.is_tensor(inp[0]) and inp[0].dim() == 4:
                                        attn_mats[l_idx] = inp[0].detach()
                                return hook
                            hooks.append(sub.register_forward_hook(make_attn_hook(idx)))
                            break

            try:
                images = images.to(analyzer.device).detach().requires_grad_(True)
                outs = analyzer.model(images)
                logits = analyzer.extract_tensor(outs)
                if logits is None:
                    continue
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                analyzer._contrastive_logit(logits, labels).sum().backward()
            finally:
                for h in hooks:
                    h.remove()

            for i in range(num_layers):
                if (i, "attn") in sub_acts and (i, "attn") in sub_grads:
                    val = (sub_acts[(i, "attn")] * sub_grads[(i, "attn")]).sum(dim=-1).clamp(min=0)
                    attn_flow_sum[i] += float(val.reshape(val.shape[0], -1).sum(dim=-1).mean().item())
                if (i, "mlp") in sub_acts and (i, "mlp") in sub_grads:
                    val = (sub_acts[(i, "mlp")] * sub_grads[(i, "mlp")]).sum(dim=-1).clamp(min=0)
                    mlp_flow_sum[i] += float(val.reshape(val.shape[0], -1).sum(dim=-1).mean().item())

            spatial_causal: Dict[int, torch.Tensor] = {}
            patch_sal: Dict[int, torch.Tensor] = {}
            for i in range(num_layers):
                if i not in acts or i not in grads:
                    continue
                a_norm, ok = analyzer._to_batch_tokens_channel(acts[i])
                g_norm, _ = analyzer._to_batch_tokens_channel(grads[i])
                if not ok or a_norm is None or g_norm is None:
                    continue
                off = analyzer._infer_cls_offset(a_norm.shape[1])
                a_sp, g_sp = a_norm[:, off:, :], g_norm[:, off:, :]
                if canonical_n is None:
                    canonical_n = a_sp.shape[1]
                    cluster_groups = _build_cluster_groups(cluster_info, canonical_n)
                    num_clusters = len(cluster_groups)
                    if num_clusters > 0:
                        cluster_layer_flow_sum = np.zeros((num_clusters, max(1, num_layers - 1)), dtype=np.float64)
                        transition_sum = np.zeros((num_layers, num_clusters, num_clusters), dtype=np.float64)
                causal_vec = a_sp * g_sp
                sal = causal_vec.sum(dim=-1).clamp(min=0)
                if sal.shape[1] != canonical_n:
                    sal = F.adaptive_avg_pool1d(sal.unsqueeze(1), canonical_n).squeeze(1)
                    causal_vec = F.adaptive_avg_pool1d(causal_vec.permute(0, 2, 1), canonical_n).permute(0, 2, 1)
                spatial_causal[i] = causal_vec
                patch_sal[i] = sal

                if i in attn_mats and num_clusters > 0:
                    a_mat = attn_mats[i].mean(dim=1)
                    if a_mat.shape[-1] > off + canonical_n:
                        continue
                    if a_mat.shape[-1] == off + canonical_n:
                        a_sp_mat = a_mat[:, off:, off:]
                        s_vec = patch_sal[i]
                        if a_sp_mat.shape[0] == s_vec.shape[0]:
                            weighted = a_sp_mat * s_vec.unsqueeze(1)
                            for ci, (_, idx_i) in enumerate(cluster_groups):
                                for cj, (_, idx_j) in enumerate(cluster_groups):
                                    flow_ij = weighted[:, idx_j, :][:, :, idx_i].sum(dim=(1, 2)).mean().item()
                                    transition_sum[i, ci, cj] += float(flow_ij)
                            attn_layer_counts[i] += 1.0

            for i in range(num_layers - 1):
                if i not in spatial_causal or (i + 1) not in spatial_causal:
                    continue
                v1, v2 = spatial_causal[i], spatial_causal[i + 1]
                if v1.shape == v2.shape:
                    cos = F.cosine_similarity(v1, v2, dim=-1).clamp(min=0)
                    w = 0.5 * (patch_sal[i] + patch_sal[i + 1])
                    layer_to_layer_sum[i] += float((cos * w).sum(dim=-1).mean().item())
                    for ci, (_, idx_i) in enumerate(cluster_groups):
                        cluster_layer_flow_sum[ci, i] += float((cos[:, idx_i] * w[:, idx_i]).sum(dim=-1).mean().item())

            count += images.size(0)
    finally:
        _restore_fused_attn(saved_fused)

    l2l_norm = layer_to_layer_sum / (layer_to_layer_sum.sum() + 1e-8)
    cl_norm = cluster_layer_flow_sum / (cluster_layer_flow_sum.sum() + 1e-8)
    stream_tot = attn_flow_sum + mlp_flow_sum + 1e-8
    has_attn = bool(attn_layer_counts.sum() > 0)
    trans_mean = transition_sum.sum(axis=0)
    trans_mean = trans_mean / (trans_mean.sum() + 1e-8) if has_attn else None

    return {
        "num_layers": num_layers,
        "num_samples": count,
        "layer_to_layer_flow": l2l_norm,
        "cluster_layer_flow": cl_norm,
        "cluster_labels": [lbl for lbl, _ in cluster_groups],
        "attn_flow": attn_flow_sum / (attn_flow_sum.sum() + mlp_flow_sum.sum() + 1e-8),
        "mlp_flow": mlp_flow_sum / (attn_flow_sum.sum() + mlp_flow_sum.sum() + 1e-8),
        "attn_share_per_layer": attn_flow_sum / stream_tot,
        "mlp_share_per_layer": mlp_flow_sum / stream_tot,
        "cluster_transition_per_layer": transition_sum if has_attn else None,
        "cluster_transition_mean": trans_mean,
    }


def draw_signal_flow_acfg(
    flow_result: Dict[str, Any],
    layer_scores: Dict[int, float],
    save_dir: str,
    filename: str = "acfg_signal_flow.png",
    show: bool = True,
) -> str:
    """Visualizes layer-to-layer signal flow, cross-frequency transitions, and Attn/MLP split."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / filename)

    n_layers = flow_result["num_layers"]
    l2l = flow_result["layer_to_layer_flow"]
    cl_flow = flow_result["cluster_layer_flow"]
    c_labels = flow_result["cluster_labels"]
    attn_f = flow_result["attn_flow"]
    mlp_f = flow_result["mlp_flow"]
    trans = flow_result["cluster_transition_mean"]

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    im0 = axes[0].imshow(cl_flow, aspect="auto", cmap="YlOrRd")
    axes[0].set_yticks(range(len(c_labels)))
    axes[0].set_yticklabels(c_labels)
    axes[0].set_xticks(range(max(1, n_layers - 1)))
    axes[0].set_xticklabels([f"L{i}->L{i+1}" for i in range(max(1, n_layers - 1))], rotation=35, ha="right", fontsize=8)
    axes[0].set_title("Cluster-to-Layer Signal Propagation")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    if trans is not None and len(c_labels) > 0:
        im1 = axes[1].imshow(trans, cmap="Blues")
        axes[1].set_xticks(range(len(c_labels)))
        axes[1].set_yticks(range(len(c_labels)))
        axes[1].set_xticklabels(c_labels, rotation=25, ha="right", fontsize=8)
        axes[1].set_yticklabels(c_labels, fontsize=8)
        axes[1].set_xlabel("Receiving Cluster")
        axes[1].set_ylabel("Source Cluster")
        axes[1].set_title("Cross-Frequency Attention Flow")
        for i in range(len(c_labels)):
            for j in range(len(c_labels)):
                axes[1].text(j, i, f"{trans[i, j]:.2f}", ha="center", va="center", fontsize=8,
                             color="white" if trans[i, j] > trans.max() * 0.5 else "black")
        plt.colorbar(im1, ax=axes[1], fraction=0.046)
    else:
        x_l = np.arange(max(1, n_layers - 1))
        axes[1].plot(x_l, l2l, marker="o", color="#c0392b", linewidth=2)
        axes[1].set_xticks(x_l)
        axes[1].set_xticklabels([f"L{i}->L{i+1}" for i in x_l], rotation=35, ha="right", fontsize=8)
        axes[1].set_title("Layer-to-Layer Causal Signal Flow")
        axes[1].grid(alpha=0.25)

    layers = np.arange(n_layers)
    axes[2].bar(layers, attn_f, label="Attention Stream", color="#2980b9")
    axes[2].bar(layers, mlp_f, bottom=attn_f, label="MLP Stream", color="#e67e22")
    axes[2].set_xticks(layers)
    axes[2].set_xticklabels([f"L{i}" for i in layers], fontsize=8)
    axes[2].set_ylabel("Normalized Causal Share")
    axes[2].set_title("Attention vs. MLP Signal Decomposition")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path
