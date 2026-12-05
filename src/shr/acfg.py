"""Publication-grade Activation-based Computational Flow Graph (ACFG) visualization."""

import os
from typing import Any, Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


# Colorblind-safe, muted academic palette (Okabe-Ito / Nature inspired)
_CLUSTER_PALETTE = [
    "#0f766e",  # deep teal
    "#1d4ed8",  # cobalt blue
    "#b45309",  # amber-ochre
    "#6d28d9",  # muted violet
    "#0369a1",  # steel cyan
    "#be185d",  # muted plum
]
_OUTLIER_COLOR = "#64748b"
_BOTTLENECK_COLOR = "#b91c1c"
_SLATE_DARK = "#0f172a"
_SLATE_MID = "#334155"
_SLATE_MUTED = "#64748b"
_BORDER_LIGHT = "#cbd5e1"
_CARD_BG = "#f8fafc"


def draw_data_driven_acfg(
    layer_scores: Dict[int, float],
    cluster_info: Dict[str, Dict[str, Any]],
    output_classes: Sequence[str],
    save_dir: str = "evaluation_results",
    filename: str = "acfg_data_driven_empirical.png",
    class_layer_scores: Optional[Dict[str, Dict[int, float]]] = None,
    bottleneck_top_k: int = 2,
    show: bool = True,
) -> str:
    """
    Renders a publication-grade two-panel Acoustic Causal Flow Graph (ACFG):
      (a) Directed causal flow: Spectral Clusters -> Transformer Layers -> Classes
      (b) Aligned layerwise SHR attribution profile with data-driven bottleneck.
    """
    os.makedirs(save_dir, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": _BORDER_LIGHT,
        "axes.linewidth": 0.8,
    })

    n_layers = len(layer_scores)
    n_clusters = len(cluster_info)
    n_out = len(output_classes)

    # Identify data-driven dominant layers (top-k by SHR score)
    ranked_layers = sorted(layer_scores.keys(), key=lambda k: layer_scores[k], reverse=True)
    bottleneck_set = set(ranked_layers[: min(bottleneck_top_k, n_layers)])
    bottleneck_mass = sum(layer_scores[k] for k in bottleneck_set)

    # Scale figure height and y-coordinates together to preserve circle aspect ratio
    scale = 1.0 if n_layers <= 12 else min(1.75, n_layers / 16.0)
    fig_h = 8.6 * scale
    y_max = 10.2 * scale
    y_top = 8.40 * scale + (0.65 * (scale - 1.0) if scale > 1.0 else 0.0)
    y_bottom = 0.65

    fig = plt.figure(figsize=(15.5, fig_h), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.15], wspace=0.06, left=0.03, right=0.97, top=0.88 if scale > 1.0 else 0.86, bottom=0.05)
    ax = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    ax.set_facecolor("#ffffff")
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, y_max)
    ax.axis("off")

    # Column coordinates
    x_in, x_layer, x_out = 1.65, 6.1, 10.55

    y_layers = np.linspace(y_top, y_bottom, n_layers) if n_layers > 1 else np.array([(y_top + y_bottom) / 2])
    pos: Dict[str, tuple] = {f"L{i}": (x_layer, float(y_layers[i])) for i in range(n_layers)}

    card_w = 2.85
    card_h = max(0.85, min(1.45, (y_top - y_bottom) / max(n_clusters, 1) - 0.45))
    y_inputs = (
        np.linspace(y_top - 0.35 * scale, y_bottom + 0.35 * scale, n_clusters)
        if n_clusters > 1
        else np.array([(y_top + y_bottom) / 2])
    )
    for i, name in enumerate(cluster_info.keys()):
        pos[name] = (x_in, float(y_inputs[i]))

    y_outputs = np.linspace(y_top - 0.40 * scale, y_bottom + 0.40 * scale, n_out) if n_out > 1 else np.array([(y_top + y_bottom) / 2])
    for i, cls in enumerate(output_classes):
        pos[cls] = (x_out, float(y_outputs[i]))

    # Subtle column headers with generous spacing above the graph
    header_y = y_max - 0.40 * scale
    underline_y = y_max - 0.68 * scale
    col_headers = [
        (x_in, "Acoustic Patch Clusters"),
        (x_layer, "Transformer Layers"),
        (x_out, "Diagnostic Classes"),
    ]
    for cx, title in col_headers:
        ax.text(cx, header_y, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=_SLATE_DARK)
        ax.plot([cx - 1.15, cx + 1.15], [underline_y, underline_y], color=_BORDER_LIGHT, lw=1.0)

    # Data-driven bottleneck highlight band(s) — group contiguous layers so split bottlenecks don't wrap unrelated layers
    if bottleneck_set:
        sorted_bn = sorted(bottleneck_set)
        bn_groups = [[sorted_bn[0]]]
        for idx in sorted_bn[1:]:
            if idx == bn_groups[-1][-1] + 1:
                bn_groups[-1].append(idx)
            else:
                bn_groups.append([idx])

        band_pad = 0.32 if n_layers <= 12 else 0.26
        top_band_y_max = -1.0
        for g_idx, grp in enumerate(bn_groups):
            b_ys = [pos[f"L{i}"][1] for i in grp]
            band_y_min = min(b_ys) - band_pad
            band_y_max = max(b_ys) + band_pad
            if g_idx == 0:
                top_band_y_max = band_y_max
            band = FancyBboxPatch(
                (x_layer - 0.56, band_y_min),
                1.12,
                band_y_max - band_y_min,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor="#fef2f2",
                edgecolor="#fca5a5",
                linewidth=1.0,
                zorder=1,
            )
            ax.add_patch(band)

        b_label = ", ".join(f"L{i}" for i in sorted_bn)
        ax.text(
            x_layer,
            top_band_y_max + 0.12,
            f"Bottleneck ({b_label}: {bottleneck_mass * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=_BOTTLENECK_COLOR,
            zorder=4,
        )

    # Edges: Clusters -> Layers (pruned cleanly by relative strength)
    max_c_score = max(
        (float(info["scores"].max()) if len(info["scores"]) > 0 else 1e-8)
        for info in cluster_info.values()
    ) + 1e-8

    cluster_colors: Dict[str, str] = {}
    c_idx = 0
    for cname, info in cluster_info.items():
        if info.get("is_outlier_group", False):
            cluster_colors[cname] = _OUTLIER_COLOR
        else:
            cluster_colors[cname] = _CLUSTER_PALETTE[c_idx % len(_CLUSTER_PALETTE)]
            c_idx += 1

    c_thresh = 0.10 if n_layers <= 12 else 0.16
    head_len = 4.5 if n_layers <= 12 else 3.8
    head_wid = 2.5 if n_layers <= 12 else 2.1

    for cname, info in cluster_info.items():
        x1, y1 = pos[cname]
        c_scores = info["scores"]
        col = cluster_colors[cname]
        for l_idx in range(n_layers):
            strength = float(c_scores[l_idx] / max_c_score)
            if strength < c_thresh:
                continue
            x2, y2 = pos[f"L{l_idx}"]
            rad = 0.05 * np.sign(y2 - y1) if abs(y2 - y1) > 0.25 else 0.0
            arrow = FancyArrowPatch(
                (x1 + card_w / 2 + 0.04, y1),
                (x2 - 0.28, y2),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle=f"-|>,head_length={head_len},head_width={head_wid}",
                linewidth=0.55 + strength * (2.6 if n_layers <= 12 else 2.2),
                color=col,
                alpha=(0.18 if n_layers <= 12 else 0.14) + strength * 0.58,
                zorder=2,
            )
            ax.add_patch(arrow)

    # Edges: Layers -> Output Classes (class-conditional if provided, else top layers)
    max_l_score = max(layer_scores.values()) + 1e-8
    l_thresh = 0.18 if n_layers <= 12 else 0.24
    for cls in output_classes:
        x2, y2 = pos[cls]
        cls_scores = class_layer_scores.get(cls, layer_scores) if class_layer_scores else layer_scores
        cls_max = max(cls_scores.values()) + 1e-8 if cls_scores else max_l_score
        for l_idx in range(n_layers):
            l_strength = float(cls_scores.get(l_idx, 0.0)) / cls_max
            if l_strength < l_thresh:
                continue
            x1, y1 = pos[f"L{l_idx}"]
            is_bn = l_idx in bottleneck_set
            rad = 0.05 * np.sign(y1 - y2) if abs(y1 - y2) > 0.25 else 0.0
            arrow = FancyArrowPatch(
                (x1 + 0.28, y1),
                (x2 - 1.12, y2),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle=f"-|>,head_length={head_len},head_width={head_wid}",
                linewidth=0.45 + l_strength * (2.4 if is_bn or n_layers <= 12 else 1.8),
                color=_BOTTLENECK_COLOR if is_bn else _SLATE_MUTED,
                alpha=(0.30 + l_strength * 0.55) if is_bn else ((0.18 if n_layers <= 12 else 0.12) + l_strength * 0.38),
                zorder=3 if is_bn else 2,
            )
            ax.add_patch(arrow)

    # Cluster cards (clean white/slate cards with left accent bar)
    for cname, info in cluster_info.items():
        x, y = pos[cname]
        col = cluster_colors[cname]
        is_outlier = info.get("is_outlier_group", False)
        is_low_support = info.get("low_support", False)

        card = FancyBboxPatch(
            (x - card_w / 2, y - card_h / 2),
            card_w,
            card_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=_CARD_BG,
            edgecolor=_BOTTLENECK_COLOR if (is_low_support and not is_outlier) else _BORDER_LIGHT,
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(card)
        accent = Rectangle((x - card_w / 2, y - card_h / 2), 0.10, card_h, facecolor=col, edgecolor="none", zorder=6)
        ax.add_patch(accent)

        hz_str = f" · ~{info['centroid_hz']:.0f} Hz" if "centroid_hz" in info else ""
        tag = " (Outlier)" if is_outlier else (" (Low N)" if is_low_support else "")
        title_str = f"{cname}{tag}"
        meta_str = (
            f"Peak: L{info['dominant_layer']}{hz_str}\n"
            f"Energy: {info['activation_energy']:.3f}  |  H: {info['routing_entropy']:.2f}  |  n={info['patch_count']}"
        )
        ax.text(x - card_w / 2 + 0.22, y + card_h * 0.20, title_str, ha="left", va="center", fontsize=8.8, fontweight="bold", color=_SLATE_DARK, zorder=7)
        ax.text(x - card_w / 2 + 0.22, y - card_h * 0.18, meta_str, ha="left", va="center", fontsize=7.6, color=_SLATE_MID, linespacing=1.45, zorder=7)

    # Layer nodes (clean circles, no overlapping score text)
    score_min, score_max = min(layer_scores.values()), max(layer_scores.values())
    gap = abs(y_layers[0] - y_layers[1]) if n_layers > 1 else 1.0
    r_min = min(0.18, gap * 0.28)
    r_max = max(r_min + 0.02, min(0.29, gap * 0.42))
    node_fs = 8.2 if n_layers <= 12 else 7.4

    for i in range(n_layers):
        x, y = pos[f"L{i}"]
        t = (layer_scores[i] - score_min) / (score_max - score_min) if score_max > score_min else 0.5
        r = r_min + t * (r_max - r_min)
        is_bn = i in bottleneck_set
        face = _BOTTLENECK_COLOR if is_bn else "#334155"
        circle = Circle((x, y), r, facecolor=face, edgecolor="#ffffff", linewidth=1.2, zorder=5)
        ax.add_patch(circle)
        ax.text(x, y, f"L{i}", ha="center", va="center", fontsize=node_fs, fontweight="bold", color="#ffffff", zorder=6)

    # Output class pills (uniform clean academic style)
    out_w, out_h = 2.15, 0.62
    for cls in output_classes:
        x, y = pos[cls]
        is_normal = cls.lower() in ("healthy", "normal")
        accent_col = "#0f766e" if is_normal else _SLATE_DARK
        box = FancyBboxPatch(
            (x - out_w / 2, y - out_h / 2),
            out_w,
            out_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=_CARD_BG,
            edgecolor=_BORDER_LIGHT,
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(box)
        bar = Rectangle((x - out_w / 2, y - out_h / 2), 0.09, out_h, facecolor=accent_col, edgecolor="none", zorder=6)
        ax.add_patch(bar)
        ax.text(x + 0.04, y, cls, ha="center", va="center", fontsize=9.2, fontweight="bold", color=_SLATE_DARK, zorder=7)

    # Layerwise SHR Attribution Profile
    ax_bar.set_facecolor("#ffffff")
    scores_ordered = [layer_scores[i] for i in range(n_layers)]
    bar_colors = [_BOTTLENECK_COLOR if i in bottleneck_set else "#94a3b8" for i in range(n_layers)]
    bar_h = min(0.42, gap * 0.52)

    ax_bar.barh(y_layers, scores_ordered, height=bar_h, color=bar_colors, edgecolor="none", zorder=3)
    ax_bar.set_ylim(0.0, y_max)
    max_bar = max(scores_ordered) if scores_ordered else 1.0
    ax_bar.set_xlim(0.0, max_bar * 1.32)
    ax_bar.set_yticks(y_layers)
    ax_bar.set_yticklabels([f"L{i}" for i in range(n_layers)], fontsize=8.0 if n_layers <= 12 else 7.6, color=_SLATE_MID)
    ax_bar.tick_params(axis="x", labelsize=8.0, colors=_SLATE_MUTED)
    ax_bar.tick_params(axis="y", length=0)
    ax_bar.grid(axis="x", linestyle=":", linewidth=0.6, color=_BORDER_LIGHT, zorder=0)
    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)

    for y_val, val, i in zip(y_layers, scores_ordered, range(n_layers)):
        ax_bar.text(
            val + max_bar * 0.03,
            y_val,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if i in bottleneck_set else "normal",
            color=_BOTTLENECK_COLOR if i in bottleneck_set else _SLATE_MID,
        )

    ax_bar.text(max_bar * 0.66, header_y, "Layerwise SHR Score", ha="center", va="center", fontsize=10.5, fontweight="bold", color=_SLATE_DARK)
    ax_bar.plot([0.0, max_bar * 1.25], [underline_y, underline_y], color=_BORDER_LIGHT, lw=1.0)

    # Figure suptitle
    routing_note = "Class-Conditional Routing" if class_layer_scores else "Aggregate Causal Routing"
    fig.suptitle(
        "Acoustic Causal Flow Graph (ACFG) & Layerwise SHR Attribution",
        fontsize=13.5,
        fontweight="bold",
        color=_SLATE_DARK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.915,
        f"{routing_note}  |  Top-{min(bottleneck_top_k, n_layers)} Bottleneck Mass: {bottleneck_mass * 100:.1f}%",
        ha="center",
        fontsize=9.5,
        color=_SLATE_MUTED,
    )

    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path
