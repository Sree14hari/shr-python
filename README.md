# Spectral Harmonic Routing (`shr`)

[![PyPI version](https://img.shields.io/pypi/v/SpectralHarmonicRouting)](https://pypi.org/project/SpectralHarmonicRouting/)
[![Python](https://img.shields.io/pypi/pyversions/SpectralHarmonicRouting)](https://pypi.org/project/SpectralHarmonicRouting/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/Sree14hari/shr-python/actions/workflows/ci.yml/badge.svg)](https://github.com/Sree14hari/shr-python/actions/workflows/ci.yml)

**Spectral Harmonic Routing (SHR)** is a PyTorch mechanistic interpretability library for Vision and Audio Transformers (ViT, LingBot-Vision, DINOv2/DINOv3, Swin, AST, and custom multi-branch Transformer ensembles). It pairs gradient-based spectral routing with causal interventions, biomarker-conditioned masking, sub-module edge patching, fusion-aware auditing, and perturbation-based faithfulness benchmarking.

---

## Installation

```bash
pip install SpectralHarmonicRouting
```

With development tools (`pytest`, `ruff`, `mypy`, `build`, `twine`):

```bash
pip install "SpectralHarmonicRouting[dev]"
```

From source:

```bash
git clone https://github.com/Sree14hari/shr-python.git
cd shr-python
pip install -e ".[dev]"
```

**Requirements:** Python `>=3.10`, `torch>=2.1`, `numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`, `scikit-learn>=1.3`, `matplotlib>=3.7`, `tqdm>=4.65`.

---

## What's New in `v0.2.0`

- **Intervention-Validated Spectral Routing (IVSR):** Combines normalized layer attribution $S_l$ with measured target-class logit sensitivity $C_l$ under controlled layer interventions (`product`, `geometric`, and `sum` combinations with zero-denominator safety).
- **Biomarker-Conditioned Spectral Routing:** Maps $F_0$, harmonic overtones, formants, and noise bands onto any 2D Mel-spaced patch grid, returning both raw ($R_{k,l}$) and band-width-normalized per-patch ($\bar{R}_{k,l}$) matrices, plus `zero` and `matched_energy_noise` perturbation controls.
- **Sub-Module Edge-Level Causal ACFG:** Independently patches each Transformer block's `attn` and `mlp` residual output edges (`L{i}.attn -> L{i}.resid`, `L{i}.mlp -> L{i}.resid`) and supports arbitrary multi-branch edge graphs.
- **Fusion-Aware Multi-Branch Auditing:** Computes joint branch-layer distributions, base-2 Jensen-Shannon divergence (JSD), analytical chain-rule scalar rescaling controls, and single-branch removal predictive dependence.
- **Depth-Normalized Entropy & Effective Depth:** Adds `routing_entropy`, `depth_normalized_entropy` ($H_{\text{norm}} \in [0, 1]$), and `effective_routing_depth` ($D_{\text{eff}} = 2^H$) for comparing networks of arbitrary depth.
- **Standardized Naming:** Renamed package branding from *Spectral Head Routing* to **Spectral Harmonic Routing (SHR)**.

---

## Core Architecture Overview

| Module | Key Functions / Classes | Purpose |
| :--- | :--- | :--- |
| `shr.analyzer` | `UniversalSHRAnalyzer` | Layer/patch discovery, contrastive-logit SHR attribution, instance saliency maps |
| `shr.metrics` | `routing_entropy`, `depth_normalized_entropy`, `effective_routing_depth`, `compute_routing_entropy_metrics`, `jensen_shannon_divergence` | Information-theoretic concentration & distribution shift metrics |
| `shr.ivsr` | `compute_layer_intervention_effects`, `compute_ivsr_scores`, `compute_ivsr` | Intervention-validated layer ranking combining $S_l$ and $C_l$ |
| `shr.biomarkers` | `mel_bins_to_hz`, `build_frequency_band_masks`, `build_biomarker_masks_from_f0`, `compute_biomarker_routing_matrix`, `perturb_spectrogram_mask` | Physical band masking, per-patch normalization, matched-energy noise controls |
| `shr.clustering` | `separate_outlier_patches`, `select_optimal_k`, `discover_acoustic_clusters` | Robust outlier separation & silhouette-guided functional clustering |
| `shr.acfg` | `draw_data_driven_acfg` | Renders data-driven Acoustic Causal Flow Graphs (ACFG) |
| `shr.flow` | `compute_signal_flow`, `draw_signal_flow_acfg` | Layer-to-layer signal propagation and Attention vs. MLP decomposition |
| `shr.edge_causal` | `compute_edge_intervention_effect`, `compute_edge_causal_graph`, `compute_submodule_edge_effects` | Edge-level causal patching across `attn`/`mlp` outputs or multi-branch graphs |
| `shr.fusion` | `compute_joint_routing_distribution`, `compare_fusion_distributions`, `expected_branch_share`, `sweep_fusion_weights`, `evaluate_branch_removal` | Multi-branch mass, JSD shift, chain-rule scaling control, branch removal |
| `shr.ablation` | `LayerAblator`, `evaluate_causal_ablation`, `sweep_layer_bypass`, `patch_activation_mediation`, `sweep_activation_patching` | Targeted layer bypass/zeroing, random controls, token-level activation patching |
| `shr.faithfulness` | `deletion_insertion_auc`, `vanilla_gradient_saliency`, `integrated_gradients_saliency`, `vit_gradcam`, `vit_gradcam_plusplus`, `attention_rollout`, `run_faithfulness_comparison` | Perturbation faithfulness (Deletion/Insertion AUC) & baseline comparisons |

---

## Usage Guide

### 1. Basic Routing Attribution, ACFG & Signal Flow

`UniversalSHRAnalyzer` automatically detects Transformer block lists (`blocks`, `layers`, `layer`, or `stages`) and strips prefix tokens (`CLS`, distillation, or register tokens). You can also pass `layers=[...]` explicitly for dual-backbone or custom models.

```python
from shr import (
    UniversalSHRAnalyzer,
    compute_signal_flow,
    discover_acoustic_clusters,
    draw_data_driven_acfg,
    draw_signal_flow_acfg,
    select_optimal_k,
    separate_outlier_patches,
)

# `batches` is a DataLoader or iterable of (inputs, labels)
analyzer = UniversalSHRAnalyzer(model, device="cuda")

# Layerwise S_l (dict[int, float]), spatial patch-by-layer matrix, and activation energy
layer_scores, patch_scores_norm, patch_energy_norm = analyzer.compute_patch_routing_scores(
    batches,
    num_samples=None,          # None processes all batches
    routing_mode="residual",   # or "marginal" for (out - in) delta
    use_positive_clamp=True,
)

# Outlier separation, optimal K selection, and functional acoustic clustering
inlier_mask, outlier_indices, _ = separate_outlier_patches(patch_scores_norm, z_thresh=3.5)
optimal_k, sil_scores, _ = select_optimal_k(patch_scores_norm[inlier_mask], random_state=42)

cluster_info = discover_acoustic_clusters(
    patch_scores_norm=patch_scores_norm,
    patch_energy_norm=patch_energy_norm,
    n_clusters=optimal_k,
    inlier_mask=inlier_mask,
    outlier_indices=outlier_indices,
    freq_range_hz=(20.0, 8000.0),
    random_state=42,
)

# Render Acoustic Causal Flow Graph (ACFG)
draw_data_driven_acfg(
    layer_scores=layer_scores,
    cluster_info=cluster_info,
    output_classes=["Chordektomie", "Laryngitis", "Rekurrensparese", "healthy"],
    save_dir="runs/acfg",
    filename="acfg.png",
    bottleneck_top_k=2,
)

# Layer-to-layer signal flow and Attention vs. MLP decomposition
flow = compute_signal_flow(analyzer, batches, cluster_info, num_samples=160)
draw_signal_flow_acfg(flow, layer_scores, save_dir="runs/acfg", filename="signal_flow.png")
```

### 2. Depth-Normalized Entropy & Effective Depth

Compare routing sharpness across models of different depths (e.g., 12-layer single backbones vs. 24-layer ensembles):

```python
from shr import compute_routing_entropy_metrics, jensen_shannon_divergence

metrics = compute_routing_entropy_metrics(layer_scores)
# {
#   "entropy": H (bits),
#   "normalized_entropy": H / log2(L) in [0, 1],
#   "effective_depth": 2^H,
#   "num_layers": L,
# }

jsd_bits = jensen_shannon_divergence(layer_scores_model_a, layer_scores_model_b)
```

### 3. Intervention-Validated Spectral Routing (IVSR)

Gradient attribution alone can misrank layers whose causal leverage on target logits differs. IVSR combines normalized attribution $\tilde{S}_l$ with measured single-layer bypass logit change $C_l = \mathbb{E}_x[|z_q(x) - z_q^{(-l)}(x)|]$:

$$R_l^* = \frac{\tilde{S}_l \cdot \tilde{C}_l}{\sum_j \tilde{S}_j \cdot \tilde{C}_j}$$

```python
from shr import compute_ivsr, compute_ivsr_scores, compute_layer_intervention_effects

# One-call pipeline
ivsr = compute_ivsr(
    analyzer,
    batches,
    num_samples=160,
    mode="bypass",          # or "zero"
    combination="product",  # "product" | "geometric" | "sum"
)
print("IVSR scores:", ivsr["ivsr_scores"])
print("IVSR entropy:", ivsr["ivsr_entropy"])

# Or compute step-by-step to compare multiple combination rules
c_effects = compute_layer_intervention_effects(analyzer, batches, max_samples=160, mode="bypass")
ivsr_prod = compute_ivsr_scores(layer_scores, c_effects, combination="product")
ivsr_geom = compute_ivsr_scores(layer_scores, c_effects, combination="geometric")
ivsr_sum = compute_ivsr_scores(layer_scores, c_effects, combination="sum")
```

### 4. Biomarker-Conditioned Routing & Matched-Energy Noise Controls

Map physical acoustic bands ($F_0$, harmonics, formants, noise) onto the exact 2D token grid of your model and normalize by active patch count $|B_k|$ to eliminate band-width confounding:

```python
import numpy as np
from shr import (
    build_biomarker_masks_from_f0,
    compute_biomarker_routing_matrix,
    perturb_spectrogram_mask,
)

# Example: 14x14 ViT spectrogram image (low frequency at bottom)
token_grid = (14, 14)
masks = build_biomarker_masks_from_f0(
    grid_shape=token_grid,
    f0_hz=200.0,
    num_harmonics=5,
    harmonic_bw_hz=40.0,
    formant_bands_hz=[(300.0, 900.0), (900.0, 2500.0), (2500.0, 3800.0)],
    noise_band_hz=(4000.0, 8000.0),
    fmin=20.0,
    fmax=8000.0,
    mel_scale=True,
    freq_axis=0,
    low_freq_at_bottom=True,
)

bio = compute_biomarker_routing_matrix(
    analyzer,
    batches,
    biomarker_masks=masks,
    num_samples=32,
)
raw_matrix = bio["normalized_matrix"]              # (K, L)
per_patch_matrix = bio["mean_per_patch_normalized"] # (K, L) normalized by |B_k|

# Controlled perturbation: zeroing vs. L2 energy-matched Gaussian noise
mask_2d = masks["F0"].reshape(token_grid)
x_zero = perturb_spectrogram_mask(sample_x, mask_2d, mode="zero", seed=42)
x_ctrl = perturb_spectrogram_mask(sample_x, mask_2d, mode="matched_energy_noise", seed=42)
```

For AST filterbank layouts where frequency runs along columns or starts at the bottom/top differently, set `freq_axis` and `low_freq_at_bottom` accordingly.

### 5. Sub-Module Edge-Level Causal ACFG

Patch each block's `attn` and `mlp` residual output edge independently between paired target and reference inputs $(x, x')$ to measure $E_e = \mathbb{E}[z_q(x) - z_q(x; \operatorname{do}(e \leftarrow e'))]$:

```python
from shr import compute_edge_causal_graph, compute_submodule_edge_effects

# sample_pairs: list of (target_tensor, reference_tensor, target_class_idx)
edge_rows = compute_submodule_edge_effects(analyzer, sample_pairs, max_pairs=8)
for row in edge_rows[:4]:
    print(row["source"], "->", row["target"], f"{row['mean_effect']:.4f} +/- {row['std_effect']:.4f}")

# Or specify custom edges across parallel branches
custom_edges = [
    {"source": "vision_out", "target": "fusion", "branch": "vision", "patch_output": True},
    {"source": "audio_out", "target": "fusion", "branch": "audio", "patch_output": True},
]
node_modules = {"vision_out": vision_branch, "audio_out": audio_branch, "fusion": fusion_head}
custom_rows = compute_edge_causal_graph(analyzer, sample_pairs, custom_edges, node_modules=node_modules)
```

### 6. Fusion-Aware Multi-Branch Auditing

Audit dual-backbone ensembles (e.g., 12-layer Vision + 12-layer Audio = 24 layers) to separate simple gradient rescaling from genuine cross-modal routing shifts and detect hidden branch dependence:

```python
from shr import (
    UniversalSHRAnalyzer,
    compare_fusion_distributions,
    compute_joint_routing_distribution,
    evaluate_branch_removal,
    sweep_fusion_weights,
)

dual_layers = (
    UniversalSHRAnalyzer(vision_model, device="cuda").layers
    + UniversalSHRAnalyzer(audio_model, device="cuda").layers
)
ens_analyzer = UniversalSHRAnalyzer(ensemble_model, device="cuda", layers=dual_layers)
scores, _, _ = ens_analyzer.compute_patch_routing_scores(paired_batches)

branch_dict = {
    "vision": {i: scores[i] for i in range(12)},
    "audio": {i - 12: scores[i] for i in range(12, 24)},
}
joint = compute_joint_routing_distribution(branch_dict)
print("Branch masses:", joint["branch_mass"])

# Compare two fusion modes (e.g., Bagging vs. Boosting)
shift = compare_fusion_distributions(bagging_branch_dict, boosting_branch_dict)
print(f"JSD = {shift['js_divergence']:.4f} bits | delta = {shift['branch_mass_delta']}")

# Chain-rule scalar rescaling control curve across weights w in [0, 1]
sweep = sweep_fusion_weights(
    branch_a="vision",
    branch_b="audio",
    baseline_masses={"vision": 0.5348, "audio": 0.4652},
    weights=[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
    observed_shares=observed_shares_list,  # optional list of {"vision": ..., "audio": ...}
)

# Single-branch removal predictive dependence
dep = evaluate_branch_removal(
    ensemble_model,
    paired_batches,
    branch_modules={"vision": ensemble_model.vision, "audio": ensemble_model.audio},
    device="cuda",
    max_samples=96,
    mode="zero",
)
```

### 7. Causal Layer Ablations & Activation Patching

Verify that top-ranked layers are causally necessary compared to bottom-ranked and random controls:

```python
from shr import evaluate_causal_ablation, sweep_activation_patching, sweep_layer_bypass

# Top-2 bypass with 3-trial random-2 control
ablation = evaluate_causal_ablation(
    analyzer,
    batches,
    ablate_indices=[0, 1],
    include_random_control=True,
    seed=42,
    max_samples=160,
    mode="bypass",
    random_trials=3,
)
print("Top-2 drop:", ablation["accuracy_drop"], "| Random-2 drop:", ablation["random_control_drop"])

# Single-layer bypass sweep across all layers
bypass_sweep = sweep_layer_bypass(analyzer, batches, mode="bypass", max_samples=160)

# Token-level activation patching across layers
patch_sweep = sweep_activation_patching(
    analyzer,
    target_image=target_x,
    reference_image=ref_x,
    target_class=target_cls,
    token_indices=list(range(10)),
)
```

### 8. Faithfulness Benchmarking

Compare SHR against Vanilla Gradients, 20-step Integrated Gradients, Grad-CAM, Grad-CAM++, and Attention Rollout using progressive Deletion AUC (lower is better), Insertion AUC (higher is better), and Faithfulness Gap (`Insertion - Deletion`):

```python
from shr import run_faithfulness_comparison

faith_df, raw_curves = run_faithfulness_comparison(
    model,
    analyzer,
    val_loader,
    device="cuda",
    n_images=15,
    gradcam_layer_idx=-1,
)
print(faith_df)
```

> **Note on `Attention Rollout`:** Hook extraction looks for submodules ending in `attn_drop`. Models using fused attention or custom attention modules without an `attn_drop` submodule are automatically skipped (`N = 0`).

---

## Development & Testing

```bash
# Lint
ruff check src tests

# Run test suite
pytest

# Build and verify distribution artifacts
python -m build
twine check dist/*
```

Releases are published automatically to PyPI via GitHub Actions Trusted Publishing whenever a version tag (`v*`) is pushed.

---

## Links

- **PyPI:** https://pypi.org/project/SpectralHarmonicRouting/
- **GitHub:** https://github.com/Sree14hari/shr-python
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **License:** MIT License ([LICENSE](LICENSE))
