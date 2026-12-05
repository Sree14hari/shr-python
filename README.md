# shr — Spectral Head Routing

Mechanistic interpretability, causal signal flow, and Acoustic Causal Flow Graphs (ACFG) for Vision and Audio Transformers.

## Installation

```bash
pip install SpectralHarmonicRouting
```

For development (testing, linting, type-checking, and building):

```bash
pip install "SpectralHarmonicRouting[dev]"
```

## Key Features

- **Universal Transformer Routing (`UniversalSHRAnalyzer`):** Computes layerwise and patch-level Spectral Head Routing (SHR) scores across Vision Transformers (ViT, LingBot-Vision, DINOv3) and Audio Spectrogram Transformers (AST), as well as dual-backbone 24-layer ensembles.
- **Acoustic Causal Flow Graphs (`discover_acoustic_clusters`, `draw_data_driven_acfg`):** Automatically separates outlier patches, selects optimal functional cluster count $K$ via silhouette score, and renders class-conditional routing bottlenecks.
- **Causal Signal Flow (`compute_signal_flow`, `draw_signal_flow_acfg`):** Decomposes layer-to-layer causal propagation into Attention vs. MLP stream contributions.
- **Causal Interventions (`evaluate_causal_ablation`, `sweep_layer_bypass`, `sweep_activation_patching`):** Validates routing bottlenecks with Top-$k$ vs. Bottom-$k$ vs. Random-$k$ layer ablation, single-layer bypass sweeps, and activation patching mediation.
- **Faithfulness Benchmarking (`run_faithfulness_comparison`, `deletion_insertion_auc`):** Evaluates Deletion AUC, Insertion AUC, and Faithfulness Gap against Vanilla Gradients, Integrated Gradients, Grad-CAM, Grad-CAM++, and Attention Rollout.

## Quickstart

```python
import torch
from shr import (
    UniversalSHRAnalyzer,
    compute_signal_flow,
    discover_acoustic_clusters,
    draw_data_driven_acfg,
    evaluate_causal_ablation,
    select_optimal_k,
    separate_outlier_patches,
)

analyzer = UniversalSHRAnalyzer(model, device="cuda")
layer_scores, patch_scores_norm, patch_energy_norm = analyzer.compute_patch_routing_scores(batches)

inlier_mask, outlier_idx, _ = separate_outlier_patches(patch_scores_norm)
optimal_k, _, _ = select_optimal_k(patch_scores_norm[inlier_mask])
cluster_info = discover_acoustic_clusters(
    patch_scores_norm=patch_scores_norm,
    patch_energy_norm=patch_energy_norm,
    n_clusters=optimal_k,
    inlier_mask=inlier_mask,
    outlier_indices=outlier_idx,
    freq_range_hz=(20.0, 8000.0),
)

draw_data_driven_acfg(
    layer_scores=layer_scores,
    cluster_info=cluster_info,
    output_classes=["Chordektomie", "Laryngitis", "Rekurrensparese", "healthy"],
    save_dir="runs/acfg",
    filename="acfg.png",
)

flow = compute_signal_flow(analyzer, batches, cluster_info)
ablation = evaluate_causal_ablation(analyzer, batches, ablate_indices=[0, 1])
```

## License

MIT License. See [LICENSE](LICENSE).
