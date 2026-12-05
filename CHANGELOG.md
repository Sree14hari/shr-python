# Changelog

All notable changes to `shr` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-05

### Added
- Initial public release of `shr` (Spectral Head Routing).
- `UniversalSHRAnalyzer` for architecture-agnostic Vision/Audio Transformer routing attribution.
- `compute_signal_flow` and `draw_signal_flow_acfg` for layer-to-layer causal signal flow and Attention/MLP decomposition.
- `discover_acoustic_clusters`, `select_optimal_k`, `separate_outlier_patches`, and `draw_data_driven_acfg` for Acoustic Causal Flow Graphs (ACFG).
- Causal intervention suite: `LayerAblator`, `evaluate_causal_ablation`, `sweep_layer_bypass`, `patch_activation_mediation`, and `sweep_activation_patching`.
- Faithfulness evaluation suite: `deletion_insertion_auc`, `run_faithfulness_comparison`, `vanilla_gradient_saliency`, `integrated_gradients_saliency`, `vit_gradcam`, `vit_gradcam_plusplus`, and `attention_rollout`.
