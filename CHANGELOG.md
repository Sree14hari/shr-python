# Changelog

All notable changes to `shr` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-27

### Changed
- Updated `README.md` with detailed v0.2.0 usage guide, module API overview, and examples for PyPI package documentation.

## [0.2.0] - 2026-12-22

### Added
- **Intervention-Validated Spectral Routing (IVSR):** `compute_layer_intervention_effects`, `compute_ivsr_scores` (supporting `product`, `geometric`, and `sum` combinations with explicit zero-denominator handling), and `compute_ivsr`.
- **Fusion-Aware Spectral Routing:** `compute_joint_routing_distribution`, `compare_fusion_distributions` (Jensen-Shannon divergence), `expected_branch_share`, `sweep_fusion_weights`, and `evaluate_branch_removal`.
- **Biomarker-Conditioned Spectral Routing:** `mel_bins_to_hz`, `build_frequency_band_masks`, `build_biomarker_masks_from_f0`, `compute_biomarker_routing_matrix`, and `perturb_spectrogram_mask` (including `matched_energy_noise` control).
- **Edge-Level Causal ACFG:** `compute_edge_intervention_effect` and `compute_edge_causal_graph` with explicit `node_modules` support for parallel audio/vision branches.
- **Depth-Normalized Routing Entropy & JSD:** `routing_entropy`, `depth_normalized_entropy`, `effective_routing_depth`, `compute_routing_entropy_metrics`, and `jensen_shannon_divergence`.

### Changed
- Standardized package naming to **Spectral Harmonic Routing (SHR)**.

## [0.1.0] - 2026-12-05

### Added
- Initial public release of `shr` (Spectral Head Routing).
- `UniversalSHRAnalyzer` for architecture-agnostic Vision/Audio Transformer routing attribution.
- `compute_signal_flow` and `draw_signal_flow_acfg` for layer-to-layer causal signal flow and Attention/MLP decomposition.
- `discover_acoustic_clusters`, `select_optimal_k`, `separate_outlier_patches`, and `draw_data_driven_acfg` for Acoustic Causal Flow Graphs (ACFG).
- Causal intervention suite: `LayerAblator`, `evaluate_causal_ablation`, `sweep_layer_bypass`, `patch_activation_mediation`, and `sweep_activation_patching`.
- Faithfulness evaluation suite: `deletion_insertion_auc`, `run_faithfulness_comparison`, `vanilla_gradient_saliency`, `integrated_gradients_saliency`, `vit_gradcam`, `vit_gradcam_plusplus`, and `attention_rollout`.
