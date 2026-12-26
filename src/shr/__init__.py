"""Spectral Harmonic Routing (SHR) mechanistic interpretability package."""

__version__ = "0.2.0"

from .ablation import (
    LayerAblator,
    evaluate_causal_ablation,
    patch_activation_mediation,
    sweep_activation_patching,
    sweep_layer_bypass,
)
from .acfg import draw_data_driven_acfg
from .analyzer import UniversalSHRAnalyzer
from .biomarkers import (
    build_biomarker_masks_from_f0,
    build_frequency_band_masks,
    compute_biomarker_routing_matrix,
    mel_bins_to_hz,
    perturb_spectrogram_mask,
)
from .clustering import (
    discover_acoustic_clusters,
    select_optimal_k,
    separate_outlier_patches,
)
from .edge_causal import (
    compute_edge_causal_graph,
    compute_edge_intervention_effect,
    compute_submodule_edge_effects,
)
from .faithfulness import (
    attention_rollout,
    deletion_insertion_auc,
    integrated_gradients_saliency,
    run_faithfulness_comparison,
    vanilla_gradient_saliency,
    vit_gradcam,
    vit_gradcam_plusplus,
)
from .flow import compute_signal_flow, draw_signal_flow_acfg
from .fusion import (
    compare_fusion_distributions,
    compute_joint_routing_distribution,
    evaluate_branch_removal,
    expected_branch_share,
    sweep_fusion_weights,
)
from .ivsr import (
    compute_ivsr,
    compute_ivsr_scores,
    compute_layer_intervention_effects,
)
from .metrics import (
    compute_routing_entropy_metrics,
    depth_normalized_entropy,
    effective_routing_depth,
    jensen_shannon_divergence,
    routing_entropy,
)

__all__ = [
    "__version__",
    "UniversalSHRAnalyzer",
    "LayerAblator",
    "evaluate_causal_ablation",
    "patch_activation_mediation",
    "sweep_activation_patching",
    "sweep_layer_bypass",
    "separate_outlier_patches",
    "select_optimal_k",
    "discover_acoustic_clusters",
    "draw_data_driven_acfg",
    "deletion_insertion_auc",
    "vanilla_gradient_saliency",
    "integrated_gradients_saliency",
    "vit_gradcam",
    "vit_gradcam_plusplus",
    "attention_rollout",
    "run_faithfulness_comparison",
    "compute_signal_flow",
    "draw_signal_flow_acfg",
    # v0.2.0: Depth-normalized entropy & JSD
    "routing_entropy",
    "depth_normalized_entropy",
    "effective_routing_depth",
    "compute_routing_entropy_metrics",
    "jensen_shannon_divergence",
    # v0.2.0: Intervention-Validated Spectral Routing (IVSR)
    "compute_layer_intervention_effects",
    "compute_ivsr_scores",
    "compute_ivsr",
    # v0.2.0: Fusion-Aware Spectral Routing
    "compute_joint_routing_distribution",
    "compare_fusion_distributions",
    "expected_branch_share",
    "sweep_fusion_weights",
    "evaluate_branch_removal",
    # v0.2.0: Biomarker-Conditioned Spectral Routing
    "mel_bins_to_hz",
    "build_frequency_band_masks",
    "build_biomarker_masks_from_f0",
    "compute_biomarker_routing_matrix",
    "perturb_spectrogram_mask",
    # v0.2.0: Edge-Level Causal ACFG
    "compute_edge_intervention_effect",
    "compute_edge_causal_graph",
    "compute_submodule_edge_effects",
]
