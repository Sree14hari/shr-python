"""Spectral Head Routing (SHR) mechanistic interpretability package."""

__version__ = "0.1.0"

from .ablation import (
    LayerAblator,
    evaluate_causal_ablation,
    patch_activation_mediation,
    sweep_activation_patching,
    sweep_layer_bypass,
)
from .acfg import draw_data_driven_acfg
from .analyzer import UniversalSHRAnalyzer
from .clustering import (
    discover_acoustic_clusters,
    select_optimal_k,
    separate_outlier_patches,
)
from .flow import compute_signal_flow, draw_signal_flow_acfg
from .faithfulness import (
    attention_rollout,
    deletion_insertion_auc,
    integrated_gradients_saliency,
    run_faithfulness_comparison,
    vanilla_gradient_saliency,
    vit_gradcam,
    vit_gradcam_plusplus,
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
]
