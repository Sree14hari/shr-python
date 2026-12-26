import numpy as np
import torch
import torch.nn as nn


class TinyAttention(nn.Module):
    def __init__(self, dim: int = 32, num_heads: int = 4):
        super().__init__()
        self.mha = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(x, x, x, need_weights=False)
        return out


class TinyMLP(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 32, num_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TinyAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = TinyMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    def __init__(self, num_classes: int = 4, dim: int = 32, depth: int = 4):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=16, stride=16)  # 64x64 -> 4x4 = 16 patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([TinyBlock(dim=dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.head(x[:, 0])


def test_public_imports_and_version():
    import shr

    assert isinstance(shr.__version__, str)
    assert len(shr.__all__) >= 19


def test_shr_end_to_end_on_tiny_vit():
    from shr import (
        UniversalSHRAnalyzer,
        compute_signal_flow,
        discover_acoustic_clusters,
        evaluate_causal_ablation,
        select_optimal_k,
        separate_outlier_patches,
        sweep_layer_bypass,
    )

    torch.manual_seed(0)
    model = TinyViT(num_classes=4, dim=32, depth=4).eval()
    batches = [(torch.randn(4, 3, 64, 64), torch.randint(0, 4, (4,))) for _ in range(2)]

    analyzer = UniversalSHRAnalyzer(model, device=torch.device("cpu"))
    assert analyzer.num_layers == 4

    layer_scores, patch_scores_norm, patch_energy_norm = analyzer.compute_patch_routing_scores(
        batches, num_samples=8, show_progress=False
    )
    assert len(layer_scores) == 4
    assert np.isclose(sum(layer_scores.values()), 1.0, atol=1e-4)
    assert patch_scores_norm.shape == (16, 4)

    inlier_mask, outlier_idx, _ = separate_outlier_patches(patch_scores_norm)
    opt_k, _, _ = select_optimal_k(patch_scores_norm[inlier_mask], random_state=42)
    cluster_info = discover_acoustic_clusters(
        patch_scores_norm=patch_scores_norm,
        patch_energy_norm=patch_energy_norm,
        n_clusters=opt_k,
        inlier_mask=inlier_mask,
        outlier_indices=outlier_idx,
        freq_range_hz=(20.0, 8000.0),
        random_state=42,
    )
    assert len(cluster_info) >= 1 and any(k.startswith("Functional Cluster") for k in cluster_info)

    flow = compute_signal_flow(analyzer, batches, cluster_info, num_samples=4, show_progress=False)
    assert "attn_flow" in flow and "mlp_flow" in flow

    ablation = evaluate_causal_ablation(
        analyzer, batches, ablate_indices=[0, 1], include_random_control=True, max_samples=8, random_trials=1
    )
    assert "accuracy_drop" in ablation

    bypass = sweep_layer_bypass(analyzer, batches, max_samples=8)
    assert len(bypass) == 4


def test_entropy_and_jsd_metrics():
    from shr import (
        compute_routing_entropy_metrics,
        depth_normalized_entropy,
        effective_routing_depth,
        jensen_shannon_divergence,
    )

    # Roadmap check: 12 equally weighted layers -> H_norm = 1, D_eff = 12
    uniform_12 = {i: 1.0 / 12.0 for i in range(12)}
    assert np.isclose(depth_normalized_entropy(uniform_12), 1.0, atol=1e-9)
    assert np.isclose(effective_routing_depth(uniform_12), 12.0, atol=1e-9)

    # Roadmap check: concentrated in one layer -> H_norm = 0, D_eff = 1
    one_hot_12 = {i: (1.0 if i == 0 else 0.0) for i in range(12)}
    m = compute_routing_entropy_metrics(one_hot_12)
    assert np.isclose(m["normalized_entropy"], 0.0, atol=1e-9)
    assert np.isclose(m["effective_depth"], 1.0, atol=1e-9)

    # JSD bounds
    assert np.isclose(jensen_shannon_divergence([0.5, 0.5], [0.5, 0.5]), 0.0, atol=1e-9)
    assert np.isclose(jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0]), 1.0, atol=1e-9)


def test_ivsr_scores_and_end_to_end():
    from shr import UniversalSHRAnalyzer, compute_ivsr, compute_ivsr_scores

    # Zero-denominator safety
    zero_out = compute_ivsr_scores({0: 0.0, 1: 0.0}, {0: 1.0, 1: 2.0})
    assert zero_out["zero_denominator"] is True
    assert all(v == 0.0 for v in zero_out["scores"].values())

    # Product normalization check
    prod = compute_ivsr_scores({0: 0.2, 1: 0.8}, {0: 1.0, 1: 1.0}, combination="product")
    assert prod["zero_denominator"] is False
    assert np.isclose(prod["scores"][0], 0.2, atol=1e-9)
    assert np.isclose(prod["scores"][1], 0.8, atol=1e-9)

    # Alternative combination modes
    geom = compute_ivsr_scores({0: 0.25, 1: 0.75}, {0: 0.25, 1: 0.75}, combination="geometric")
    assert np.isclose(sum(geom["scores"].values()), 1.0, atol=1e-9)

    torch.manual_seed(0)
    model = TinyViT(num_classes=4, dim=32, depth=4).eval()
    batches = [(torch.randn(4, 3, 64, 64), torch.randint(0, 4, (4,)))]
    analyzer = UniversalSHRAnalyzer(model, device=torch.device("cpu"))
    res = compute_ivsr(analyzer, batches, num_samples=4, show_progress=False)
    assert len(res["ivsr_scores"]) == 4
    assert "ivsr_entropy" in res


def test_fusion_aware_routing_utilities():
    from shr import (
        compare_fusion_distributions,
        compute_joint_routing_distribution,
        expected_branch_share,
        sweep_fusion_weights,
    )

    # Roadmap illustrative control: 0.5348 and 0.4652
    baseline = {"lingbot": 0.5348, "ast": 0.4652}
    w = 0.3
    expected_v = (0.5348 * w) / (0.5348 * w + 0.4652 * (1.0 - w))
    out = expected_branch_share(baseline, {"lingbot": w, "ast": 1.0 - w})
    assert np.isclose(out["lingbot"], expected_v, atol=1e-9)
    assert np.isclose(out["ast"], 1.0 - expected_v, atol=1e-9)

    pre = {"lingbot": {0: 0.3, 1: 0.2348}, "ast": {0: 0.2652, 1: 0.2}}
    post = {"lingbot": {0: 0.2, 1: 0.1840}, "ast": {0: 0.35, 1: 0.2660}}
    joint = compute_joint_routing_distribution(pre)
    assert np.isclose(sum(joint["branch_mass"].values()), 1.0, atol=1e-9)

    cmp = compare_fusion_distributions(pre, post)
    assert 0.0 <= cmp["js_divergence"] <= 1.0

    sweep = sweep_fusion_weights(
        "lingbot",
        "ast",
        baseline,
        weights=[0.2, 0.5, 0.8],
        observed_shares=[{"lingbot": 0.25, "ast": 0.75}, baseline, {"lingbot": 0.8, "ast": 0.2}],
    )
    assert len(sweep) == 3
    assert "residual_lingbot" in sweep[0]


def test_biomarker_routing_and_perturbation():
    from shr import (
        UniversalSHRAnalyzer,
        build_biomarker_masks_from_f0,
        compute_biomarker_routing_matrix,
        mel_bins_to_hz,
        perturb_spectrogram_mask,
    )

    freqs = mel_bins_to_hz(4, fmin=20.0, fmax=8000.0)
    assert freqs.shape == (4,)
    assert np.isclose(freqs[0], 20.0, atol=1e-6)
    assert np.isclose(freqs[-1], 8000.0, atol=1e-6)

    masks = build_biomarker_masks_from_f0((4, 4), f0_hz=200.0)
    assert set(masks.keys()) == {"F0", "harmonics", "noise", "formants"}
    assert all(m.shape == (16,) for m in masks.values())

    torch.manual_seed(0)
    model = TinyViT(num_classes=4, dim=32, depth=4).eval()
    batches = [(torch.randn(2, 3, 64, 64), torch.randint(0, 4, (2,)))]
    analyzer = UniversalSHRAnalyzer(model, device=torch.device("cpu"))
    res = compute_biomarker_routing_matrix(analyzer, batches, masks, num_samples=2, show_progress=False)
    assert res["matrix"].shape == (4, 4)
    assert res["normalized_matrix"].shape == (4, 4)
    assert res["mask_patch_counts"].shape == (4,)
    assert res["mean_per_patch_normalized"].shape == (4, 4)

    # Matched-energy noise control preserves L2 norm of masked region
    x = torch.randn(1, 3, 16, 16)
    m2d = np.zeros((16, 16), dtype=np.float32)
    m2d[:8, :] = 1.0
    x_pert = perturb_spectrogram_mask(x, m2d, mode="matched_energy_noise", seed=42)
    mt = torch.as_tensor(m2d).unsqueeze(0).unsqueeze(0)
    assert np.isclose(float(torch.norm(x * mt)), float(torch.norm(x_pert * mt)), rtol=1e-4)


def test_edge_causal_graph_on_tiny_vit():
    from shr import UniversalSHRAnalyzer, compute_edge_causal_graph

    torch.manual_seed(0)
    model = TinyViT(num_classes=4, dim=32, depth=4).eval()
    analyzer = UniversalSHRAnalyzer(model, device=torch.device("cpu"))

    tgt = torch.randn(3, 64, 64)
    ref = torch.randn(3, 64, 64)
    edges = [
        {"source": 0, "target": 1, "branch": "main"},
        {"source": 1, "target": 2, "branch": "main"},
    ]
    out = compute_edge_causal_graph(analyzer, [(tgt, ref, 0)], edges)
    assert len(out) == 2
    assert out[0]["num_pairs"] == 1
    assert np.isfinite(out[0]["mean_effect"])

    from shr import compute_submodule_edge_effects
    sub_out = compute_submodule_edge_effects(analyzer, [(tgt, ref, 0)])
    assert len(sub_out) == 8  # 4 layers * (attn + mlp)
    assert {r["branch"] for r in sub_out} == {"attn", "mlp"}
    # Sub-module edge effects should NOT all be identical like a full sequential cut
    vals = [round(r["mean_effect"], 8) for r in sub_out]
    assert len(set(vals)) > 1
