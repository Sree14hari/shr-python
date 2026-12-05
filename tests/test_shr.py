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
