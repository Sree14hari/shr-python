"""Architecture-agnostic Spectral Harmonic Routing (SHR) analyzer."""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


class UniversalSHRAnalyzer:
    """
    Universal Spectral Harmonic Routing (SHR) Analyzer.

    Works with arbitrary Transformer architectures (timm ViT, DINOv2, DINOv3,
    EVA-02, Focal, CaiT, DeiT, Swin, LingBot-Vision, HuggingFace ViT/AST, and
    custom PyTorch nn.Module transformers).
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        layers: Optional[Sequence[nn.Module]] = None,
        num_prefix_tokens: Optional[int] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        flatten_stages: bool = True,
    ):
        self.model = model
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)

        if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            self.base_model = model.module
        else:
            self.base_model = model

        self.num_prefix_tokens = num_prefix_tokens
        self.grid_size = grid_size
        self.flatten_stages = flatten_stages

        if layers is not None:
            self.layers = list(layers)
        else:
            self.layers = list(self._find_layers(self.base_model))

        self.num_layers = len(self.layers)
        if self.num_layers == 0:
            raise ValueError("No transformer layers found. Pass `layers=...` explicitly.")

        self._warned_ambiguous_cls = False
        self._layer_weights_cache: Optional[Dict[int, float]] = None

    def _maybe_flatten_stages(self, modules: Sequence[nn.Module]) -> List[nn.Module]:
        if not self.flatten_stages:
            return list(modules)
        flattened: List[nn.Module] = []
        for mod in modules:
            if hasattr(mod, "blocks") and isinstance(mod.blocks, (nn.ModuleList, list)):
                flattened.extend(list(mod.blocks))
            elif hasattr(mod, "layers") and isinstance(mod.layers, (nn.ModuleList, list)):
                flattened.extend(list(mod.layers))
            else:
                flattened.append(mod)
        return flattened

    def _find_layers(self, model: nn.Module) -> List[nn.Module]:
        roots = [model]
        for attr in ("backbone", "model", "vit", "ast", "dinov2", "swin", "transformer", "encoder"):
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Module):
                roots.append(sub)
                enc = getattr(sub, "encoder", None)
                if isinstance(enc, nn.Module):
                    roots.append(enc)

        for root in roots:
            for attr in ("blocks", "layers", "layer", "stages"):
                cand = getattr(root, attr, None)
                if isinstance(cand, (nn.ModuleList, nn.ModuleDict)) and len(cand) >= 1:
                    items = list(cand.values()) if isinstance(cand, nn.ModuleDict) else list(cand)
                    flattened = self._maybe_flatten_stages(items)
                    if len(flattened) >= 2:
                        return flattened

        # Fallback: deep search for ModuleList/ModuleDict containing transformer blocks
        best_match: List[nn.Module] = []
        for _, module in model.named_modules():
            if isinstance(module, (nn.ModuleList, nn.ModuleDict)) and len(module) >= 2:
                children = list(module.values()) if isinstance(module, nn.ModuleDict) else list(module)
                first = children[0]
                if any(hasattr(first, a) for a in ("attn", "attention", "self_attn", "mlp", "ffn", "blocks")):
                    cand = self._maybe_flatten_stages(children)
                    if len(cand) > len(best_match):
                        best_match = cand

        if best_match:
            return best_match

        raise ValueError(
            "Could not automatically locate transformer layers. "
            "Pass `layers=[...]` explicitly to UniversalSHRAnalyzer."
        )

    @staticmethod
    def extract_tensor(output) -> Optional[torch.Tensor]:
        """Extracts the primary tensor from Tensor, list, tuple, or dict/ModelOutput."""
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (list, tuple)):
            for item in output:
                if isinstance(item, torch.Tensor):
                    return item
            return None
        if isinstance(output, dict):
            for key in ("logits", "last_hidden_state", "hidden_states"):
                val = output.get(key)
                if isinstance(val, torch.Tensor):
                    return val
            for val in output.values():
                if isinstance(val, torch.Tensor):
                    return val
            return None
        # HuggingFace ModelOutput / dataclass-like objects
        for attr in ("logits", "last_hidden_state"):
            val = getattr(output, attr, None)
            if isinstance(val, torch.Tensor):
                return val
        return None

    @staticmethod
    def _to_batch_tokens_channel(t: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], bool]:
        """Normalizes activation/gradient tensors to (B, N, C) token format."""
        if t is None or not torch.is_tensor(t) or not t.is_floating_point():
            return None, False
        if t.dim() == 2:
            return None, False
        if t.dim() == 3:
            return t, True
        if t.dim() == 4:
            b, d1, d2, d3 = t.shape
            # Detect (B, C, H, W) vs (B, H, W, C)
            if d2 == d3 and d1 != d2:
                t = t.permute(0, 2, 3, 1).contiguous()
                b, d1, d2, d3 = t.shape
            return t.reshape(b, d1 * d2, d3), True
        if t.dim() > 4:
            b, c = t.shape[0], t.shape[-1]
            return t.reshape(b, -1, c), True
        return None, False

    def _infer_cls_offset(self, num_tokens: int) -> int:
        """Infers prefix token count (CLS / distillation / register tokens)."""
        if self.num_prefix_tokens is not None:
            return min(self.num_prefix_tokens, max(0, num_tokens - 1))

        if self.grid_size is not None:
            expected_spatial = self.grid_size[0] * self.grid_size[1]
            if num_tokens >= expected_spatial:
                return num_tokens - expected_spatial

        # Common prefix counts: 0 (no CLS), 1 (CLS), 2 (DeiT dist), 5 (CLS + 4 registers)
        for prefix in (0, 1, 2, 5):
            rem = num_tokens - prefix
            if rem > 0:
                root = int(round(rem ** 0.5))
                if root * root == rem:
                    return prefix

        if not self._warned_ambiguous_cls:
            self._warned_ambiguous_cls = True
        return 0

    def _infer_grid_shape(self, num_spatial_tokens: int) -> Optional[Tuple[int, int]]:
        if self.grid_size is not None and self.grid_size[0] * self.grid_size[1] == num_spatial_tokens:
            return self.grid_size
        root = int(round(num_spatial_tokens ** 0.5))
        if root * root == num_spatial_tokens:
            return (root, root)
        return None

    @staticmethod
    def _mad_clip(arr: np.ndarray, z_thresh: float = 3.5) -> np.ndarray:
        """Robust MAD clip to dampen ViT sink/register outlier tokens."""
        median = np.median(arr)
        mad = np.median(np.abs(arr - median))
        if mad <= 1e-12:
            return arr
        mod_z = 0.6745 * (arr - median) / mad
        clip_val = median + (z_thresh * mad / 0.6745)
        return np.where(mod_z > z_thresh, clip_val, arr)

    @staticmethod
    def _gaussian_blur_2d(arr: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        if sigma is None or sigma <= 0:
            return arr
        try:
            from scipy.ndimage import gaussian_filter
            return gaussian_filter(arr, sigma=sigma)
        except ImportError:
            radius = max(1, int(3 * sigma))
            x = np.arange(-radius, radius + 1)
            kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
            kernel /= kernel.sum()
            out = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 0, arr)
            out = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 1, out)
            return out

    @staticmethod
    def _contrastive_logit(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        target_logits = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
        if logits.shape[1] > 1:
            mean_other = (logits.sum(dim=1) - target_logits) / (logits.shape[1] - 1)
            return target_logits - mean_other
        return target_logits

    def _register_layer_hooks(
        self,
        layer_indices: Iterable[int],
        acts: Dict[int, torch.Tensor],
        grads: Dict[int, torch.Tensor],
        routing_mode: str = "residual",
        modules: Optional[Sequence[nn.Module]] = None,
    ) -> List[torch.utils.hooks.RemovableHandle]:
        target_modules = self.layers if modules is None else modules
        hooks = []
        for i in layer_indices:
            if i < 0 or i >= len(target_modules) or target_modules[i] is None:
                continue

            def make_hook(idx: int):
                def hook(_mod, inp, out):
                    t_out = self.extract_tensor(out)
                    if t_out is None:
                        return
                    if routing_mode == "marginal":
                        raw_in = inp[0] if isinstance(inp, (tuple, list)) and len(inp) > 0 else inp
                        t_in = self.extract_tensor(raw_in)
                        if t_in is not None and t_in.shape == t_out.shape:
                            acts[idx] = (t_out - t_in).detach()
                        else:
                            acts[idx] = t_out.detach()
                    else:
                        acts[idx] = t_out.detach()
                    if t_out.is_floating_point():
                        if not t_out.requires_grad:
                            t_out.requires_grad_(True)
                        t_out.retain_grad()
                        t_out.register_hook(lambda g, inner_idx=idx: grads.update({inner_idx: g.detach()}))

                return hook

            hooks.append(target_modules[i].register_forward_hook(make_hook(i)))
        return hooks

    @staticmethod
    def _find_submodules(layer: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        attn_mod = None
        mlp_mod = None
        for attr in ("attn", "attention", "self_attn"):
            cand = getattr(layer, attr, None)
            if isinstance(cand, nn.Module):
                attn_mod = cand
                break
        for attr in ("mlp", "ffn", "feed_forward"):
            cand = getattr(layer, attr, None)
            if isinstance(cand, nn.Module):
                mlp_mod = cand
                break
        return attn_mod, mlp_mod

    def compute_patch_routing_scores(
        self,
        dataloader,
        num_samples: Optional[int] = 50,
        target_class: Optional[int] = None,
        use_positive_clamp: bool = True,
        routing_mode: str = "residual",
        show_progress: bool = True,
    ) -> Tuple[Dict[int, float], np.ndarray, np.ndarray]:
        """
        Computes dataset-wide (or class-conditional if `target_class` is set)
        layer routing scores and patch-level routing / activation energy matrices.
        Set `routing_mode="marginal"` to isolate each layer's added delta (out - in).
        """
        count = 0
        patch_scores_sum = None
        patch_energy_sum = None
        canonical_n = None
        layer_scores = {i: 0.0 for i in range(self.num_layers)}

        self.model.eval()
        iterator = tqdm(dataloader, desc="Patch SHR") if show_progress else dataloader

        for batch in iterator:
            if num_samples is not None and count >= num_samples:
                break

            images, labels = batch[0], batch[1]
            labels = labels.view(-1).to(self.device)

            if target_class is not None:
                mask = labels == int(target_class)
                if not mask.any():
                    continue
                images = images[mask.to(images.device)]
                labels = labels[mask]

            self.model.zero_grad()
            acts: Dict[int, torch.Tensor] = {}
            grads: Dict[int, torch.Tensor] = {}
            hooks = self._register_layer_hooks(
                range(self.num_layers), acts, grads, routing_mode=routing_mode
            )

            try:
                images = images.to(self.device).detach().requires_grad_(True)
                outs = self.model(images)
                logits = self.extract_tensor(outs)
                if logits is None:
                    continue
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)

                signal = self._contrastive_logit(logits, labels).sum()
                signal.backward()
            finally:
                for h in hooks:
                    h.remove()

            normalized = {}
            per_layer_n = []

            for i in range(self.num_layers):
                if i not in acts or i not in grads:
                    continue

                prod = (acts[i] * grads[i]).sum(dim=-1)
                causal_prod = prod.clamp(min=0) if use_positive_clamp else prod.abs()
                layer_scores[i] += causal_prod.reshape(causal_prod.shape[0], -1).sum(dim=-1).mean().item()

                a_norm, has_spatial = self._to_batch_tokens_channel(acts[i])
                g_norm, _ = self._to_batch_tokens_channel(grads[i])
                if not has_spatial or a_norm is None or g_norm is None:
                    continue

                cls_offset = self._infer_cls_offset(a_norm.shape[1])
                a_norm = a_norm[:, cls_offset:, :]
                g_norm = g_norm[:, cls_offset:, :]

                normalized[i] = (a_norm, g_norm)
                per_layer_n.append(a_norm.shape[1])

            if not normalized:
                count += images.size(0)
                continue

            if canonical_n is None and per_layer_n:
                canonical_n = Counter(per_layer_n).most_common(1)[0][0]

            for i, (a_norm, g_norm) in normalized.items():
                p_prod = (a_norm * g_norm).sum(dim=2)
                patch_contrib = p_prod.clamp(min=0) if use_positive_clamp else p_prod.abs()
                patch_energy = a_norm.abs().sum(dim=2)

                if patch_contrib.shape[1] != canonical_n:
                    patch_contrib = F.adaptive_avg_pool1d(patch_contrib.unsqueeze(1), canonical_n).squeeze(1)
                    patch_energy = F.adaptive_avg_pool1d(patch_energy.unsqueeze(1), canonical_n).squeeze(1)

                if patch_scores_sum is None:
                    patch_scores_sum = np.zeros((canonical_n, self.num_layers), dtype=np.float64)
                    patch_energy_sum = np.zeros((canonical_n, self.num_layers), dtype=np.float64)

                patch_scores_sum[:, i] += patch_contrib.mean(dim=0).detach().cpu().numpy()
                patch_energy_sum[:, i] += patch_energy.mean(dim=0).detach().cpu().numpy()

            count += images.size(0)

        total_layer = sum(layer_scores.values()) + 1e-8
        layer_scores = {k: v / total_layer for k, v in layer_scores.items()}
        self._layer_weights_cache = dict(layer_scores)

        if patch_scores_sum is not None:
            patch_scores_norm = patch_scores_sum / (patch_scores_sum.sum() + 1e-8)
            patch_energy_norm = patch_energy_sum / (patch_energy_sum.sum() + 1e-8)
        else:
            patch_scores_norm = np.zeros((1, self.num_layers), dtype=np.float64)
            patch_energy_norm = np.zeros((1, self.num_layers), dtype=np.float64)

        return layer_scores, patch_scores_norm, patch_energy_norm

    def compute_signed_routing_scores(
        self,
        dataloader,
        num_samples: Optional[int] = 50,
        target_class: Optional[int] = None,
        routing_mode: str = "residual",
        show_progress: bool = True,
    ) -> Dict[str, object]:
        """
        Separates excitatory (+) and inhibitory (-) causal routing across layers and patches.
        """
        count = 0
        exc_layer = {i: 0.0 for i in range(self.num_layers)}
        inh_layer = {i: 0.0 for i in range(self.num_layers)}
        exc_patch_sum = None
        inh_patch_sum = None
        canonical_n = None

        self.model.eval()
        iterator = tqdm(dataloader, desc="Signed SHR") if show_progress else dataloader

        for batch in iterator:
            if num_samples is not None and count >= num_samples:
                break
            images, labels = batch[0], batch[1].view(-1).to(self.device)
            if target_class is not None:
                mask = labels == int(target_class)
                if not mask.any():
                    continue
                images, labels = images[mask.to(images.device)], labels[mask]

            self.model.zero_grad()
            acts: Dict[int, torch.Tensor] = {}
            grads: Dict[int, torch.Tensor] = {}
            hooks = self._register_layer_hooks(
                range(self.num_layers), acts, grads, routing_mode=routing_mode
            )
            try:
                images = images.to(self.device).detach().requires_grad_(True)
                logits = self.extract_tensor(self.model(images))
                if logits is None:
                    continue
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                self._contrastive_logit(logits, labels).sum().backward()
            finally:
                for h in hooks:
                    h.remove()

            normalized = {}
            per_layer_n = []
            for i in range(self.num_layers):
                if i not in acts or i not in grads:
                    continue
                prod = (acts[i] * grads[i]).sum(dim=-1)
                exc_layer[i] += prod.clamp(min=0).reshape(prod.shape[0], -1).sum(dim=-1).mean().item()
                inh_layer[i] += (-prod).clamp(min=0).reshape(prod.shape[0], -1).sum(dim=-1).mean().item()

                a_norm, has_spatial = self._to_batch_tokens_channel(acts[i])
                g_norm, _ = self._to_batch_tokens_channel(grads[i])
                if not has_spatial or a_norm is None or g_norm is None:
                    continue
                cls_offset = self._infer_cls_offset(a_norm.shape[1])
                normalized[i] = (a_norm[:, cls_offset:, :], g_norm[:, cls_offset:, :])
                per_layer_n.append(normalized[i][0].shape[1])

            if normalized:
                if canonical_n is None:
                    canonical_n = Counter(per_layer_n).most_common(1)[0][0]
                for i, (a_norm, g_norm) in normalized.items():
                    p_prod = (a_norm * g_norm).sum(dim=2)
                    p_exc = p_prod.clamp(min=0)
                    p_inh = (-p_prod).clamp(min=0)
                    if p_exc.shape[1] != canonical_n:
                        p_exc = F.adaptive_avg_pool1d(p_exc.unsqueeze(1), canonical_n).squeeze(1)
                        p_inh = F.adaptive_avg_pool1d(p_inh.unsqueeze(1), canonical_n).squeeze(1)
                    if exc_patch_sum is None:
                        exc_patch_sum = np.zeros((canonical_n, self.num_layers), dtype=np.float64)
                        inh_patch_sum = np.zeros((canonical_n, self.num_layers), dtype=np.float64)
                    exc_patch_sum[:, i] += p_exc.mean(dim=0).detach().cpu().numpy()
                    inh_patch_sum[:, i] += p_inh.mean(dim=0).detach().cpu().numpy()
            count += images.size(0)

        exc_tot = sum(exc_layer.values()) + 1e-8
        inh_tot = sum(inh_layer.values()) + 1e-8
        return {
            "excitatory_layer_scores": {k: v / exc_tot for k, v in exc_layer.items()},
            "inhibitory_layer_scores": {k: v / inh_tot for k, v in inh_layer.items()},
            "excitatory_patch_scores": (
                exc_patch_sum / (exc_patch_sum.sum() + 1e-8)
                if exc_patch_sum is not None
                else np.zeros((1, self.num_layers), dtype=np.float64)
            ),
            "inhibitory_patch_scores": (
                inh_patch_sum / (inh_patch_sum.sum() + 1e-8)
                if inh_patch_sum is not None
                else np.zeros((1, self.num_layers), dtype=np.float64)
            ),
        }

    def compute_component_routing_scores(
        self,
        dataloader,
        num_samples: Optional[int] = 50,
        target_class: Optional[int] = None,
        num_heads: Optional[int] = None,
        top_k_mlp_channels: int = 10,
        show_progress: bool = True,
    ) -> Dict[str, object]:
        """
        Decomposes each transformer block into Attention (with per-head breakdown
        when `num_heads` is inferable or provided) and MLP routing scores.
        """
        attn_mods, mlp_mods, inferred_heads = [], [], []
        for layer in self.layers:
            a_mod, m_mod = self._find_submodules(layer)
            attn_mods.append(a_mod)
            mlp_mods.append(m_mod)
            h = num_heads
            if h is None and a_mod is not None:
                h = getattr(a_mod, "num_heads", getattr(a_mod, "num_attention_heads", None))
            inferred_heads.append(h)

        attn_scores = {i: 0.0 for i in range(self.num_layers)}
        mlp_scores = {i: 0.0 for i in range(self.num_layers)}
        head_scores_acc: Dict[int, np.ndarray] = {}
        mlp_chan_acc: Dict[int, np.ndarray] = {}

        count = 0
        self.model.eval()
        iterator = tqdm(dataloader, desc="Component SHR") if show_progress else dataloader

        for batch in iterator:
            if num_samples is not None and count >= num_samples:
                break
            images, labels = batch[0], batch[1].view(-1).to(self.device)
            if target_class is not None:
                mask = labels == int(target_class)
                if not mask.any():
                    continue
                images, labels = images[mask.to(images.device)], labels[mask]

            self.model.zero_grad()
            a_acts, a_grads = {}, {}
            m_acts, m_grads = {}, {}
            hooks = self._register_layer_hooks(
                range(self.num_layers), a_acts, a_grads, modules=attn_mods
            ) + self._register_layer_hooks(
                range(self.num_layers), m_acts, m_grads, modules=mlp_mods
            )
            try:
                images = images.to(self.device).detach().requires_grad_(True)
                logits = self.extract_tensor(self.model(images))
                if logits is None:
                    continue
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                self._contrastive_logit(logits, labels).sum().backward()
            finally:
                for h in hooks:
                    h.remove()

            for i in range(self.num_layers):
                if i in a_acts and i in a_grads:
                    prod = (a_acts[i] * a_grads[i]).clamp(min=0)
                    attn_scores[i] += prod.reshape(prod.shape[0], -1).sum(dim=-1).mean().item()
                    a_tok, ok = self._to_batch_tokens_channel(a_acts[i])
                    g_tok, _ = self._to_batch_tokens_channel(a_grads[i])
                    h_cnt = inferred_heads[i]
                    if ok and a_tok is not None and h_cnt and a_tok.shape[-1] % h_cnt == 0:
                        head_dim = a_tok.shape[-1] // h_cnt
                        b, n, _ = a_tok.shape
                        ah = a_tok.view(b, n, h_cnt, head_dim)
                        gh = g_tok.view(b, n, h_cnt, head_dim)
                        h_val = (ah * gh).sum(dim=-1).clamp(min=0).sum(dim=1).mean(dim=0).detach().cpu().numpy()
                        head_scores_acc[i] = head_scores_acc[i] + h_val if i in head_scores_acc else h_val

                if i in m_acts and i in m_grads:
                    prod = (m_acts[i] * m_grads[i]).clamp(min=0)
                    mlp_scores[i] += prod.reshape(prod.shape[0], -1).sum(dim=-1).mean().item()
                    m_tok, ok = self._to_batch_tokens_channel(m_acts[i])
                    mg_tok, _ = self._to_batch_tokens_channel(m_grads[i])
                    if ok and m_tok is not None:
                        c_val = (m_tok * mg_tok).clamp(min=0).sum(dim=1).mean(dim=0).detach().cpu().numpy()
                        mlp_chan_acc[i] = mlp_chan_acc[i] + c_val if i in mlp_chan_acc else c_val

            count += images.size(0)

        tot_a = sum(attn_scores.values()) + 1e-8
        tot_m = sum(mlp_scores.values()) + 1e-8
        head_norm = {
            i: (v / (v.sum() + 1e-8)).tolist() for i, v in head_scores_acc.items()
        }
        top_mlp = {
            i: np.argsort(v)[::-1][:top_k_mlp_channels].tolist() for i, v in mlp_chan_acc.items()
        }
        return {
            "attn_layer_scores": {k: v / tot_a for k, v in attn_scores.items()},
            "mlp_layer_scores": {k: v / tot_m for k, v in mlp_scores.items()},
            "head_scores": head_norm,
            "top_mlp_channels": top_mlp,
        }

    def get_instance_saliency_map(
        self,
        image: torch.Tensor,
        label: int,
        target_layers: Optional[Sequence[int]] = None,
        layer_weights: Union[str, Dict[int, float], None] = "auto",
        top_k_layers: Optional[int] = None,
        aggregation: str = "weighted_sum",
        routing_mode: str = "residual",
        method: str = "grad_act",
        ig_steps: int = 10,
        baseline: Optional[torch.Tensor] = None,
        num_samples: int = 1,
        noise_std: float = 0.10,
        sink_z_thresh: Optional[float] = 3.5,
        gaussian_sigma: float = 0.0,
        normalize: Optional[str] = "minmax",
        output_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Generates a 2D spatial saliency map (`method='grad_act'` or `'integrated'`)."""
        self.model.eval()

        if target_layers is None:
            target_layers = list(range(self.num_layers))
        else:
            target_layers = list(target_layers)

        if layer_weights == "auto":
            weights = (
                dict(self._layer_weights_cache)
                if self._layer_weights_cache
                else {i: 1.0 for i in target_layers}
            )
        elif layer_weights is None:
            weights = {i: 1.0 for i in target_layers}
        else:
            weights = dict(layer_weights)

        if top_k_layers is not None:
            ranked = sorted(target_layers, key=lambda idx: weights.get(idx, 0.0), reverse=True)
            target_layers = ranked[:top_k_layers]

        base_image = image.clone().to(self.device)
        if base_image.dim() == 3:
            base_image = base_image.unsqueeze(0)

        if output_size is None:
            output_size = (int(base_image.shape[-2]), int(base_image.shape[-1]))

        total_shr_map = None
        n_runs = max(1, num_samples)

        for _ in range(n_runs):
            self.model.zero_grad()
            img = base_image
            if n_runs > 1:
                img = img + torch.randn_like(img) * noise_std
            img = img.clone().detach().requires_grad_(True)

            acts: Dict[int, torch.Tensor] = {}
            grads: Dict[int, torch.Tensor] = {}

            if method == "integrated":
                base_ref = (
                    torch.zeros_like(img)
                    if baseline is None
                    else baseline.clone().to(self.device).view_as(img)
                )
                base_acts: Dict[int, torch.Tensor] = {}
                base_grads: Dict[int, torch.Tensor] = {}
                b_hooks = self._register_layer_hooks(
                    target_layers, base_acts, base_grads, routing_mode=routing_mode
                )
                try:
                    with torch.no_grad():
                        self.model(base_ref)
                finally:
                    for h in b_hooks:
                        h.remove()

                # Capture actual activations at target image
                t_hooks = self._register_layer_hooks(
                    target_layers, acts, {}, routing_mode=routing_mode
                )
                try:
                    with torch.no_grad():
                        self.model(img)
                finally:
                    for h in t_hooks:
                        h.remove()

                steps = max(2, int(ig_steps))
                label_tensor = torch.tensor([int(label)], device=self.device, dtype=torch.long)
                grad_sums: Dict[int, torch.Tensor] = {}
                for alpha in np.linspace(1.0 / steps, 1.0, steps):
                    self.model.zero_grad()
                    interp = (base_ref + float(alpha) * (img - base_ref)).detach().requires_grad_(True)
                    step_acts: Dict[int, torch.Tensor] = {}
                    step_grads: Dict[int, torch.Tensor] = {}
                    s_hooks = self._register_layer_hooks(
                        target_layers, step_acts, step_grads, routing_mode=routing_mode
                    )
                    try:
                        logits = self.extract_tensor(self.model(interp))
                        if logits.dim() == 1:
                            logits = logits.unsqueeze(0)
                        self._contrastive_logit(logits, label_tensor).sum().backward()
                    finally:
                        for h in s_hooks:
                            h.remove()
                    for k, g in step_grads.items():
                        grad_sums[k] = grad_sums[k] + g if k in grad_sums else g.clone()

                for k in list(acts.keys()):
                    if k in grad_sums:
                        grads[k] = grad_sums[k] / steps
                    if k in base_acts and base_acts[k].shape == acts[k].shape:
                        acts[k] = acts[k] - base_acts[k]
            else:
                hooks = self._register_layer_hooks(
                    target_layers, acts, grads, routing_mode=routing_mode
                )
                try:
                    outs = self.model(img)
                    logits = self.extract_tensor(outs)
                    if logits.dim() == 1:
                        logits = logits.unsqueeze(0)

                    label_tensor = torch.tensor([int(label)], device=self.device, dtype=torch.long)
                    contrastive_signal = self._contrastive_logit(logits, label_tensor).sum()
                    contrastive_signal.backward()
                finally:
                    for h in hooks:
                        h.remove()

            sample_map = None
            for i in target_layers:
                if i not in acts or i not in grads:
                    continue
                w = weights.get(i, 1.0)
                if w <= 0:
                    continue

                a_norm, has_spatial = self._to_batch_tokens_channel(acts[i])
                g_norm, _ = self._to_batch_tokens_channel(grads[i])
                if not has_spatial or a_norm is None or g_norm is None:
                    continue

                cls_offset = self._infer_cls_offset(a_norm.shape[1])
                a_sp = a_norm[:, cls_offset:, :]
                g_sp = g_norm[:, cls_offset:, :]
                flat = (a_sp * g_sp).sum(dim=-1).clamp(min=0)[0]

                grid_hw = self._infer_grid_shape(flat.shape[0])
                if grid_hw is None:
                    continue

                flat_np = flat.detach().cpu().numpy()
                if sink_z_thresh:
                    flat_np = self._mad_clip(flat_np, z_thresh=sink_z_thresh)

                mn, mx = flat_np.min(), flat_np.max()
                if mx > mn:
                    flat_np = (flat_np - mn) / (mx - mn)
                else:
                    flat_np = np.zeros_like(flat_np)

                causal_map = (
                    torch.from_numpy(flat_np)
                    .to(self.device)
                    .view(1, 1, grid_hw[0], grid_hw[1])
                    .float()
                )
                upsampled = F.interpolate(causal_map, size=output_size, mode="bilinear", align_corners=False)

                if aggregation == "max":
                    weighted = upsampled * w if w != 1.0 else upsampled
                    sample_map = weighted if sample_map is None else torch.maximum(sample_map, weighted)
                else:
                    sample_map = upsampled * w if sample_map is None else sample_map + upsampled * w

            if sample_map is None:
                sample_map = torch.zeros(1, 1, output_size[0], output_size[1], device=self.device)

            total_shr_map = sample_map if total_shr_map is None else total_shr_map + sample_map

        out_map = (total_shr_map / n_runs).squeeze().cpu().detach().numpy()

        if gaussian_sigma:
            out_map = self._gaussian_blur_2d(out_map, sigma=gaussian_sigma)

        if normalize == "minmax":
            mn, mx = out_map.min(), out_map.max()
            if mx > mn:
                out_map = (out_map - mn) / (mx - mn)

        return out_map
