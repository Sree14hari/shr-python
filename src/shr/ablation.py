"""Causal layer ablation utilities for any Transformer analyzed by UniversalSHRAnalyzer."""

import random
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

from .analyzer import UniversalSHRAnalyzer


def _zero_like_output(out):
    if isinstance(out, torch.Tensor):
        return torch.zeros_like(out)
    if isinstance(out, tuple):
        return tuple(_zero_like_output(x) if i == 0 else x for i, x in enumerate(out))
    if isinstance(out, list):
        return [_zero_like_output(x) if i == 0 else x for i, x in enumerate(out)]
    if isinstance(out, dict):
        new_out = dict(out)
        for key in ("last_hidden_state", "logits", "hidden_states"):
            if key in new_out and isinstance(new_out[key], torch.Tensor):
                new_out[key] = torch.zeros_like(new_out[key])
                break
        return new_out
    return out


class LayerAblator:
    """Context manager that bypasses (residual-delta ablation) or zeros selected transformer layers."""

    def __init__(self, layers: Sequence[nn.Module], layer_indices: Iterable[int], mode: str = "bypass"):
        self.layers = list(layers)
        self.layer_indices = [int(i) for i in layer_indices if 0 <= int(i) < len(self.layers)]
        self.mode = mode
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self):
        for idx in self.layer_indices:
            def hook(_mod, inp, out):
                if self.mode == "bypass":
                    x_in = inp[0] if isinstance(inp, (tuple, list)) and len(inp) > 0 else inp
                    if isinstance(x_in, torch.Tensor):
                        if isinstance(out, torch.Tensor) and x_in.shape == out.shape:
                            return x_in
                        if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor) and x_in.shape == out[0].shape:
                            return (x_in,) + out[1:]
                return _zero_like_output(out)

            self._hooks.append(self.layers[idx].register_forward_hook(hook))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def _eval_accuracy(
    model: nn.Module,
    dataloader,
    device: torch.device,
    max_samples: Optional[int] = None,
) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch[0].to(device), batch[1].view(-1).to(device)
            outs = model(images)
            logits = UniversalSHRAnalyzer.extract_tensor(outs)
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())
            if max_samples is not None and total >= max_samples:
                break
    return correct / max(total, 1)


def evaluate_causal_ablation(
    analyzer: UniversalSHRAnalyzer,
    dataloader,
    ablate_indices: Sequence[int],
    include_random_control: bool = True,
    seed: int = 42,
    max_samples: Optional[int] = None,
    mode: str = "bypass",
    random_trials: int = 5,
) -> Dict[str, object]:
    """
    Measures baseline accuracy, accuracy after ablating `ablate_indices`,
    and (optionally) a multi-seed random-layer control ablation of the same cardinality.
    """
    baseline_acc = _eval_accuracy(analyzer.model, dataloader, analyzer.device, max_samples=max_samples)

    with LayerAblator(analyzer.layers, ablate_indices, mode=mode):
        ablated_acc = _eval_accuracy(analyzer.model, dataloader, analyzer.device, max_samples=max_samples)

    result: Dict[str, object] = {
        "baseline_accuracy": baseline_acc,
        "ablated_layers": list(ablate_indices),
        "ablated_accuracy": ablated_acc,
        "accuracy_drop": baseline_acc - ablated_acc,
    }

    if include_random_control:
        remaining = [i for i in range(analyzer.num_layers) if i not in set(ablate_indices)]
        k = min(len(ablate_indices), len(remaining))
        if k > 0:
            rand_accs = []
            last_rand_layers = []
            for t in range(max(1, random_trials)):
                rng = random.Random(seed + t)
                last_rand_layers = sorted(rng.sample(remaining, k))
                with LayerAblator(analyzer.layers, last_rand_layers, mode=mode):
                    rand_accs.append(_eval_accuracy(analyzer.model, dataloader, analyzer.device, max_samples=max_samples))
            mean_rand_acc = sum(rand_accs) / len(rand_accs)
            result["random_control_layers"] = last_rand_layers
            result["random_control_accuracy"] = mean_rand_acc
            result["random_control_drop"] = baseline_acc - mean_rand_acc

    return result


def _replace_tokens_in_output(out, ref_tensor: torch.Tensor, token_indices: Sequence[int], analyzer: UniversalSHRAnalyzer, include_prefix_offset: bool):
    """Replaces selected spatial token indices in `out` with values from `ref_tensor`."""
    t_out = UniversalSHRAnalyzer.extract_tensor(out)
    if t_out is None or t_out.shape != ref_tensor.shape:
        return out

    patched = t_out.clone()
    idx_list = [int(i) for i in token_indices]

    if patched.dim() == 3:
        offset = analyzer._infer_cls_offset(patched.shape[1]) if include_prefix_offset else 0
        valid = [offset + i for i in idx_list if 0 <= offset + i < patched.shape[1]]
        if valid:
            patched[:, valid, :] = ref_tensor[:, valid, :]
    elif patched.dim() == 4:
        b, d1, d2, d3 = patched.shape
        if d2 == d3 and d1 != d2:
            # (B, C, H, W)
            flat_p = patched.view(b, d1, d2 * d3)
            flat_r = ref_tensor.view(b, d1, d2 * d3)
            valid = [i for i in idx_list if 0 <= i < d2 * d3]
            if valid:
                flat_p[:, :, valid] = flat_r[:, :, valid]
            patched = flat_p.view(b, d1, d2, d3)
        else:
            # (B, H, W, C)
            flat_p = patched.view(b, d1 * d2, d3)
            flat_r = ref_tensor.view(b, d1 * d2, d3)
            valid = [i for i in idx_list if 0 <= i < d1 * d2]
            if valid:
                flat_p[:, valid, :] = flat_r[:, valid, :]
            patched = flat_p.view(b, d1, d2, d3)

    if isinstance(out, torch.Tensor):
        return patched
    if isinstance(out, tuple):
        return tuple(patched if i == 0 else x for i, x in enumerate(out))
    if isinstance(out, list):
        return [patched if i == 0 else x for i, x in enumerate(out)]
    if isinstance(out, dict):
        new_out = dict(out)
        for key in ("logits", "last_hidden_state", "hidden_states"):
            if key in new_out and isinstance(new_out[key], torch.Tensor):
                new_out[key] = patched
                break
        return new_out
    return out


def patch_activation_mediation(
    analyzer: UniversalSHRAnalyzer,
    target_image: torch.Tensor,
    reference_image: torch.Tensor,
    target_class: int,
    layer_idx: int,
    token_indices: Sequence[int],
    include_prefix_offset: bool = True,
) -> Dict[str, float]:
    """
    Causal mediation via token-level activation patching: replaces `token_indices`
    at `layer_idx` in `target_image` with activations from `reference_image` and
    measures the shift in target class logit.
    """
    analyzer.model.eval()
    tgt = target_image.clone().to(analyzer.device)
    ref = reference_image.clone().to(analyzer.device)
    if tgt.dim() in (2, 3):
        tgt = tgt.unsqueeze(0)
    if ref.dim() in (2, 3):
        ref = ref.unsqueeze(0)

    ref_cache = {}

    def capture_hook(_mod, _inp, out):
        t = UniversalSHRAnalyzer.extract_tensor(out)
        if t is not None:
            ref_cache["act"] = t.detach()

    h_cap = analyzer.layers[layer_idx].register_forward_hook(capture_hook)
    try:
        with torch.no_grad():
            analyzer.model(ref)
    finally:
        h_cap.remove()

    with torch.no_grad():
        base_logits = UniversalSHRAnalyzer.extract_tensor(analyzer.model(tgt))
        if base_logits.dim() == 1:
            base_logits = base_logits.unsqueeze(0)
        base_logit = float(base_logits[0, int(target_class)].item())

    if "act" not in ref_cache:
        return {"base_logit": base_logit, "patched_logit": base_logit, "causal_effect": 0.0}

    def patch_hook(_mod, _inp, out):
        return _replace_tokens_in_output(out, ref_cache["act"], token_indices, analyzer, include_prefix_offset)

    h_patch = analyzer.layers[layer_idx].register_forward_hook(patch_hook)
    try:
        with torch.no_grad():
            patched_logits = UniversalSHRAnalyzer.extract_tensor(analyzer.model(tgt))
            if patched_logits.dim() == 1:
                patched_logits = patched_logits.unsqueeze(0)
            patched_logit = float(patched_logits[0, int(target_class)].item())
    finally:
        h_patch.remove()

    return {
        "layer_idx": int(layer_idx),
        "base_logit": base_logit,
        "patched_logit": patched_logit,
        "causal_effect": base_logit - patched_logit,
    }


def sweep_activation_patching(
    analyzer: UniversalSHRAnalyzer,
    target_image: torch.Tensor,
    reference_image: torch.Tensor,
    target_class: int,
    token_indices: Sequence[int],
    include_prefix_offset: bool = True,
) -> List[Dict[str, float]]:
    """Sweeps token-level activation patching across all layers to locate the critical layer."""
    return [
        patch_activation_mediation(
            analyzer,
            target_image,
            reference_image,
            target_class,
            layer_idx=i,
            token_indices=token_indices,
            include_prefix_offset=include_prefix_offset,
        )
        for i in range(analyzer.num_layers)
    ]


def sweep_layer_bypass(
    analyzer: UniversalSHRAnalyzer,
    dataloader,
    mode: str = "bypass",
    max_samples: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Evaluates single-layer bypass ablation drop across every layer."""
    baseline_acc = _eval_accuracy(analyzer.model, dataloader, analyzer.device, max_samples=max_samples)
    rows: List[Dict[str, float]] = []
    for i in range(analyzer.num_layers):
        with LayerAblator(analyzer.layers, [i], mode=mode):
            acc_i = _eval_accuracy(analyzer.model, dataloader, analyzer.device, max_samples=max_samples)
        rows.append({
            "layer_idx": int(i),
            "baseline_accuracy": float(baseline_acc),
            "ablated_accuracy": float(acc_i),
            "accuracy_drop": float(baseline_acc - acc_i),
        })
    return rows
