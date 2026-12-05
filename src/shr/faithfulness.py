"""Faithfulness evaluation (deletion/insertion games) and XAI baselines."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .analyzer import UniversalSHRAnalyzer


def _to_4d_image(image: torch.Tensor, device: torch.device) -> torch.Tensor:
    img = image.clone().to(device)
    if img.dim() == 2:
        return img.unsqueeze(0).unsqueeze(0)
    if img.dim() == 3:
        return img.unsqueeze(0)
    return img


def deletion_insertion_auc(
    model,
    image: torch.Tensor,
    label: int,
    saliency_map: np.ndarray,
    device: torch.device,
    steps: int = 20,
    mode: str = "deletion",
    baseline: str = "blur",
    blur_ksize: int = 11,
) -> Tuple[float, List[float], List[float]]:
    """
    Deletion / Insertion faithfulness AUC (Petsiuk et al., RISE).
    Lower is better for 'deletion'; higher is better for 'insertion'.
    """
    model.eval()
    img = _to_4d_image(image, device)

    if baseline == "blur":
        base_img = F.avg_pool2d(
            F.pad(img, (blur_ksize // 2,) * 4, mode="reflect"),
            kernel_size=blur_ksize,
            stride=1,
        )
    elif baseline == "zero":
        base_img = torch.zeros_like(img)
    else:
        raise ValueError("baseline must be 'blur' or 'zero'")

    sal_flat = torch.from_numpy(np.asarray(saliency_map)).flatten()
    order = torch.argsort(sal_flat, descending=True)
    n_pixels = sal_flat.numel()

    x_fracs, y_probs = [], []
    with torch.no_grad():
        for step in range(steps + 1):
            frac = step / steps
            n_reveal = int(frac * n_pixels)

            mask = torch.zeros(n_pixels, dtype=torch.bool)
            mask[order[:n_reveal]] = True
            mask = mask.view(saliency_map.shape).to(device)

            if mode == "deletion":
                working = torch.where(mask, base_img, img)
            elif mode == "insertion":
                working = torch.where(mask, img, base_img)
            else:
                raise ValueError("mode must be 'deletion' or 'insertion'")

            outs = model(working)
            logits = UniversalSHRAnalyzer.extract_tensor(outs)
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            probs = torch.softmax(logits, dim=-1)
            y_probs.append(float(probs[0, int(label)].item()))
            x_fracs.append(frac)

    auc = float(np.trapezoid(y_probs, x_fracs) if hasattr(np, "trapezoid") else np.trapz(y_probs, x_fracs))
    return auc, x_fracs, y_probs


def vanilla_gradient_saliency(model, image: torch.Tensor, label: int, device: torch.device) -> np.ndarray:
    model.eval()
    img = _to_4d_image(image, device)
    img.requires_grad_(True)

    logits = UniversalSHRAnalyzer.extract_tensor(model(img))
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)

    model.zero_grad()
    logits[0, int(label)].backward()
    sal = img.grad[0].abs().max(dim=0)[0]
    return sal.detach().cpu().numpy()


def integrated_gradients_saliency(
    model,
    image: torch.Tensor,
    label: int,
    device: torch.device,
    steps: int = 20,
    baseline: Optional[torch.Tensor] = None,
) -> np.ndarray:
    model.eval()
    img = _to_4d_image(image, device)

    if baseline is None:
        baseline = torch.zeros_like(img)

    total_grad = torch.zeros_like(img)
    for alpha in np.linspace(0, 1, steps):
        interp = (baseline + float(alpha) * (img - baseline)).clone().detach().requires_grad_(True)
        logits = UniversalSHRAnalyzer.extract_tensor(model(interp))
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        model.zero_grad()
        logits[0, int(label)].backward()
        total_grad += interp.grad.detach()

    avg_grad = total_grad / max(steps, 1)
    ig = (img - baseline) * avg_grad
    sal = ig[0].abs().max(dim=0)[0]
    return sal.detach().cpu().numpy()


def _capture_block_act_grad(model, analyzer: UniversalSHRAnalyzer, image, label: int, device, layer_idx: int):
    img = _to_4d_image(image, device)
    img.requires_grad_(True)

    acts, grads = {}, {}
    layer = analyzer.layers[layer_idx]

    def hook(_mod, _inp, out):
        t = analyzer.extract_tensor(out)
        if t is None or not t.is_floating_point():
            return
        acts["a"] = t.detach()
        if not t.requires_grad:
            t.requires_grad_(True)
        t.retain_grad()
        t.register_hook(lambda g: grads.update({"g": g.detach()}))

    h = layer.register_forward_hook(hook)
    model.zero_grad()
    try:
        logits = analyzer.extract_tensor(model(img))
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        logits[0, int(label)].backward()
    finally:
        h.remove()

    if "a" not in acts or "g" not in grads:
        return None, None

    a_norm, _ = analyzer._to_batch_tokens_channel(acts["a"])
    g_norm, _ = analyzer._to_batch_tokens_channel(grads["g"])
    if a_norm is None or g_norm is None:
        return None, None
    cls_offset = analyzer._infer_cls_offset(a_norm.shape[1])
    return a_norm[0, cls_offset:, :], g_norm[0, cls_offset:, :]


def _tokens_to_map(
    analyzer: UniversalSHRAnalyzer,
    token_map: torch.Tensor,
    output_size: Tuple[int, int],
    gaussian_sigma: float = 1.0,
) -> Optional[np.ndarray]:
    grid_hw = analyzer._infer_grid_shape(token_map.shape[0])
    if grid_hw is None:
        return None
    m = token_map.view(1, 1, grid_hw[0], grid_hw[1]).float()
    if grid_hw[0] != grid_hw[1] and (grid_hw[0] < grid_hw[1]) != (output_size[0] < output_size[1]):
        m = m.transpose(2, 3)
    m = F.interpolate(m, size=output_size, mode="bilinear", align_corners=False)
    m_np = m.squeeze().detach().cpu().numpy()
    if gaussian_sigma:
        m_np = analyzer._gaussian_blur_2d(m_np, sigma=gaussian_sigma)
    mn, mx = m_np.min(), m_np.max()
    if mx > mn:
        m_np = (m_np - mn) / (mx - mn)
    return m_np


def vit_gradcam(model, analyzer: UniversalSHRAnalyzer, image, label: int, device, layer_idx: int = -1):
    a, g = _capture_block_act_grad(model, analyzer, image, label, device, layer_idx)
    if a is None:
        return None
    weights = g.mean(dim=0)
    cam = torch.relu((a * weights.unsqueeze(0)).sum(dim=-1))
    out_hw = (int(image.shape[-2]), int(image.shape[-1]))
    return _tokens_to_map(analyzer, cam, out_hw)


def vit_gradcam_plusplus(model, analyzer: UniversalSHRAnalyzer, image, label: int, device, layer_idx: int = -1):
    a, g = _capture_block_act_grad(model, analyzer, image, label, device, layer_idx)
    if a is None:
        return None
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + (a * g3).sum(dim=0, keepdim=True)
    denom = torch.where(denom != 0, denom, torch.ones_like(denom))
    alpha = g2 / denom
    weights = (torch.relu(g) * alpha).sum(dim=0)
    cam = torch.relu((a * weights.unsqueeze(0)).sum(dim=-1))
    out_hw = (int(image.shape[-2]), int(image.shape[-1]))
    return _tokens_to_map(analyzer, cam, out_hw)


def _disable_fused_attn(base_model):
    saved = []
    for _, mod in base_model.named_modules():
        if hasattr(mod, "fused_attn"):
            saved.append((mod, mod.fused_attn))
            mod.fused_attn = False
    return saved


def _restore_fused_attn(saved):
    for mod, val in saved:
        mod.fused_attn = val


def attention_rollout(
    model,
    analyzer: UniversalSHRAnalyzer,
    image: torch.Tensor,
    device: torch.device,
    discard_ratio: float = 0.9,
    head_fusion: str = "mean",
) -> Optional[np.ndarray]:
    attn_mats = []
    hooks = []

    def make_hook():
        def hook(_mod, inp, _out):
            if len(inp) > 0 and torch.is_tensor(inp[0]) and inp[0].dim() == 4:
                attn_mats.append(inp[0].detach())
        return hook

    for name, mod in analyzer.base_model.named_modules():
        if name.endswith("attn_drop"):
            hooks.append(mod.register_forward_hook(make_hook()))

    img = _to_4d_image(image, device)

    saved_fused = _disable_fused_attn(analyzer.base_model)
    try:
        with torch.no_grad():
            model(img)
    finally:
        _restore_fused_attn(saved_fused)
        for h in hooks:
            h.remove()

    if not attn_mats:
        return None

    result = None
    for attn in attn_mats:
        if head_fusion == "mean":
            a = attn.mean(dim=1)
        elif head_fusion == "max":
            a = attn.max(dim=1)[0]
        else:
            a = attn.min(dim=1)[0]

        flat = a.view(a.shape[0], -1)
        n_discard = int(flat.shape[1] * discard_ratio)
        if n_discard > 0:
            thresh = flat.kthvalue(n_discard, dim=-1, keepdim=True)[0]
            a = torch.where(a < thresh.unsqueeze(-1), torch.zeros_like(a), a)

        eye = torch.eye(a.shape[-1], device=a.device).unsqueeze(0)
        a = (a + eye) / 2
        a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        result = a if result is None else torch.matmul(a, result)

    cls_offset = analyzer._infer_cls_offset(result.shape[-1])
    mask = result[0, 0, cls_offset:] if cls_offset else result[0].mean(dim=0)
    out_hw = (int(image.shape[-2]), int(image.shape[-1]))
    return _tokens_to_map(analyzer, mask, out_hw)


def run_faithfulness_comparison(
    model,
    analyzer: UniversalSHRAnalyzer,
    test_loader,
    device: torch.device,
    n_images: int = 20,
    gradcam_layer_idx: int = -1,
    shr_kwargs: Optional[Dict] = None,
):
    """Compares SHR against standard XAI baselines on Deletion and Insertion AUC."""
    import pandas as pd

    shr_kwargs = shr_kwargs or {}
    methods = ["SHR", "Vanilla Grad", "Integrated Grad", "Grad-CAM", "Grad-CAM++", "Attn Rollout"]
    results = {m: {"deletion": [], "insertion": []} for m in methods}

    seen = 0
    for images, labels in test_loader:
        for i in range(images.shape[0]):
            if seen >= n_images:
                break
            img, label = images[i], int(labels[i])
            target_hw = (int(img.shape[-2]), int(img.shape[-1]))

            maps = {
                "SHR": analyzer.get_instance_saliency_map(img, label, **shr_kwargs),
                "Vanilla Grad": vanilla_gradient_saliency(model, img, label, device),
                "Integrated Grad": integrated_gradients_saliency(model, img, label, device, steps=20),
                "Grad-CAM": vit_gradcam(model, analyzer, img, label, device, layer_idx=gradcam_layer_idx),
                "Grad-CAM++": vit_gradcam_plusplus(model, analyzer, img, label, device, layer_idx=gradcam_layer_idx),
                "Attn Rollout": attention_rollout(model, analyzer, img, device),
            }

            for m in methods:
                sal = maps[m]
                if sal is None or sal.shape != target_hw:
                    continue
                auc_del, _, _ = deletion_insertion_auc(model, img, label, sal, device, mode="deletion")
                auc_ins, _, _ = deletion_insertion_auc(model, img, label, sal, device, mode="insertion")
                results[m]["deletion"].append(auc_del)
                results[m]["insertion"].append(auc_ins)

            seen += 1
        if seen >= n_images:
            break

    rows = []
    for m in methods:
        d, ins = results[m]["deletion"], results[m]["insertion"]
        rows.append({
            "Method": m,
            "N": len(d),
            "Deletion AUC (lower=better)": float(np.mean(d)) if d else np.nan,
            "Deletion Std": float(np.std(d)) if d else np.nan,
            "Insertion AUC (higher=better)": float(np.mean(ins)) if ins else np.nan,
            "Insertion Std": float(np.std(ins)) if ins else np.nan,
            "Faithfulness Gap (Ins - Del)": (float(np.mean(ins)) - float(np.mean(d))) if (d and ins) else np.nan,
        })

    df = pd.DataFrame(rows).set_index("Method")
    return df, results
