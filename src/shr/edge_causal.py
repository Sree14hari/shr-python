"""Edge-Level Causal Computational Flow Graph (ACFG) interventions (SHR v0.2.0).

Measures causal intervention effects on computational edges:

    E_e = E_x[z_q(x) - z_q(x; do(e <- e'))]

Supports:
  - Parallel multi-branch graphs via explicit `node_modules`
  - Token-subset patching (so interventions don't replace an entire sequential cut)
  - Sub-module edge interventions (`attn` / `mlp` outputs per Transformer block)
"""

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .analyzer import UniversalSHRAnalyzer


def _replace_primary_tensor(out, replacement: torch.Tensor):
    if isinstance(out, torch.Tensor):
        return replacement
    if isinstance(out, tuple):
        return tuple(replacement if i == 0 else x for i, x in enumerate(out))
    if isinstance(out, list):
        return [replacement if i == 0 else x for i, x in enumerate(out)]
    if isinstance(out, dict):
        new_out = dict(out)
        for key in ("logits", "last_hidden_state", "hidden_states"):
            if key in new_out and isinstance(new_out[key], torch.Tensor):
                new_out[key] = replacement
                break
        return new_out
    return out


def _blend_token_subset(
    target_tensor: torch.Tensor,
    replacement: torch.Tensor,
    token_indices: Optional[Sequence[int]],
    analyzer: UniversalSHRAnalyzer,
    include_prefix_offset: bool = True,
) -> torch.Tensor:
    if token_indices is None:
        return replacement
    patched = target_tensor.clone()
    idx_list = [int(i) for i in token_indices]
    if patched.dim() == 3:
        offset = analyzer._infer_cls_offset(patched.shape[1]) if include_prefix_offset else 0
        valid = [offset + i for i in idx_list if 0 <= offset + i < patched.shape[1]]
        if valid:
            patched[:, valid, :] = replacement[:, valid, :]
    elif patched.dim() == 4:
        b, d1, d2, d3 = patched.shape
        if d2 == d3 and d1 != d2:
            fp = patched.view(b, d1, d2 * d3)
            fr = replacement.view(b, d1, d2 * d3)
            valid = [i for i in idx_list if 0 <= i < d2 * d3]
            if valid:
                fp[:, :, valid] = fr[:, :, valid]
            patched = fp.view(b, d1, d2, d3)
        else:
            fp = patched.view(b, d1 * d2, d3)
            fr = replacement.view(b, d1 * d2, d3)
            valid = [i for i in idx_list if 0 <= i < d1 * d2]
            if valid:
                fp[:, valid, :] = fr[:, valid, :]
            patched = fp.view(b, d1, d2, d3)
    return patched


def compute_edge_intervention_effect(
    analyzer: UniversalSHRAnalyzer,
    target_image: torch.Tensor,
    reference_image: torch.Tensor,
    target_class: int,
    source_layer: Optional[int] = None,
    target_layer: Optional[int] = None,
    source_module: Optional[nn.Module] = None,
    target_module: Optional[nn.Module] = None,
    token_indices: Optional[Sequence[int]] = None,
    include_prefix_offset: bool = True,
    patch_output: bool = False,
) -> Dict[str, float]:
    """
    Computes the single-pair edge intervention effect:

        E_e(x) = z_q(x) - z_q(x; do(e <- e'))

    If `patch_output=True`, patches the output of `source_module` directly (useful
    for sub-module edges like a block's `attn` or `mlp` contribution to the residual
    stream). Otherwise captures at `source_module` output and patches into the input
    of `target_module`.
    """
    src_mod = source_module if source_module is not None else analyzer.layers[int(source_layer)]  # type: ignore[arg-type]
    tgt_mod = src_mod if patch_output else (
        target_module if target_module is not None else analyzer.layers[int(target_layer)]  # type: ignore[arg-type]
    )

    tgt = target_image.to(analyzer.device)
    ref = reference_image.to(analyzer.device)
    if tgt.dim() in (2, 3):
        tgt = tgt.unsqueeze(0)
    if ref.dim() in (2, 3):
        ref = ref.unsqueeze(0)

    analyzer.model.eval()
    ref_cache: Dict[str, torch.Tensor] = {}

    def capture_hook(_mod, _inp, out):
        t = UniversalSHRAnalyzer.extract_tensor(out)
        if t is not None:
            ref_cache["act"] = t.detach()

    h_cap = src_mod.register_forward_hook(capture_hook)
    try:
        with torch.no_grad():
            analyzer.model(ref)
    finally:
        h_cap.remove()

    with torch.no_grad():
        base_logits = UniversalSHRAnalyzer.extract_tensor(analyzer.model(tgt))
        if base_logits is None:
            return {"base_logit": 0.0, "intervened_logit": 0.0, "edge_effect": 0.0}
        if base_logits.dim() == 1:
            base_logits = base_logits.unsqueeze(0)
        z_base = float(base_logits[0, int(target_class)].item())

    if "act" not in ref_cache:
        return {"base_logit": z_base, "intervened_logit": z_base, "edge_effect": 0.0}

    if patch_output:
        def out_hook(_mod, _inp, out):
            t_out = UniversalSHRAnalyzer.extract_tensor(out)
            rep = ref_cache["act"]
            if t_out is None or t_out.shape != rep.shape:
                return out
            patched = _blend_token_subset(t_out, rep, token_indices, analyzer, include_prefix_offset)
            return _replace_primary_tensor(out, patched)

        h_int = tgt_mod.register_forward_hook(out_hook)
    else:
        def pre_hook(_mod, inp):
            if len(inp) == 0:
                return inp
            x_in = UniversalSHRAnalyzer.extract_tensor(inp[0])
            rep = ref_cache["act"]
            if x_in is None or x_in.shape != rep.shape:
                return inp
            patched = _blend_token_subset(x_in, rep, token_indices, analyzer, include_prefix_offset)
            if isinstance(inp, tuple):
                return (_replace_primary_tensor(inp[0], patched),) + inp[1:]
            return inp

        h_int = tgt_mod.register_forward_pre_hook(pre_hook)

    try:
        with torch.no_grad():
            int_logits = UniversalSHRAnalyzer.extract_tensor(analyzer.model(tgt))
            if int_logits is None:
                z_int = z_base
            else:
                if int_logits.dim() == 1:
                    int_logits = int_logits.unsqueeze(0)
                z_int = float(int_logits[0, int(target_class)].item())
    finally:
        h_int.remove()

    return {
        "base_logit": z_base,
        "intervened_logit": z_int,
        "edge_effect": z_base - z_int,
    }


def compute_edge_causal_graph(
    analyzer: UniversalSHRAnalyzer,
    sample_pairs: Iterable[Tuple[torch.Tensor, torch.Tensor, int]],
    edges: Sequence[Dict[str, object]],
    node_modules: Optional[Mapping[str, nn.Module]] = None,
    max_pairs: Optional[int] = None,
    token_indices: Optional[Sequence[int]] = None,
) -> List[Dict[str, object]]:
    """
    Estimates E_e = E_x[z_q(x) - z_q(x; do(e <- e'))] across a set of computational edges.

    Each item in `edges` is a dict containing:
      - "source": node name (in `node_modules`) or integer layer index
      - "target": node name (in `node_modules`) or integer layer index
      - "branch": optional branch label (e.g., "vision", "audio", "fusion")
      - "patch_output": optional bool (True to intervene directly on source output)
    """
    pairs = list(sample_pairs)
    if max_pairs is not None:
        pairs = pairs[: int(max_pairs)]

    results: List[Dict[str, object]] = []
    for edge in edges:
        src = edge["source"]
        tgt = edge["target"]
        branch = str(edge.get("branch", "default"))
        patch_out = bool(edge.get("patch_output", False))

        src_mod = node_modules[str(src)] if (node_modules is not None and str(src) in node_modules) else None
        tgt_mod = node_modules[str(tgt)] if (node_modules is not None and str(tgt) in node_modules) else None
        src_idx = int(src) if (src_mod is None and isinstance(src, int)) else None
        tgt_idx = int(tgt) if (tgt_mod is None and isinstance(tgt, int)) else None

        effects: List[float] = []
        for target_img, ref_img, target_cls in pairs:
            out = compute_edge_intervention_effect(
                analyzer=analyzer,
                target_image=target_img,
                reference_image=ref_img,
                target_class=int(target_cls),
                source_layer=src_idx,
                target_layer=tgt_idx,
                source_module=src_mod,
                target_module=tgt_mod,
                token_indices=token_indices,
                patch_output=patch_out,
            )
            effects.append(float(out["edge_effect"]))

        arr = np.asarray(effects, dtype=np.float64) if effects else np.zeros(0, dtype=np.float64)
        results.append({
            "source": src,
            "target": tgt,
            "branch": branch,
            "mean_effect": float(arr.mean()) if arr.size else 0.0,
            "std_effect": float(arr.std()) if arr.size else 0.0,
            "num_pairs": int(arr.size),
        })

    return results


def compute_submodule_edge_effects(
    analyzer: UniversalSHRAnalyzer,
    sample_pairs: Iterable[Tuple[torch.Tensor, torch.Tensor, int]],
    max_pairs: Optional[int] = None,
    token_indices: Optional[Sequence[int]] = None,
) -> List[Dict[str, object]]:
    """
    Measures causal edge intervention effects on each Transformer layer's `attn` and
    `mlp` sub-module output edges into the residual stream.

    Unlike patching the full sequential residual tensor between layers (which replaces
    all downstream computation identically for every layer), patching `attn` or `mlp`
    independently isolates each sub-component's specific causal edge contribution.
    """
    node_modules: Dict[str, nn.Module] = {}
    edges: List[Dict[str, object]] = []
    for i, layer in enumerate(analyzer.layers):
        attn_mod, mlp_mod = analyzer._find_submodules(layer)
        if attn_mod is not None:
            name = f"L{i}.attn"
            node_modules[name] = attn_mod
            edges.append({"source": name, "target": f"L{i}.resid", "branch": "attn", "patch_output": True})
        if mlp_mod is not None:
            name = f"L{i}.mlp"
            node_modules[name] = mlp_mod
            edges.append({"source": name, "target": f"L{i}.resid", "branch": "mlp", "patch_output": True})

    return compute_edge_causal_graph(
        analyzer=analyzer,
        sample_pairs=sample_pairs,
        edges=edges,
        node_modules=node_modules,
        max_pairs=max_pairs,
        token_indices=token_indices,
    )
