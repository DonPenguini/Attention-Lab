"""Attention-logit intervention engine.

Intervention point (verified, see docs/transformerlens-verification.md):
``blocks.{layer}.attn.hook_attn_scores`` — pre-softmax logits with shape
[batch, n_heads, seqQ, seqK]. The hook modifies those logits; the model's own
causal masking and softmax then produce ``hook_pattern``, which feeds the
rest of the forward pass. This is a genuine forward-pass intervention, not a
display-time edit of a heatmap.

Safety invariants enforced here regardless of library version:
- only finite (allowed) scores are modified — causally masked (-inf) entries
  are never touched;
- only key<=query pairs are modified (causal masking cannot be bypassed);
- each hook returns a tensor of the same shape/dtype/device.
"""
from __future__ import annotations

from typing import Any, Optional

import torch

from app.schemas import InterventionSpec

SUPPRESS_LOGIT = -1e4  # finite, large negative: post-softmax weight ~0 after renormalisation


def apply_attention_bias(
    scores: torch.Tensor,
    *,
    heads: Optional[list[int]],
    query_positions: list[int],
    key_positions: list[int],
    operation: str,
    bias: float,
) -> torch.Tensor:
    """Pure tensor transform of hook_attn_scores. Unit-testable without a model.

    scores: [batch, n_heads, seqQ, seqK]
    query position -1 resolves to the last query index (seqQ-1).
    """
    if scores.ndim != 4:
        raise ValueError(f"expected [batch, heads, q, k] scores, got shape {tuple(scores.shape)}")
    _, n_heads, seq_q, seq_k = scores.shape
    out = scores.clone()
    q_idx = [seq_q - 1 if q == -1 else q for q in query_positions]
    head_idx = list(range(n_heads)) if heads is None else [h for h in heads if 0 <= h < n_heads]
    for h in head_idx:
        for q in q_idx:
            if not (0 <= q < seq_q):
                continue
            for k in key_positions:
                if not (0 <= k < seq_k) or k > q:  # causal guard
                    continue
                if not torch.isfinite(out[0, h, q, k]):
                    continue  # masked entry: never unmask it
                if operation == "suppress":
                    out[0, h, q, k] = SUPPRESS_LOGIT
                else:
                    out[0, h, q, k] = out[0, h, q, k] + float(bias)
    return out


def build_attention_hooks(spec: InterventionSpec) -> list[tuple[str, Any]]:
    """Build (hook_name, hook_fn) pairs for every selected layer."""
    hooks: list[tuple[str, Any]] = []

    for layer in spec.layers:

        def make_hook(layer: int = layer):
            def hook_fn(tensor: torch.Tensor, *, hook=None) -> torch.Tensor:
                return apply_attention_bias(
                    tensor,
                    heads=spec.heads,
                    query_positions=list(spec.query_positions),
                    key_positions=list(spec.key_positions),
                    operation=spec.operation,
                    bias=float(spec.bias),
                )

            return hook_fn

        hooks.append((f"blocks.{layer}.attn.hook_attn_scores", make_hook()))
    return hooks


def validate_intervention(spec: InterventionSpec, *, n_layers: int, n_heads: int, seq_len: int) -> None:
    for layer in spec.layers:
        if not (0 <= layer < n_layers):
            raise ValueError(f"layer {layer} out of range [0, {n_layers})")
    for head in spec.heads or []:
        if not (0 <= head < n_heads):
            raise ValueError(f"head {head} out of range [0, {n_heads})")
    for k in spec.key_positions:
        if not (0 <= k < seq_len):
            raise ValueError(f"key_position {k} out of range for sequence length {seq_len}")
    for q in spec.query_positions:
        if q != -1 and not (0 <= q < seq_len):
            raise ValueError(f"query_position {q} out of range for sequence length {seq_len} (use -1 for last)")
