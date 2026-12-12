"""Attention extraction from real forward passes.

Returns hook_pattern sliced how the API promises: pattern tensor is
[batch=1, n_heads, seq, seq]; we return one head, or the mean over heads
(flagged `averaged_over_heads` in the response so the UI never presents an
aggregate as a single head's behaviour).
"""
from __future__ import annotations

from typing import Any, Optional

import torch


def pattern_hook_name(layer: int) -> str:
    return f"blocks.{layer}.attn.hook_pattern"


def extract_pattern(
    service,
    token_ids: list[int],
    layer: int,
    head: Optional[int],
    fwd_hooks: Optional[list] = None,
) -> torch.Tensor:
    """Run one forward pass and return pattern as [heads, seq, seq] (batch dropped).

    Attention weights depend on the layer's inputs, so interventions on earlier
    layers legitimately change later layers' patterns — extraction therefore
    always runs with whatever hooks the caller installed.
    """
    model = service.model
    toks = torch.tensor([token_ids], dtype=torch.long, device=service.device)
    names_filter = lambda n: n == pattern_hook_name(layer)  # noqa: E731
    with torch.no_grad():
        if fwd_hooks:
            with service.hooks(fwd_hooks):
                _, cache = model.run_with_cache(toks, names_filter=names_filter)
        else:
            _, cache = model.run_with_cache(toks, names_filter=names_filter)
    pattern = cache[pattern_hook_name(layer)]
    return pattern[0].detach().float().cpu()  # [heads, seq, seq]


def pattern_matrix(pattern_heads: torch.Tensor, head: Optional[int]) -> tuple[list[list[float]], bool]:
    """Slice one head or average. Returns (matrix, averaged_over_heads)."""
    if head is None:
        matrix = pattern_heads.mean(dim=0)
        return matrix.tolist(), True
    return pattern_heads[head].tolist(), False
