"""Sampling primitives (pure, unit-testable without the model)."""
from __future__ import annotations

import torch


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        return logits
    return logits / float(temperature)


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0:
        return logits
    k = min(int(top_k), logits.shape[-1])
    values, _ = torch.topk(logits, k)
    cutoff = values[..., -1, None]
    return torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)


def apply_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Zero out (set logit to -inf) tokens outside the smallest nucleus."""
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Keep tokens until cumulative mass exceeds top_p (always keep the first).
    keep_sorted = cumulative - sorted_probs < top_p
    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask.scatter_(-1, sorted_idx, keep_sorted)
    return torch.where(mask, probs, torch.zeros_like(probs))


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
) -> int:
    """logits: 1-D [vocab]. Greedy when temperature == 0."""
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    scaled = apply_top_k(apply_temperature(logits.float(), temperature), top_k)
    probs = torch.softmax(scaled, dim=-1)
    probs = apply_top_p(probs, top_p)
    total = probs.sum()
    if not torch.isfinite(total) or total <= 0:
        return int(torch.argmax(logits).item())
    probs = probs / total
    return int(torch.multinomial(probs, 1, generator=generator).item())


def top_token_probs(logits: torch.Tensor, decode, n: int = 20) -> list[dict]:
    probs = torch.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probs, min(n, probs.shape[-1]))
    return [
        {"token_id": int(i), "text": decode(int(i)), "prob": float(p)}
        for p, i in zip(values.tolist(), indices.tolist())
    ]
