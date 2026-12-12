"""Autoregressive generation.

Own loop (full re-forward each step, no KV cache) so that hooks installed via
``ModelService.hooks`` — notably attention interventions on
``hook_attn_scores`` — stay active with well-defined absolute positions at
every decoding step. Deterministic given (temperature, top_k, top_p, seed).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import torch

from app.core.sampling import sample_next_token, top_token_probs


def forward_logits(model: Any, token_ids: list[int], device: torch.device) -> torch.Tensor:
    """Run one forward pass; return last-position logits [vocab]."""
    toks = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(toks)
    logits = out[0, -1] if isinstance(out, torch.Tensor) else out.logits[0, -1]
    return logits.detach().float().cpu()


def generate_ids(
    model: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: Optional[int],
    device: torch.device,
) -> tuple[list[int], torch.Tensor]:
    """Generate greedily/sampled; return (generated_ids, final_next_logits)."""
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(int(seed))
    ids = list(prompt_ids)
    generated: list[int] = []
    last_logits: Optional[torch.Tensor] = None
    for _ in range(int(max_new_tokens)):
        last_logits = forward_logits(model, ids, device)
        nxt = sample_next_token(
            last_logits, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
        )
        generated.append(nxt)
        ids.append(nxt)
    # Logits after the final generated token (the "next token" distribution
    # reported to the UI). If max_new_tokens==0 this is the prompt's next-token dist.
    if generated or int(max_new_tokens) == 0:
        last_logits = forward_logits(model, ids, device)
    assert last_logits is not None
    return generated, last_logits


def make_token_infos(token_ids: list[int], prompt_len: int, decode: Callable[[int], str]) -> list[dict]:
    return [
        {"index": i, "token_id": int(t), "text": decode(int(t)), "is_prompt": i < prompt_len}
        for i, t in enumerate(token_ids)
    ]
