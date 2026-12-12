"""Run generation with/without an attention intervention and compare."""
from __future__ import annotations

from typing import Optional

from app.core.attention_extractor import extract_pattern, pattern_matrix
from app.core.generation import generate_ids
from app.core.intervention_engine import build_attention_hooks
from app.schemas import InterventionSpec


def run_generate(service, prompt_ids, gen: dict, intervention: Optional[InterventionSpec] = None):
    hooks = build_attention_hooks(intervention) if intervention else []
    with service.hooks(hooks):
        generated, logits = generate_ids(
            service.model,
            prompt_ids,
            max_new_tokens=gen["max_new_tokens"],
            temperature=gen["temperature"],
            top_k=gen["top_k"],
            top_p=gen["top_p"],
            seed=gen["seed"],
            device=service.device,
        )
    return generated, logits


def intervention_attention_matrices(service, prompt_ids, spec: InterventionSpec, head: Optional[int]):
    """Original vs intervened attention for the first selected layer/head."""
    layer = spec.layers[0]
    use_head = head if head is not None else (spec.heads[0] if spec.heads else None)
    orig = pattern_matrix(extract_pattern(service, prompt_ids, layer, use_head), use_head)[0]
    mod = pattern_matrix(
        extract_pattern(service, prompt_ids, layer, use_head, fwd_hooks=build_attention_hooks(spec)),
        use_head,
    )[0]
    delta = 0.0
    for r1, r2 in zip(orig, mod):
        for a, b in zip(r1, r2):
            delta = max(delta, abs(a - b))
    return orig, mod, delta
