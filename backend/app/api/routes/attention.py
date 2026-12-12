"""POST /api/attention/intervene — change where a token attends, compare predictions."""
from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import check_intervention, ensure_model, gen_kwargs, resolve_ids
from app.core.generation import make_token_infos
from app.core.intervention_runner import intervention_attention_matrices, run_generate
from app.core.sampling import top_token_probs
from app.schemas import (
    GenerationConfig,
    InterveneRequest,
    InterveneResponse,
    PredictionComparison,
)

router = APIRouter(tags=["attention"])


@router.post("/attention/intervene", response_model=InterveneResponse)
def intervene(req: InterveneRequest) -> InterveneResponse:
    svc = ensure_model()
    prompt_ids = resolve_ids(svc, req.prompt, req.token_ids)
    check_intervention(svc, req.intervention, len(prompt_ids))
    cfg = gen_kwargs(req)
    orig_gen, orig_logits = run_generate(svc, prompt_ids, cfg, None)
    mod_gen, mod_logits = run_generate(svc, prompt_ids, cfg, req.intervention)
    orig_mat, mod_mat, delta = intervention_attention_matrices(
        svc,
        prompt_ids,
        req.intervention,
        req.intervention.heads[0] if req.intervention.heads else None,
    )

    def decode_text(ids):
        return svc.tokenizer.decode(ids) if ids else ""

    return InterveneResponse(
        prompt_tokens=make_token_infos(prompt_ids, len(prompt_ids), svc.decode_token),
        original=PredictionComparison(
            next_token_top=top_token_probs(orig_logits, svc.decode_token, 20),
            generated_text=decode_text(orig_gen),
            token_ids=prompt_ids + orig_gen,
        ),
        modified=PredictionComparison(
            next_token_top=top_token_probs(mod_logits, svc.decode_token, 20),
            generated_text=decode_text(mod_gen),
            token_ids=prompt_ids + mod_gen,
        ),
        original_attention=orig_mat,
        modified_attention=mod_mat,
        attention_max_delta=delta,
        intervention=req.intervention,
        config=GenerationConfig(
            temperature=cfg["temperature"],
            top_k=cfg["top_k"],
            top_p=cfg["top_p"],
            max_new_tokens=cfg["max_new_tokens"],
            seed=cfg["seed"],
        ),
    )
