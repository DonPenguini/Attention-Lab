"""POST /api/generate"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import check_intervention, ensure_model, gen_kwargs, resolve_ids
from app.core.generation import make_token_infos
from app.core.intervention_runner import run_generate
from app.core.sampling import top_token_probs
from app.schemas import GenerateRequest, GenerateResponse, GenerationConfig

router = APIRouter(tags=["generation"])


@router.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    svc = ensure_model()
    prompt_ids = resolve_ids(svc, req.prompt, req.token_ids)
    if req.intervention:
        check_intervention(svc, req.intervention, len(prompt_ids))
    cfg = gen_kwargs(req)
    generated, logits = run_generate(svc, prompt_ids, cfg, req.intervention)
    all_ids = prompt_ids + generated
    infos = make_token_infos(all_ids, len(prompt_ids), svc.decode_token)
    return GenerateResponse(
        prompt=svc.tokenizer.decode(prompt_ids),
        prompt_tokens=infos[: len(prompt_ids)],
        generated_tokens=infos[len(prompt_ids) :],
        generated_text=svc.tokenizer.decode(generated) if generated else "",
        full_text=svc.tokenizer.decode(all_ids),
        token_ids=all_ids,
        next_token_top=top_token_probs(logits, svc.decode_token, 20),
        config=GenerationConfig(**{k: cfg[k] for k in ("temperature", "top_k", "top_p", "max_new_tokens", "seed")}),
        intervention_applied=req.intervention is not None,
        device=str(svc.device),
    )
