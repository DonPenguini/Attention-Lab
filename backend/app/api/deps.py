"""Shared route helpers: validation + error mapping."""
from __future__ import annotations

from fastapi import HTTPException

from app.config import get_settings
from app.core.model_loader import get_model_service
from app.schemas import InterventionSpec


def service():
    return get_model_service()


def ensure_model():
    svc = service()
    try:
        svc.ensure_loaded()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Model backend unavailable: {exc}") from exc
    return svc


def encode_checked(svc, prompt: str) -> list[int]:
    settings = get_settings()
    ids = svc.encode(prompt)
    if not ids:
        raise HTTPException(status_code=422, detail="Prompt tokenizes to zero tokens")
    if len(ids) > settings.max_seq_len:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt too long: {len(ids)} tokens (max {settings.max_seq_len})",
        )
    return ids


def resolve_ids(svc, prompt: str, token_ids: list[int] | None) -> list[int]:
    """Exact token_ids win over re-tokenizing `prompt` (token-by-token clients)."""
    if token_ids:
        settings = get_settings()
        if len(token_ids) > settings.max_seq_len:
            raise HTTPException(
                status_code=422,
                detail=f"Sequence too long: {len(token_ids)} tokens (max {settings.max_seq_len})",
            )
        return [int(t) for t in token_ids]
    if not prompt or not prompt.strip():
        raise HTTPException(status_code=422, detail="prompt or token_ids is required")
    return encode_checked(svc, prompt)


def check_intervention(svc, spec: InterventionSpec, seq_len: int) -> None:
    from app.core.intervention_engine import validate_intervention

    try:
        validate_intervention(spec, n_layers=int(svc.cfg.n_layers), n_heads=int(svc.cfg.n_heads), seq_len=seq_len)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def gen_kwargs(req) -> dict:
    settings = get_settings()
    return {
        "max_new_tokens": min(int(req.max_new_tokens), settings.max_new_tokens_cap),
        "temperature": float(req.temperature),
        "top_k": int(req.top_k),
        "top_p": float(req.top_p),
        "seed": req.seed,
    }
