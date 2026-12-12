"""GET /api/health — never blocks on model loading."""
from __future__ import annotations

import torch
from fastapi import APIRouter

from app.api.deps import service
from app.config import get_settings
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = service()
    return HealthResponse(
        status="ok",
        model_name=get_settings().model_name,
        model_loaded=svc.loaded,
        device=str(svc.device),
        cuda_available=torch.cuda.is_available(),
        detail=svc.error,
    )
