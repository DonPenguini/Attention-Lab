"""GET /api/model/info — metadata from the loaded model, never hardcoded."""
from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import ensure_model
from app.schemas import ModelInfoResponse

router = APIRouter(tags=["model"])


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    svc = ensure_model()
    return ModelInfoResponse(**svc.info())
