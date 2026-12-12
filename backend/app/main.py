"""AttentionLab backend entry point."""
from __future__ import annotations

import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import attention, generation, health, model
from app.config import get_settings
from app.core.model_loader import get_model_service

logger = logging.getLogger("attentionlab")


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.autoload:
            try:
                get_model_service().ensure_loaded()
                logger.info("Model loaded on startup (device=%s)", get_model_service().device)
            except Exception as exc:  # keep serving /api/health with the error surfaced
                logger.warning("Autoload failed: %s", exc)
        yield

    app = FastAPI(title="AttentionLab API", description="Interactive Transformer attention playground backend (Pythia-160M via TransformerLens).", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in (health.router, model.router, generation.router, attention.router):
        app.include_router(router, prefix="/api")

    @app.get("/")
    def root() -> dict:
        return {
            "service": "AttentionLab API",
            "docs": "/docs",
            "health": "/api/health",
            "model": settings.model_name,
            "model_loaded": get_model_service().loaded,
        }

    return app


app = create_app()
