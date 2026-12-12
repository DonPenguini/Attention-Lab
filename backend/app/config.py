"""AttentionLab backend configuration (environment-driven)."""
from __future__ import annotations

import os
from functools import lru_cache


class Settings:
    def __init__(self) -> None:
        self.model_name: str = os.getenv("ATTENTIONLAB_MODEL", "EleutherAI/pythia-160m")
        # "auto" | "cpu" | "cuda" | "cuda:0" ...
        self.device_setting: str = os.getenv("ATTENTIONLAB_DEVICE", "auto")
        self.autoload: bool = os.getenv("ATTENTIONLAB_AUTOLOAD", "false").lower() in ("1", "true", "yes")
        self.max_seq_len: int = int(os.getenv("ATTENTIONLAB_MAX_SEQ_LEN", "512"))
        self.max_new_tokens_cap: int = int(os.getenv("ATTENTIONLAB_MAX_NEW_TOKENS", "128"))
        cors = os.getenv("ATTENTIONLAB_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
        self.cors_origins: list[str] = [o.strip() for o in cors.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
