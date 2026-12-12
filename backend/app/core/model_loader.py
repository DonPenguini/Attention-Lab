"""Model loading: singleton, loaded once per process.

Supports TransformerLens >= 4 (TransformerBridge.boot_transformers +
enable_compatibility_mode) and < 4 (HookedTransformer.from_pretrained).
See docs/transformerlens-verification.md for the empirically verified hooks.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch

from app.config import get_settings


def resolve_device(setting: str) -> torch.device:
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if setting.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(setting)


class ModelService:
    """Owns the single loaded model instance and its tokenizer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._api = ""
        self._error: Optional[str] = None
        self.device: torch.device = resolve_device(get_settings().device_setting)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def api(self) -> str:
        return self._api

    def ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            settings = get_settings()
            try:
                model, api = self._load(settings.model_name)
            except Exception as exc:  # surfaced as 503 by the API layer
                self._error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(f"Failed to load model {settings.model_name}: {self._error}") from exc
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self._model = model
            self._api = api
            self._error = None
            return model

    def _load(self, model_name: str) -> tuple[Any, str]:
        # Preferred: TransformerLens >= 4 Bridge API (HookedTransformer removed).
        try:
            from transformer_lens import TransformerBridge

            model = TransformerBridge.boot_transformers(model_name, device=str(self.device))
            # HookedTransformer-equivalent numerics + legacy hook names
            # (blocks.{l}.attn.hook_attn_scores etc. resolve on the Bridge).
            try:
                model.enable_compatibility_mode()
            except Exception:
                pass
            return model, "TransformerBridge.boot_transformers (compat mode)"
        except (ImportError, AttributeError):
            pass
        # Legacy fallback: TransformerLens < 4.
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(model_name, device=str(self.device))
        return model, "HookedTransformer.from_pretrained (legacy)"

    @property
    def model(self) -> Any:
        return self.ensure_loaded()

    @property
    def tokenizer(self) -> Any:
        return self.model.tokenizer

    @property
    def cfg(self) -> Any:
        return self.model.cfg

    @contextmanager
    def hooks(self, fwd_hooks: list[tuple[str, Any]]) -> Iterator[None]:
        """Scoped forward hooks for one forward pass / generation loop.

        TransformerLens 4.x: ``with model.hooks(fwd_hooks=...)``.
        v4 rejects ``run_with_cache(fwd_hooks=...)``, so all intervention
        code goes through this context manager.
        """
        if not fwd_hooks:
            yield
            return
        model = self.model
        hooks_fn = getattr(model, "hooks", None)
        if callable(hooks_fn):
            with hooks_fn(fwd_hooks=fwd_hooks):
                yield
        else:  # very old versions: manual add/remove
            handles = [model.add_hook(name, fn) for name, fn in fwd_hooks]
            try:
                yield
            finally:
                for h in handles:
                    try:
                        h.remove()
                    except Exception:
                        pass

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id])

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        return [self.decode_token(t) for t in token_ids]

    def info(self) -> dict[str, Any]:
        model = self.model
        cfg = self.cfg
        tok = self.tokenizer
        n_params = 0
        try:
            # Prefer TransformerLens' own parameter registry: on the Bridge,
            # named_parameters() also counts Bridge-side copies and inflates
            # the total (183M vs the model's true 162M for pythia-160m).
            tl_named = getattr(model, "tl_named_parameters", None)
            params = list(tl_named()) if callable(tl_named) else [(None, p) for p in model.parameters()]
            seen: set[int] = set()
            for _name, p in params:
                if id(p) not in seen:
                    seen.add(id(p))
                    n_params += p.numel()
        except Exception:
            pass
        arch = getattr(cfg, "architecture", None) or getattr(cfg, "original_architecture", None) or "GPTNeoXForCausalLM"
        return {
            "model_name": get_settings().model_name,
            "architecture": str(arch),
            "parameter_count": int(n_params or getattr(cfg, "n_params", 0) or 0),
            "n_layers": int(cfg.n_layers),
            "n_heads": int(cfg.n_heads),
            "d_model": int(cfg.d_model),
            "d_head": int(getattr(cfg, "d_head", cfg.d_model // cfg.n_heads)),
            "n_ctx": int(getattr(cfg, "n_ctx", 2048)),
            "vocab_size": int(getattr(cfg, "d_vocab", len(tok))),
            "tokenizer_name": type(tok).__name__,
            "tokenizer_vocab_size": int(getattr(tok, "vocab_size", len(tok))),
            "loaded": self.loaded,
            "device": str(self.device),
            "transformer_lens_api": self._api,
        }


# Process-wide singleton: the model is loaded at most once.
model_service = ModelService()


def get_model_service() -> ModelService:
    return model_service
