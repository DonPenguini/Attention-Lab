"""Pydantic request/response schemas for the AttentionLab API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class TokenInfo(BaseModel):
    index: int
    token_id: int
    text: str
    is_prompt: bool


class TopTokenProb(BaseModel):
    token_id: int
    text: str
    prob: float


class GenerationConfig(BaseModel):
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 20
    seed: Optional[int] = None


class InterventionSpec(BaseModel):
    """Attention-logit intervention applied inside the model forward pass.

    Applied to ``blocks.{layer}.attn.hook_attn_scores`` (pre-softmax logits,
    shape [batch, n_heads, seqQ, seqK]) before the model's own causal mask /
    softmax. `bias` adds to selected logits; `suppress` sets selected logits
    to a very negative value so their post-softmax weight is ~0.
    Query position -1 means "last position of the current forward pass"
    (at each generation step, the position predicting the next token).
    """

    layers: list[int] = Field(min_length=1)
    heads: Optional[list[int]] = None  # None = all heads in those layers
    query_positions: list[int] = Field(default_factory=lambda: [-1])
    key_positions: list[int] = Field(min_length=1)
    operation: Literal["bias", "suppress"] = "bias"
    bias: float = 5.0


class GenerateRequest(BaseModel):
    prompt: str = Field(default="", max_length=4000)
    # Exact token-id sequence to continue from (takes precedence over `prompt`
    # tokenization). Lets token-by-token clients round-trip generated tokens
    # without risking re-tokenization differences.
    token_ids: Optional[list[int]] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0, le=500)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    # 0 = no new token; just return the next-token distribution for the sequence.
    max_new_tokens: int = Field(default=20, ge=0, le=128)
    seed: Optional[int] = None
    intervention: Optional[InterventionSpec] = None


class GenerateResponse(BaseModel):
    prompt: str
    prompt_tokens: list[TokenInfo]
    generated_tokens: list[TokenInfo]
    generated_text: str  # continuation only (prompt excluded)
    full_text: str
    token_ids: list[int]  # prompt + generated
    next_token_top: list[TopTokenProb]  # distribution after final forward pass
    config: GenerationConfig
    intervention_applied: bool
    device: str


class InterveneRequest(BaseModel):
    prompt: str = Field(default="", max_length=4000)
    token_ids: Optional[list[int]] = None  # exact sequence; precedence over prompt tokenization
    intervention: InterventionSpec
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    # 0 = snapshot only: compare distributions/attention without appending a token.
    max_new_tokens: int = Field(default=20, ge=0, le=128)
    seed: Optional[int] = None


class PredictionComparison(BaseModel):
    next_token_top: list[TopTokenProb]
    generated_text: str
    token_ids: list[int]


class InterveneResponse(BaseModel):
    prompt_tokens: list[TokenInfo]
    original: PredictionComparison
    modified: PredictionComparison
    original_attention: Optional[list[list[float]]] = None
    modified_attention: Optional[list[list[float]]] = None
    attention_max_delta: Optional[float] = None
    intervention: InterventionSpec
    config: GenerationConfig
    # Attention matrices are for the first selected layer/head, prompt forward
    # pass: [query_position][key_position], rows sum to ~1 over key<=query.


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    parameter_count: int
    n_layers: int
    n_heads: int
    d_model: int
    d_head: int
    n_ctx: int
    vocab_size: int
    tokenizer_name: str
    tokenizer_vocab_size: int
    loaded: bool
    device: str
    transformer_lens_api: str


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_loaded: bool
    device: str
    cuda_available: bool
    detail: Optional[str] = None
