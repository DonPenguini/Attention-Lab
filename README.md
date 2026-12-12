# AttentionLab — Change where a token looks, see the next word change

A single-purpose tool built on **EleutherAI/pythia-160m** (via TransformerLens): pick a token in your prompt, force the model to attend to a different token by editing attention logits *inside the forward pass*, and compare the original vs modified next-word predictions and continuations side by side.

> Attention shows routing, not a complete explanation of reasoning. The intervention below is a genuine forward-pass edit, not a display/visualization tweak.

## Try it (verified example)

1. `./scripts/setup.sh --dev` (once) then `./scripts/run.sh`; open http://localhost:3000.
2. Prompt: `The capital of France is`, Temperature **0**, press **Generate + compare** with the defaults already set (Layer 0 · Head 5 · Query = last position · Key = #0 “The” · Bias +15).
3. Original top next token is “ in”; under the intervention the prediction flips (max attention change ≈ 0.93). The page shows both continuations, both next-token probability bars, and where the last token looked before/after.

## How it works

```
Prompt tokens ──► choose (layer, head, query position, key position, bias)
                        │
Next.js page ──REST──► FastAPI ──► TransformerLens hook on
                        blocks.{layer}.attn.hook_attn_scores (pre-softmax)
                        bias added → model's causal mask + softmax renormalizes
                        │
                        ▼
        original vs intervened: attention rows, next-token probs, continuation
```

- Intervention point (verified empirically, see `docs/transformerlens-verification.md`): `hook_attn_scores`, shape `[batch, n_heads, seqQ, seqK]`. TransformerLens 4.x removed `HookedTransformer`; the loader uses `TransformerBridge.boot_transformers(...)` + compatibility mode, with a legacy fallback.
- Only finite (unmasked) scores with `key ≤ query` are modified — causal masking cannot be bypassed; suppression sets the logit to a large negative value.
- Generation re-runs the full sequence each step with hooks installed, so the intervention stays active across decoding steps. Query `-1` = last position of the current forward pass. Original and modified runs use identical settings/seed.
- A bias always changes attention/probabilities; it does not *always* flip the greedy word — compare the probability bars and max Δweight, not just text.

## Run it

```bash
./scripts/setup.sh --dev   # backend venv (backend/.venv) + CPU torch + frontend node_modules
./scripts/run.sh           # backend :8000 + frontend :3000; Ctrl+C stops both
```

Manual equivalent: backend `python3 -m venv .venv && pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt && uvicorn app.main:app --port 8000`; frontend `cp .env.local.example .env.local && npm install && npm run dev`.

- **GPU:** `ATTENTIONLAB_TORCH=cuda ./scripts/setup.sh` on a CUDA host (or set `ATTENTIONLAB_DEVICE=cuda`). Kaggle gives a session GPU, not a persistent API — run the backend there behind a tunnel for demos; use a persistent GPU server (same uvicorn command, `ATTENTIONLAB_AUTOLOAD=true`, HTTPS, `ATTENTIONLAB_CORS_ORIGINS`) for sharing.
- Env vars: `ATTENTIONLAB_MODEL`, `ATTENTIONLAB_DEVICE` (`auto|cpu|cuda`), `ATTENTIONLAB_AUTOLOAD`, `ATTENTIONLAB_CORS_ORIGINS`, `ATTENTIONLAB_MAX_SEQ_LEN`, `ATTENTIONLAB_MAX_NEW_TOKENS`.

## API (only what's needed)

| Endpoint | Description |
|---|---|
| `GET /api/health` | Status, device, model-loaded flag (never blocks on loading) |
| `GET /api/model/info` | Live metadata used for layer/head dropdowns (12 layers · 12 heads for pythia-160m) |
| `POST /api/generate` | Plain generation (temperature/top-k/top-p/max tokens/seed, optional intervention); token-level prompt/generated split + next-token probs |
| `POST /api/attention/intervene` | `{prompt, intervention{layers, heads, query_positions, key_positions, operation: bias\|suppress, bias}, generation…}` → original vs modified continuations + next-token probs, both attention matrices (first layer/head, prompt forward), max Δweight |

Interactive schema at `http://localhost:8000/docs`. Attention matrices are `[query][key]`; rows sum to ~1 over `key ≤ query`, future entries are 0.

## Tests

```bash
cd backend && source .venv/bin/activate && python -m pytest tests/ -q   # incl. real intervention test
cd frontend && npm test && npm run typecheck && npm run build
```

## Structure

```
frontend/src/app/page.tsx        the single page (prompt, intervention panel, comparison)
frontend/src/lib/api.ts          REST client (timeout + error mapping)
backend/app/api/routes/          health, model, generation, attention (intervene only)
backend/app/core/                model_loader, generation, sampling,
                                 attention_extractor, intervention_engine, intervention_runner
backend/app/schemas/             Pydantic models
docs/transformerlens-verification.md
scripts/setup.sh · scripts/run.sh
```

## Limitations

Single model (pythia-160m), batch size 1, no KV cache (full re-forward per step keeps intervention positions exact; prompt ≤512 tokens, ≤128 new tokens by default).
