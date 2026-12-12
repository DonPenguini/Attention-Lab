# TransformerLens verification (done before implementation)

Verified against the installed library on 2026-12-11 (Ubuntu, CPU):

- Installed: `transformer-lens 4.5.0`, `torch 2.15.0+cpu`, `transformers 5.23.0`.
- **Breaking change in TransformerLens 4.x:** `HookedTransformer` was REMOVED.
  `from transformer_lens import HookedTransformer` raises `ImportError`.
  The supported entry point is:

  ```python
  from transformer_lens import TransformerBridge
  model = TransformerBridge.boot_transformers("EleutherAI/pythia-160m")
  model.enable_compatibility_mode()   # HookedTransformer-equivalent numerics + legacy hook names
  ```

  The loader (`backend/app/core/model_loader.py`) tries the Bridge API first and
  falls back to `HookedTransformer.from_pretrained(...)` on TransformerLens < 4,
  so both generations work. Do not assume either API exists without the shim.

- Pythia-160m config observed from the loaded model (not hardcoded in the API):
  `n_layers=12`, `n_heads=12`, `d_model=768`, `d_head=64` (768/12),
  `n_ctx=2048`, tokenizer `GPTNeoXTokenizer` (vocab 50254), cfg `d_vocab=50304`,
  `parallel_attn_mlp=True` (Pythia runs attention and MLP in parallel — residual
  hook semantics follow the library, we do not re-implement them).

## Hook points used (verified present in `model.hook_dict`)

| Hook | Shape (batch=1) | Role |
|---|---|---|
| `blocks.{l}.attn.hook_attn_scores` | `[1, n_heads, seqQ, seqK]` | **Pre-softmax attention logits. This is the intervention point.** Adding a bias here flows through the model's own masking/softmax/pattern/Z computation. |
| `blocks.{l}.attn.hook_pattern` | `[1, n_heads, seqQ, seqK]` | Post-softmax attention weights (rows sum to 1, causal). Used for visualization/extraction only. |
| `blocks.{l}.attn.hook_q/_k/_v` | `[1, seq, n_heads, d_head]` | Q/K/V projections (not intervened on). |
| `blocks.{l}.attn.hook_z` | `[1, seq, n_heads, d_head]` | Per-head output before `hook_result`/output projection. **Head ablation zeroes one head slice here.** |
| `blocks.{l}.hook_resid_pre/post`, `blocks.{l}.hook_attn_out`, `blocks.{l}.hook_mlp_out` | `[1, seq, d_model]` | Activation-patching sites. |

## Empirical checks performed against the real model

Prompt `"The capital of France is"` (5 tokens, no BOS prepended by us):

1. `run_with_cache` captures `hook_attn_scores` `[1,12,5,5]`; future (key>query)
   entries are already `-inf`, i.e. the cached scores are causally masked.
2. A hook on `hook_attn_scores` adding `+10` at `[0, head0, query=last, key=0]`,
   run inside `with model.hooks(fwd_hooks=[...]):`, changed that row's pattern
   from `[2.6e-05, 2.6e-05, 0.771, 0.071, 0.159]` to
   `[0.362, 1.6e-05, 0.492, 0.045, 0.101]` and changed the next-token logits
   (max |Δlogit| ≈ 0.46). => The intervention is inside the real forward pass.
3. Adding `+20` to a *future* position (`query=0, key=4`) leaked nothing:
   pattern row stayed `[1,0,0,0,0]`, logits unchanged. Our hook additionally
   guards `key <= query` and finite scores explicitly, so masking cannot be
   bypassed even if a future library version stops pre-masking cached scores.
4. Zeroing head 0 of `blocks.0.attn.hook_z` changed logits (max |Δ| ≈ 5.25).
5. `model.hooks(fwd_hooks=...)` is the v4 context manager for scoped hooks;
   `run_with_cache(..., fwd_hooks=...)` is **rejected** in v4. The engine uses
   the context manager and falls back to `run_with_hooks` where needed.

## Consequences for generation with interventions

We generate with our own loop that re-runs the *full* sequence each step
(no KV cache) while the intervention hooks are installed. This keeps absolute
query/key positions well-defined at every step (shape always
`[batch, heads, seq, seq]`) at the cost of recomputing the prefix; acceptable
for a 160M model and short playground generations, and it guarantees the
intervention stays active across decoding steps. Query position `-1` in an
intervention means "the last position of the current forward pass" (i.e. the
position predicting the next token at each step).
