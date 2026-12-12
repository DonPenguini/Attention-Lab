# AttentionLab Backend

FastAPI + PyTorch + TransformerLens backend: generate text and change where a token attends (attention-logit intervention inside the forward pass), then compare predictions. See the root README.

```bash
./scripts/setup.sh --dev   # from repo root: creates backend/.venv + installs deps
./scripts/run.sh           # backend :8000 + frontend :3000
```

Endpoints: `GET /api/health`, `GET /api/model/info`, `POST /api/generate`, `POST /api/attention/intervene`. Docs at http://localhost:8000/docs. Model loads once per process (lazy singleton); `/api/health` never blocks on loading. Verified hooks: `../docs/transformerlens-verification.md`.
