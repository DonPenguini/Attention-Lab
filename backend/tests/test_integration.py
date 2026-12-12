"""Integration tests against the real Pythia-160M model via the HTTP API.

These download/load the pretrained weights (cached after first run).
Set ATTENTIONLAB_SKIP_MODEL_TESTS=1 to skip in constrained environments.
"""
import os

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    os.getenv("ATTENTIONLAB_SKIP_MODEL_TESTS") == "1", reason="model tests disabled by env"
)

from app.main import app  # noqa: E402
from app.core.model_loader import get_model_service  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def svc():
    return get_model_service().ensure_loaded() and get_model_service()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ok"


def test_model_info_not_hardcoded(client):
    r = client.get("/api/model/info")
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["n_layers"] == 12 and info["n_heads"] == 12 and info["d_model"] == 768
    assert 160_000_000 < info["parameter_count"] < 165_000_000
    assert info["loaded"] is True


def test_tokenization_roundtrip(svc):
    text = "The capital of France is"
    ids = svc.encode(text)
    assert svc.tokenizer.decode(ids) == text
    assert svc.decode_token(svc.encode("Hello")[0]) == "Hello"


def test_generate_greedy_deterministic(client):
    payload = {"prompt": "The capital of France is", "max_new_tokens": 5, "temperature": 0.0, "seed": 42}
    a = client.post("/api/generate", json=payload)
    b = client.post("/api/generate", json=payload)
    assert a.status_code == 200, a.text
    assert a.json()["token_ids"] == b.json()["token_ids"]
    assert a.json()["generated_tokens"] and a.json()["generated_text"]


def test_intervention_changes_attention_and_logits(client):
    """The key integration test: a real forward-pass intervention.

    Layer 0 / head 5, last query position -> key 0 ("The"), bias +12.
    Attention to that key must move a lot, rows stay normalised/causal,
    and the next-token distribution must change.
    """
    r = client.post(
        "/api/attention/intervene",
        json={
            "prompt": "The capital of France is",
            "intervention": {
                "layers": [0],
                "heads": [5],
                "query_positions": [-1],
                "key_positions": [0],
                "operation": "bias",
                "bias": 12.0,
            },
            "max_new_tokens": 5,
            "temperature": 0.0,
            "seed": 1,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["attention_max_delta"] is not None and body["attention_max_delta"] > 0.05
    for matrix in (body["original_attention"], body["modified_attention"]):
        for q, row in enumerate(matrix):
            assert abs(sum(row) - 1.0) < 1e-3
            assert all(v == 0.0 for v in row[q + 1 :])  # causal
    orig_top = body["original"]["next_token_top"][0]
    mod_top = body["modified"]["next_token_top"][0]
    orig_p = next((t["prob"] for t in body["original"]["next_token_top"] if t["token_id"] == mod_top["token_id"]), 0.0)
    assert orig_top["token_id"] != mod_top["token_id"] or abs(orig_top["prob"] - mod_top["prob"]) > 0.05 or orig_p != mod_top["prob"]


def test_invalid_layer_is_422(client):
    r = client.post(
        "/api/attention/intervene",
        json={
            "prompt": "hi there",
            "intervention": {"layers": [999], "heads": [0], "query_positions": [-1], "key_positions": [0], "bias": 5},
            "max_new_tokens": 2,
        },
    )
    assert r.status_code == 422


def test_removed_endpoints_are_gone(client):
    assert client.post("/api/experiments/ablation", json={}).status_code == 404
    assert client.post("/api/attention/extract", json={}).status_code == 404


def test_generate_zero_tokens_and_token_ids_roundtrip(client):
    """Token-by-token clients: exact ids in, zero-token snapshot out."""
    first = client.post(
        "/api/generate",
        json={"prompt": "The capital of France is", "max_new_tokens": 1, "temperature": 0.0},
    )
    assert first.status_code == 200, first.text
    ids = first.json()["token_ids"]
    assert len(ids) == 6  # 5 prompt + 1 generated
    snap = client.post(
        "/api/generate",
        json={"token_ids": ids, "max_new_tokens": 0, "temperature": 0.0},
    )
    assert snap.status_code == 200, snap.text
    body = snap.json()
    assert body["generated_tokens"] == [] and body["token_ids"] == ids
    assert body["next_token_top"]  # distribution for the upcoming token


def test_intervene_snapshot_with_token_ids_changes_distribution(client):
    prompt_ids = client.post(
        "/api/generate",
        json={"prompt": "The capital of France is", "max_new_tokens": 1, "temperature": 0.0},
    ).json()["token_ids"]
    r = client.post(
        "/api/attention/intervene",
        json={
            "token_ids": prompt_ids,
            "intervention": {
                "layers": [0],
                "heads": [5],
                "query_positions": [len(prompt_ids) - 1],
                "key_positions": [0],
                "operation": "bias",
                "bias": 15.0,
            },
            "max_new_tokens": 0,
            "temperature": 0.0,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["original"]["generated_text"] == "" and body["modified"]["generated_text"] == ""
    assert body["attention_max_delta"] > 0.05
    assert body["original_attention"][-1][0] != body["modified_attention"][-1][0]
