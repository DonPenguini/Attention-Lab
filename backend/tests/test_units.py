"""Pure-unit tests: sampling + intervention tensor logic (no model download)."""
import torch

from app.core.intervention_engine import apply_attention_bias
from app.core.sampling import apply_temperature, apply_top_k, sample_next_token


def test_temperature_scaling():
    logits = torch.tensor([0.0, 2.0])
    assert torch.allclose(apply_temperature(logits, 2.0), torch.tensor([0.0, 1.0]))


def test_top_k_masks_rest():
    logits = torch.tensor([1.0, 5.0, 3.0, 0.0])
    out = apply_top_k(logits, 2)
    assert torch.isfinite(out[1]) and torch.isfinite(out[2])
    assert torch.isinf(out[0]) and out[0] < 0 and torch.isinf(out[3])


def test_greedy_ignores_seed_and_sampling_is_seeded():
    logits = torch.tensor([0.0, 1.0, 0.2, 0.1], dtype=torch.float32)
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a = sample_next_token(logits, temperature=1.0, top_k=0, top_p=1.0, generator=g1)
    b = sample_next_token(logits, temperature=1.0, top_k=0, top_p=1.0, generator=g2)
    assert a == b
    g3 = torch.Generator().manual_seed(0)
    assert sample_next_token(logits, temperature=0.0, top_k=0, top_p=1.0, generator=g3) == 1


def _scores():
    # [batch, heads, q, k] with -inf in the future (causal)
    s = torch.zeros(1, 2, 4, 4)
    for q in range(4):
        for k in range(q + 1, 4):
            s[0, :, q, k] = float("-inf")
    return s


def test_bias_changes_only_selected_causal_entry():
    out = apply_attention_bias(_scores(), heads=[0], query_positions=[3], key_positions=[0], operation="bias", bias=10.0)
    assert out[0, 0, 3, 0] == 10.0
    assert out[0, 1, 3, 0] == 0.0  # other head untouched
    assert out[0, 0, 3, 1] == 0.0


def test_bias_never_unmasks_future_or_masked():
    out = apply_attention_bias(_scores(), heads=None, query_positions=[0], key_positions=[3], operation="bias", bias=100.0)
    assert torch.isinf(out[0, 0, 0, 3])  # causal: untouched
    out2 = apply_attention_bias(_scores(), heads=None, query_positions=[-1], key_positions=[0], operation="bias", bias=5.0)
    assert out2[0, 0, 3, 0] == 5.0  # -1 resolves to last query


def test_suppress_renormalises_to_zero_mass():
    scores = torch.tensor([[[[0.0, 0.0, 0.0]]]])  # 1 head, q=0... use q=2 row below instead
    scores = torch.zeros(1, 1, 3, 3)
    scores[0, 0] = torch.tensor([[0.0, float("-inf"), float("-inf")], [0.0, 0.0, float("-inf")], [0.0, 0.0, 0.0]])
    out = apply_attention_bias(scores, heads=[0], query_positions=[2], key_positions=[0], operation="suppress", bias=0.0)
    probs = torch.softmax(out[0, 0, 2], dim=-1)
    assert probs[0].item() < 1e-6 and abs(probs.sum().item() - 1.0) < 1e-6
    base = torch.softmax(scores[0, 0, 2], dim=-1)
    assert base[0].item() > 0.3
