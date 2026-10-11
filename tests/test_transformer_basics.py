"""Every number on docs/study/kv/00-attention-and-transformers.md, plus a check against PyTorch."""

from __future__ import annotations

import math

import pytest
import torch

from inference_lab import transformer_basics as TB

# The worked example: "Time flies fast", d_k = 4.
Q = [[2, 0, 0, 0], [0, 2, 0, 2], [2, 2, 0, 0]]
K = [[2, 0, 0, 0], [2, 2, 0, 0], [0, 2, 2, 0]]
V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def test_worked_example_scores_and_weights():
    raw, _, _ = TB.attend(Q, K, V, causal=False, scale=False)
    assert raw == [[4, 4, 0], [0, 4, 4], [4, 8, 4]]
    scores, w, out = TB.attend(Q, K, V)
    assert scores[1][:2] == [0.0, 2.0] and scores[2] == [2.0, 4.0, 2.0]
    assert scores[0][1] == -math.inf
    assert [round(x, 3) for x in w[0]] == [1.0, 0.0, 0.0]
    assert [round(x, 3) for x in w[1]] == [0.119, 0.881, 0.0]
    assert [round(x, 3) for x in w[2]] == [0.107, 0.787, 0.107]
    assert w[1][0] == pytest.approx(1 / (1 + math.e**2))
    assert w[2][1] == pytest.approx(math.e**2 / (2 + math.e**2))
    # V is one-hot, so each output row is the weight row (padded with a 0).
    assert [round(x, 3) for x in out[2]] == [0.107, 0.787, 0.107, 0.0]
    for r in w:
        assert sum(r) == pytest.approx(1.0)


def test_worked_example_without_mask_reads_the_future():
    _, w, _ = TB.attend(Q, K, V, causal=False)
    assert [round(x, 3) for x in w[0]] == [0.468, 0.468, 0.063]
    assert [round(x, 3) for x in w[1]] == [0.063, 0.468, 0.468]  # check-yourself question


def test_worked_example_matches_pytorch_sdpa():
    t = [torch.tensor(m, dtype=torch.float64)[None, None] for m in (Q, K, V)]
    ref = torch.nn.functional.scaled_dot_product_attention(*t, is_causal=True)[0, 0]
    _, _, out = TB.attend(Q, K, V)
    assert torch.allclose(ref, torch.tensor(out, dtype=torch.float64))


def test_why_divide_by_sqrt_dk():
    raw = TB.softmax([2, 10, 3])
    scaled = TB.softmax([2 / 8, 10 / 8, 3 / 8])
    assert [round(x, 3) for x in raw] == [0.0, 0.999, 0.001]
    assert [round(x, 3) for x in scaled] == [0.206, 0.56, 0.234]


def test_dot_product_spread_grows_like_sqrt_dk():
    g = torch.Generator().manual_seed(0)
    for d_k in (4, 64, 512):
        q, k = torch.randn(20000, d_k, generator=g), torch.randn(20000, d_k, generator=g)
        std = (q * k).sum(-1).std().item()
        assert std == pytest.approx(math.sqrt(d_k), rel=0.05)


def test_parameter_counts():
    d = 4096
    assert 128256 * d == 525_336_576  # Llama-3 embedding table
    assert TB.attention_params(d, 32) == 4 * d * d == 67_108_864
    assert TB.mlp_params(d, 4 * d) == 8 * d * d == 134_217_728
    assert TB.attention_params(d, 32) + TB.mlp_params(d, 4 * d) == 12 * d * d == 201_326_592
    assert TB.swiglu_dff(d) == 11008
    assert 8 * d / 3 == pytest.approx(10922.67, abs=0.01)
    # Llama-3-8B shape: 32 layers, GQA-8, SwiGLU 14,336, untied embeddings, RMSNorm weights.
    attn = TB.attention_params(d, 32, 8)
    mlp = TB.mlp_params(d, 14336, gated=True)
    assert (attn, mlp) == (41_943_040, 176_160_768)
    total = 32 * (attn + mlp + 2 * d) + 2 * 128256 * d + d
    assert total == 8_030_261_248


def test_attention_cost_crossover():
    m = TB.layer_macs(4096, 512)
    assert m["projections"] + m["mlp"] > m["attention"]
    assert TB.attention_crossover_T(4096) == 24_576
    assert TB.attention_crossover_T(4096, causal=True) == 49_152
    m = TB.layer_macs(4096, 24_576)
    assert m["attention"] == m["projections"] + m["mlp"]
    m = TB.layer_macs(4096, 49_152, causal=True)
    assert m["attention"] == m["projections"] + m["mlp"]
