"""Pins K08: linear attention is a recurrence with a fixed-size state; the delta rule overwrites."""

from __future__ import annotations

import torch

from inference_lab import linear_attn as LA


def _qkv(t=12, dk=8, dv=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(t, dk, generator=g, dtype=torch.float64),
            torch.randn(t, dk, generator=g, dtype=torch.float64),
            torch.randn(t, dv, generator=g, dtype=torch.float64))


def test_parallel_and_recurrent_forms_agree():
    q, k, v = _qkv()
    out, S, z = LA.linear_attention_recurrent(q, k, v)
    assert torch.allclose(out, LA.linear_attention_parallel(q, k, v), atol=1e-10)
    assert S.shape == (8, 6) and z.shape == (8,)


def test_state_is_constant_while_cache_grows():
    assert LA.state_elems(128, 128) == 128 * 128 + 128
    assert LA.cache_elems(1, 128, 128) == 256
    assert LA.cache_elems(100_000, 128, 128) == 25_600_000
    # break-even length: the cache is smaller than the state below ~65 tokens at d=128
    assert LA.cache_elems(64, 128, 128) < LA.state_elems(128, 128) < LA.cache_elems(65, 128, 128)


def test_delta_rule_writes_and_overwrites():
    dk, dv = 4, 3
    k = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    v1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    v2 = torch.tensor([-1.0, 0.5, 4.0], dtype=torch.float64)
    keep = torch.ones(dk, dtype=torch.float64)
    S = LA.gated_delta_step(torch.zeros(dk, dv, dtype=torch.float64), k, v1, keep, 1.0)
    assert torch.allclose(S.T @ k, v1)
    S = LA.gated_delta_step(S, k, v2, keep, 1.0)       # same key: replaced, not added
    assert torch.allclose(S.T @ k, v2)


def test_forget_gate_and_zero_update():
    S = torch.randn(4, 3, dtype=torch.float64)
    k = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    v = torch.randn(3, dtype=torch.float64)
    assert torch.allclose(LA.gated_delta_step(S, k, v, torch.ones(4, dtype=torch.float64), 0.0), S)
    assert torch.allclose(LA.gated_delta_step(S, k, v, torch.zeros(4, dtype=torch.float64), 0.0),
                          torch.zeros(4, 3, dtype=torch.float64))
