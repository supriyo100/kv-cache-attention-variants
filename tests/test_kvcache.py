"""Pins K01/K02: a KV cache changes the cost of decoding, never its output."""

from __future__ import annotations

import pytest
import torch

from inference_lab.kvcache import (
    ConcatCache,
    StaticCache,
    TinyGPT,
    generate,
    rows_with_cache,
    rows_without_cache,
)

PROMPT = torch.tensor([[1, 2, 3, 4]])


def test_cached_and_uncached_outputs_are_identical():
    m = TinyGPT()
    plain = generate(m, PROMPT, 6)
    concat = generate(m, PROMPT, 6, ConcatCache(m.layers))
    static = generate(m, PROMPT, 6, StaticCache(m.layers, 1, m.heads, 16, m.d_h))
    assert torch.equal(plain, concat) and torch.equal(plain, static)


def test_one_decode_step_matches_a_full_forward():
    m = TinyGPT().eval()
    seq = torch.tensor([[5, 9, 2, 7, 1]])
    with torch.no_grad():
        full = m(seq)[:, -1]
        cache = ConcatCache(m.layers)
        m(seq[:, :-1], cache)
        step = m(seq[:, -1:], cache)[:, -1]
    assert torch.allclose(full, step, atol=1e-5)


def test_rows_computed_match_the_formulas():
    m = TinyGPT()
    generate(m, PROMPT, 6)
    assert m.kv_rows == rows_without_cache(4, 6) == 39
    m.kv_rows = 0
    generate(m, PROMPT, 6, ConcatCache(m.layers))
    assert m.kv_rows == rows_with_cache(4, 6) == 9


def test_rows_ratio_for_a_long_answer():
    assert rows_without_cache(1000, 1000) == 1_499_500
    assert rows_with_cache(1000, 1000) == 1_999
    assert round(rows_without_cache(1000, 1000) / rows_with_cache(1000, 1000)) == 750


def test_static_cache_refuses_to_overflow():
    m = TinyGPT()
    with pytest.raises(ValueError, match="cache full"):
        generate(m, PROMPT, 6, StaticCache(m.layers, 1, m.heads, 8, m.d_h))


def test_reset_makes_runs_repeatable_and_forgetting_it_does_not():
    m = TinyGPT()
    cache = StaticCache(m.layers, 1, m.heads, 32, m.d_h)
    first = generate(m, PROMPT, 4, cache)
    generate(m, PROMPT, 4, cache)                   # bug: no reset, positions continue from 7
    stale_pos = cache.pos
    cache.reset()
    again = generate(m, PROMPT, 4, cache)
    assert cache.pos == 7 and torch.equal(first, again)
    assert stale_pos == 14                          # the stale output may coincide; positions prove the bug
