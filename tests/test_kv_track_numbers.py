"""Every number quoted on the Part 1 module pages (docs/study/kv/*). One test per page section."""

from __future__ import annotations

import pytest

from inference_lab import kv_math as K
from inference_lab.kvcache import (
    StaticCache,
    TinyGPT,
    generate,
    rows_with_cache,
    rows_without_cache,
)

MiB, GiB = 2**20, 2**30


# K01 · Decoding without a cache (the by-hand numbers live in tests/test_kvcache.py)
def test_k01_check_yourself_rows():
    assert rows_without_cache(10, 5) == 60
    assert rows_with_cache(10, 5) == 14


# K02 · Build a KV cache
def test_k02_pointer_after_a_run_and_the_overflow_message():
    import torch

    m = TinyGPT()
    cache = StaticCache(m.layers, 1, m.heads, 16, m.d_h)
    generate(m, torch.tensor([[1, 2, 3, 4]]), 6, cache)
    assert cache.pos == 9                          # 4 prompt rows + 5 fed tokens
    with pytest.raises(ValueError, match=r"need 9 slots, max_len=8"):
        generate(m, torch.tensor([[1, 2, 3, 4]]), 6, StaticCache(m.layers, 1, m.heads, 8, m.d_h))


def test_k02_check_yourself_capacity():
    # max_len 12, prompt 5: needs 5 + N - 1 slots, so 8 new tokens fit and the 9th needs 13
    import torch

    m, prompt = TinyGPT(), torch.tensor([[1, 2, 3, 4, 5]])
    generate(m, prompt, 8, StaticCache(m.layers, 1, m.heads, 12, m.d_h))
    with pytest.raises(ValueError, match=r"need 13 slots, max_len=12"):
        generate(m, prompt, 9, StaticCache(m.layers, 1, m.heads, 12, m.d_h))


# K03 · How big is the cache?
def test_k03_bytes_per_token_match_survey_fig3():
    # Xu et al. 2026, Fig. 3: 7B 0.50 MB/token (32L x 32H), 13B 0.78, 70B-GQA 0.31, all FP16
    assert K.kv_bytes_per_token(K.LLAMA2_7B) == 524_288 == 0.5 * MiB
    assert K.kv_bytes_per_token(K.LLAMA2_13B) == 819_200
    assert round(K.kv_bytes_per_token(K.LLAMA2_13B) / MiB, 2) == 0.78
    assert K.kv_bytes_per_token(K.LLAMA3_70B) == 327_680
    assert round(K.kv_bytes_per_token(K.LLAMA3_70B) / MiB, 2) == 0.31


def test_k03_survey_fp32_note():
    # The survey's Eq. 1 says B is "typically 4 for float32"; serving uses BF16 (2) or FP8 (1).
    assert K.kv_bytes_per_token(K.LLAMA2_7B, "fp32") == 2 * K.kv_bytes_per_token(K.LLAMA2_7B)


def test_k03_7b_overflows_a_24gb_card_at_48k():
    assert K.kv_cache_bytes(K.LLAMA2_7B, 48 * 1024) / GiB == 24.0
    assert K.kv_cache_bytes(K.LLAMA2_7B, 128 * 1024) / GiB == 64.0


def test_k03_survey_a100_caption_needs_the_weights_too():
    # Survey Fig. 3 caption: at 128K the 7B cache (64 GB) "exceeds" an A100-80GB.
    kv = K.kv_cache_bytes(K.LLAMA2_7B, 128 * 1024)
    w = K.weight_bytes(K.LLAMA2_7B)
    assert round(kv / 1e9, 1) == 68.7 and kv < 80e9           # 64 GiB alone fits
    assert round(w / 1e9, 1) == 13.4 and round((kv + w) / 1e9, 1) == 82.1
    assert kv + w > 80e9


def test_k03_mla_and_gqa_per_token():
    assert K.kv_bytes_per_token(K.LLAMA3_8B) == 131_072
    assert K.kv_bytes_per_token(K.DEEPSEEK_V3) == 70_272          # 61 x (512 + 64) x 2


def test_k03_engine_budget_example():
    # Kiely, Inference Engineering §5.3.2: B200 180 GB, 100 GB weights+buffers, 80% → 64 GB
    assert K.kv_budget_bytes(180, 100, 0.8) == pytest.approx(64e9)


def test_k03_tokens_that_fit():
    assert K.max_concurrent_tokens(K.LLAMA3_8B, K.H100_SXM) == 427_246


def test_k03_check_yourself():
    assert K.kv_cache_bytes(K.LLAMA3_8B, 32 * 1024) == 2**32 == 4 * GiB
    assert K.kv_bytes_per_token(K.LLAMA3_8B, "fp8") == 65_536
    assert K.max_concurrent_tokens(K.LLAMA3_8B, K.H100_SXM, kv_dtype="fp8") == 854_492
    assert K.LLAMA3_70B.layers * K.LLAMA3_70B.kv_heads == 640
    assert K.LLAMA2_7B.layers * K.LLAMA2_7B.kv_heads == 1_024
    one_m = K.kv_cache_bytes(K.LLAMA2_7B, 10**6)
    assert one_m / MiB == 500_000 and round(one_m / GiB) == 488 and round(one_m / 1e9) == 524
    assert one_m / 80e9 > 6


# K04 · Why decode is memory-bound
@pytest.mark.parametrize("batch,ai", [(1, 1.1), (8, 7.2), (64, 23.1), (256, 30.3)])
def test_k04_decode_intensity_saturates_below_the_ridge(batch, ai):
    f, b = K.step_cost(K.LLAMA3_8B, batch, 1, 4096)
    assert round(f / b, 1) == ai
    assert K.roofline_time(f, b, K.H100_SXM)[1] == "memory"
    assert round(K.H100_SXM.ridge_bf16) == 295


def test_k04_intensity_ceiling_at_4k_context():
    # B -> infinity: (2P + 4 L H_q d_h T) / ((T + 1) * kv_per_token), weights no longer matter
    m, t = K.LLAMA3_8B, 4096
    ceiling = (2 * m.active + 4 * m.layers * m.q_heads * m.head_dim * t) / ((t + 1) * K.kv_bytes_per_token(m))
    assert round(ceiling, 1) == 33.8
    assert ceiling < K.H100_SXM.ridge_bf16


@pytest.mark.parametrize("batch,ms,tps,kv_share", [(1, 4.94, 203, 0.03), (64, 15.0, 4257, 0.68),
                                                   (256, 45.8, 5588, 0.90)])
def test_k04_tpot_lower_bound_from_bytes(batch, ms, tps, kv_share):
    f, b = K.step_cost(K.LLAMA3_8B, batch, 1, 4096)
    t = b / (K.H100_SXM.bandwidth_tbs * 1e12)
    assert K.roofline_time(f, b, K.H100_SXM)[0] == t
    assert round(t * 1e3, 2 if batch == 1 else 1) == ms
    assert round(batch / t) == tps
    assert round(batch * 4096 * K.kv_bytes_per_token(K.LLAMA3_8B) / b, 2) == kv_share


def test_k04_build_it_output_and_extras():
    lines = []
    for b in (1, 8, 64, 256):
        f, q = K.step_cost(K.LLAMA3_8B, batch=b, new_tokens=1, context=4096)
        t, bound = K.roofline_time(f, q, K.H100_SXM)
        lines.append(f"{b} {round(f / q, 1)} {bound} {t * 1e3:.2f} ms")
    assert lines == ["1 1.1 memory 4.94 ms", "8 7.2 memory 6.06 ms",
                     "64 23.1 memory 15.04 ms", "256 30.3 memory 45.81 ms"]
    f, q = K.step_cost(K.LLAMA3_8B, 1, 1, 4096)
    assert round(K.weight_bytes(K.LLAMA3_8B) / q, 2) == 0.97 and round(q / 1e9, 1) == 16.5
    assert 4096 * K.kv_bytes_per_token(K.LLAMA3_8B) == 536_870_912 == GiB // 2


def test_k04_ceiling_falls_with_longer_context():
    m, kv = K.LLAMA3_8B, K.kv_bytes_per_token(K.LLAMA3_8B)

    def ceiling(t):
        return (2 * m.active + 4 * m.layers * m.q_heads * m.head_dim * t) / ((t + 1) * kv)

    assert ceiling(8192) < ceiling(4096)
