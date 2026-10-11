"""Every number quoted on the Part 1 module pages (docs/study/kv/*). One test per page section."""

from __future__ import annotations

import pytest

from inference_lab import (
    disagg,
    eviction,
    fragmentation,
    paged,
    prefix,
    quant,
    routing,
    scheduler,
    tiers,
)
from inference_lab import kv_math as K
from inference_lab import lowrank as LR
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


@pytest.mark.parametrize("n,rows", [(8, 36), (32, 528), (128, 8256), (256, 32896)])
def test_k01_naive_vs_cached_widget_points(n, rows):
    # P = 1: N*P + N(N-1)/2 = N(N+1)/2 rows without a cache, N with one; the newest query still
    # reads sum(P + i) = N(N+1)/2 keys with the cache. Mirrors kv-core.js naiveVsCached.
    assert rows_without_cache(1, n) == rows == n * (n + 1) // 2
    assert rows_with_cache(1, n) == n
    assert sum(1 + i for i in range(n)) == rows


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


# K03 toy 7B (L32, H_q 32, H_kv 8, d_h 64, FP16), 100K tokens, A100 40GB
TOY7B = K.TOY_7B


def test_k03_toy_7b_every_unit():
    assert 2 * 8 * 64 == 1_024 and 2 * 8 * 64 * 2 == 2_048           # per layer per token
    per = K.kv_bytes_per_token(TOY7B, "fp16")
    assert per == 65_536 == 64 * 1024                                 # 64 KiB, not 64 KB
    kv = K.kv_cache_bytes(TOY7B, 100_000, "fp16")
    assert kv == 6_553_600_000
    assert round(kv / 1e9, 2) == 6.55 and round(kv / GiB, 2) == 6.10
    assert 64 * 1000 * 100_000 / 1e9 == 6.4                           # the KB-for-KiB slip
    assert round(per / 64_000 - 1, 3) == 0.024 and round(GiB / 1e9 - 1, 3) == 0.074


def test_k03_toy_7b_variants_and_batch():
    gb = {v: K.kv_bytes_per_token_variant(TOY7B, v, "fp16") * 100_000 / 1e9 for v in ("mha", "mqa")}
    assert K.kv_bytes_per_token_variant(TOY7B, "mha", "fp16") == 262_144
    assert K.kv_bytes_per_token_variant(TOY7B, "mqa", "fp16") == 8_192
    assert round(gb["mha"], 1) == 26.2 and round(gb["mqa"], 2) == 0.82
    one = K.kv_cache_bytes(TOY7B, 100_000, "fp16") / 1e9
    assert [round(one * b, 1 if b > 1 else 2) for b in (1, 4, 8, 16)] == [6.55, 26.2, 52.4, 104.9]


def test_k03_toy_7b_on_an_a100_40gb():
    w = K.weight_bytes(TOY7B, "fp16") / 1e9
    one = K.kv_cache_bytes(TOY7B, 100_000, "fp16") / 1e9
    assert w == 14.0
    other = 1.5 + 1.0 + 1.5                                            # vram_budget_a100.svg
    assert round(w + one + other, 2) == 24.55 and round(40 - (w + one + other), 2) == 15.45
    assert round(w + 4 * one, 1) == 40.2 and w + 4 * one > 40         # now you try: batch 4
    assert round(w + 2 * one, 1) == 27.1


def test_k03_prefill_limits():
    assert 4096 * K.kv_bytes_per_token(K.LLAMA3_8B) == 512 * MiB      # 4,096 x 128 KiB
    assert K.kv_bytes_per_token(K.LLAMA3_8B) == 128 * 1024
    tile = 4096 * 4096 * 2                                            # BF16 T x T scores, one head
    assert tile == 33_554_432 and round(tile / 1e6, 1) == 33.6 and tile == 32 * MiB   # brief said 33.5 (truncated)


def test_k03_three_gauges():
    f, q = K.step_cost(K.LLAMA3_8B, 64, 1, 4096)
    t, bound = K.roofline_time(f, q, K.H100_SXM)
    assert bound == "memory"
    compute_share = f / t / (K.H100_SXM.bf16_tflops * 1e12)
    assert round(100 * compute_share, 1) == 7.8
    assert round(23.1 * 3.35 / 989 * 100, 1) == 7.8                  # the caption's arithmetic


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


@pytest.mark.parametrize("batch,ms,tps,kv_share", [(1, 4.94, 203, 0.03), (8, 6.06, 1320, 0.21),
                                                   (64, 15.0, 4257, 0.68), (256, 45.8, 5588, 0.90)])
def test_k04_tpot_lower_bound_from_bytes(batch, ms, tps, kv_share):
    f, b = K.step_cost(K.LLAMA3_8B, batch, 1, 4096)
    t = b / (K.H100_SXM.bandwidth_tbs * 1e12)
    assert K.roofline_time(f, b, K.H100_SXM)[0] == t
    assert round(t * 1e3, 2 if batch <= 8 else 1) == ms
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


def _roof(peak_tflops, bw_gbs, intensity):
    """(ridge FLOP/B, attainable TFLOPS); mirrors kv-core.js roofline."""
    return peak_tflops * 1000 / bw_gbs, min(peak_tflops, intensity * bw_gbs / 1000)


def test_k04_calculate_it_two_made_up_gpus():
    assert _roof(1000, 500, 10) == (2000, 5)
    assert [_roof(1000, 500, i)[1] for i in (10, 100, 500)] == [5, 50, 250]
    assert [100 * _roof(1000, 500, i)[1] / 1000 for i in (10, 100, 500)] == [0.5, 5, 25]
    ridge, roof = _roof(100, 500, 10)
    assert (ridge, roof) == (200, 5) and 100 * roof / 100 == 5
    assert _roof(100, 500, 20)[1] == 10
    assert round(100 * 4.5 / 100, 2) == 4.5 and round(100 * 4.5 / roof) == 90
    ridge, roof = _roof(989, 3350, 1.1)
    assert round(ridge) == 295 and round(roof, 3) == 3.685 and round(100 * roof / 989, 2) == 0.37


def test_k04_prefill_vs_decode_shapes():
    t, dh, s = 4096, 128, 2
    prefill = (2 * t * t * dh) / (2 * t * dh * s)                     # T / 2
    decode = (2 * t * dh) / (t * dh * s)
    assert prefill == t / 2 == 2048 and prefill > K.H100_SXM.ridge_bf16
    assert decode == 1


def test_k04_latency_budget():
    # TTFT = queue + prefill (arrival to first token); E2E = TTFT + (N - 1) TPOT. Mirrors kv-core.js.
    def e2e(queue, prefill, tpot, n):
        return (queue + prefill) + (n - 1) * tpot

    assert e2e(0, 500, 25, 200) == 5475
    assert e2e(0, 500, 25, 100) == 2975
    assert 1000 / 25 == 40
    assert e2e(0, 0, 30, 101) == 3000                                 # 30 ms/token, 100 more = 3 s
    assert e2e(200, 300, 20, 11) == 700                               # the queue is counted once
    assert 1e12 / 100e12 * 1e3 == 10                                  # 1 TFLOP at 100 TFLOPS = 10 ms


def test_k04_ceiling_falls_with_longer_context():
    m, kv = K.LLAMA3_8B, K.kv_bytes_per_token(K.LLAMA3_8B)

    def ceiling(t):
        return (2 * m.active + 4 * m.layers * m.q_heads * m.head_dim * t) / ((t + 1) * kv)

    assert ceiling(8192) < ceiling(4096)


# K05 · MQA/GQA
def test_k05_gqa_saving():
    assert K.kv_bytes_per_token_variant(K.LLAMA3_8B, "mha") == 524_288
    assert K.kv_bytes_per_token_variant(K.LLAMA3_8B, "gqa") == 131_072      # 8 groups → 4x
    assert K.kv_bytes_per_token_variant(K.LLAMA3_8B, "mqa") == 16_384       # 32x


# K07 · cross-layer sharing and windows
def test_k07_cla_halves_the_cache():
    assert K.kv_bytes_shared_layers(K.LLAMA3_8B, 2) == 65_536
    with pytest.raises(ValueError):
        K.kv_bytes_shared_layers(K.LLAMA3_8B, 3)                             # 32 layers not divisible


def test_k07_window_and_hybrid():
    per_layer = 4096                                                         # 131072 / 32
    assert K.kv_bytes_windowed(K.LLAMA3_8B, 32_768, 4096) == per_layer * 32 * 4096
    hybrid = K.kv_bytes_windowed(K.LLAMA3_8B, 32_768, 4096, global_every=4)  # 8 global, 24 local
    assert hybrid == per_layer * (8 * 32_768 + 24 * 4096) == 1_476_395_008
    assert K.kv_bytes_windowed(K.LLAMA3_8B, 1000, 4096) == K.kv_cache_bytes(K.LLAMA3_8B, 1000)


def test_k05_attention_intensity_ratio_and_tp_replication():
    # decode attention FLOP/byte ~ H_q / H_kv at s = 2: 1, 4, 32 for MHA, GQA-8, MQA on Llama-3-8B
    m = K.LLAMA3_8B
    assert [m.q_heads // h for h in (32, 8, 1)] == [1, 4, 32] and m.q_heads // m.kv_heads == 4
    # Llama-3-70B, 8 KV heads: one KV head per GPU at TP=8 and (replicated) at TP=16
    per_gpu = K.kv_bytes_per_token_variant(K.LLAMA3_70B, "gqa", groups=1)
    assert per_gpu == 40_960 == 40 * 1024
    assert 8 * per_gpu == K.kv_bytes_per_token(K.LLAMA3_70B) == 327_680 == 320 * 1024
    assert 16 * per_gpu == 640 * 1024


def test_k05_calculate_it_llama3_70b():
    m, tokens = K.LLAMA3_70B, 32 * 8192
    mha = K.kv_bytes_per_token_variant(m, "mha")
    assert mha == 2_621_440 == 2.5 * MiB and mha / K.kv_bytes_per_token(m) == 8
    assert tokens == 262_144
    assert K.kv_cache_bytes(m, tokens) == 85_899_345_920 == 80 * GiB
    assert mha * tokens == 640 * GiB
    mqa = K.kv_bytes_per_token_variant(m, "mqa")
    assert mqa == 40_960 and mqa * tokens == 10_737_418_240 == 10 * GiB
    assert mha / mqa == 64


def test_k05_check_yourself():
    gqa4 = K.kv_bytes_per_token_variant(K.LLAMA3_8B, "gqa", groups=4)
    assert gqa4 == 65_536 and gqa4 * 32 * 1024 == 2_147_483_648 == 2 * GiB
    t = 131_072
    assert [K.kv_bytes_per_token_variant(K.LLAMA3_8B, v) * t / GiB for v in ("mha", "gqa", "mqa")] == [64, 16, 2]


# K06 · MLA
def test_k06_mla_vs_gqa():
    v3, l70 = K.kv_bytes_per_token(K.DEEPSEEK_V3), K.kv_bytes_per_token(K.LLAMA3_70B)
    assert round(l70 / v3, 2) == 4.66
    assert v3 * 32_768 == 2_302_672_896 and round(v3 * 32_768 / GiB, 2) == 2.14
    assert l70 * 32_768 == 10 * GiB
    mha_layer = 2 * 128 * 128
    assert mha_layer == 32_768 and round(mha_layer / 576, 1) == 56.9 and 576 / (2 * 128) == 2.25


def test_k06_calculate_it_requests_in_a_64gb_budget():
    v3, budget, t = K.kv_bytes_per_token(K.DEEPSEEK_V3), K.kv_budget_bytes(180, 100, 0.8), 131_072
    one = v3 * t
    assert one == 9_210_691_584 and one / GiB == 8.578125
    assert round(budget / one, 2) == 6.95 and int(budget // one) == 6
    l70 = K.kv_cache_bytes(K.LLAMA3_70B, t)
    assert l70 == 40 * GiB == 42_949_672_960 and round(budget / l70, 2) == 1.49 and int(budget // l70) == 1
    fp8 = K.kv_bytes_per_token(K.DEEPSEEK_V3, "fp8")
    assert fp8 == 35_136 and fp8 * t == 4_605_345_792
    assert round(budget / (fp8 * t), 1) == 13.9 and int(budget // (fp8 * t)) == 13


# K07 · more by-hand numbers
def test_k07_by_hand_extras():
    m = K.LLAMA3_8B
    assert K.kv_bytes_windowed(m, 32_768, 4096) == 536_870_912 == 512 * MiB
    assert K.kv_cache_bytes(m, 32_768) == 4 * GiB
    assert K.kv_bytes_windowed(m, 32_768, 4096, global_every=4) / GiB == 1.375
    assert K.kv_bytes_windowed(m, 131_072, 4096) == 512 * MiB                # flat past the window
    assert K.kv_cache_bytes(m, 131_072) == 16 * GiB
    assert K.kv_cache_bytes(m, 131_072) / K.kv_bytes_windowed(m, 131_072, 4096) == 32
    assert K.kv_bytes_per_token_variant(m, "mha") / K.kv_bytes_shared_layers(m, 2) == 8
    assert 32_768 // 4096 == 8 and 32 * 4096 == 131_072                       # Mistral 7B: 8x, ~131K span


def test_k07_calculate_it_hybrid_at_128k():
    m, t = K.LLAMA3_8B, 131_072
    h4 = K.kv_bytes_windowed(m, t, 4096, global_every=4)
    assert h4 == 4096 * (8 * t + 24 * 4096) == 4096 * 1_146_880 == 4_697_620_480
    assert h4 / GiB == 4.375 and round(K.kv_cache_bytes(m, t) / h4, 2) == 3.66
    assert 4096 * 8 * t == 4 * GiB
    h8 = K.kv_bytes_windowed(m, t, 4096, global_every=8)
    assert h8 == 4096 * (4 * t + 28 * 4096) == 4096 * 638_976 == 2_617_245_696
    assert h8 / GiB == 2.4375 and round(K.kv_cache_bytes(m, t) / h8, 2) == 6.56


# K08 · state instead of cache
def test_k08_plain_linear_attention_adds():
    import torch

    k = torch.tensor([1.0, 0.0, 0.0, 0.0])
    S = torch.outer(k, torch.tensor([1.0, 2.0, 3.0])) + torch.outer(k, torch.tensor([-1.0, 0.5, 4.0]))
    assert torch.allclose(S.T @ k, torch.tensor([0.0, 2.5, 7.0]))


def test_k08_check_yourself_d64_and_checkpoints():
    from inference_lab import linear_attn as LA

    assert LA.state_elems(64, 64) == 4_160 and LA.cache_elems(1, 64, 64) == 128
    assert LA.cache_elems(32, 64, 64) == 4_096 and LA.cache_elems(33, 64, 64) == 4_224
    assert LA.cache_elems(32, 64, 64) < LA.state_elems(64, 64) < LA.cache_elems(33, 64, 64)

    def restart(prefix, interval):                     # nearest checkpoint at or before the prefix
        return interval * (prefix // interval)

    assert restart(15_000, 10_000) == 10_000 and 15_000 - restart(15_000, 10_000) == 5_000
    assert restart(6_000, 4_096) == 4_096                # checkpoints at 4,096 and 8,192


def test_k08_calculate_it_hybrid():
    from inference_lab import linear_attn as LA

    state_layer = 8 * LA.state_elems(128, 128) * 2
    assert state_layer == 264_192 and 24 * state_layer == 6_340_608
    full = 8 * 4096 * 131_072
    assert full == 4_294_967_296 == 4 * GiB
    total = full + 24 * state_layer
    assert total == 4_301_307_904 and round(total / GiB, 3) == 4.006
    assert round(K.kv_cache_bytes(K.LLAMA3_8B, 131_072) / total, 2) == 3.99
    full_1m = 8 * 4096 * 1_048_576
    assert full_1m == 34_359_738_368 == 32 * GiB
    total_1m = full_1m + 6_340_608
    assert total_1m == 34_366_078_976 and round(total_1m / GiB, 3) == 32.006
    assert K.kv_cache_bytes(K.LLAMA3_8B, 1_048_576) == 128 * GiB
    assert 3.99 < 128 * GiB / total_1m < 4


def test_k05_mha_70b_needs_more_than_eight_gpus():
    mha = K.kv_bytes_per_token_variant(K.LLAMA3_70B, "mha") * 262_144
    assert round(mha / 1e9) == 687 and mha > 8 * 80e9


# K09 · Fragmentation and paged KV
def test_k09_internal_waste_bound():
    # a block of 16 wastes at most 15 slots per sequence, and nothing when the length is a multiple
    assert fragmentation.internal_waste(17, 16) == 15
    assert fragmentation.internal_waste(18, 16) == 14
    assert fragmentation.internal_waste(32, 16) == 0


def test_k09_paged_beats_contiguous_on_the_same_trace():
    # Stats has no concurrency field: compare admissions and the external-fragmentation rejections
    trace = fragmentation.make_trace(200, seed=0)
    contig = fragmentation.simulate(trace, total_slots=200_000, mode="contiguous")
    pag = fragmentation.simulate(trace, total_slots=200_000, mode="paged", block_size=16)
    assert (contig.admitted, contig.rejected_external) == (191, 9)
    assert (pag.admitted, pag.rejected_external, pag.rejected_full) == (200, 0, 0)


def test_k09_path06_table_and_block_size_sweep():
    # path/06's experiment: 300 requests, seed 1, a 65,536-slot pool
    trace = fragmentation.make_trace(300, seed=1)
    c = fragmentation.simulate(trace, 64 * 1024, "contiguous")
    assert (c.admitted, c.rejected_external, c.rejected_full) == (127, 169, 4)
    assert round(100 * c.mean_utilization, 1) == 65.5 and round(c.mean_reservation_waste) == 15_525
    sweep = {}
    for b in (8, 16, 32, 64, 128):
        s = fragmentation.simulate(trace, 64 * 1024, "paged", block_size=b)
        sweep[b] = (s.admitted, round(100 * s.mean_utilization, 1), round(s.mean_internal_waste))
    assert sweep == {8: (281, 99.7, 135), 16: (274, 99.4, 268), 32: (262, 98.7, 539),
                     64: (255, 97.3, 1121), 128: (239, 94.9, 2132)}


def test_k09_calculate_it_llama3_8b_on_h100():
    m = K.LLAMA3_8B
    per_tok = K.kv_bytes_per_token(m)
    assert 16 * per_tok == 2 * MiB                                 # one block, all layers
    assert 7.5 * per_tok == 960 * 1024 and 15 * per_tok == 1.875 * MiB
    tokens = K.max_concurrent_tokens(m, K.H100_SXM)
    assert tokens == 427_246 and tokens // 16 == 26_702
    # prompt 500, max_tokens 2048, stops after 200
    reserve = 500 + 2048
    assert reserve == 2548 and reserve * per_tok / MiB == 318.5
    assert tokens // reserve == 167
    assert round(100 * (500 + 200 / 2) / reserve, 1) == 23.5
    blocks = -(-700 // 16)
    assert blocks == 44 and blocks * 16 - 700 == 4 == fragmentation.internal_waste(700, 16)
    assert (tokens // 16) // blocks == 606
    assert round(606 / 167, 1) == 3.6


def test_k09_now_you_try_llama3_70b_tp4():
    m = K.LLAMA3_70B
    assert 16 * K.kv_bytes_per_token(m) == 5 * MiB
    tokens = K.max_concurrent_tokens(m, K.H100_SXM, n_gpus=4)
    assert tokens == 447_998 and tokens // 16 == 27_999
    assert tokens // (1000 + 4096) == 87
    assert -(-1500 // 16) == 94 and 27_999 // 94 == 297
    assert round(297 / 87, 1) == 3.4


def test_k09_block_table_and_copy_on_write():
    c = paged.PagedKVCache(num_blocks=8, block_size=16)
    c.add("a", 54)                                                 # path/07 figure: 4 blocks
    assert len(c.seqs["a"].table) == 4 and c.internal_waste_slots() == 10
    phys, off = c.physical_slot("a", 37)
    assert off == 5 and phys == c.seqs["a"].table[2]               # logical block 2, offset 5
    assert (32 * 1024 // 16) * 4 == 8 * 1024                      # 32K tokens: 2,048 entries, 8 KiB
    # fork shares every block; only the first writer of the shared partial block copies it
    c.fork("a", "b")
    assert c.alloc.refcount[c.seqs["a"].table[-1]] == 2
    c.append_token("b")
    c.append_token("a")
    assert c.alloc.copies == 1
    c.check_invariants()


# K10 · Reuse across requests: prefix caching
def test_k10_hash_chain_shares_only_whole_leading_blocks():
    a = prefix.block_hashes(list(range(40)), 16)
    b = prefix.block_hashes(list(range(32)) + [999] * 8, 16)
    assert a[:2] == b[:2] and len(a) == len(b) == 2          # the partial 8-token tail is not hashed


def _shared_leading_blocks(x: list[int], y: list[int], block: int) -> int:
    n = 0
    for hx, hy in zip(prefix.block_hashes(x, block), prefix.block_hashes(y, block)):
        if hx != hy:
            break
        n += 1
    return n


def test_k10_by_hand_first_token_vs_last_token():
    base = list(range(64))                                         # 4 blocks of 16
    first = [999] + base[1:]
    last = base[:63] + [999]
    assert _shared_leading_blocks(base, first, 16) == 0
    assert _shared_leading_blocks(base, last, 16) == 3
    # the cache never serves a prompt's last block, so even an identical prompt reuses 48 tokens
    for other, cached in ((first, 0), (last, 48), (base, 48)):
        c = prefix.HashBlockCache(num_blocks=16, block_size=16)
        c.acquire(base)
        assert c.acquire(other)[1] == cached


def test_k10_timestamp_position_in_a_2000_token_system_prompt():
    sys_prompt = list(range(2000))
    early = sys_prompt[:10] + [-1] + sys_prompt[11:]               # timestamp at token 10
    late = sys_prompt[:1990] + [-1] + sys_prompt[1991:]            # timestamp at token 1,990
    assert _shared_leading_blocks(sys_prompt, early, 16) == 0
    assert _shared_leading_blocks(sys_prompt, late, 16) == 124 and 2000 // 16 == 125


def test_k10_weather_example_on_the_radix_tree():
    # Kiely §5.3.1: "Weather in Paris?" vs "Weather in London?"; token ids stand in for words
    weather, in_, paris, london, q = 1, 2, 3, 4, 5
    assert prefix.block_hashes([weather, in_, paris, q], 16) == []  # no full block of 16 to share
    r = prefix.RadixCache(100)
    r.insert([weather, in_, paris, q])
    assert r.match([weather, in_, london, q])[0] == 2              # the shared "?" doesn't count
    r2 = prefix.RadixCache(100)
    r2.insert([paris, weather, in_, q])
    assert r2.match([london, weather, in_, q])[0] == 0


def _users_sharing(n_users: int, shared: int, private: int, num_blocks: int,
                   block_size: int = 16) -> tuple[int, int]:
    c = prefix.HashBlockCache(num_blocks=num_blocks, block_size=block_size)
    cached = 0
    for u in range(n_users):
        own = [10**7 + u * 10_000 + i for i in range(private)]
        cached += c.acquire(list(range(shared)) + own)[1]
    return num_blocks - len(c.free), cached


def test_k10_calculate_it_50_users_llama3_8b():
    assert -(-2200 // 16) == 138 and 2000 // 16 == 125
    used, cached = _users_sharing(50, 2000, 200, num_blocks=1000)
    assert used == 775 == 125 + 50 * 13 and 50 * 138 == 6_900
    assert cached == 98_000 and round(100 * cached / (50 * 2200), 1) == 89.1
    block = 16 * K.kv_bytes_per_token(K.LLAMA3_8B)
    assert 775 * block / MiB == 1_550 and 6_900 * block / MiB == 13_800
    assert round(6_900 * block / GiB, 2) == 13.48 and (6_900 - 775) * block / MiB == 12_250
    flops = K.linear_flops(K.LLAMA3_8B, 2000)
    assert flops == 3.2e13 and round(flops / (K.H100_SXM.bf16_tflops * 1e12) * 1e3, 1) == 32.4


def test_k10_now_you_try_llama3_70b():
    assert -(-4396 // 16) == 275 and 4096 // 16 == 256
    used, cached = _users_sharing(100, 4096, 300, num_blocks=3000)
    assert used == 2_156 == 256 + 100 * 19 and 100 * 275 == 27_500
    assert cached == 405_504 and round(100 * cached / (100 * 4396), 1) == 92.2
    block = 16 * K.kv_bytes_per_token(K.LLAMA3_70B)
    assert 27_500 * block / MiB == 137_500 and round(27_500 * block / GiB, 1) == 134.3
    assert 2_156 * block / MiB == 10_780 and round(2_156 * block / GiB, 1) == 10.5


# K11 · When blocks run out: scheduling under KV pressure
def test_k11_calculate_it_admission_and_headroom():
    need = -(-(2000 + 1) // 16)                                    # admission: prompt + 1 token
    assert need == 126
    assert 4096 // need == 32 and 4096 - 32 * need == 64
    assert 64 * 16 * K.kv_bytes_per_token(K.LLAMA3_8B) == 128 * MiB
    assert need * 16 - 2001 == 15                                  # slack in each last block


def test_k11_first_preemption_comes_at_decode_step_48():
    # step the real allocator: 32 sequences of 2,001 tokens in 4,096 blocks of 16
    c = paged.PagedKVCache(num_blocks=4096, block_size=16)
    for i in range(32):
        c.add(str(i), 2001)
    assert c.alloc.num_free == 64
    step = 0
    with pytest.raises(paged.OutOfBlocks):
        while True:
            step += 1
            for i in range(32):
                c.append_token(str(i))
    assert step == 48                                              # 47 steps run without preemption
    # the scheduler agrees: 48 tokens each (47 decode steps) finish clean, a 49th forces a preemption
    for output, preempted in ((48, 0), (49, 1)):
        trace = [scheduler.Req(i, 0.0, 2000, output) for i in range(32)]
        assert scheduler.simulate(trace, "continuous", num_blocks=4096).preemptions == preempted


def test_k11_calculate_it_one_victim_at_peak():
    t = 2200                                                       # 2,000 prompt + 200 generated
    flops = K.linear_flops(K.LLAMA3_8B, t)
    assert flops == 3.52e13 and round(flops / (K.H100_SXM.bf16_tflops * 1e12) * 1e3, 1) == 35.6
    kv = K.kv_cache_bytes(K.LLAMA3_8B, t)
    assert kv == 288_358_400 and round(kv / MiB) == 275
    pcie = disagg.LINKS_GBS["PCIe Gen5 x16"] * 1e9
    assert round(2 * kv / pcie * 1e3, 1) == 9.0
    assert round((flops / (K.H100_SXM.bf16_tflops * 1e12)) / (2 * kv / pcie)) == 4


def test_k11_chunked_prefill_iterations():
    assert -(-4096 // (512 - 64)) == 10
    assert -(-4096 // (8192 - 128)) == 1                           # vllm serve on H100: 8,192 tokens
    assert -(-4096 // (2048 - 128)) == 3                           # vllm serve on < 70 GiB GPUs: 2,048


def test_k11_path09_scheduler_table():
    def row(trace, policy):
        r = scheduler.simulate(trace, policy)
        return (round(r.throughput_tok_s), round(r.ttft_mean, 2), round(r.itl_p99 * 1e3, 1),
                r.preemptions)

    short = scheduler.poisson_trace(200, rate=20.0, seed=3)
    assert row(short, "static") == (2614, 4.41, 6.9, 0)
    assert row(short, "continuous") == (3791, 0.62, 54.2, 26)
    assert row(short, "chunked") == (4313, 0.03, 8.7, 0)
    long_ = scheduler.poisson_trace(200, rate=20.0, seed=3, prompt=(1024, 4096))
    assert row(long_, "continuous") == (1981, 7.24, 81.1, 16)
    assert row(long_, "chunked") == (2611, 4.12, 9.1, 27)


# K12 · Evict and select tokens
def test_k12_adakv_by_hand():
    import torch

    concentrated = torch.tensor([0.86] + [0.02] * 7)
    dispersed = torch.full((8,), 0.125)
    scores = torch.stack([concentrated, dispersed])
    assert eviction.adakv_budgets(scores, 4) == [1, 3]

    def kept(budgets):                                             # attention mass the kept tokens hold
        return round(sum(float(r.topk(b).values.sum()) for r, b in zip(scores, budgets)), 3)

    assert kept([2, 2]) == 1.13                                    # uniform: 0.88 + 0.25
    assert kept([1, 3]) == 1.235                                   # Ada-KV: 0.86 + 0.375


def test_k12_pyramid_by_hand():
    b = eviction.pyramid_budgets(layers=32, mean=128, ratio=4.0)
    assert sum(b) == 4096 and (b[0], b[15], b[16], b[-1]) == (205, 131, 125, 51)
    assert 4096 * 4 / 80 == 204.8 and 4096 * 1 / 80 == 51.2       # weights 4 ... 1 sum to 32 x 2.5 = 80
    assert round(b[0] / b[-1], 2) == 4.02


def test_k12_needle_experiment():
    k, v, d, pos = eviction.needle_context()
    q_obs = eviction.queries_toward(d, 32, seed=5)
    q_future = eviction.queries_toward(d, 16, seed=6)
    assert pos.tolist()[0] == 168 and pos.tolist()[-1] == 869       # all between the sinks and the window
    assert 1024 - (128 - 4) == 900
    mass = eviction.attention_probs(q_future, k)[:, pos].sum(dim=1).mean()
    assert round(float(mass), 3) == 0.958
    err = {
        "streaming": eviction.output_error(q_future, k, v, eviction.streaming(1024, 128)),
        "h2o": eviction.output_error(q_future, k, v, eviction.h2o(eviction.attention_probs(q_obs, k), 128, 64)),
        "snapkv": eviction.output_error(q_future, k, v, eviction.snapkv(q_obs, k, 128)),
    }
    assert {n: round(e, 3) for n, e in err.items()} == {"streaming": 1.028, "h2o": 0.048, "snapkv": 0.051}


def test_k12_calculate_it_llama3_8b_32k():
    per_tok = K.kv_bytes_per_token(K.LLAMA3_8B)
    full, kept = 32_768 + 1_024, 1_024 + 1_024
    assert full * per_tok == 4_429_185_024 and full * per_tok / GiB == 4.125
    assert kept * per_tok == 256 * MiB and round(full / kept, 1) == 16.5
    assert 32_768 - 1_024 == 31_744                                  # prompt tokens evicted
    tokens = K.max_concurrent_tokens(K.LLAMA3_8B, K.H100_SXM)
    assert tokens // full == 12 and tokens // kept == 208
    bw = K.H100_SXM.bandwidth_tbs * 1e12
    assert round(32_768 * per_tok / bw * 1e3, 2) == 1.28 and round(1_024 * per_tok / bw * 1e3, 2) == 0.04


def test_k12_now_you_try_llama3_70b_tp4():
    per_tok = K.kv_bytes_per_token(K.LLAMA3_70B)
    full, kept = 131_072 + 2_048, 2_048 + 2_048
    assert full * per_tok / GiB == 40.625 and kept * per_tok / GiB == 1.25
    tokens = K.max_concurrent_tokens(K.LLAMA3_70B, K.H100_SXM, n_gpus=4)
    assert tokens // full == 3 and tokens // kept == 109


# K13 · Quantize the cache
def test_k13_keys_per_channel_values_either_way():
    k, v = quant.synthetic_kv()
    e = {(name, mode, bits): round(quant.rel_error(quant.quantize_grouped(x, bits, mode), x), 3)
         for name, x in (("k", k), ("v", v)) for mode in ("per_token", "per_channel") for bits in (2, 3)}
    assert (e["k", "per_token", 2], e["k", "per_channel", 2]) == (0.756, 0.145)
    assert (e["k", "per_token", 3], e["k", "per_channel", 3]) == (0.262, 0.062)
    assert round(e["k", "per_token", 2] / e["k", "per_channel", 2]) == 5
    assert (e["v", "per_token", 2], e["v", "per_channel", 2]) == (0.395, 0.393)


def test_k13_step_size_per_token_vs_per_channel():
    import torch

    k, _ = quant.synthetic_kv()
    tok = torch.cat([(g.amax(1) - g.amin(1)) / 3 for g in k.split(32, dim=1)])
    ch = torch.cat([(g.amax(0) - g.amin(0)) / 3 for g in k.split(32, dim=0)])
    assert (round(float(tok.mean()), 2), round(float(ch.mean()), 2)) == (4.71, 1.42)
    assert float((tok > 3).float().mean()) == 0.5                  # outlier channels stretch half the token groups


def test_k13_dense_and_sparse():
    k, _ = quant.synthetic_kv()
    assert k.numel() == 65_536 and round(0.04 * k.numel()) == 2_621 and 4 * 512 == 2_048
    plain = quant.rel_error(quant.quantize(k, 3, dim=1), k)
    ds4 = quant.rel_error(quant.dense_sparse(k, 3, dim=1, outlier_frac=0.04), k)
    ds1 = quant.rel_error(quant.dense_sparse(k, 3, dim=1, outlier_frac=0.01), k)
    assert (round(plain, 3), round(ds4, 3), round(ds1, 3)) == (0.474, 0.065, 0.391)
    assert round(plain / ds4, 1) == 7.3
    assert round(0.04 * (16 + 32), 2) == 1.92 and round(0.01 * (16 + 32), 2) == 0.48


def test_k13_effective_bits():
    assert quant.bytes_per_elem(2, 32) == 0.375 and quant.bytes_per_elem(2, 32) * 8 == 3.0
    assert quant.bytes_per_elem(4, 128) * 8 == 4.25
    assert 32 * K.kv_bytes_per_token(K.LLAMA3_8B) == 4 * MiB          # KIVI's 32-token BF16 window


def test_k13_calculate_it_llama3_8b_on_h100():
    m = K.LLAMA3_8B
    assert K.kv_bytes_per_token(m) == 131_072 and K.kv_bytes_per_token(m, "fp8") == 65_536
    kivi = K.kv_bytes_per_token(m) * 3 / 16
    assert kivi == 24_576
    free = K.H100_SXM.hbm_gb * 1e9 * 0.9 - K.weight_bytes(m)
    assert free == 56e9
    caps = (K.max_concurrent_tokens(m, K.H100_SXM), K.max_concurrent_tokens(m, K.H100_SXM, kv_dtype="fp8"),
            int(free // kivi))
    assert caps == (427_246, 854_492, 2_278_645)
    assert tuple(c // 32_768 for c in caps) == (13, 26, 69)
    assert 32_768 * kivi / GiB == 0.75
    assert 32_768 * K.kv_bytes_per_token(m, "fp8") == 2 * GiB and 32_768 * K.kv_bytes_per_token(m) == 4 * GiB
    assert round(131_072 / kivi, 1) == round(69 / 13, 1) == 5.3
    assert round((10.0 - 0.02) / 7, 3) == 1.426                    # survey's KVQuant example, uniform 3-bit step


def test_k13_now_you_try_llama3_70b_fp8():
    m = K.LLAMA3_70B
    assert K.kv_bytes_per_token(m, "fp8") == 163_840
    assert K.kv_bytes_per_token(m) * 4.25 / 16 == 87_040
    bf16 = K.max_concurrent_tokens(m, K.H100_SXM, n_gpus=4)
    fp8 = K.max_concurrent_tokens(m, K.H100_SXM, n_gpus=4, kv_dtype="fp8")
    assert (bf16, fp8) == (447_998, 895_996) and (bf16 // 131_072, fp8 // 131_072) == (3, 6)


# K14 · Low rank and merging
def test_k14_storage_ratio_by_hand():
    r = LR.lowrank_bytes_ratio(4096, 128, 32)
    assert 4096 * 32 + 32 * 128 == 135_168 and r == 0.2578125 and round(1 / r, 2) == 3.88
    assert round(100 * r, 1) == 25.8 and 32 / 128 == 0.25
    assert round(100 * (128 + 2) / (2 * 128), 1) == 50.8                # a merged pair: one direction, two norms


def test_k14_planted_rank_energy():
    x = LR.synthetic_lowrank(t=256, d=64, rank=8, noise=0.01, seed=0)
    assert LR.rank_for_energy(x, 0.99) == 8
    assert [round(LR.energy_kept(x, r), 3) for r in (1, 2, 4, 8, 16)] == [0.225, 0.405, 0.669, 1.0, 1.0]


def test_k14_slerp_by_hand():
    import math

    import torch

    a = torch.tensor([3.0, 4.0], dtype=torch.float64)
    b = torch.tensor([0.0, 2.0], dtype=torch.float64)
    d, na, nb = LR.slerp_merge(a, b)
    assert [round(x, 4) for x in d.tolist()] == [0.3162, 0.9487] and (float(na), float(nb)) == (5.0, 2.0)
    assert round(math.degrees(math.acos(0.8)), 2) == 36.87
    assert round(math.sqrt(0.6**2 + 1.8**2), 3) == 1.897
    ra, rb = d * na, d * nb
    assert [round(x, 2) for x in ra.tolist()] == [1.58, 4.74] and [round(x, 2) for x in rb.tolist()] == [0.63, 1.90]
    err_a, err_b = float((ra - a).norm() / na), float((rb - b).norm() / nb)
    assert round(err_a, 3) == round(err_b, 3) == round(2 * math.sin(math.acos(0.8) / 4), 3) == 0.320


def test_k14_calculate_it_shadowkv_llama3_8b():
    r = LR.lowrank_bytes_ratio(32_768, 1_024, 160)                # one layer's keys: T x (8 heads x 128)
    assert r == 0.1611328125
    assert round(160 / 32_768, 5) == 0.00488 and round(100 * r) == 16
    keys = 32 * 32_768 * 1_024 * 2
    assert keys == 2 * GiB and keys == K.kv_cache_bytes(K.LLAMA3_8B, 32_768) / 2
    assert keys * r / MiB == 330 and round(4 * 1024 / 330, 1) == 12.4


def test_k14_now_you_try_llama3_70b_128k():
    r = LR.lowrank_bytes_ratio(131_072, 1_024, 160)
    assert r == 0.157470703125
    assert round(160 / 131_072, 5) == 0.00122 and round(r, 5) == 0.15747
    keys = 80 * 131_072 * 1_024 * 2
    assert keys == 20 * GiB and keys * r / MiB == 3_225 and round(3_225 / 1024, 2) == 3.15


# ---- Task 8c: the learning-thread additions to K05-K14 (mirrors kv-core.js where a widget prints them)
def _softmax(xs):
    import math

    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    return [x / sum(e) for x in e]


GQA_Q = [[1, 0], [0, 1], [1, 1], [-1, 0.5]]
GQA_K0 = [[1, 0], [0, 1], [0.5, 0.5]]


def test_k05_gqa_diversity_widget_default():
    # MQA: four query heads read the same K0, yet every softmax row differs (kv-core.js gqaRows)
    import math

    rows = [_softmax([sum(a * b for a, b in zip(q, k)) / math.sqrt(2) for k in GQA_K0]) for q in GQA_Q]
    assert [round(x, 3) for x in rows[0]] == [0.456, 0.225, 0.32]
    assert [round(x, 3) for x in rows[2]] == [0.333, 0.333, 0.333]
    assert len({tuple(round(x, 3) for x in r) for r in rows}) == 4


def test_k05_sharing_ratio_table_toy_7b():
    gb = {r: 2 * 32 * (32 // r) * 64 * 2 * 100_000 / 1e9 for r in (1, 2, 4, 8, 32)}
    assert [2 * 32 * (32 // r) * 64 * 2 for r in (1, 2, 4, 8, 32)] == [262_144, 131_072, 65_536, 32_768, 8_192]
    assert [round(gb[1], 1), round(gb[2], 1), round(gb[4], 2), round(gb[8], 2), round(gb[32], 2)] == [26.2, 13.1, 6.55, 3.28, 0.82]
    assert K.kv_cache_bytes(TOY7B, 100_000, "fp16") / 1e9 == gb[4]
    assert (K.LLAMA3_8B.q_heads // K.LLAMA3_8B.kv_heads, K.LLAMA3_70B.q_heads // K.LLAMA3_70B.kv_heads) == (4, 8)


def test_k05_weight_shapes_to_scale():
    d_model, heads, d_h = 2048, 32, 64
    assert heads * d_h == d_model                                    # W_Q is square
    assert 2 * d_model * d_model == 8_388_608 and 2 * d_model * d_h == 262_144
    assert 8_388_608 // 262_144 == 32
    assert (2 * heads * d_h, 2 * 1 * d_h) == (4_096, 128)
    assert 100 * d_h / d_model == 3.125                               # px width of the MQA strips


def test_k06_four_way_per_token_table():
    H, d_h, d_c, d_r = 32, 128, 512, 64
    nums = {"mha": 2 * H * d_h, "gqa8": 2 * 8 * d_h, "mqa": 2 * 1 * d_h, "mla": d_c + d_r}
    assert nums == {"mha": 8_192, "gqa8": 2_048, "mqa": 256, "mla": 576}
    assert [2 * v for v in nums.values()] == [16_384, 4_096, 512, 1_152]
    assert round(8_192 / 576, 1) == 14.2
    assert 520 * 576 / 8_192 == 36.5625 and 520 * 2_048 / 8_192 == 130


def test_k06_owner_toy_row_convention_is_not_an_inverse():
    import torch

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])                         # a row vector
    w_dkv = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])   # 4 x 2, rows (1,0;0,1;1,1;1,-1)
    w_uk = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, -1.0]])        # 2 x 4, re-derived from x_hat
    c = x @ w_dkv
    assert c.tolist() == [[8.0, 1.0]]
    x_hat = c @ w_uk
    assert x_hat.tolist() == [[8.0, 1.0, 9.0, -1.0]] and not torch.equal(x_hat, x)
    assert torch.linalg.matrix_rank(w_dkv @ w_uk) == 2               # rank <= d_c, the identity has 4
    assert (torch.tensor([[2.0, 3.0, 2.0, 4.0]]) @ w_dkv).tolist() == [[8.0, 1.0]]   # same c, other x
    # the site's column convention is the transpose: read mlatoy's W^D and W^U from widgets.js
    import json
    import re
    from pathlib import Path

    js = (Path(__file__).parents[1] / "docs/assets/javascripts/widgets.js").read_text(encoding="utf-8")
    m = re.search(r"const WD = (\[\[.*?\]\]), WU = (\[\[.*?\]\]);", js)
    assert m, "mlatoy's WD/WU line moved"
    assert torch.equal(w_dkv.T, torch.tensor(json.loads(m.group(1)), dtype=torch.float32))
    assert torch.equal(w_uk.T, torch.tensor(json.loads(m.group(2)), dtype=torch.float32))


def test_k07_complexity_table_and_flat_window():
    n, w = 100_000, 4_096
    assert round(n / w, 1) == 24.4
    full = n * (n + 1) // 2
    win = w * (w + 1) // 2 + (n - w) * w
    assert (full, win) == (5_000_050_000, 401_213_440) and round(full / win, 1) == 12.5
    assert w * 32 == 131_072                                          # receptive field W x layers
    per_tok = K.kv_bytes_per_token(K.LLAMA3_8B)
    assert w * per_tok == 512 * MiB                                   # 4,096 x 128 KiB
    for t in (32_768, 100_000, 1_048_576):
        assert K.kv_bytes_windowed(K.LLAMA3_8B, t, w) == 512 * MiB
    assert K.kv_bytes_windowed(K.LLAMA3_8B, 131_072, w, global_every=4) / GiB == 4.375
    assert K.kv_cache_bytes(K.LLAMA3_8B, 131_072) / GiB == 16


def test_k09_owner_block_example():
    # the allocator preset (kv-core.js pagedSlots): 2 blocks, 32 slots, 14 empty, 2 tokens in block 1
    cache = paged.PagedKVCache(8, 16)
    cache.add(0, 18)
    assert len(cache.seqs[0].table) == 2
    assert fragmentation.internal_waste(18, 16) == 14
    blocks = -(-18 // 16)
    assert (blocks, blocks * 16, blocks * 16 - 18, 18 - 16) == (2, 32, 14, 2)


def test_k10_three_users_one_prefix():
    s, u, q = 100, 3, 50
    assert u * (s + q) == 450 and s + u * q == 250                    # token slots, no sharing vs sharing
    # the widget's preset: blocks of 10 (a teaching size), run through the real hash-chained cache
    used, cached = _users_sharing(u, s, q, num_blocks=100, block_size=10)
    assert used == 25 and used * 10 == 250 and 3 * -(-(s + q) // 10) * 10 == 450
    assert cached == 200                                               # users 2 and 3 reuse the prefix
    # refcount 3 -> 2 -> 1 -> 0 as users finish; blocks held 25 -> 20 -> 15 -> 0
    c = prefix.HashBlockCache(num_blocks=100, block_size=10)
    tables = [c.acquire(list(range(s)) + [10**7 + k * 1000 + i for i in range(q)])[0] for k in range(u)]
    shared_block = tables[0][0]
    refs, held = [c.ref[shared_block]], [100 - len(c.free)]
    for t in tables:
        c.release(t)
        refs.append(c.ref[shared_block])
        held.append(100 - len(c.free))
    assert refs == [3, 2, 1, 0] and held == [25, 20, 15, 0]
    assert s // 16 * 16 == 96                                         # with B = 16, 4 prefix tokens stay private


def test_k11_static_vs_continuous_timeline():
    lengths = {"A": 20, "B": 500, "C": 50, "D": 1000}
    longest = max(lengths.values())
    idle = sum(longest - v for v in lengths.values())
    assert idle == 980 + 500 + 950 == 2_430 and 4 * longest == 4_000
    assert round(100 * idle / 4_000) == 61


def test_k13_fp_bit_layouts_and_intensity():
    import torch

    assert torch.finfo(torch.float16).max == (2 - 2**-10) * 2**15 == 65_504
    assert torch.finfo(torch.bfloat16).bits == torch.finfo(torch.float16).bits == 16
    assert torch.finfo(torch.float8_e5m2).max == (2 - 2**-2) * 2**15 == 57_344
    assert torch.finfo(torch.float8_e4m3fn).max == 1.75 * 2**8 == 448
    assert torch.finfo(torch.bfloat16).max > 1e38                       # FP32's range
    assert [1 + 5 + 10, 1 + 8 + 7, 1 + 4 + 3, 1 + 5 + 2] == [16, 16, 8, 8]
    flops, bf16_bytes = 10e9, 1e9
    assert flops / bf16_bytes == 10 and flops / (bf16_bytes / 2) == 20
    assert round(K.kv_cache_bytes(TOY7B, 100_000, "fp8") / 1e9, 2) == 3.28


# K15 · Offloading and memory tiers (more pins in tests/test_tiers.py)
def test_k15_calculate_it_crossover_by_hand():
    h100 = K.H100_SXM.bf16_tflops * 1e12
    rows = {}
    for m in (K.LLAMA2_7B, K.LLAMA3_8B, K.LLAMA3_70B, K.DEEPSEEK_V3):
        rec = 2 * m.active / h100                                   # s per token, linear layers at peak
        assert rec == tiers.recompute_s_per_token(m, K.H100_SXM)
        rows[m.name] = (K.kv_bytes_per_token(m), round(rec * 1e6, 1), round(K.kv_bytes_per_token(m) / rec / 1e9, 2))
    assert rows == {
        "Llama-2-7B": (524_288, 13.5, 38.70),
        "Llama-3-8B": (131_072, 16.2, 8.10),
        "Llama-3-70B": (327_680, 142.8, 2.30),
        "DeepSeek-V3": (70_272, 74.8, 0.94),
    }
    g = {t.name: t.gbs for t in tiers.TIERS}
    assert g == {"G1": 3350.0, "G2": 64.0, "G3": 7.0, "G4": 2.0}
    wins = {m.name: [tiers.load_beats_recompute(m, K.H100_SXM, v) for v in g.values()]
            for m in (K.LLAMA2_7B, K.LLAMA3_8B, K.LLAMA3_70B, K.DEEPSEEK_V3)}
    assert wins == {"Llama-2-7B": [True, True, False, False], "Llama-3-8B": [True, True, False, False],
                    "Llama-3-70B": [True, True, True, False], "DeepSeek-V3": [True, True, True, True]}


def test_k15_now_you_try_llama3_70b_from_ssd():
    t = 32_768
    load = t * tiers.load_s_per_token(K.LLAMA3_70B, 7.0)
    rec = t * tiers.recompute_s_per_token(K.LLAMA3_70B, K.H100_SXM)
    assert round(K.kv_cache_bytes(K.LLAMA3_70B, t) / 1e9, 2) == 10.74
    assert round(load, 2) == 1.53 and round(rec, 2) == 4.68
    assert round(t * tiers.load_s_per_token(K.LLAMA3_70B, 2.0), 2) == 5.37   # G4: recompute wins


# K16 · KV across machines
TRACE16 = routing.chat_trace(sessions=24, turns=6, system_prompt=512, turn_tokens=64, seed=0)


def test_k16_trace_by_hand():
    total = sum(len(t.tokens) for t in TRACE16)
    assert len(TRACE16) == 144 and total == 24 * (6 * 512 + 64 * (1 + 2 + 3 + 4 + 5 + 6)) == 105_984
    unique = 512 + 24 * 6 * 64
    assert unique == 9_728
    assert routing.best_possible(TRACE16) == pytest.approx(1 - unique / total)
    assert round(100 * (1 - unique / total), 1) == 90.8
    # four replicas with session affinity: each replica computes the system prompt once
    assert round(100 * (1 - (unique + 3 * 512) / total), 1) == 89.4


def test_k16_routing_hit_rates():
    rr = routing.simulate(TRACE16, 4, 8_000, "round_robin")
    aff = routing.simulate(TRACE16, 4, 8_000, "session_affinity")
    assert (round(100 * rr, 1), round(100 * aff, 1)) == (76.4, 89.4)
    total = 105_984
    assert round(total * (1 - rr)) == 24_960 and round(total * (1 - aff)) == 11_264    # tokens prefilled
    assert (round(1 / (1 - rr), 2), round(1 / (1 - aff), 2)) == (4.25, 9.41)          # ideal speedup
    assert round(100 * routing.simulate(TRACE16, 1, 8_000, "round_robin"), 1) == 89.9


def test_k16_capacity_curve():
    caps = [2_000, 4_000, 8_000, 16_000, 32_000, 64_000]
    one = [round(100 * routing.simulate(TRACE16, 1, c, "round_robin"), 1) for c in caps]
    rr = [round(100 * routing.simulate(TRACE16, 4, c, "round_robin"), 1) for c in caps]
    aff = [round(100 * routing.simulate(TRACE16, 4, c, "session_affinity"), 1) for c in caps]
    assert one == [74.6, 80.7, 89.9, 90.8, 90.8, 90.8]
    assert rr == [72.2, 75.2, 76.4, 76.4, 76.4, 76.4]
    assert aff == [85.1, 89.4, 89.4, 89.4, 89.4, 89.4]


def test_k16_disagg_transfer_ratios_llama3_70b_8k():
    r = {k: round(disagg.transfer_ratio(K.LLAMA3_70B, K.H100_SXM, 8192, v), 3) for k, v in disagg.LINKS_GBS.items()}
    assert r == {"NVLink 4 (H100)": 0.005, "InfiniBand NDR 400G": 0.043, "RoCE 200G": 0.085,
                 "PCIe Gen5 x16": 0.033, "100GbE TCP": 0.171}
    assert round(disagg.prefill_time(K.LLAMA3_70B, K.H100_SXM, 8192), 2) == 1.26
    assert round(disagg.transfer_time(K.LLAMA3_70B, 8192, 50.0) * 1e3, 1) == 53.7


def test_k16_toy_handoff():
    kv = K.kv_cache_bytes(TOY7B, 100_000, "fp16")
    assert kv == 6_553_600_000
    ms = {k: round(disagg.transfer_time(TOY7B, 100_000, v, "fp16") * 1e3, 1) for k, v in disagg.LINKS_GBS.items()}
    assert ms == {"NVLink 4 (H100)": 14.6, "InfiniBand NDR 400G": 131.1, "RoCE 200G": 262.1,
                  "PCIe Gen5 x16": 102.4, "100GbE TCP": 524.3}
    pre = disagg.prefill_time(TOY7B, K.H100_SXM, 100_000)
    assert round(pre, 2) == 2.74
    assert round(100 * ms["InfiniBand NDR 400G"] / 1e3 / pre, 1) == 4.8


def test_k16_context_parallel_ring():
    tokens, gpus = 1_000_000, 4
    per_tok = K.kv_bytes_per_token(TOY7B, "fp16")
    per_layer = per_tok // TOY7B.layers
    assert per_layer == 2_048
    shard = tokens // gpus
    assert shard == 250_000 and shard * per_tok == 16_384_000_000            # 16.4 GB per GPU
    assert tokens * per_tok == 65_536_000_000                                 # 65.5 GB in all
    block = shard * per_layer                                                 # one hop, one layer
    assert block == 512_000_000
    assert round(block / 450e9 * 1e3, 2) == 1.14                              # NVLink 4
    assert round(block / 50e9 * 1e3, 2) == 10.24                              # InfiniBand NDR
    assert round(block / (K.H100_SXM.bandwidth_tbs * 1e12) * 1e3, 3) == 0.153 # same bytes from HBM
    assert round(K.H100_SXM.bandwidth_tbs * 1e3 / 450, 1) == 7.4 and round(K.H100_SXM.bandwidth_tbs * 1e3 / 50) == 67
    flops = 4 * TOY7B.q_heads * TOY7B.head_dim * shard * shard                # one block pair, one layer
    assert flops == 5.12e14 and round(flops / (K.H100_SXM.bf16_tflops * 1e12), 2) == 0.52
    per_pass = (gpus - 1) * block * TOY7B.layers
    assert per_pass == 49_152_000_000
    assert round(per_pass / 450e9 * 1e3) == 109                               # decode, if K/V travelled
    assert round(shard * per_tok / (K.H100_SXM.bandwidth_tbs * 1e12) * 1e3, 1) == 4.9   # local HBM read
    assert TOY7B.q_heads * TOY7B.head_dim * 2 == 4_096                       # partial output per layer, BF16


def test_k15_ratios_quoted_in_prose():
    b = K.kv_bytes_per_token(K.LLAMA3_70B) / K.kv_bytes_per_token(K.LLAMA3_8B)
    f = K.LLAMA3_70B.active / K.LLAMA3_8B.active
    assert b == 2.5 and round(f, 1) == 8.8
    toy_load = 100_000 * tiers.load_s_per_token(TOY7B, 64.0, "fp16")
    toy_rec = 100_000 * tiers.recompute_s_per_token(TOY7B, K.H100_SXM)
    assert round(toy_rec / toy_load) == 14
    t = 32_768
    load70 = t * tiers.load_s_per_token(K.LLAMA3_70B, 7.0)
    rec70 = t * tiers.recompute_s_per_token(K.LLAMA3_70B, K.H100_SXM)
    assert round(rec70 / load70) == 3
    a = tiers.recompute_s_per_token(K.LLAMA3_8B, K.H100_SXM)
    bb = tiers.load_s_per_token(K.LLAMA3_8B, 64.0)
    assert round(a * 1e6, 1) == 16.2 and round(bb * 1e6, 2) == 2.05 and round((a + bb) * 1e6, 1) == 18.2
    # the page's hand arithmetic, with the inputs it prints: 32,768 x 2.048 / 18.226 = 3,682
    assert round(a * 1e6, 3) == 16.178 and bb * 1e6 == 2.048 and round((a + bb) * 1e6, 3) == 18.226
    assert round(t * 2.048 / 18.226) == 3_682 == tiers.kvpr_split(K.LLAMA3_8B, K.H100_SXM, t, 64.0)
    best = tiers.pipeline_s(K.LLAMA3_8B, K.H100_SXM, t, 64.0, 3_682)
    assert round(100 * (1 - best / (t * bb))) == 11                          # "about 11% less"
    v3 = K.DEEPSEEK_V3                                                        # MLA latent + rope per layer
    assert K.kv_bytes_per_token(v3) / (v3.layers * 2) == v3.mla_latent + v3.mla_rope == 576


def test_k16_tokens_and_prose_ratios():
    total = 105_984
    rr = routing.simulate(TRACE16, 4, 8_000, "round_robin")
    aff = routing.simulate(TRACE16, 4, 8_000, "session_affinity")
    assert round(rr * total) == 81_024 and round(aff * total) == 94_720
    assert round((total - 81_024) / (total - 94_720), 1) == 2.2
    flops, _ = K.step_cost(TOY7B, 1, 100_000, 50_000)
    assert K.linear_flops(TOY7B, 100_000) == 1.4e15 and round((flops - 1.4e15) / 1e15, 1) == 1.3
    room = (1 - 0.1) * K.H100_SXM.hbm_gb - K.weight_bytes(TOY7B, "fp16") / 1e9   # K03's 10% reserve
    assert room == 58.0 and K.kv_cache_bytes(TOY7B, 1_000_000, "fp16") / 1e9 > room  # 1M doesn't fit
    slow, ib = disagg.LINKS_GBS["100GbE TCP"], disagg.LINKS_GBS["InfiniBand NDR 400G"]
    assert ib / slow == 4                                                     # IB is a quarter of 100GbE
    ms70 = {k: round(disagg.transfer_time(K.LLAMA3_70B, 8192, v) * 1e3, 1) for k, v in disagg.LINKS_GBS.items()}
    assert ms70 == {"NVLink 4 (H100)": 6.0, "InfiniBand NDR 400G": 53.7, "RoCE 200G": 107.4,
                    "PCIe Gen5 x16": 41.9, "100GbE TCP": 214.7}


def test_k15_sota_map_card_llama3_8b_4k():
    t, m = 4_096, K.LLAMA3_8B
    assert K.kv_cache_bytes(m, t) == 512 * MiB
    assert round(t * tiers.load_s_per_token(m, 64.0) * 1e3, 1) == 8.4
    assert round(t * tiers.recompute_s_per_token(m, K.H100_SXM) * 1e3) == 66


# K17 · Choosing a strategy
def test_k17_doc_qa_llama3_70b_on_8_h100():
    m, h = K.LLAMA3_70B, K.H100_SXM
    assert K.weight_bytes(m) / 1e9 == 141.2 and round(K.weight_bytes(m) / 8 / 1e9, 2) == 17.65
    assert K.kv_bytes_per_token(m) == 327_680 and K.kv_bytes_per_token(m, "fp8") == 163_840
    assert round(K.kv_cache_bytes(m, 131_072) / 1e9, 2) == 42.95
    assert round(0.9 * 640 - K.weight_bytes(m) / 1e9, 1) == 434.8              # K03's 10% reserve
    bf16 = K.max_concurrent_tokens(m, h, n_gpus=8)
    fp8 = K.max_concurrent_tokens(m, h, n_gpus=8, kv_dtype="fp8")
    assert (bf16, fp8) == (1_326_904, 2_653_808)
    assert (bf16 // 131_072, fp8 // 131_072) == (10, 20)
    assert (16 - 1) * K.kv_bytes_per_token(m) == 4_915_200                      # worst-case tail, block 16
    assert 131_072**2 * 2 == 34_359_738_368                                     # one head's T x T scores, BF16
    for batch, dtype in ((10, "bf16"), (20, "fp8")):                            # TPOT floor, 8 x 3.35 TB/s
        _, q = K.step_cost(m, batch, 1, 131_072, kv_dtype=dtype)
        assert round(q / (8 * h.bandwidth_tbs * 1e12) * 1e3, 1) == 21.3
    assert round(disagg.prefill_time(m, h, 131_072), 1) == 41.5
    assert round(disagg.prefill_time(m, h, 131_072) / 8, 2) == 5.19              # ideal TP-8 split, at peak
    # now you try: 40 documents
    assert round(40 * K.kv_cache_bytes(m, 131_072) / 1e9) == 1_718
    assert round(40 * K.kv_cache_bytes(m, 131_072, "fp8") / 1e9) == 859
    assert (-(-40 // (bf16 // 131_072)), -(-40 // (fp8 // 131_072))) == (4, 2)   # nodes of 8 H100s


def test_k17_support_bot_shared_system_prompt():
    per = K.kv_bytes_per_token(K.LLAMA3_8B)
    assert 2_000 * per == 262_144_000 and 2_000 * per / MiB == 250
    assert round(1_000 * 2_000 * per / GiB, 1) == 244.1 and 3 * 80e9 < 1_000 * 2_000 * per < 4 * 80e9
    assert round(K.linear_flops(K.LLAMA3_8B, 2_000) / (K.H100_SXM.bf16_tflops * 1e12) * 1e3, 1) == 32.4


def test_k17_edge_8b_on_a_24gb_card():
    m = K.LLAMA3_8B
    assert K.weight_bytes(m) / 1e9 == 16.0
    free = 0.9 * 24 - K.weight_bytes(m) / 1e9
    assert round(free, 1) == 5.6
    kivi = quant.bytes_per_elem(2, 32) * 2 * m.layers * m.kv_heads * m.head_dim   # 3 effective bits
    assert kivi == 24_576
    assert int(round(free, 1) * 1e9 // K.kv_bytes_per_token(m)) == 42_724
    assert int(round(free, 1) * 1e9 // kivi) == 227_864
    assert round(K.kv_cache_bytes(m, 131_072) / 1e9, 1) == 17.2 and round(131_072 * kivi / 1e9, 2) == 3.22
    assert round(K.kv_bytes_windowed(m, 131_072, 4_096) / 1e9, 3) == 0.537
    assert round(4_096 * kivi / 1e6, 1) == 100.7


def test_k17_quantize_then_offload_moves_fewer_bytes():
    ms = {d: round(100_000 * tiers.load_s_per_token(TOY7B, 64.0, d) * 1e3, 1) for d in ("fp16", "fp8", "int4")}
    assert ms == {"fp16": 102.4, "fp8": 51.2, "int4": 25.6}


# K18 · Production runbook
def test_k18_capacity_check_a100_40gb():
    w = K.weight_bytes(TOY7B, "fp16") / 1e9
    one = K.kv_cache_bytes(TOY7B, 100_000, "fp16") / 1e9
    work = 1.5 + 1.0 + 1.5                                                     # vram_budget_a100.svg
    assert (w, round(one, 2), work) == (14.0, 6.55, 4.0)
    assert round(w + one + work, 2) == 24.55 and w + one + work < 40
    assert round(4 * one, 1) == 26.2 and round(w + 4 * one, 1) == 40.2 and round(w + 4 * one + work, 1) == 44.2
    # fixes, batch 4 at 100K
    fp8 = K.kv_cache_bytes(TOY7B, 100_000, "fp8") / 1e9
    assert K.kv_bytes_per_token(TOY7B, "fp8") == 32_768
    assert round(fp8, 2) == 3.28 and round(4 * fp8, 1) == 13.1 and round(w + 4 * fp8 + work, 1) == 31.1
    gqa2 = K.kv_bytes_per_token_variant(TOY7B, "gqa", "fp16", groups=2) * 100_000 / 1e9
    assert K.kv_bytes_per_token_variant(TOY7B, "gqa", "fp16", groups=2) == 16_384
    assert round(gqa2, 2) == 1.64 and round(4 * gqa2, 2) == 6.55 and round(w + 4 * gqa2 + work, 1) == 24.6
    room = 40 - w - work
    assert room == 22.0 and int(room // one) == 3
    assert round(w + 3 * one + work, 1) == 37.7 and round(3 * one, 1) == 19.7
    assert round(w + one + work, 1) == 24.6 and round(40 - (w + one + work), 2) == 15.45
    # now you try: 32K requests
    k32 = K.kv_cache_bytes(TOY7B, 32_768, "fp16") / 1e9
    assert round(k32, 2) == 2.15 and int(room // k32) == 10
    k32f = K.kv_cache_bytes(TOY7B, 32_768, "fp8") / 1e9
    assert round(k32f, 2) == 1.07 and int(room // k32f) == 20
    assert round(100_000 * tiers.load_s_per_token(TOY7B, 32.0, "fp16") * 1e3, 1) == 204.8   # PCIe Gen4 x16


def test_k18_gpu_util_35_hbm_90():
    f, q = K.step_cost(K.LLAMA3_8B, 64, 1, 4096)
    ai = f / q
    assert round(ai, 1) == 23.1 and round(100 * ai / K.H100_SXM.ridge_bf16, 1) == 7.8
    assert round(K.H100_SXM.ridge_bf16) == 295


CAP_TOKENS = 32_768                                                            # capstone: average session


def test_k18_capstone_reference_design():
    m, h = K.LLAMA3_70B, K.H100_SXM
    s = K.kv_cache_bytes(m, CAP_TOKENS)
    assert s == 10_737_418_240 and round(s / 1e9, 2) == 10.74
    per_node = {d: K.max_concurrent_tokens(m, h, n_gpus=8, kv_dtype=d) // CAP_TOKENS for d in ("bf16", "fp8")}
    assert per_node == {"bf16": 40, "fp8": 80}
    assert (2 * per_node["bf16"], 2 * per_node["fp8"]) == (80, 160)
    assert round(200 * s / 1e12, 2) == 2.15 and round(200 * K.kv_cache_bytes(m, CAP_TOKENS, "fp8") / 1e12, 2) == 1.07
    assert round((200 - 80) * s / 2 / 1e12, 2) == 0.64                          # parked in G2 per node, BF16
    assert (200 - 80) * s / 2 / 1e9 < {t.name: t.capacity_gb for t in tiers.TIERS}["G2"]   # ~1 TB host
    reload = s / 8 / 64e9                                                      # TP-8: each GPU reloads 1/8 over its own link
    assert round(reload * 1e3, 1) == 21.0
    assert round(disagg.prefill_time(m, h, CAP_TOKENS) / 8, 2) == 0.76           # a full miss, ideal TP-8, at peak
    new = K.roofline_time(*K.step_cost(m, 1, 1_024, CAP_TOKENS), h)[0] / 8
    assert round(new * 1e3, 1) == 29.4                                          # a hit: prefill only the new 1,024 tokens
    assert round(tiers.crossover_gbs(m, h), 1) == 2.3
    _, q = K.step_cost(m, 40, 1, CAP_TOKENS)
    assert round(q / (8 * h.bandwidth_tbs * 1e12) * 1e3, 1) == 21.3              # TPOT floor, 40 sessions decoding
