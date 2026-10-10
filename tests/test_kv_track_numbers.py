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
