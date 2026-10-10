"""Every number quoted on the Part 1 module pages (docs/study/kv/*). One test per page section."""

from __future__ import annotations

import pytest

from inference_lab import disagg, fragmentation, paged, prefix, scheduler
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


def _users_sharing(n_users: int, shared: int, private: int, num_blocks: int) -> tuple[int, int]:
    c = prefix.HashBlockCache(num_blocks=num_blocks, block_size=16)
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
