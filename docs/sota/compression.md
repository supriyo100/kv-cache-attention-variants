---
title: "KV research 2 · Compression"
description: >-
  Paper cards for KV cache compression: KIVI, KVQuant, Palu, MiniCache and TurboQuant.
  Quantization, low-rank projection and cross-layer merging, with what each reports and where it
  breaks.
---

# Compression

<p class="lede">Eviction asks which tokens to drop. Compression keeps every token and stores each
one in fewer bytes: fewer bits per number, fewer dimensions per vector, or one vector shared by
two layers.</p>

Three families live here, matching the token-level "quantization", "low-rank" and "merging"
branches of the [Li et al. taxonomy](index.md#three-levels) and direction 2 of the survey by Xu,
Khaira and Singh ([arXiv 2603.20397](https://arxiv.org/abs/2603.20397), §3.2, Table 3).
Quantization rounds each number to a few bits, with a scale and zero-point per group. Low-rank
methods cache a short latent vector and expand it when attention needs it. Merging notices that
neighbouring layers store nearly the same thing and keeps one copy. All three exploit structure in
the cache: keys have a few large channels, KV matrices have fast-decaying singular values, and
middle-to-deep layers drift slowly.

The cost has two parts. First, error: every method is lossy, and the loss lands unevenly (outlier
channels, the first token, sensitive layers). Most of the engineering in these papers is about
*where* to spend precision. Second, work: the compressed form must be expanded, by dequantizing
or multiplying by an up-projection, on every decode step, unless a kernel fuses that work into
attention. A method that halves bytes but runs an unfused reconstruction can end up slower.

### KIVI: keys per channel, values per token {#kivi}

**Paper:** Liu et al., 2024 · [arXiv 2402.02750](https://arxiv.org/abs/2402.02750) · code [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI)

**Phase:** decode (the prompt's cache is quantized after prefill; new tokens join in groups)

**Mechanism:** 2-bit asymmetric quantization with no tuning. Keys have a few channels with large values, so they are quantized per channel (a scale for each channel over a group of tokens). Values have no such pattern, so they are quantized per token. The newest tokens sit in a small FP16 residual window until there are enough of them to form a group.

**Reported:** (checked against the paper's abstract) on Llama, Falcon and Mistral, almost the same quality with 2.6× less peak memory (including model weights), which allows up to 4× larger batches and 2.35×–3.47× throughput on a real inference workload.

**Breaks when:** your kernels don't fuse dequantization into attention, so the savings in bytes turn into extra passes. Two bits also leave little margin for long reasoning chains.

**Learn the base idea:** [K13 · Quantize the cache](../study/kv/13-quantization.md)

### KVQuant: quantize keys before RoPE, protect the outliers {#kvquant}

**Paper:** Hooper et al., 2024 · [arXiv 2401.18079](https://arxiv.org/abs/2401.18079) · code [SqueezeAILab/KVQuant](https://github.com/SqueezeAILab/KVQuant)

**Phase:** decode (calibration offline; quantization as tokens are written)

**Mechanism:** four ideas stacked. Keys are quantized per channel, and *before* RoPE, because rotation mixes channel pairs and smears the outlier structure. Quantization levels are non-uniform, placed per layer by a sensitivity-weighted fit to the data. About 1% of values per vector, the outliers, are kept in a separate sparse FP16 store (dense-and-sparse). The first token, an attention sink, stays in FP16.

**Reported:** (checked against the paper's abstract) under 0.1 perplexity degradation with 3-bit quantization on Wikitext-2 and C4 for LLaMA, Llama-2, Llama-3 and Mistral; LLaMA-7B served at up to 1 million tokens of context on one A100-80GB and up to 10 million on 8 GPUs; custom kernels up to ~1.7× faster than baseline fp16 matrix-vector multiplication.

**Breaks when:** you can't run calibration or custom kernels. Pre-RoPE storage also means RoPE is reapplied to dequantized keys at every step.

**Learn the base idea:** [K13 · Quantize the cache](../study/kv/13-quantization.md)

### Palu: cache a low-rank latent {#palu}

**Paper:** Chang et al., 2024 · [arXiv 2407.21118](https://arxiv.org/abs/2407.21118) · code [shadowpa0327/Palu](https://github.com/shadowpa0327/Palu)

**Phase:** prefill and decode (the projection is factored offline)

**Mechanism:** factor each key and value projection with SVD into a down-projection and an up-projection. Cache the short down-projected vector; rebuild K and V on the fly. Heads are decomposed in groups, a middle ground between per-head (cheap, less accurate) and joint (accurate, costly). A rank search spends more rank on sensitive layers. The value up-projection can be folded into the output projection; RoPE keys can't, so a fused kernel rebuilds them.

**Reported:** (checked against the paper's abstract) 50% KV cache compression with strong accuracy and up to 1.89× speedup on the RoPE-based attention module; combined with quantization, up to 2.91× speedup on that module.

**Breaks when:** the rank is too low for a sensitive layer, or the key reconstruction kernel isn't available. RoPE blocks the "free" absorption that MLA gets.

**Learn the base idea:** [K14 · Low rank and merging](../study/kv/14-low-rank-and-merging.md)

### MiniCache: merge adjacent layers {#minicache}

**Paper:** Liu et al., 2024 · [arXiv 2405.14366](https://arxiv.org/abs/2405.14366) · code [AkideLiu/MiniCache](https://github.com/AkideLiu/MiniCache)

**Phase:** after prefill and during decode (training-free)

**Mechanism:** compression along depth. In the middle-to-deep layers, a token's KV state in layer *l* is close to its state in layer *l*+1. Split each vector into length and direction, interpolate the two directions on the sphere (SLERP), and store one shared direction plus the two lengths. Token pairs that are too different stay unmerged.

**Reported:** (checked against the paper's abstract) on ShareGPT with LLaMA-2-7B and 4-bit MiniCache: compression ratio up to 5.02×, about 5× inference throughput and 41% less memory than the FP16 full cache, near-lossless.

**Breaks when:** applied to shallow layers, which don't agree, or with a loose similarity threshold. The merge is stacked on quantization in the headline numbers, so the merge alone gives less.

**Learn the base idea:** [K14 · Low rank and merging](../study/kv/14-low-rank-and-merging.md)

### TurboQuant: rotate, then quantize each coordinate {#turboquant}

**Paper:** Zandieh et al., 2025 · [arXiv 2504.19874](https://arxiv.org/abs/2504.19874) · code: none official found; our rebuild and the most-starred community implementation are on [S04](techniques.md#s04-kv-quantization-turboquant-and-kivi)

**Phase:** decode (online, no calibration)

**Mechanism:** a random rotation makes every coordinate of a vector follow the same known distribution, nearly independently. So one precomputed optimal scalar quantizer works for every coordinate, with no data-dependent scales. A second stage quantizes the residual to 1 bit with a random projection, which makes inner-product estimates unbiased.

**Reported:** (checked against the paper's abstract) for KV cache quantization, quality neutral at 3.5 bits per channel and marginally degraded at 2.5 bits per channel; distortion within a small constant factor (≈ 2.7) of the information-theoretic lower bound.

**Breaks when:** the rotation and residual stage aren't fused into the attention kernel, so you pay extra matrix work per token. Drop the residual stage and the scores become biased.

**Learn the base idea:** [K13 · Quantize the cache](../study/kv/13-quantization.md)
