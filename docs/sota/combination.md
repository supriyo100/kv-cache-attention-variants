---
title: "KV research 5 · Combinations"
description: >-
  Paper cards for methods that combine KV cache techniques: FlexGen, Q-Hitter, ShadowKV and
  TailorKV. Offloading plus quantization, selection plus quantization, low rank plus offloading.
---

# Combinations

<p class="lede">Each single technique hits a wall: eviction loses tokens, quantization loses
bits, offloading loses bandwidth. Combinations pair two techniques whose weaknesses don't
overlap, so each covers the other's wall.</p>

This is direction 5 of the survey by Xu, Khaira and Singh ([arXiv 2603.20397](https://arxiv.org/abs/2603.20397), §3.5).
It has no column of its own in the [Li et al. taxonomy](index.md#three-levels): a combination
sits in two cells at once, usually one token-level and one system-level. The pairings follow a
pattern. Quantization makes offloaded bytes cheaper to move (FlexGen). Selection decides which
tokens are worth quantizing at all (Q-Hitter). Low rank keeps a small key on the GPU so the large
values can live in host memory and be fetched sparsely (ShadowKV). Per-layer choices put each
layer where it hurts least (TailorKV).

The cost is the sum of the parts' complexity, plus the interaction you didn't predict. Two
approximations stacked can fail together: low-bit keys pick the wrong tokens, and the wrong
tokens are then the only ones kept. Each method also brings its own tuning knobs, and the
interesting operating points are narrow. These designs pay off when one constraint is extreme:
one consumer GPU, a 128K context on that same GPU, or a batch size far beyond what HBM holds.

[K17 · Choosing a strategy](../study/kv/17-choosing-a-strategy.md#how-combinations-interact) works
the two interactions that matter most in practice: stacked lossy methods compound their error, and
quantizing before offloading multiplies what each byte over the link is worth.

### FlexGen: place everything, then compress it {#flexgen}

**Paper:** Sheng et al., 2023 · [arXiv 2303.06865](https://arxiv.org/abs/2303.06865) · code [FMInference/FlexLLMGen](https://github.com/FMInference/FlexLLMGen)

**Phase:** prefill and decode, for throughput-oriented batch jobs

**Mechanism:** spread weights, activations and KV cache over GPU, CPU memory and disk. A cost model of each device's memory and bandwidth feeds a linear program that picks the placement. Weights and cache are compressed to 4 bits with group-wise quantization. A zig-zag block schedule runs many batches through one layer before moving on, so each layer's weights are loaded once for many batches.

**Reported:** (checked against the paper's abstract) running OPT-175B on a single 16 GB GPU, 1 token/s generation throughput with an effective batch size of 144, significantly higher than state-of-the-art offloading systems; 4-bit compression with negligible accuracy loss.

**Breaks when:** you need low latency. Large effective batches and slow tiers are the point, and an interactive user waits for all of it.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### Q-Hitter: keep tokens that are both important and easy to quantize {#q-hitter}

**Paper:** Zhang et al., MLSys 2024 · [proceedings](https://proceedings.mlsys.org/paper_files/paper/2024/hash/bbb7506579431a85861a05fff048d3e1-Abstract-Conference.html) (no arXiv version) · code [VITA-Group/Q-Hitter](https://github.com/VITA-Group/Q-Hitter)

**Phase:** decode

**Mechanism:** H2O picks heavy hitters by accumulated attention; quantizing them afterwards works badly, because low-bit keys distort the scores that pick them, and some heavy hitters quantize poorly. Q-Hitter scores each token by both accumulated attention and "quantization friendliness", per layer, and keeps the top tokens in low-bit form. The rest are evicted.

**Reported:** (checked against the paper's abstract on the MLSys proceedings page) full model quality preserved with up to 20× less memory, and up to 33×, 33×, 4× and 1.3× throughput compared with Hugging Face Accelerate, DeepSpeed, FlexGen and H2O.

**Breaks when:** the evicted tokens are needed later: it inherits H2O's permanent eviction.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md); [K13 · Quantize the cache](../study/kv/13-quantization.md)

### ShadowKV: low-rank keys on GPU, values on CPU {#shadowkv}

**Paper:** Sun et al., 2024 · [arXiv 2410.21465](https://arxiv.org/abs/2410.21465) · code [ByteDance-Seed/ShadowKV](https://github.com/ByteDance-Seed/ShadowKV)

**Phase:** prefill (build) and decode (sparse fetch)

**Mechanism:** pre-RoPE keys are close to low rank, so ShadowKV keeps an SVD-compressed copy of them on the GPU. Values aren't, so they go to CPU memory. Post-RoPE keys are cut into chunks with one mean "landmark" each; tokens far from their landmark are outliers and stay on the GPU in full. At decode, landmarks pick the chunks that matter, their values are fetched, and their keys rebuilt from the low-rank copy.

**Reported:** (checked against the paper's abstract) on an A100, up to 6× larger batch sizes and up to 3.04× throughput without sacrificing accuracy, across RULER, LongBench and Needle In A Haystack.

**Breaks when:** attention is spread evenly over many chunks, so sparse fetching has to fetch nearly everything and the link becomes the bottleneck.

**Learn the base idea:** [K14 · Low rank and merging](../study/kv/14-low-rank-and-merging.md); [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### TailorKV: quantize some layers, offload and select in others {#tailorkv}

**Paper:** Yao et al., 2025 · [arXiv 2505.19586](https://arxiv.org/abs/2505.19586) · code [ydyhello/TailorKV](https://github.com/ydyhello/TailorKV)

**Phase:** classification offline, then prefill and decode

**Mechanism:** per layer, measure how concentrated attention is: sum the top-k attention mass of the last query. A layer that spreads attention widely is quantization-friendly, so its whole cache is quantized hard and kept on the GPU. A layer that concentrates on a few tokens is sparsity-friendly, so its cache moves to CPU memory and only the top tokens are fetched each step, with transfers double-buffered behind compute.

**Reported:** (checked against the paper's abstract) nearly lossless under aggressive compression; Llama-3.1-8B with a 128K context served on a single RTX 3090 at 82 ms per token during decoding.

**Breaks when:** a layer's behaviour changes with the input, so the offline split puts it in the wrong regime.

**Learn the base idea:** [K13 · Quantize the cache](../study/kv/13-quantization.md); [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)
