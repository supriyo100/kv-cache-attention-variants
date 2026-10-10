---
title: "KV research 4 · New attention"
description: >-
  Paper cards for attention designs that shrink or replace the KV cache: MQA/GQA, MLA, CLA,
  YOCO, linear, log-linear, local linear and Kimi Linear (KDA), plus how position encoding
  (NoPE+RoPE, decoupled RoPE, partial RoPE) shapes what the cache can do.
---

# New attention

<p class="lede">Every other direction works around a cache whose size the model already fixed.
This one changes the model, so that each token leaves less behind, or a fixed-size state
replaces the growing cache altogether.</p>

This is the model-level branch of the [Li et al. taxonomy](index.md#three-levels) (grouping and
sharing, architecture alteration, non-transformer) and direction 4 of the survey by Xu, Khaira
and Singh ([arXiv 2603.20397](https://arxiv.org/abs/2603.20397), §3.4, Table 5). There are two
families. The first keeps softmax attention and shares or compresses what it stores: fewer KV
heads (MQA, GQA), a shared latent (MLA), one cache for several layers (CLA, YOCO). The second
drops the growing cache: linear attention folds the past into a fixed-size matrix, and
log-linear attention keeps a logarithmic number of them. Hybrids such as Kimi Linear mix both
kinds of layer.

The cost is training. None of these is a switch you flip on a deployed model; each needs
pretraining or at least uptraining, and the quality of the result is the paper's claim to prove.
State-based layers also change what "the cache" means for the serving stack: a fixed state can't
be cut at an arbitrary token, so prefix caching, eviction and paging have to be rethought. And
position encoding interacts with all of it, which is why this page ends with three cards on RoPE.

### MQA and GQA: share key/value heads {#gqa}

**Paper:** Shazeer, 2019 · [arXiv 1911.02150](https://arxiv.org/abs/1911.02150) (MQA); Ainslie et al., 2023 · [arXiv 2305.13245](https://arxiv.org/abs/2305.13245) (GQA) · code: none found

**Phase:** architecture (trained in, or uptrained); smaller cache in prefill and decode

**Mechanism:** many query heads read the same key/value head. MQA uses one KV head for all; GQA uses *g* groups, between one and the number of query heads. The cache shrinks by the ratio of query heads to KV heads, and so does the bandwidth each decode step reads.

**Reported:** (checked against the papers' abstracts) MQA: much faster decoding with minor quality loss, no headline figure. GQA: existing multi-head checkpoints can be uptrained using 5% of the original pre-training compute, and uptrained GQA reaches quality close to multi-head attention at a speed comparable to MQA.

**Breaks when:** you push to one KV head on a large model and lose quality, or use tensor parallelism with more GPUs than KV heads, so heads get replicated and the saving shrinks per GPU.

**Learn the base idea:** [K05 · Share heads: MQA and GQA](../study/kv/05-mqa-gqa.md)

### MLA: cache one latent per token {#mla}

**Paper:** DeepSeek-AI, 2024 · [arXiv 2405.04434](https://arxiv.org/abs/2405.04434) · code [deepseek-ai/DeepSeek-V2](https://github.com/deepseek-ai/DeepSeek-V2)

**Phase:** architecture; smaller cache in prefill and decode

**Mechanism:** project each token's hidden state down to one shared latent vector and cache only that. Every head's keys and values are linear functions of the latent, so the up-projections can be absorbed into the query and output weights, and attention runs directly on the latent. Worked through step by step in [MLA by hand](../study/mla_by_hand.md).

**Reported:** (checked against the paper's abstract) compared with DeepSeek 67B, DeepSeek-V2 reduces the KV cache by 93.3%, raises maximum generation throughput to 5.76× and saves 42.5% of training costs.

**Breaks when:** you don't absorb, and rebuild full K and V every step instead. Absorbed attention also becomes compute-heavy per byte, so it needs kernels built for it (FlashMLA and similar).

**Learn the base idea:** [K06 · Compress: Multi-head Latent Attention](../study/kv/06-mla.md)

### CLA: share KV across adjacent layers {#cla}

**Paper:** Brandon et al., 2024 · [arXiv 2405.12981](https://arxiv.org/abs/2405.12981) · code: none found

**Phase:** architecture (trained from scratch)

**Mechanism:** some layers compute no keys and values of their own; they attend to the cache of the layer below. With a sharing factor of 2, half the layers write a cache. This stacks with MQA/GQA, which share across heads.

**Reported:** (checked against the paper's abstract) in 1B and 3B models trained from scratch, a further 2× KV cache reduction over MQA at nearly the same accuracy.

**Breaks when:** you want it on a model that was not trained that way; MiniCache is the training-free cousin.

**Learn the base idea:** [K07 · Share across layers, limit the window](../study/kv/07-layers-and-windows.md)

### YOCO: you only cache once {#yoco}

**Paper:** Sun et al., 2024 · [arXiv 2405.05254](https://arxiv.org/abs/2405.05254) · code [microsoft/unilm (YOCO)](https://github.com/microsoft/unilm/tree/master/YOCO)

**Phase:** architecture; prefill can exit early

**Mechanism:** a decoder-decoder. The lower half (self-decoder) uses efficient attention and produces one global KV cache. The upper half (cross-decoder) cross-attends to that single cache in every layer, so the model stores one layer's worth of global KV. Because the upper half only reads the cache, prefill can skip it for the prompt.

**Reported:** (checked against the paper's abstract) near-perfect needle retrieval at 1M context, and gains in inference memory, prefill latency and throughput described as "orders of magnitude" without one headline figure.

**Breaks when:** you need the upper layers to build their own view of the context; every upper layer reads the same cache.

**Learn the base idea:** [K07 · Share across layers, limit the window](../study/kv/07-layers-and-windows.md)

### Linear attention: the past as one matrix {#linear-attention}

**Paper:** Katharopoulos et al., 2020 · [arXiv 2006.16236](https://arxiv.org/abs/2006.16236) · code [idiap/fast-transformers](https://github.com/idiap/fast-transformers)

**Phase:** architecture; decode with constant memory

**Mechanism:** replace softmax(q·k) with a dot product of feature maps φ(q)·φ(k). Matrix products are associative, so the sum over past tokens folds into a running state S = Σ φ(k)vᵀ (and a normalizer). Each step updates S and reads it: constant time and memory per token, like an RNN.

**Reported:** (checked against the paper's abstract) performance similar to vanilla transformers and up to 4000× faster autoregressive prediction on very long sequences.

**Breaks when:** the task needs exact recall of one token among many (copying, needle lookup). A fixed-size state must overwrite, and plain linear attention has no way to choose what.

**Learn the base idea:** [K08 · Replace the cache with a state](../study/kv/08-state-instead-of-cache.md)

### Log-linear attention: a logarithmic number of states {#log-linear}

**Paper:** Guo et al., 2025 · [arXiv 2506.04761](https://arxiv.org/abs/2506.04761) · code [HanGuo97/log-linear-attention](https://github.com/HanGuo97/log-linear-attention)

**Phase:** architecture; decode with O(log T) state

**Mechanism:** split the past into Fenwick-tree buckets whose sizes are powers of two, recent tokens in small buckets and older ones in large. Keep one linear-attention state per bucket and weight them per query. Memory grows as O(log T), and training cost as O(T log T). It wraps existing linear models such as Mamba-2 and Gated DeltaNet.

**Reported:** see paper (no headline figure in the abstract)

**Breaks when:** you need constant memory exactly, or a kernel stack that only knows fixed-size states.

**Learn the base idea:** [K08 · Replace the cache with a state](../study/kv/08-state-instead-of-cache.md)

### Local linear attention: regression around each query {#local-linear}

**Paper:** Zuo et al., 2025 · [arXiv 2510.01450](https://arxiv.org/abs/2510.01450) · code [Yifei-Zuo/Flash-LLA](https://github.com/Yifei-Zuo/Flash-LLA)

**Phase:** architecture

**Mechanism:** read attention as regression. Softmax is a locally constant fit around the query; linear attention is one global linear fit. LLA fits a local linear model around each query, which the authors argue trades bias against variance better than either. It is more expressive, not cheaper: memory-efficient primitives and a blockwise kernel make it tractable.

**Reported:** see paper (no headline figure in the abstract)

**Breaks when:** your goal is a smaller cache. LLA still keeps the past around; it is on this page because it redraws the attention family, not because it saves memory.

**Learn the base idea:** [K08 · Replace the cache with a state](../study/kv/08-state-instead-of-cache.md)

### Kimi Linear: gated delta rule in a 3:1 hybrid {#kimi-linear}

**Paper:** Kimi Team, 2025 · [arXiv 2510.26692](https://arxiv.org/abs/2510.26692) · code [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear)

**Phase:** architecture; most layers decode with a fixed-size state

**Mechanism:** Kimi Delta Attention (KDA) is a gated delta rule: each step decays the state channel by channel, removes what the state currently stores for the new key, and writes the new key–value pair. Three KDA layers alternate with one full MLA layer (3:1), so a minority of layers keeps a growing cache. Serving it changes prefix caching: Mooncake's post ["When prefix cache meets KDA"](https://kvcache.ai/blog/kimi-k3-day0-support/) explains that a KDA state summarizes the whole prefix, so unlike per-token KV it can't be truncated at any token, and reuse needs states saved at chosen boundaries.

**Reported:** (checked against the paper's abstract) with an identical training recipe, outperforms full MLA across the evaluated tasks while using up to 75% less KV cache and reaching up to 6× decoding throughput at 1M context.

**Breaks when:** your serving stack assumes every layer has per-token KV: prefix matching, paging and eviction all need a state-aware path.

**Learn the base idea:** [K08 · Replace the cache with a state](../study/kv/08-state-instead-of-cache.md)

## Position encoding and the cache

Where the position signal enters decides what you can do with cached keys. RoPE rotates keys
by their position *before* they are cached, so a cached key is tied to its slot: moving it,
reusing it at another offset, or absorbing weights into it all collide with that rotation. The
three cards below show three answers: drop position from some layers, keep it in a separate
small key, or keep it on only some dimensions.

### NoPE + RoPE hybrids {#nope-rope}

**Paper:** Yang et al., 2025 · [arXiv 2501.18795](https://arxiv.org/abs/2501.18795) · code: none found

**Phase:** architecture; affects the cache of every layer

**Mechanism:** interleave layers with no positional encoding (NoPE) and RoPE layers, giving local attention spans to RoPE layers and global spans to NoPE layers. Meta's Llama 4 uses the same pattern, interleaved attention layers without positional embeddings, which it calls iRoPE ([Llama 4 announcement](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)). For the cache, a NoPE layer's keys carry no position, so they stay valid if a block of tokens moves (re-positioning, reuse outside the prefix, longer contexts than trained). Local RoPE windows also cap those layers' caches, so cache size differs per layer.

**Reported:** see paper (no headline figure in the abstract)

**Breaks when:** you treat the NoPE layers' keys as fully position-free. Causal masking still leaks order into the hidden states, so reuse at a new offset is only approximate.

**Learn the base idea:** [K07 · Share across layers, limit the window](../study/kv/07-layers-and-windows.md); [RoPE by hand](../study/rope_by_hand.md#nope-rope)

### Decoupled RoPE in MLA {#decoupled-rope}

**Paper:** DeepSeek-AI, 2024 · [arXiv 2405.04434](https://arxiv.org/abs/2405.04434) · code [deepseek-ai/DeepSeek-V2](https://github.com/deepseek-ai/DeepSeek-V2)

**Phase:** architecture; smaller cache in prefill and decode

**Mechanism:** RoPE applied to keys rebuilt from the latent would put a position-dependent rotation between the query and the up-projection, which blocks weight absorption. So MLA keeps the content latent position-free and adds one small rotated key shared by all heads. In DeepSeek-V2 the latent has $d_c = 512$ and the shared RoPE key $d_R = 64$, so each layer caches $d_c + d_R = 576$ numbers per token, and the cache costs $L \cdot (d_c + d_R) \cdot s$ bytes per token for $L$ layers at $s$ bytes per number. [MLA by hand §7](../study/mla_by_hand.md#7-the-decoupled-rope-key) derives it.

**Reported:** (checked against the paper's abstract) the paper's figures are for MLA as a whole (see the MLA card); the abstract gives none for the decoupled key alone.

**Breaks when:** you try to quantize or compress the RoPE part as aggressively as the latent; it carries all the position information.

**Learn the base idea:** [K06 · Compress: Multi-head Latent Attention](../study/kv/06-mla.md)

### Partial RoPE and conversion to MLA {#partial-rope}

**Paper:** Ji et al., 2025 · [arXiv 2502.14837](https://arxiv.org/abs/2502.14837) (MHA2MLA) · code [JT-Ushio/MHA2MLA](https://github.com/JT-Ushio/MHA2MLA); Meng et al., 2025 · [arXiv 2502.07864](https://arxiv.org/abs/2502.07864) (TransMLA) · code [MuLabPKU/TransMLA](https://github.com/MuLabPKU/TransMLA)

**Phase:** post-training conversion plus fine-tuning

**Mechanism:** keep RoPE only on the dimensions that matter most for attention scores, and remove it from the rest. The position-free dimensions can then be compressed jointly with values into a latent (via SVD of the pretrained weights) and absorbed, as in MLA. MHA2MLA does this for MHA models; TransMLA converts GQA models into a form DeepSeek's MLA code paths can serve.

**Reported:** (checked against the papers' abstracts) MHA2MLA: Llama2-7B KV cache reduced by 92.19% with a 0.5% drop on LongBench, recovering with 0.3%–0.6% of the data. TransMLA: 93% of LLaMA-2-7B's KV cache compressed, 10.6× inference speedup at 8K context, after 6 billion tokens of fine-tuning.

**Breaks when:** the dimensions you strip of RoPE were carrying position the task needs; quality then depends on how much fine-tuning you can afford.

**Learn the base idea:** [K06 · Compress: Multi-head Latent Attention](../study/kv/06-mla.md)
