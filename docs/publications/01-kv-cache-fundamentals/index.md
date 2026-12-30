---
title: "Why LLM Inference Runs Out of GPU Memory: Understanding the KV Cache"
description: >-
  From transformer attention to autoregressive decoding, memory growth and GPU bandwidth, with the KV
  cache formula, worked examples, a deployment problem and runnable notebooks.
---

# Why LLM inference runs out of GPU memory

<p class="lede">Publication 01 of <a href="../index.html">AI Inference Engineering</a>: from transformer
attention to autoregressive decoding, memory growth and GPU bandwidth.</p>

[Download the PDF guide (12 pages)](guide.pdf){ .md-button .md-button--primary }

## 1. The model loads, then users arrive {#introduction}

Llama 3.1 70B needs about 141 GB for its weights in 16-bit form. A server with eight H100 GPUs has
640 GB, so it loads with plenty of room. The first 128K-token document works. So do the next few.
Around the eleventh, the server is full.

![GPU memory holding the weights, ten 128K requests and a 10% reserve; the eleventh request does not fit](diagrams/gpu-memory.svg)

The model hasn't changed. What grew is the **KV cache**: the notes a model keeps on every token of
every active request. Weights are a fixed cost, shared by everyone. The cache is a running cost,
and on this server four 128K requests already need more memory than the weights.

## 2. Attention in brief {#attention}

An LLM doesn't write a whole answer at once. It predicts one token (a word or part of a word), adds it to
the text, and predicts again. This is *autoregressive* generation.

![Tokens pass through every layer; each layer stores a key and value per token; the next token joins the text](diagrams/generation-loop.svg)

Most of a request is usually prompt. A 1,000-token system prompt, a 10,000-token document and a 100-token
question make 11,100 tokens. On Llama 3.1 70B that is already 3.4 GiB of cache before the first word of the
answer.

Each token is represented by a vector called an embedding. In every layer, learned matrices project the
token's vector three ways:

- **Query (Q):** what this token is looking for.
- **Key (K):** what this token can be matched on.
- **Value (V):** the information it hands over when it matches.

![A token becomes a query, key and value; scores become weights; weights mix the values](diagrams/attention-flow.svg)

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

Here $d$ is the length of each key vector. Generation uses *causal* attention: a token reads itself and
earlier tokens, never later ones.

![Causal mask over four tokens](diagrams/causal-mask.svg)

So new text can't change an old token's key or value. Once computed, they stay correct, and that is what
makes caching safe. [K00](../../study/kv/00-attention-and-transformers.md) works through attention by hand.

## 3. Without and with a cache {#without-and-with}

An LLM writes one token at a time. Without a cache, it processes the whole text again for each one. With a
cache, it computes K and V for the new token, appends them, and reads the rest.

![Without a cache each step recomputes everything; with one it computes a single token](diagrams/with-without-cache.svg)

For a prompt of $P$ tokens and $N$ new tokens, each layer computes $NP + N(N-1)/2$ key/value pairs without
a cache and $P + N - 1$ with one. For 1,000 and 1,000, that is 1,499,500 against 1,999: 750 times fewer.

This runnable example does one attention head both ways:

```python
import numpy as np

rng = np.random.default_rng(0)
d = 16
X = rng.normal(size=(6, d))                 # 6 tokens
Wq, Wk, Wv = rng.normal(size=(3, d, d))     # projection matrices

def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

# Without a cache: process all tokens together, with a causal mask
scores = (X @ Wq) @ (X @ Wk).T / np.sqrt(d)
scores[np.triu_indices(6, 1)] = -np.inf
full = softmax(scores) @ (X @ Wv)

# With a cache: one token at a time, appending one K and one V
K = V = np.empty((0, d))
out = []
for x in X:
    K = np.vstack([K, x @ Wk])
    V = np.vstack([V, x @ Wv])
    out.append(softmax(K @ (x @ Wq) / np.sqrt(d)) @ V)

print(np.allclose(full, out))   # True
```

### Measured on a CPU {#measured}

[Notebook 04](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/04_cached_vs_uncached_decoding.ipynb)
times both on a small model, starting from a 64-token prompt. The tokens are identical each time.

| New tokens | No cache | KV cache | Speedup |
|---:|---:|---:|---:|
| 64 | 0.34 s | 0.16 s | 2.1× |
| 128 | 0.80 s | 0.31 s | 2.6× |
| 256 | 2.17 s | 0.70 s | 3.1× |
| 512 | 7.52 s | 1.29 s | 5.8× |

*Measured on one laptop: AMD Ryzen 7 5800U, 8 threads, PyTorch 2.13 on CPU, medians of three runs, a
3.5M-parameter model with random weights. Expect different times on your machine. This says nothing about
GPU speed.*

The cache removes repeated computation. It does not remove attention over the past: each new token still
reads every stored key and value.

## 4. Prefill and decode {#prefill-and-decode}

![Prefill fills the cache; decode reads it and adds one entry per step](diagrams/prefill-decode.svg)

**Prefill** sends all prompt tokens through together, fills the cache and gives the first new token. It is
usually limited by compute. **Decode** produces one token per step. It is often limited by memory bandwidth.

Tensor shapes in one layer of Llama 3.1 8B, for a 1,000-token prompt, as (batch, heads, tokens, head size):

| Tensor | Prefill | First decode step |
|---|---|---|
| Query | (1, 32, 1000, 128) | (1, 32, 1, 128) |
| New key, and new value | (1, 8, 1000, 128) | (1, 8, 1, 128) |
| Cached key, and cached value | (1, 8, 1000, 128) | (1, 8, 1001, 128) |

**Time to First Token (TTFT)** is queueing plus prefill, so long prompts raise it. **Inter-Token Latency
(ITL)** is the gap between later tokens, so a large cache raises it. The
[metrics page](../../study/kv/metrics.md) animates both.

## 5. The memory formula {#formula}

One head stores $D$ numbers for the key and $D$ for the value. Multiply by the heads in a layer, the layers
and the bytes per number to get one token. Then multiply by tokens and by requests:

$$\text{KV bytes} = 2 \times B \times S \times L \times H \times D \times P$$

| Symbol | Meaning | Where it comes from |
|---|---|---|
| 2 | One key and one value | Always 2 in standard attention |
| B | Requests running at once | Your traffic |
| S | Tokens per request | Prompt plus answer so far |
| L | Layers | `num_hidden_layers` |
| H | Key/value heads per layer | `num_key_value_heads` |
| D | Numbers per head | Often hidden size ÷ query heads |
| P | Bytes per number | 2 for 16-bit formats, 1 for 8-bit |

| Model | One token | 8K request | 32K request | 128K request |
|---|---|---:|---:|---:|
| Llama 3.1 70B | 2 × 80 × 8 × 128 × 2 = 320 KiB | 2.5 GiB | 10 GiB | 40 GiB |
| Llama 3.1 8B | 2 × 32 × 8 × 128 × 2 = 128 KiB | 1 GiB | 4 GiB | 16 GiB |

Llama 3 8B has the same cache size per token as Llama 3.1 8B, but its context stops at 8K.

!!! warning "Count key/value heads, not query heads"
    Llama 3.1 70B has 64 query heads that share 8 key/value heads. This is grouped-query attention (GQA).
    Using 64 in the formula would give 320 GiB for a 128K request, eight times too much.

### Growth with context and batch size {#growth}

![Cache per request doubles with context length for both models](diagrams/context-growth.svg)

Requests multiply it again. For Llama 3.1 70B:

| Running at once | 8K each | 32K each | 128K each |
|---|---:|---:|---:|
| 1 request | 2.5 GiB | 10 GiB | 40 GiB |
| 4 requests | 10 GiB | 40 GiB | 160 GiB |
| 16 requests | 40 GiB | 160 GiB | **640 GiB** |
| 64 requests | 160 GiB | **640 GiB** | **2,560 GiB** |

Bold cells are more than eight H100s can hold after the weights and a 10% reserve, about 435 GB.

## 6. Capacity and bandwidth {#two-limits}

The cache also has to be read. In a simple model of decode, every step reads the weights once and the cache
of every active request. Eight H100s read at most 26.8 TB per second, so one step for the 70B model takes at
least this long:

![5.3 ms for weights only, 21.3 ms with ten 128K caches, 0.6 ms of arithmetic](diagrams/capacity-bandwidth.svg)

Every user's next token takes four times longer, and the arithmetic needs only 0.6 ms. A GPU with more
compute and the same memory speed wouldn't help.

| | Capacity limit | Bandwidth limit |
|---|---|---|
| Cause | The cache doesn't fit | It fits, but reading it is slow |
| Symptom | Requests wait or get evicted | ITL rises with context or batch |
| Measure | Peak KV memory | ITL as the cache grows |
| GPU spec | GB of memory | TB per second |
| Can help | Paging, offloading | Smaller batches, fewer KV bytes read |

Paging makes room but reads the same bytes. An 8-bit cache helps both limits, if quality holds up on your
task. [K04](../../study/kv/04-why-decode-is-memory-bound.md) derives the bandwidth model.

## 7. Scenario: how many users fit? {#scenario}

You serve Llama 3.1 8B on one 80 GB GPU. The weights take 16 GB, and each request may use 8K tokens.

![80 GB split into 16 GB of weights, 56 GB of cache and 8 GB held back](diagrams/memory-budget.svg)

1. **Memory per request:** 128 KiB × 8,192 = 1 GiB, or 1.07 GB.
2. **Ceiling:** 80 − 16 = 64 GB free, and 64 ÷ 1.074 gives **59 requests**. The tempting answer, 64, mixes
   GB with GiB.
3. **Overhead:** the engine needs working buffers, and memory is handed out in blocks that aren't always
   full. Holding back 10% leaves 56 GB, or **52 requests**. That 10% is a planning guess, not a rule.
4. **Context doubles to 16K:** each request needs 2 GiB, so the count halves to **29** at most, **26** with
   the reserve.
5. **Before you deploy, ask:**
    - How many bytes does one token need? Check whether the model uses GQA, MQA or MLA.
    - How long are real prompts and answers, not only on average?
    - How many requests must run at once, and at what cache precision?
    - Does the engine support paging and prefix caching?
    - Under real load, what are peak memory, TTFT and ITL for the slowest 5% of requests, and how often do
      requests wait or get evicted?

## 8. Where optimization acts {#optimization}

Once you know the formula, the long list of techniques gets easier to sort. Some shrink one of its terms. For a
model with the shape of Llama 3.1 70B, which uses GQA:

![Per token: MHA 2,560 KiB, GQA 320, MQA 40, MLA 90](diagrams/heads-compared.svg)

*Calculated. MLA uses DeepSeek-V2's ratios on this shape. The drawing shows 8 query heads; the real model
has 64.*

| Reduces | Technique | What to know |
|---|---|---|
| H, KV heads | [GQA, MQA](../../study/kv/05-mqa-gqa.md) | Built into the model |
| H × D, stored size | [MLA](../../study/kv/06-mla.md) | Built into the model |
| L, layers stored | [Cross-layer attention, YOCO](../../study/kv/07-layers-and-windows.md) | Built into the model |
| S, tokens kept | [Sliding window](../../study/kv/07-layers-and-windows.md), [eviction](../../sota/eviction.md) | Dropped tokens are gone |
| P, bytes per number | [FP8, INT8, 4-bit](../../study/kv/13-quantization.md) | Lossy, so check quality |

Others leave the formula alone and use the memory better. They keep every value exact:

| Technique | What it changes |
|---|---|
| [PagedAttention](../../study/kv/09-fragmentation-and-paging.md) | Less reserved but empty space |
| [Prefix caching](../../study/kv/10-prefix-caching.md) | One stored copy of a shared prompt |
| [CPU offloading](../../study/kv/15-offloading-and-tiers.md) | Moves idle caches off the GPU |

## 9. Run it yourself {#practice}

| Notebook | What it does |
|---|---|
| [04 Cached vs uncached decoding](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/04_cached_vs_uncached_decoding.ipynb) | Builds both, checks the tokens match, times them, varies context and batch size |
| [05 KV cache memory calculator](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/05_kv_cache_memory_calculator.ipynb) | Sizes the cache for real models |
| [12 Prefill vs decode](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/12_prefill_vs_decode.ipynb) | Shows which limit each phase hits |

The [calculators](../../lab/tools.md) do the same sums in your browser.

## 10. Key takeaways {#takeaways}

- The cache trades memory for computation. The output stays the same.
- It grows with every token of every active request.
- Count key/value heads, not query heads.
- Capacity and bandwidth are separate limits with different fixes.
- Calculate first, then measure on your own workload.

**Next, Publication 02:** Architectural KV Cache Optimization: MHA vs MQA vs GQA vs MLA.

## Where the numbers come from {#evidence}

| Kind | In this publication |
|---|---|
| Established math | The attention equation, the pair counts, the memory formula |
| Calculated by us | GPU memory, request counts and step times, from model shapes and datasheet peaks |
| Measured by us | The CPU timings in section 3 |
| Reported by authors | Results in the table below; we have not reproduced them |

GPU figures use the [H100 SXM datasheet](https://www.nvidia.com/en-us/data-center/h100/): 80 GB, 3.35 TB/s,
and 989 TFLOP/s for dense 16-bit work (half of the listed figure, which assumes sparsity).

## References

| Paper | Problem | Contribution, as reported | Limits to keep in mind | Code |
|---|---|---|---|---|
| Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017 | Recurrent translation models train slowly | The Transformer, built on attention alone | About translation and training, not LLM serving | [tensor2tensor](https://github.com/tensorflow/tensor2tensor) |
| Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102), MLSys 2023 | Low-latency inference for very large models | A cost model for partitioning; 29 ms per token at low batch size on PaLM 540B | TPU v4 and 2,048-token context | None linked by the paper's abstract |
| Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245), EMNLP 2023 | One shared K/V head is fast but can hurt quality | Groups of query heads share K/V heads; quality close to multi-head attention at near multi-query speed | Results are for the models the authors converted | None linked by the paper's abstract |
| Kwon et al., [PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023 | Cache memory wasted by fragmentation and duplication | Paged cache blocks; 2–4× throughput over the systems compared at the same latency | Doesn't shrink the bytes per token; baselines are from 2023 | [vLLM](https://github.com/vllm-project/vllm) |
| Llama Team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), 2024 | Openly released foundation models | Models up to 405B parameters with context up to 128K | A technical report, not a serving study | [llama-models](https://github.com/meta-llama/llama-models) |

**Further reading:** NVIDIA, [Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
(2023, updated 2025); Modular, [KV cache compression](https://handbook.modular.com/inference-optimization/kv-cache-compression/);
[I/O for LLM inference: a survey of storage and memory bottlenecks](https://link.springer.com/article/10.1007/s10462-026-11651-1)
(Artificial Intelligence Review, 2026).
