---
title: The path of one request
description: >-
  A twelve-step route through LLM inference engineering that follows one request from arrival
  to its last token, introducing each technique at the moment it becomes the bottleneck.
---

# The path of one request

!!! info "Part 2 preview"
    This track is being rebuilt as Part 2 · Inference. To learn the KV cache properly first, start [Part 1](../study/kv/index.md).

<p class="lede">Twelve steps, one request. We follow a chat request from the moment it reaches the
server to the moment its memory is returned, and stop at each place where something becomes the
bottleneck. Each stop explains why the obvious fix fails, what the field does instead, and what
that costs.</p>

## Why this order

Inference techniques are usually taught as a catalogue: here is GQA, here is PagedAttention,
here is FlashAttention. A catalogue hides the dependency chain. You cannot see why paging is
needed until you know the cache grows one token at a time to an unknown final length. You
cannot see why decode is slow until you have computed its arithmetic intensity. So the steps
build on each other:

```mermaid
flowchart LR
  A[1 Request] --> B[2 Prefill vs decode]
  B --> C[3 Attention cost]
  C --> D[4 KV cache]
  D --> E[5 MHA/GQA/MLA]
  D --> F[6 Fragmentation]
  F --> G[7 Paged KV]
  G --> H[8 Prefix sharing]
  G --> I[9 Scheduling]
  C --> J[10 FlashAttention]
  E --> K[11 Long context]
  I --> K
  J --> K
  K --> L[12 Scaling out]
```

## Six layers, six different questions

Most confusion about inference comes from mixing layers. "PagedAttention makes attention
faster" and "FlashAttention saves KV memory" are both wrong for the same reason: each technique
answers one question at one layer. Every page here names the layer it works on.

| Layer | The question it answers | Techniques | Step |
|---|---|---|---|
| Model architecture | How much KV must exist per token? | MHA, MQA, GQA, MLA, sliding window, hybrid SSM | [4](04-kv-cache.md), [5](05-attention-variants.md) |
| Cache management | Where does that KV physically live? | Paged KV, block tables, block size | [6](06-fragmentation.md), [7](07-paged-kv.md) |
| Cache sharing | Can requests reuse each other's KV? | Prefix caching, radix trees, copy-on-write | [8](08-prefix-sharing.md) |
| Scheduling | Which requests run this iteration? | Continuous batching, chunked prefill, preemption | [9](09-scheduling.md) |
| Kernel | How efficiently is attention computed? | FlashAttention, split-KV decoding, fused kernels | [10](10-flashattention.md) |
| Hardware and network | What is the GPU actually waiting on? | HBM bandwidth, tensor cores, NVLink, InfiniBand | [2](02-prefill-and-decode.md), [12](12-scaling-out.md) |

## Which steps Part 1 covers in depth

Steps 4 to 8 are short versions of Part 1 modules. Read them here to keep the thread, or follow the
link for the worked examples, exercises and production settings.

| Step | In Part 1 |
|---|---|
| [4. The KV cache](04-kv-cache.md) | [K01](../study/kv/01-decoding-without-a-cache.md) to [K04](../study/kv/04-why-decode-is-memory-bound.md) |
| [5. MHA, MQA, GQA, MLA](05-attention-variants.md) | [K05](../study/kv/05-mqa-gqa.md) and [K06](../study/kv/06-mla.md) |
| [6. Fragmentation](06-fragmentation.md), [7. Paged KV](07-paged-kv.md) | [K09](../study/kv/09-fragmentation-and-paging.md) |
| [8. Prefix sharing](08-prefix-sharing.md) | [K10](../study/kv/10-prefix-caching.md) |

## The template every step follows

Each page answers the same questions in the same order, so you can skip to what you need.

1. **Problem.** What breaks, with numbers.
2. **Naive solution, and why it fails.** The obvious fix, and the specific reason it falls short.
3. **Core idea.** One paragraph.
4. **Math.** The derivation, with every variable defined.
5. **System design.** Where it sits in a serving engine, with a figure.
6. **Implementation.** A small, tested reference in `inference_lab`.
7. **Experiment.** A run of that code, labelled measured, theoretical or expected trend.
8. **Trade-offs and failure modes.** What it costs, and when it hurts.
9. **Production notes and state of the art.** What vLLM, SGLang, TensorRT-LLM and current
   models actually do.
10. **Questions.** Ones that test understanding, not recall.
11. **Sources.** Papers and repositories, and what each one contributed.

## Notation used throughout

| Symbol | Meaning | Llama-3-8B |
|---|---|---|
| $L$ | transformer layers | 32 |
| $d$ | model (hidden) width | 4096 |
| $H_q$ | query heads | 32 |
| $H_{kv}$ | key/value heads | 8 |
| $d_h$ | head dimension | 128 |
| $T$ | tokens in context (prompt + generated so far) | — |
| $B$ | sequences in the running batch | — |
| $s$ | bytes per element (2 for BF16, 1 for FP8) | 2 |
| $P$ | parameters (active parameters $P_a$ for MoE) | $8.0\times10^9$ |
| $\beta$ | HBM bandwidth, bytes/s | H100: $3.35\times10^{12}$ |
| $\pi$ | peak dense matmul throughput, FLOP/s | H100 BF16: $9.89\times10^{14}$ |

Hardware figures are NVIDIA datasheet peaks (dense, no sparsity). They are upper bounds that
real kernels approach but never reach.
