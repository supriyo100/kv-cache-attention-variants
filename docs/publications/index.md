---
title: Publications
description: >-
  AI Inference Engineering: a series of downloadable guides on LLM inference, each with an article,
  runnable notebooks and checked references.
---

# AI Inference Engineering

<p class="lede">Understanding, implementing and optimizing LLM systems. Each publication is a short
PDF guide with an article, notebooks you can run on a CPU, and checked references.</p>

## 01 · KV cache fundamentals

**Why LLM Inference Runs Out of GPU Memory: Understanding the KV Cache.** What the cache stores, how
to calculate its size, and how to tell a capacity problem from a bandwidth problem.

| Format | Open it |
|---|---|
| PDF guide, 10 pages | [Download the guide](01-kv-cache-fundamentals/guide.pdf) |
| Article | [Read it here](01-kv-cache-fundamentals/index.md) |
| Notebooks | [04 Cached vs uncached](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/04_cached_vs_uncached_decoding.ipynb), [05 Memory calculator](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/05_kv_cache_memory_calculator.ipynb), [12 Prefill vs decode](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/12_prefill_vs_decode.ipynb) |
| Interactive | [Calculators and simulators](../lab/tools.md) |
| References | [Papers behind this guide](01-kv-cache-fundamentals/index.md#references) |

## Next

**02 · Architectural KV cache optimization:** MHA vs MQA vs GQA vs MLA. Until it is out, the course
covers the same ideas in [K05](../study/kv/05-mqa-gqa.md) and [K06](../study/kv/06-mla.md).

## How to read the numbers

Every guide labels where a figure comes from: *calculated* from model shapes and datasheets,
*measured* by a notebook in this repository, or *reported* by a paper's authors. Calculated figures
are best cases, not benchmarks.
