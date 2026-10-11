---
title: "Which KV cache method for which workload"
description: >-
  Eight deployment scenarios, from million-token single requests to edge devices and
  accuracy-critical reasoning, with the KV cache methods that fit, the ones to avoid, and the Part 1
  module where you practise each, plus a decision flowchart.
---

# Which method for which workload

<p class="lede">No KV method wins everywhere. The right one depends on what you can change, what
you can't lose, and which resource runs out first. Here are eight common situations, what fits
each, and what to avoid.</p>

The recommendations follow §5 of the survey by Xu, Khaira and Singh
([arXiv 2603.20397](https://arxiv.org/abs/2603.20397)). The reasons are in our words, and each
method links to its card, where the figures its paper reports are checked against its abstract.
The flowchart at the end turns the eight sections into questions you can ask in order.
[K17 · Choosing a strategy](../study/kv/17-choosing-a-strategy.md) walks three workloads through
these boxes with numbers, and [K18 · Production runbook and capstone](../study/kv/18-production-runbook.md)
covers the knobs, metrics and incidents once one is running.

## S1 · One very long request (over a million tokens) {#s1}

**What the survey recommends.** Eviction and compression, or a combination of the two. From the
new-attention family, [Kimi Linear](new-attention.md#kimi-linear), which was built for
million-token contexts.

**Why.** With one request there is no batch to amortize anything over, and the cache of that one
request is the whole problem. Eviction ([SnapKV](eviction.md#snapkv),
[RocketKV](eviction.md#rocketkv), [KVzip](eviction.md#kvzip)) and quantization
([KVQuant](compression.md#kvquant), [KIVI](compression.md#kivi)) attack its size directly. A
hybrid model like Kimi Linear never builds most of that cache in the first place.

**Avoid.** Methods that only remove waste around the cache (paging alone): they don't shrink a
single request's cache. Pure offloading also struggles, because every decode step must read the
whole context back over the link.

**Practise it in.** [K12 · Evict and select tokens](../study/kv/12-eviction.md) and [K13 · Quantize the cache](../study/kv/13-quantization.md).

## S2 · You can't change the model {#s2}

**What the survey recommends.** Eviction and compression that need no fine-tuning:
[Ada-KV](eviction.md#ada-kv), [SnapKV](eviction.md#snapkv) and, if you'd rather quantize than
drop tokens, [KIVI](compression.md#kivi), a tuning-free 2-bit method.

**Why.** These are plug-in methods. They read attention or the cache values of the model you
have and act on them; the weights stay as they are.

**Avoid.** The new-attention family ([linear](new-attention.md#linear-attention),
[log-linear](new-attention.md#log-linear), [local linear](new-attention.md#local-linear),
[Kimi Linear](new-attention.md#kimi-linear)). Each is a different architecture and needs
training, which is exactly what you can't do.

**Practise it in.** [K12 · Evict and select tokens](../study/kv/12-eviction.md) and [K13 · Quantize the cache](../study/kv/13-quantization.md).

## S3 · High-throughput serving {#s3}

**What the survey recommends.** Hybrid memory, above all [PagedAttention](hybrid-memory.md#pagedattention)
(vLLM), which exists to fit more requests in a batch. [Oneiros](hybrid-memory.md#oneiros) for
multi-tenant serving. [ShadowKV](combination.md#shadowkv), which combines low rank with
offloading. On a single GPU, [FlexGen](combination.md#flexgen) and
[Q-Hitter](combination.md#q-hitter).

**Why.** Throughput is batch size, and batch size is limited by how many caches fit. Paging
removes the waste between them; offloading and low rank make each one smaller on the GPU.

**Avoid.** Anything that makes a single request faster at the expense of memory per request.
Watch per-step overheads too: an extra dequantization or transfer per token is multiplied by the
batch.

**Practise it in.** [K09 · Fragmentation and paged KV](../study/kv/09-fragmentation-and-paging.md) and
[K11 · When blocks run out: scheduling under KV pressure](../study/kv/11-cache-pressure.md).

## S4 · Edge and memory-limited devices {#s4}

**What the survey recommends.** Eviction and compression again. InfiniPot (§3.1 of the survey,
not carded here), designed for a fixed on-device memory budget, and
[TailorKV](combination.md#tailorkv), which serves a 128K-context 8B model on one consumer GPU.

**Why.** On a phone or a single consumer card, memory is a hard wall, and there is often no
fast second tier to spill into. The only lever left is storing less.

**Avoid.** Most hybrid-memory systems. They assume data-centre hardware: plenty of host memory,
fast CPU–GPU links ([Oneiros](hybrid-memory.md#oneiros) needs a coherent superchip link), or
computational SSDs ([INF2](hybrid-memory.md#inf2)).

**Practise it in.** [K13 · Quantize the cache](../study/kv/13-quantization.md) and [K14 · Low rank and merging](../study/kv/14-low-rank-and-merging.md).

## S5 · Multi-turn conversations {#s5}

**What the survey recommends.** Methods built to keep later turns answerable: RocketKV's
multi-turn variant (it keeps all tokens and limits only per-turn selection),
[KVzip](eviction.md#kvzip) (query-agnostic, so one compressed cache serves any later question),
and [ShadowKV](combination.md#shadowkv).

**Why.** A conversation asks its questions one at a time. A method that picks tokens using this
turn's question will throw away what the next turn asks about.

**Avoid.** Permanent eviction keyed to the current question ([H2O](eviction.md#h2o) and its
relatives). Also avoid high-latency batch engines such as [FlexGen](combination.md#flexgen): a
person is waiting for each reply.

**Practise it in.** [K10 · Reuse across requests: prefix caching](../study/kv/10-prefix-caching.md) and
[K16 · KV across machines](../study/kv/16-kv-across-machines.md).

## S6 · Prefill-heavy workloads {#s6}

**What the survey recommends.** [NACL](eviction.md#nacl), which evicts once during encoding
instead of step by step. HashEvict (§3.1 of the survey, not carded here), which decides before
computing attention. If time to first token is the bottleneck, [LayerKV](hybrid-memory.md#layerkv)
or [MiniCache](compression.md#minicache). [CLO](hybrid-memory.md#clo) also fits, since it
prefills in parallel and prefetches sparsely afterwards.

**Why.** When prompts are long and answers short, the work and the waiting happen before the
first token. A method that adds cost to every decode step barely helps; one that makes prefill
cheaper, or stops long prompts from queueing for memory, does.

**Avoid.** Methods whose savings are all in decode (per-step selection such as
[Quest](eviction.md#quest)): with few output tokens there is little to save.

**Practise it in.** [K11 · When blocks run out: scheduling under KV pressure](../study/kv/11-cache-pressure.md) and
[K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md).

## S7 · Accuracy-critical reasoning {#s7}

**What the survey recommends.** Hybrid memory such as [PagedAttention](hybrid-memory.md#pagedattention),
which changes where the cache lives and not what it contains, so results stay exact.

**Why.** Long reasoning chains depend on details from far back, and a small error early can
derail every step after it. Lossless methods give you capacity without that risk.

**Avoid.** Eviction and compression, which trade accuracy for memory by design. Linear and
log-linear attention also tend to fall behind full attention on hard reasoning.

**Practise it in.** [K09 · Fragmentation and paged KV](../study/kv/09-fragmentation-and-paging.md), [K10 · Reuse across requests: prefix caching](../study/kv/10-prefix-caching.md)
and [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md).

## S8 · Hardware-specific constraints {#s8}

**What the survey recommends.** With very fast CPU–GPU links (Grace Hopper class),
[Oneiros](hybrid-memory.md#oneiros) and [CLO](hybrid-memory.md#clo). With computational SSDs,
[INF2](hybrid-memory.md#inf2). For a small GPU plus large host memory and disk,
[FlexGen](combination.md#flexgen).

**Why.** These systems are designed around one piece of hardware. Where it exists, they turn a
resource that usually sits idle (link bandwidth, storage-side compute, host memory) into cache
capacity.

**Avoid.** Running them where that hardware is missing. The design that wins on a coherent
superchip link becomes transfer-bound over ordinary PCIe.

**Practise it in.** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md).

## Decide in order {#decide}

Ask the questions top to bottom. A "yes" to retraining doesn't end the walk: the model you train
still has to be served, so continue down the "no" path for serving.
For the arithmetic behind each question (the 10-step triage, the order of reach and the three tiers
of cost), see [K17](../study/kv/17-choosing-a-strategy.md#work-it-by-hand).

```mermaid
flowchart TD
    Q1{"Can you retrain or fine-tune the model?"}
    Q1 -->|yes| NA["New attention: GQA, MLA, cross-layer, linear hybrids (K05–K08)"]
    Q1 -->|no| Q2
    NA -.->|then, to serve it| Q2
    Q2{"Is accuracy critical?"}
    Q2 -->|yes| LL["Lossless only: paging, prefix reuse, tiers (K09–K11, K15)"]
    Q2 -->|no| Q3
    Q3{"Is the context bigger than HBM?"}
    Q3 -->|yes| TQ["Tiers (K15) plus eviction or quantization (K12–K13)"]
    Q3 -->|no| Q4
    Q4{"Do many requests share a prefix?"}
    Q4 -->|yes| PR["Prefix caching and cache-aware routing (K10, K16)"]
    Q4 -->|no| Q5
    Q5{"Is decode bound by reading the cache?"}
    Q5 -->|yes| QS["Quantize (K13), select per step (K12), or low rank (K14)"]
    Q5 -->|no| PS["Paged KV and scheduling are enough (K09, K11)"]
```
