---
title: "KV research: a map of KV cache methods"
description: >-
  KV cache research sorted two ways: the five directions of Xu, Khaira and Singh (eviction,
  compression, hybrid memory, new attention, combinations) and the token/model/system levels of
  Li et al., cross-walked to the Part 1 modules, plus recent papers to read next.
---

# KV research

<p class="lede">KV cache research sorted two ways. Use the first to ask <em>what does this method
give up?</em> and the second to ask <em>where in the stack does it live?</em></p>

Each method below has a card on its direction page: the paper, the phase it acts in, the
mechanism in a few lines, the figures its abstract reports, the case where it breaks, and the
Part 1 module that teaches the base idea. Modules that aren't published yet are marked "coming
soon". For our own runnable rebuilds of eight of these ideas, see
[Implementations (S01–S08)](techniques.md). For the rest of the serving stack (speculative
decoding, kernels, parallelism), see the [whole-stack landscape](landscape.md).

## Five directions (Xu et al., 2026) {#five-directions}

Xu, Khaira and Singh, [KV Cache Optimization Strategies for Scalable and Efficient LLM
Inference](https://arxiv.org/abs/2603.20397) (§2.4, Table 1), sort methods by what they change.
The table below is our summary of their comparison.

| Direction | What it optimizes | What it trades away | Representative methods | Good for |
|---|---|---|---|---|
| [1 · Eviction and selection](eviction.md) | Cache size and decode latency | Accuracy: a dropped token is gone | [H2O](eviction.md#h2o), [SnapKV](eviction.md#snapkv), [NACL](eviction.md#nacl), [RocketKV](eviction.md#rocketkv), [KVzip](eviction.md#kvzip), [Ada-KV](eviction.md#ada-kv) | One long request, edge devices, models you can't change |
| [2 · Compression](compression.md) | Bytes per token, so more tokens or a bigger batch | Some accuracy, plus the work of dequantizing or reconstructing | [KIVI](compression.md#kivi), [KVQuant](compression.md#kvquant), [Palu](compression.md#palu), [MiniCache](compression.md#minicache) | Bandwidth-bound decode, edge devices, very long contexts |
| [3 · Hybrid memory](hybrid-memory.md) | Time to first token and system efficiency, with exact results | Hardware (host memory, fast links, special SSDs) and system complexity | [PagedAttention](hybrid-memory.md#pagedattention), [InfiniGen](hybrid-memory.md#infinigen), [LayerKV](hybrid-memory.md#layerkv), [INF2](hybrid-memory.md#inf2), [KVPR](hybrid-memory.md#kvpr), [Oneiros](hybrid-memory.md#oneiros), [CLO](hybrid-memory.md#clo) | High-throughput serving, multi-tenant data centres |
| [4 · New attention](new-attention.md) | The cost of attention itself, and so speed | Retraining, and accuracy on some tasks | [Linear](new-attention.md#linear-attention), [log-linear](new-attention.md#log-linear), [local linear](new-attention.md#local-linear), [Kimi Linear](new-attention.md#kimi-linear) | Agentic and long-horizon work |
| [5 · Combinations](combination.md) | A balance of throughput and latency | Design and tuning complexity | [FlexGen](combination.md#flexgen), [Q-Hitter](combination.md#q-hitter), [ShadowKV](combination.md#shadowkv), [TailorKV](combination.md#tailorkv) | Consumer GPUs, mixed workloads |

The survey's new-attention row lists only the linear family. We also card the softmax variants
that shrink the cache (MQA/GQA, MLA, CLA, YOCO) on the same page, since Part 1 teaches them first.

The timeline below puts the same five directions on a time axis. Each box is a paper cited on
this site, dated by its first arXiv version, with one line on what it does to the cache. Until
2023 the work changed the model; since 2024 all five directions move at once.

![KV cache evolution, 2019 to 2026: the five directions as swim lanes](../assets/excalidraw/kv_cache_evolution.svg){ .excalidraw }

## Three levels (awesome-kv-cache-management / Li et al. survey arXiv 2412.19442) {#three-levels}

Li et al., [A Survey on Large Language Model Acceleration based on KV Cache
Management](https://arxiv.org/abs/2412.19442), and its paper list
[awesome-kv-cache-management](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management) sort
methods by the layer of the stack they touch.

| Level | Branches | What changes |
|---|---|---|
| Token-level | selection, budget allocation, merging, quantization, low-rank | Which tokens are kept, and how each is stored. The model and the engine stay as they are. |
| Model-level | grouping and sharing, architecture alteration, non-transformer | The attention design, so the model has to be trained or adapted. |
| System-level | memory management, scheduling, hardware-aware design | Where the cache lives and when it moves. The numbers stay exact. |

## Cross-walk {#cross-walk}

Rows are the five directions; columns are the three levels. Each cell lists the carded methods,
then the Part 1 module that teaches the base idea. An empty cell means no carded method sits
there.

| | Token-level | Model-level | System-level |
|---|---|---|---|
| **Eviction and selection** | Selection: [StreamingLLM](eviction.md#streamingllm), [H2O](eviction.md#h2o), [SnapKV](eviction.md#snapkv), [Quest](eviction.md#quest), [NACL](eviction.md#nacl), [KVzip](eviction.md#kvzip), [RocketKV](eviction.md#rocketkv). Budget allocation: [Ada-KV](eviction.md#ada-kv), [PyramidKV](eviction.md#pyramidkv). Module K12 | — | — |
| **Compression** | Quantization: [KIVI](compression.md#kivi), [KVQuant](compression.md#kvquant), [TurboQuant](compression.md#turboquant) (K13). Low rank: [Palu](compression.md#palu); merging: [MiniCache](compression.md#minicache) (K14) | — | — |
| **Hybrid memory** | — | — | Memory management: [PagedAttention](hybrid-memory.md#pagedattention) (K09, K11). Offloading and scheduling: [InfiniGen](hybrid-memory.md#infinigen), [LayerKV](hybrid-memory.md#layerkv), [KVPR](hybrid-memory.md#kvpr), [CLO](hybrid-memory.md#clo), [Oneiros](hybrid-memory.md#oneiros), [INF2](hybrid-memory.md#inf2) (K15). Reuse across requests and machines: [Mooncake](hybrid-memory.md#mooncake), [LMCache](hybrid-memory.md#lmcache) (K10, K16) |
| **New attention** | — | Grouping and sharing: [MQA/GQA](new-attention.md#gqa) (K05), [MLA](new-attention.md#mla), [decoupled RoPE](new-attention.md#decoupled-rope), [partial RoPE](new-attention.md#partial-rope) (K06), [CLA](new-attention.md#cla), [YOCO](new-attention.md#yoco), [NoPE + RoPE](new-attention.md#nope-rope) (K07). Non-transformer: [linear](new-attention.md#linear-attention), [log-linear](new-attention.md#log-linear), [local linear](new-attention.md#local-linear), [Kimi Linear](new-attention.md#kimi-linear) (K08) | — |
| **Combinations** | [Q-Hitter](combination.md#q-hitter) (selection + quantization, K12–K13); the token half of [ShadowKV](combination.md#shadowkv) (low rank, K14) and [TailorKV](combination.md#tailorkv) (quantization, K13) | — | [FlexGen](combination.md#flexgen) (placement + 4-bit, K15); the system half of ShadowKV and TailorKV (offloading, K15) |

Choosing among the cells for a workload is the subject of [K17 · Choosing a strategy](../study/kv/17-choosing-a-strategy.md),
and operating the result is [K18 · Production runbook and capstone](../study/kv/18-production-runbook.md). Both draw
on [Which method for which workload](scenarios.md).

**The two taxonomies disagree on PagedAttention.** The survey files it under hybrid memory, next
to systems that offload to CPU and SSD. Li et al. file it under system-level memory management,
next to allocators. Both readings are fair. PagedAttention's main job is allocation inside GPU
memory: blocks remove fragmentation and let requests share a prefix, which is memory management.
But the same block table is what makes the cache movable at all. Once the cache is a set of
fixed-size blocks, swapping a preempted request's blocks to host memory, or loading them from a
pool on another machine, is a table update plus a copy. The survey files it by what it enabled;
Li et al. file it by what it does on one GPU.

## How to read a reported number {#reading-numbers}

Every **Reported** line on the cards comes from the paper's own abstract, checked by us, and it
is the paper's claim, not our measurement.

- A speedup is a ratio against a named baseline, on named hardware, on named models. Change any
  of the three and the ratio changes. When the abstract doesn't name a baseline, the card says so.
- "Up to" means the best case the authors found. The typical case is smaller, and the paper's
  tables tell you how much smaller.
- Accuracy claims ("negligible loss", "near-lossless") hold on the paper's benchmarks. Your
  workload (long reasoning, exact recall, a different model) may disagree.
- Two papers' numbers are not comparable. Different baselines, models and hardware make "3×"
  next to "5×" meaningless. Our cards say "reported by" and never rank papers by their figures.

## Advanced papers (2025–2026) {#advanced}

Recent work that extends the carded methods. Each is checked against its arXiv abstract; none is
carded yet. The idea column is our one-line reading of the abstract.

| Paper | Direction | Level | The one idea that is new | Extends |
|---|---|---|---|---|
| [R-KV](https://arxiv.org/abs/2505.24133) (Cai et al., 2025) | Eviction | Token | Reasoning models write long, repetitive traces that attention-based compression breaks; target the redundant tokens instead | K12 |
| [CAKE](https://arxiv.org/abs/2503.12491) (Qin et al., 2025) | Eviction | Token | Slice the budget across layers by each layer's attention pattern in space and time, and evict with an indicator that tracks how a token's importance shifts | K12 |
| [Expected Attention](https://arxiv.org/abs/2510.00636) (Devoto et al., 2025) | Eviction | Token | Estimate in closed form how *future* queries will attend to each KV pair, from activation statistics, instead of reading past scores that FlashAttention never materializes; ships with the KVPress library | K12 |
| [CommVQ](https://arxiv.org/abs/2506.18879) (Li et al., 2025) | Compression | Token | Vector-quantize the cache with a codebook that commutes with RoPE, so decoding folds into attention as a matrix multiply | K13 |
| [KVTuner](https://arxiv.org/abs/2502.04420) (Li et al., 2025) | Compression | Token | Search offline for a key/value precision pair per layer, because layers differ in how much quantization error they tolerate and keys matter more than values | K13 |
| [xKV](https://arxiv.org/abs/2503.18893) (Chang et al., 2025) | Compression | Token | The dominant singular vectors of KV align across layers, so a group of layers can share one low-rank subspace after training | K14 |
| [KVFlow](https://arxiv.org/abs/2507.07400) (Pan et al., 2025) | Hybrid memory | System | For agent workflows, replace LRU with eviction by "steps until this agent runs again", and prefetch the next agent's prefix from CPU in the background | K10 |
| [RetroInfer](https://arxiv.org/abs/2505.02922) (Chen et al., 2025) | Combination | System | Treat the offloaded cache as a vector database: an attention-aware index finds the tokens a query needs, and a GPU–CPU buffer manager moves them | K15 |
| [SpeCache](https://arxiv.org/abs/2503.16163) (Jie et al., 2025) | Combination | System | Keep a low-bit copy of the cache on the GPU to rank tokens, keep the full cache on the CPU, and speculatively prefetch what the next token will need | K15 |
| [Tensor Product Attention](https://arxiv.org/abs/2501.06425) (Zhang et al., 2025) | New attention | Model | Factor queries, keys and values into contextual low-rank tensor products that work with RoPE, a rival to MLA for small caches | K06 |
| [Native Sparse Attention](https://arxiv.org/abs/2502.11089) (Yuan et al., 2025) | New attention | Model | Train sparsity in from the start: compressed coarse tokens plus selected fine tokens, with kernels shaped for the hardware | K12 |

## Keep up {#keep-up}

- [awesome-kv-cache-management](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management): the
  paper list behind the three-level taxonomy, updated as papers appear.
- [The kvcache.ai blog](https://kvcache.ai/blog/): the Mooncake and KTransformers team on running
  KV caches in production (budgets, SSD tiers, serving hybrid-attention models).
- The arXiv listing query `cat:cs.LG AND abs:"KV cache"`, run at
  [arxiv.org/search/advanced](https://arxiv.org/search/advanced) or through the arXiv API, sorted
  by submission date.
