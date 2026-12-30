# LLM Inference Engineering: Attention & KV-Cache Optimization

## Course purpose

A practical, research-backed learning series that explains how Transformer attention behaves during inference, why KV-cache memory becomes a bottleneck, and how modern systems reduce memory use or improve serving efficiency.

The course connects four levels of understanding:

1. **Mathematics** — attention, tensor shapes, memory formulas, complexity.
2. **Model architecture** — MHA, MQA, GQA, MLA, sliding-window and hybrid attention.
3. **Inference systems** — KV-cache allocation, paging, prefix reuse, quantization, eviction and offloading.
4. **Engineering practice** — implement small examples, inspect real inference engines, benchmark and explain trade-offs.

The intended audience is ML engineers, AI engineers and developers moving into LLM inference / systems engineering. The course should be approachable without hiding the technical details.

## Learning outcomes

By the end, learners should be able to:

- Explain the Transformer attention operation and the roles of Q, K and V.
- Trace prefill and autoregressive decode, including KV-cache creation and reuse.
- Calculate approximate KV-cache memory for a model, context length, batch size and precision.
- Distinguish memory capacity, memory bandwidth, compute and allocation bottlenecks.
- Explain the differences between MHA, MQA, GQA, MLA and other attention variants.
- Compare paging, prefix caching, quantization, eviction, compression and offloading.
- Read KV-cache research papers and identify the assumptions behind reported results.
- Benchmark inference changes using latency, throughput, memory and quality metrics.
- Make workload-aware optimization choices rather than treating one technique as universally best.

## Teaching and publishing format

Each module should have:

- **Article:** A self-contained LinkedIn article with a practical opening problem, clear explanation, diagrams, equations, trade-offs and a concise takeaway.
- **Notebook:** Reproducible code or calculations that demonstrate the key concept.
- **Visuals:** Original diagrams created for this course. Do not reuse copyrighted paper figures or third-party diagrams without permission. Cite research and documentation when ideas or claims are discussed.
- **Paper reading:** A small set of foundational and recent papers, with a short explanation of what each contributes.
- **Implementation note:** Where relevant, connect the concept to libraries or inference engines such as Hugging Face Transformers, vLLM or SGLang. Verify version-specific behavior before publishing.
- **Evaluation:** A short exercise, experiment or set of questions to check understanding.

Recommended article rhythm:

1. Start with a concrete engineering question or deployment scenario.
2. Explain the underlying mechanism before introducing optimization names.
3. Show a diagram or small worked example.
4. Derive the important equation and define every variable.
5. Explain what the technique improves and what it does not improve.
6. Discuss limitations and workload suitability.
7. End with a practical takeaway and a pointer to the next module.

## Course roadmap

### Module 00 — Orientation: The LLM inference problem

**Core question:** What actually happens between submitting a prompt and receiving generated tokens?

Topics:
- Model weights versus runtime memory.
- High-level inference request lifecycle.
- Prefill and decode at a glance.
- TTFT, inter-token latency, throughput and concurrency.
- Why inference is a systems problem, not only a model problem.

Deliverables:
- Course map and glossary.
- A simple inference lifecycle diagram.
- Notebook: estimate model-weight memory from parameter count and precision.

### Module 01 — KV Cache Fundamentals

**Core question:** Why does inference memory grow with context length?

Topics:
- Transformer block and self-attention refresher.
- Q, K and V projections: shapes and purpose.
- Scaled dot-product attention.
- Causal masking and autoregressive generation.
- Prefill: processing prompt tokens and populating the cache.
- Decode: calculating the new token's Q/K/V and reusing historical K/V.
- What is cached, where it is stored, and why it persists across decode steps.
- KV-cache memory formula:

  `M_KV = 2 × B × S × L × H_kv × D × P`

  where `B` is active sequences, `S` cached tokens, `L` cache-bearing layers, `H_kv` KV heads, `D` head dimension and `P` bytes per element.
- Memory growth with context length and concurrency.
- Capacity versus bandwidth bottlenecks.
- MHA example and GQA-based model example; clarify that model architecture changes the number of KV heads.
- Practical limits: runtime buffers, activations, allocator overhead, tensor parallelism and cache metadata.

Notebook / demos:
- Implement a tiny causal self-attention layer.
- Compare naïve decoding with incremental KV caching.
- Inspect K/V tensor shapes across layers and decode steps.
- Build an interactive or parameterized KV-memory calculator.
- Plot cache memory against context length, batch size and precision.

Article visual set:
- Q/K/V attention flow.
- Without cache versus with cache.
- Prefill-to-decode lifecycle.
- KV-memory formula annotated with tensor dimensions.
- Context-length memory growth chart.

Completion check:
- Explain why caching saves repeated projection computation but does not eliminate attention over historical context.
- Calculate cache memory for a specified model configuration.
- Explain why a model can load successfully but fail at higher concurrency.

### Module 02 — Attention Architecture Variants

**Core question:** Can we design the model to store less KV information per token?

Topics:
- Multi-Head Attention (MHA) baseline.
- Multi-Query Attention (MQA).
- Grouped-Query Attention (GQA).
- KV-head sharing and its effect on tensor shapes and memory.
- Multi-head Latent Attention (MLA).
- Latent KV representation, low-rank compression and decoupled positional information in MLA.
- Sliding-window attention and local attention.
- Hybrid attention patterns.
- Cross-layer KV reuse, including CLA and YOCO-style approaches.
- Quality, training and inference trade-offs.

Notebook / demos:
- Calculate KV-cache size for MHA, MQA and GQA configurations.
- Visualize query-head to KV-head mapping.
- Compare theoretical cache sizes for selected model configurations.
- Optional small implementation of grouped-query attention.

Research reading:
- GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.
- DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA).
- Streaming / local attention architecture papers as relevant.

Completion check:
- Explain why GQA reduces cache size and why it is an architectural choice.
- Distinguish MLA from simply quantizing a conventional KV cache.

### Module 03 — KV-Cache Memory Management

**Core question:** How can an inference server use GPU memory more efficiently without changing the model's attention representation?

Topics:
- Static, dynamic and paged cache allocation.
- Memory fragmentation and reserved-but-unused capacity.
- PagedAttention and block-based KV allocation.
- Block tables, logical versus physical blocks and request scheduling.
- Continuous batching and its interaction with cache allocation.
- Prefix caching and shared prompt prefixes.
- Cache identity, matching rules, lifetime and eviction of cached prefixes.
- Multi-tenant isolation and cache side-channel considerations.
- CPU / host-memory offloading and transfer costs.
- When recomputation can be cheaper than transferring an offloaded cache.

Notebook / demos:
- Toy allocator: contiguous versus block-based allocation.
- Calculate padding / reservation waste under simple batching assumptions.
- Demonstrate prefix reuse with matching and non-matching prompts.
- Estimate offload transfer time from cache size and link bandwidth.

Research / implementation reading:
- PagedAttention / vLLM paper.
- vLLM and SGLang documentation for current cache and prefix-reuse behavior.

Completion check:
- Explain why paging improves utilization but does not inherently reduce the logical number of KV bytes per token.
- Identify when prefix caching helps and when it cannot reuse a prefix.

### Module 04 — KV-Cache Quantization

**Core question:** Can we store each Key and Value using fewer bits?

Topics:
- Floating-point formats and quantization basics.
- FP16 / BF16, FP8, INT8, INT4 and low-bit representations.
- Symmetric and asymmetric quantization.
- Per-tensor, per-channel, per-head and per-token scaling.
- Why Key and Value tensors can respond differently to quantization.
- Outliers, clipping, calibration and scale metadata.
- Quantization error and its effect on attention scores and outputs.
- Dequantization overhead and kernel efficiency.
- Quality versus memory versus latency trade-offs.

Research reading:
- KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.
- KVQuant and other low-bit KV-cache quantization work.
- TurboQuant, with claims and evaluations checked against the original paper and implementation.

Notebook / demos:
- Quantize and dequantize synthetic K/V tensors.
- Compare reconstruction error across formats and scaling axes.
- Compare estimated cache size including scale metadata.
- Evaluate attention-output deviation on a small example.

Completion check:
- Explain why a nominal 4-bit cache does not always use exactly one quarter of the original allocated memory.
- Distinguish model-weight quantization from KV-cache quantization.

### Module 05 — Token Selection, Eviction and Cache Compression

**Core question:** Do we need to retain every historical token in the cache?

Topics:
- Exact retention versus lossy eviction.
- Sliding-window retention and attention sinks.
- Heavy-hitter token selection.
- Attention-based importance estimation.
- Prompt-observation-based selection.
- Layer-wise and head-wise cache budgets.
- Query-aware versus query-agnostic selection.
- Token merging and low-rank compression.
- Long-context retrieval failures and rare but important tokens.
- Combining eviction with quantization.

Research reading:
- StreamingLLM.
- H2O: Heavy-Hitter Oracle.
- SnapKV.
- PyramidKV.
- Quest.
- KVzip.
- Palu and relevant token-merging work.

Notebook / demos:
- Implement a basic sliding-window cache.
- Build a simplified attention-score-based token selector.
- Compare retained-token strategies on a toy sequence.
- Create a test where an old, low-frequency detail is needed later.

Completion check:
- Explain why attention importance is not necessarily the same as future task importance.
- Identify risks for RAG, agents, tool use and long-document question answering.

### Module 06 — Advanced and Emerging Architectures

**Core question:** How are newer models redesigning attention and memory rather than merely compressing a standard cache?

Topics:
- Hybrid full, local, sparse and linear attention.
- Latent attention and compressed state representations.
- Sparse attention and retrieval / block selection.
- Recurrent or state-space alternatives and how their memory behavior differs.
- Hybrid KV-cache and recurrent-state designs.
- Hardware-aware attention patterns.
- Reading new model technical reports critically.

Research watchlist:
- DeepSeek-V2 / V3 / V4 technical reports, where available and verified.
- Kimi Linear.
- MiniMax sparse-attention research.
- New work on hybrid attention, linear attention and cache compression.

Note: This module is maintained as a rolling research watchlist. Model names, publication status, benchmark claims and availability must be checked against primary sources before being included in a public article.

### Module 07 — Production Inference Engines

**Core question:** How do these ideas appear in real serving systems?

Topics:
- Hugging Face Transformers cache abstractions.
- vLLM architecture and KV-cache manager.
- PagedAttention and block allocation.
- SGLang runtime and RadixAttention / prefix reuse.
- Continuous batching and scheduling.
- Tensor parallelism and cache distribution.
- Chunked prefill and long-prompt serving.
- Speculative decoding interaction with cache management.
- Metrics, observability and failure modes.

Hands-on:
- Serve a small model locally where hardware permits.
- Inspect cache configuration and memory metrics.
- Compare a baseline with supported paging, prefix caching or quantized-cache options.
- Record software versions, GPU details and exact configuration.

### Module 08 — Benchmarking and Evaluation

**Core question:** How do we know an optimization is actually better?

Topics:
- TTFT, ITL / TPOT, end-to-end latency and throughput.
- Requests per second and output tokens per second.
- Peak and steady-state GPU memory.
- Cache hit rate and prefix reuse.
- Concurrency and context-length sweeps.
- Quality evaluation for quantization and eviction.
- Warm-up, repeated runs, variance and reproducibility.
- Comparing at equal memory budgets.
- Why paper benchmarks are not directly comparable across hardware and workloads.

Final benchmark matrix:
- Short versus long prompts.
- Low versus high concurrency.
- Shared versus unique prefixes.
- BF16 versus supported quantized cache formats.
- Exact retention versus selected-token cache methods.
- Quality, latency, throughput and memory recorded together.

### Module 09 — Capstone: Design an Inference Strategy

**Scenario:** Design an inference configuration for a workload with a defined model, GPU budget, prompt-length distribution, output length, concurrency target and quality requirement.

Tasks:
1. Establish a baseline memory estimate.
2. Identify the primary bottleneck: capacity, bandwidth, compute, allocation or scheduling.
3. Select compatible architectural and runtime techniques.
4. Estimate memory and throughput implications.
5. Implement or configure the feasible options.
6. Benchmark and evaluate output quality.
7. Document trade-offs, failure cases and deployment recommendations.

Final deliverables:
- Architecture diagram.
- Memory calculator and assumptions.
- Reproducible benchmark notebook / scripts.
- Results table and plots.
- Engineering decision record explaining why the selected approach fits the workload.
- Final LinkedIn article summarizing the findings.

## Cross-course comparison framework

Use the following questions whenever a technique is introduced:

| Dimension | Question |
|---|---|
| Memory capacity | How many bytes are saved per token or request? |
| Memory traffic | Does it reduce bytes read during decode? |
| Compute | Does it add projection, selection, quantization or reconstruction work? |
| Quality | Is information approximated, quantized, merged or discarded? |
| Latency | What happens to TTFT and ITL? |
| Throughput | Does it increase sustainable concurrency or token throughput? |
| Compatibility | Does it require a different model architecture or custom kernels? |
| Operational risk | Does it introduce cache isolation, eviction or lifecycle concerns? |

## Standard metrics and definitions

- **TTFT:** Time from request arrival to first generated token.
- **ITL:** Time between successive generated tokens; report the precise definition used by the benchmark.
- **TPOT:** Time per output token, with the benchmark's convention stated.
- **Throughput:** Report both output tokens / second and requests / second where useful.
- **Peak GPU memory:** Maximum observed device memory during the workload.
- **KV-cache memory:** Memory attributable to cached keys and values, separated from weights and other runtime allocations where possible.
- **Cache hit rate:** Define whether this is a request-, prefix-, token- or block-level metric.
- **Quality:** Task-appropriate accuracy or evaluation, not only tensor reconstruction error.

## Repository structure

```text
kv-cache-attention-variants/
├── plan-series.md
├── README.md
├── 00_orientation/
│   ├── article.md
│   └── notebooks/
├── 01_kv_cache_fundamentals/
│   ├── article.md
│   ├── notebooks/
│   ├── diagrams/
│   └── references.md
├── 02_attention_architecture_variants/
├── 03_kv_cache_memory_management/
├── 04_kv_cache_quantization/
├── 05_token_selection_and_compression/
├── 06_advanced_architectures/
├── 07_production_inference_engines/
├── 08_benchmarking_and_evaluation/
└── 09_capstone/
```

## Publication sequence

| Order | Article title | Main reader question |
|---:|---|---|
| 00 | The LLM Inference Problem | What happens when an LLM serves a request? |
| 01 | Why LLM Inference Runs Out of GPU Memory: KV Cache Fundamentals | Why does memory grow with context length? |
| 02 | MHA vs MQA vs GQA vs MLA | Can the model architecture store less KV information? |
| 03 | PagedAttention and Prefix Caching | How can serving systems use memory more efficiently? |
| 04 | KV-Cache Quantization | Can we store the cache with fewer bits? |
| 05 | KV Eviction and Compression | Which historical tokens should we retain? |
| 06 | Hybrid and Emerging Attention Architectures | What comes after conventional attention? |
| 07 | Inside vLLM and SGLang | How do inference engines implement these ideas? |
| 08 | Benchmarking KV-Cache Optimizations | How do we measure real improvements? |
| 09 | Building a Workload-Aware Inference Strategy | How do we choose and combine techniques? |

## Editorial and research standards

- Write original explanations and create original diagrams. Do not copy figures, charts or substantial text from papers, handbooks, documentation or other creators.
- Cite original papers, official technical reports and implementation documentation next to claims they support.
- Separate theoretical calculations, author-reported results and independently reproduced measurements.
- Never compare headline speedups or compression ratios without stating the model, baseline, hardware, context length, batch / concurrency, quality metric and measurement method.
- Mark preprints, under-review work and unverified claims clearly.
- Check paper titles, publication venues, dates, links and code repositories against primary sources before publication.
- Keep a distinction between **lossless memory management** (for example, paging and exact prefix reuse) and **lossy representation / retention changes** (for example, quantization and eviction).
- Explain when a technique changes the model architecture and when it is a runtime serving optimization.
- Avoid claiming that paging reduces the logical KV-cache size or that offloading reduces total cache bytes; explain the resource each technique changes.
- Include hardware limitations honestly. A theoretical memory reduction does not guarantee a throughput improvement.

## Definition of done for each article

- [ ] Reader problem and intended audience are clear.
- [ ] All symbols and tensor dimensions are defined.
- [ ] At least one worked numerical example is checked.
- [ ] Diagrams are original, legible and consistent with the explanation.
- [ ] At least two useful primary references are linked where appropriate.
- [ ] Claims are classified as theory, paper-reported result or reproduced measurement.
- [ ] Limitations and failure cases are included.
- [ ] Notebook / code links work and reproduce the stated result.
- [ ] The article ends with a useful takeaway and a clear next step.

## Immediate next steps

1. Finalize Module 01 terminology, equations and worked examples.
2. Implement the no-cache versus incremental-cache toy notebook.
3. Validate the Llama 3.1 70B KV-cache calculation and document assumptions.
4. Create the original visual set for Module 01.
5. Publish Article 01 and link its notebooks and references.
6. Use reader questions and notebook feedback to refine Module 02.


## What the repository already covers

Mapped on 2026-12-30 with a graphify graph of the KV course, research pages, LinkedIn drafts and `inference_lab`. Course pages are in `docs/study/kv/`, code in `src/inference_lab/`. Notebooks marked (up) are in `teaching_notebooks/`: they come from the upstream course, so credit it or write a new one.

| Article | Course pages to draw on | Code and notebooks that exist | Still to make |
|---|---|---|---|
| 00 Orientation | K00, K03, K04, metrics | `kv_math.py`; `12_prefill_vs_decode` | Lifecycle image, article |
| 01 KV cache fundamentals | K00–K04 | `kv_math.py`; `04_cached_vs_uncached_decoding`, `05_kv_cache_memory_calculator` | PDF guide, article page and caption built; not yet published |
| 02 MHA, MQA, GQA, MLA | K05–K07 | `mla.py`; `sota_02_mla_absorption`; `04_mqa`, `05_gqa`, `06_mla` (up) | Article, image; sliding-window example |
| 03 Paging and prefix caching | K09–K11, K15, K16 | `paged.py`, `prefix.py`, `tiers.py`; `07`, `08`, `sota_01` | Article, image; offload-time notebook |
| 04 Quantization | K13 | `quant.py`; `sota_04_kv_quant_kivi_turboquant` | Article, image |
| 05 Eviction and compression | K12, K14 | `eviction.py`, `lowrank.py`; `sota_05_kv_eviction` | Article, image |
| 06 Emerging architectures | K06–K08 | `linear_attn.py` | Article, image, notebook; DeepSeek-V4 and MiniMax MSA2 are not in the course yet |
| 07 Inside vLLM and SGLang | K09–K11, K16, K18 | `scheduler.py`, `routing.py`; `11`, `sota_07`, `sota_08` | Article, image; a real engine run |
| 08 Benchmarking | K04, K17, K18, metrics | `metrics.py` | Article, image; **measured results, none exist yet** |
| 09 Workload strategy | K03, K17, K18 | `kv_math.py` | Article, image |

Already drafted: Article 01 (`01-kv-cache-fundamentals.md`) with its infographic, and `kv-cache-article.md` with its image. That article spans modules 02 to 06, so use it as the series opener or as a recap, not as a numbered module.

Add each new image as a function in `tools/linkedin_series_card.py` so the look and the numbers stay consistent.
