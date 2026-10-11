---
title: "KV research 3 · Hybrid memory"
description: >-
  Paper cards for hybrid-memory KV cache systems: PagedAttention, InfiniGen, LayerKV, KVPR, CLO
  (LiteCache), Oneiros, INF2 (HILOS), Mooncake and LMCache. Where the cache lives, how it moves,
  and what each system reports.
---

# Hybrid memory

<p class="lede">HBM is fast and small. CPU DRAM is bigger and much slower to reach, and SSDs
are bigger and slower still. Hybrid memory keeps every byte of the cache, exactly, and
decides where each byte lives and when it moves.</p>

This is the system-level branch of the [Li et al. taxonomy](index.md#three-levels) (memory
management, scheduling, hardware-aware design) and direction 3 of the survey by Xu, Khaira and
Singh ([arXiv 2603.20397](https://arxiv.org/abs/2603.20397), §3.3, Table 4). Nothing about the
numbers changes, so accuracy is untouched. What changes is placement: blocks instead of one
contiguous slab, layers or tokens parked in host memory, cache pooled across machines and
reused across requests. The recurring trick is overlap. If the next layer's KV arrives over PCIe
while the GPU is still busy with this layer, the move costs nothing.

The cost is bandwidth and complexity. The link between host and GPU is far slower than
HBM ([K15](../study/kv/15-offloading-and-tiers.md) works out by how much). Any byte that has to cross the link at the wrong moment stalls decode. So
these systems are only as good as their prediction of what is needed next (InfiniGen, CLO),
their balance of transfer against compute (LayerKV, KVPR), or the reuse they find
(Mooncake, LMCache). They also need hardware: lots of host memory, fast links, sometimes special
SSDs.

### PagedAttention: virtual memory for the cache {#pagedattention}

**Paper:** Kwon et al., 2023 · [arXiv 2309.06180](https://arxiv.org/abs/2309.06180) · code [vllm-project/vllm](https://github.com/vllm-project/vllm)

**Phase:** prefill and decode (the memory manager under both)

**Mechanism:** split each sequence's cache into fixed-size blocks that can sit anywhere in GPU memory. A block table maps logical blocks to physical ones, like a page table. Attention reads block by block. Sequences that share a prompt share its blocks, with reference counts and copy-on-write. Blocks can also be swapped to CPU memory when a request is preempted.

**Reported:** (checked against the paper's abstract) vLLM improves throughput of popular LLMs by 2–4× at the same latency compared with FasterTransformer and Orca, with near-zero KV memory waste.

**Breaks when:** the cache itself is too big. Paging removes waste around the cache; it doesn't shrink it. Block size is a trade between internal fragmentation and table overhead.

**Learn the base idea:** [K09 · Fragmentation and paged KV](../study/kv/09-fragmentation-and-paging.md); sharing blocks across requests: [K10 · Reuse across requests: prefix caching](../study/kv/10-prefix-caching.md)

### InfiniGen: rehearse the next layer, prefetch what it needs {#infinigen}

**Paper:** Lee et al., 2024 · [arXiv 2406.19707](https://arxiv.org/abs/2406.19707) · code [snu-comparch/InfiniGen](https://github.com/snu-comparch/InfiniGen)

**Phase:** decode (the cache lives in CPU memory; offline preparation of weights)

**Mechanism:** partial-Q speculation. While layer *l* runs, multiply its input by a slice of layer *l*+1's query weight W_Q and by a slice of the cached keys to approximate layer *l*+1's attention. An offline SVD-based transform concentrates the useful signal into the few columns kept. Prefetch only the tokens that the rehearsal says will matter.

**Reported:** (checked against the paper's abstract) up to 3.00× overall performance over prior KV cache management methods in a modern offloading-based system, with substantially better accuracy.

**Breaks when:** the rehearsal misses a token the real query needs; accuracy then depends on how much you prefetch. Without spare host memory and PCIe bandwidth there is nothing to offload into.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### LayerKV: offload whole layers to cut queueing {#layerkv}

**Paper:** Xiong et al., 2024 · [arXiv 2410.00428](https://arxiv.org/abs/2410.00428) · code: none found

**Phase:** prefill (admission and layer placement), then decode

**Mechanism:** long prompts wait in the queue because the scheduler can't find KV blocks for all layers at once. LayerKV allocates and offloads per layer: keep the fewest layers on the GPU so that moving the rest takes no longer than prefill itself (offload time ≤ prefill time), and an SLO-aware scheduler admits only as many new requests as the per-token latency target allows.

**Reported:** (checked against the paper's abstract) on 7B–70B models across GPU configurations, TTFT up to 69× better and SLO violation rate 28.7% lower; the abstract does not name the baseline.

**Breaks when:** the bottleneck is not queueing. If prefill is short or memory is plentiful, there's no wait to remove, and the transfers only add traffic.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### KVPR: recompute part, transfer the rest {#kvpr}

**Paper:** Jiang et al., 2024 · [arXiv 2411.17089](https://arxiv.org/abs/2411.17089) · code [chaoyij/KVPR](https://github.com/chaoyij/KVPR)

**Phase:** decode (cache offloaded to CPU)

**Mechanism:** recompute part of the KV while the rest streams. The CPU first sends the activations for a slice of tokens; the GPU recomputes that slice's K and V while the remaining KV crosses PCIe. A profiler measures link bandwidth and GPU speed, and a scheduler sizes the split so both finish together.

**Reported:** (checked against the paper's abstract) up to 35.8% lower latency and 46.2% higher throughput during decoding than state-of-the-art approaches.

**Breaks when:** the GPU has no spare compute (large batches already saturate it), or the link is fast enough that transfer alone keeps up.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### CLO (now LiteCache): reuse when the query hasn't moved {#clo}

**Paper:** Yi et al., 2025 · [arXiv 2511.14510](https://arxiv.org/abs/2511.14510) (version 2 is titled "LiteCache") · code: none found

**Phase:** decode (cache offloaded to host memory)

**Mechanism:** consecutive queries of the same head point in nearly the same direction, so they want nearly the same top-k tokens. If the cosine similarity with the previous query is high, the head reuses the KV it already has on the GPU; otherwise it fetches, with InfiniGen-style speculative prefetch. A GPU-centric controller and a zero-copy transfer path keep the CPU out of the loop and stay compatible with CUDA Graphs.

**Reported:** (checked against the paper's abstract) accuracy comparable to baselines and decoding throughput 10.7–224.2% higher on H100 and A40 GPUs, with sequences beyond 1M tokens.

**Breaks when:** the query jumps (topic shifts, retrieval-heavy steps), so reuse misses and every step fetches. It relies on top-k attention being an acceptable approximation.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### Oneiros: lend weight memory to the cache {#oneiros}

**Paper:** Li et al., 2025 · [arXiv 2507.11507](https://arxiv.org/abs/2507.11507) · code [UT-SysML/Oneiros](https://github.com/UT-SysML/Oneiros)

**Phase:** decode (multi-tenant serving)

**Mechanism:** weights never change at runtime; the cache does. So instead of swapping the cache out, Oneiros moves *parameters* out (first those of idle models, then evenly spaced layers of active ones) and remaps their GPU memory to KV. A remapped layer's weights stream back just before they are needed, hidden behind the layers in between.

**Reported:** (checked against the paper's abstract) compared with vLLM on hardware with high CPU–GPU bandwidth such as Grace Hopper: 44.8%–82.5% lower tail time-between-tokens, 20.7%–99.3% lower tail TTFT and 6.6%–86.7% higher throughput.

**Breaks when:** the CPU–GPU link is ordinary PCIe. Streaming weights back in time needs the very high bandwidth of a coherent superchip link.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### INF2 (now HILOS): attention next to the SSD {#inf2}

**Paper:** Jang et al., 2025 · [arXiv 2502.09921](https://arxiv.org/abs/2502.09921) (version 2 is titled "A Cost-Effective Near-Storage Processing Solution for Offline Inference of Long-Context LLMs" and calls the system HILOS) · code [hongsunjang/HILOS](https://github.com/hongsunjang/HILOS)

**Phase:** decode (offline, batched inference)

**Mechanism:** keep the cache on computational storage, SSDs with an attached accelerator. Run attention there, next to the data, so only small results cross the system interconnect while the GPU does the rest of the layer. New KV is buffered in host memory and written back to storage in batches.

**Reported:** (checked against the paper's abstract) on a real system with 16 SmartSSDs, up to 7.86× throughput and up to 85% less energy than state-of-the-art offloading-based inference frameworks.

**Breaks when:** you don't have computational SSDs, or you need low latency. It targets throughput for offline batches.

**Learn the base idea:** [K15 · Offloading and memory tiers](../study/kv/15-offloading-and-tiers.md)

### Mooncake: a cache pool across the cluster {#mooncake}

**Paper:** Qin et al., 2024 · [arXiv 2407.00079](https://arxiv.org/abs/2407.00079) · code [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)

**Phase:** prefill and decode (disaggregated clusters)

**Mechanism:** a production system the survey does not cover. Prefill and decode run on separate clusters, and the spare CPU DRAM and SSD of the GPU servers form one shared KV pool. A KV-centric scheduler places requests where their prefix already lives, and rejects early when overloaded. The team's posts explain why tiers pay: [hit rate shows diminishing returns as the DRAM budget grows](https://kvcache.ai/blog/calculate-kvcache-cache-budge/), and [reuse is bimodal, so a cheap SSD tier keeps the long tail of agentic contexts](https://kvcache.ai/blog/scaling-kv-cache-beyond-memory/).

**Reported:** (checked against the paper's abstract) up to 525% higher throughput than the baseline in some simulated scenarios while meeting SLOs; under real workloads, Kimi handles 75% more requests.

**Breaks when:** requests share little. A pool only pays when prefixes are reused, and the network must move KV faster than prefill would recompute it.

**Learn the base idea:** [K16 · KV across machines](../study/kv/16-kv-across-machines.md)

### LMCache: a KV layer outside the engine {#lmcache}

**Paper:** Liu et al., 2025 · [arXiv 2510.09665](https://arxiv.org/abs/2510.09665) · code [LMCache/LMCache](https://github.com/LMCache/LMCache)

**Phase:** prefill (reuse) and the prefill-to-decode handoff

**Mechanism:** a production system the survey does not cover. It pulls KV out of vLLM or SGLang into CPU, storage or remote tiers, and serves it back to any engine or query that shares the prefix. Batched transfers pipelined with compute, a connector that isolates engine changes, and a control API for placing cache across tiers. It also carries KV between prefill and decode instances.

**Reported:** (checked against the paper's abstract) combined with vLLM, up to 15× throughput on workloads such as multi-round question answering and document analysis. From enterprise use, the abstract also notes that context truncation can cut the prefix cache hit ratio by half.

**Breaks when:** prompts are rewritten between calls. Truncating or reordering context breaks prefix matches, and reuse disappears.

**Learn the base idea:** [K16 · KV across machines](../study/kv/16-kv-across-machines.md)
