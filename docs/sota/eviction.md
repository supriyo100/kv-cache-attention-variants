---
title: "KV research 1 · Eviction and selection"
description: >-
  Paper cards for KV cache eviction and selection: StreamingLLM, H2O, SnapKV, Ada-KV, PyramidKV,
  Quest, NACL, KVzip and RocketKV. What each keeps, when it decides, what it reports, and where it
  breaks.
---

# Eviction and selection

<p class="lede">Your cache holds every token of a long prompt, but each decode step pays mostly
for a few of them. Eviction keeps the few and drops the rest. Selection keeps everything and
reads only the few.</p>

Every method here answers one question: *which tokens does the next query need?* The answer
comes from attention itself. A token that drew attention so far, or that the last tokens of
the prompt attend to, is likely to matter again. Methods differ in when they decide (once at
the end of prefill, or at every decode step), at what grain (token, page, head, layer), and
whether the decision is permanent. This is the token-level "selection" and "budget allocation"
branch of the [Li et al. taxonomy](index.md#three-levels),
and direction 1 of the survey by Xu, Khaira and Singh ([arXiv 2603.20397](https://arxiv.org/abs/2603.20397), §3.1, Table 2).

The cost is accuracy, and it is paid late. An evicted token is gone. If a later question needs
it, no amount of compute brings it back, short of recomputing the prefix. So the hard cases are
the ones you can't see at eviction time: a needle that nobody has asked about yet, a second
question in a multi-turn chat, a reasoning chain that circles back. Selection (Quest, the
second stage of RocketKV) avoids that loss, but it only saves bandwidth: the full cache still
sits in memory.

### StreamingLLM: attention sinks plus a window {#streamingllm}

**Paper:** Xiao et al., 2023 · [arXiv 2309.17453](https://arxiv.org/abs/2309.17453) · code [mit-han-lab/streaming-llm](https://github.com/mit-han-lab/streaming-llm)

**Phase:** decode (every step, fixed-size cache)

**Mechanism:** keep the first few tokens, which soak up attention as "sinks" whatever their content, plus a sliding window of the most recent tokens. Drop everything in between. Positions are assigned inside the cache, so the model never sees a gap larger than it was trained on.

**Reported:** (checked against the paper's abstract) stable language modeling up to 4 million tokens on Llama-2, MPT, Falcon and Pythia, and up to 22.2× speedup over the sliding-window-with-recomputation baseline in streaming settings.

**Breaks when:** the answer lives in the dropped middle. It keeps the model fluent on endless input; it does not make it remember that input.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### H2O: heavy-hitter oracle {#h2o}

**Paper:** Zhang et al., 2023 · [arXiv 2306.14048](https://arxiv.org/abs/2306.14048) · code [FMInference/H2O](https://github.com/FMInference/H2O)

**Phase:** decode (after prefill)

**Mechanism:** keep the tokens with the largest accumulated attention ("heavy hitters") plus a recent window; evict the rest permanently. When the budget is full, the lowest-scoring token goes, one at a time.

**Reported:** (checked against the paper's abstract) with 20% heavy hitters, throughput up to 29×, 29× and 3× higher than DeepSpeed Zero-Inference, Hugging Face Accelerate and FlexGen on OPT-6.7B and OPT-30B; at the same batch size, latency up to 1.9× lower.

**Breaks when:** a token that mattered little so far becomes the answer later (needle questions); accumulated scores favour early tokens, which have simply been around longer.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### SnapKV: let the prompt's tail vote {#snapkv}

**Paper:** Li et al., 2024 · [arXiv 2404.14469](https://arxiv.org/abs/2404.14469) · code [FasterDecoding/SnapKV](https://github.com/FasterDecoding/SnapKV)

**Phase:** end of prefill (one compression, then decode on the smaller cache)

**Mechanism:** an "observation window" of the last prompt tokens scores every earlier position, per head. Pooling over neighbouring positions keeps small clusters instead of isolated tokens. The cache keeps the selected clusters plus the window itself.

**Reported:** (checked against the paper's abstract) at 16K-token inputs, 3.6× faster generation and 8.2× better memory efficiency than the baseline, with comparable performance on 16 long-sequence datasets; up to 380K context tokens on one A100-80GB with a Hugging Face implementation.

**Breaks when:** the question is not at the end of the prompt. The vote is taken by the prompt's tail, so a follow-up turn that asks about something else finds it already dropped.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### Ada-KV: give each head its own budget {#ada-kv}

**Paper:** Feng et al., 2024 · [arXiv 2407.11550](https://arxiv.org/abs/2407.11550) · code [FFY0/AdaKV](https://github.com/FFY0/AdaKV)

**Phase:** end of prefill (budget allocation on top of a selector such as SnapKV)

**Mechanism:** a uniform per-head budget wastes slots on heads whose attention is concentrated and starves heads whose attention is spread out. Ada-KV bounds the error that eviction causes in the attention output, and moves budget between heads to shrink that bound. It plugs into existing selectors.

**Reported:** see paper (no headline figure in the abstract)

**Breaks when:** your kernel or paged layout assumes every head has the same sequence length. Ragged per-head caches need kernel support, and the allocation is only as good as the window it was measured on.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### PyramidKV: bigger budgets in lower layers {#pyramidkv}

**Paper:** Cai et al., 2024 · [arXiv 2406.02069](https://arxiv.org/abs/2406.02069) · code [Zefan-Cai/KVCache-Factory](https://github.com/Zefan-Cai/KVCache-Factory)

**Phase:** end of prefill

**Mechanism:** lower layers spread attention widely; higher layers focus on a few tokens. So the per-layer budget shrinks with depth, like a pyramid, and tokens within each layer are picked SnapKV-style.

**Reported:** (checked against the paper's abstract) on LongBench, matches full-cache performance while keeping 12% of the KV cache; at 0.7% retention, up to 20.5 points absolute accuracy over other KV compression methods on TREC.

**Breaks when:** a model's attention does not funnel that way. The schedule is a prior about the model, not a measurement of your request.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### Quest: select pages per query, evict nothing {#quest}

**Paper:** Tang et al., 2024 · [arXiv 2406.10774](https://arxiv.org/abs/2406.10774) · code [mit-han-lab/Quest](https://github.com/mit-han-lab/Quest)

**Phase:** decode (every step)

**Mechanism:** selection *without* permanent eviction. For each KV page, store the elementwise minimum and maximum of its keys. For the current query, those two vectors give an upper bound on any score in the page. Load only the top-K pages for attention. Everything stays in memory, so a later query can pick different pages.

**Reported:** (checked against the paper's abstract) up to 2.23× self-attention speedup and 7.03× lower inference latency, with negligible accuracy loss on tasks with long dependencies.

**Breaks when:** memory capacity is your problem. Quest saves bandwidth, not bytes. The bound is also loose when a page mixes very different keys, so a small K can miss diffuse attention.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### NACL: one eviction, proxy tokens plus randomness {#nacl}

**Paper:** Chen et al., 2024 · [arXiv 2408.03675](https://arxiv.org/abs/2408.03675) · code [PaddlePaddle/Research (ACL2024-NACL)](https://github.com/PaddlePaddle/Research/tree/master/NLP/ACL2024-NACL)

**Phase:** prefill (a single eviction during encoding)

**Mechanism:** score every token by the attention it gets from a few "proxy" tokens (usually the question at the end of the input), not from all tokens. Fill part of the budget by those scores, and the rest by sampling from a softmax of them, which keeps some diversity and softens attention bias. All evictions happen at once, not step by step.

**Reported:** (checked against the paper's abstract) KV cache reduced by up to 50% while keeping over 95% of performance. The abstract also states 80% and 76% improvements on short- and long-text tasks without naming the baseline there.

**Breaks when:** the proxy tokens are not the real question (a generic instruction, or a question that comes in a later turn). Random eviction can also drop a needle by chance.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### KVzip: score tokens by how well the cache rebuilds the context {#kvzip}

**Paper:** Kim et al., 2025 · [arXiv 2505.23416](https://arxiv.org/abs/2505.23416) · code [snu-mllab/KVzip](https://github.com/snu-mllab/KVzip)

**Phase:** after prefill (one compression, reused by later queries)

**Mechanism:** query-agnostic, reconstruction-scored. Prompt the model to repeat the context using only its cache. The attention each KV pair receives while the model rebuilds the text is that pair's importance. Evict the low scorers. Because no question was used, the compressed cache serves any later question.

**Reported:** (checked against the paper's abstract) KV cache 3–4× smaller and FlashAttention decoding latency about 2× lower, with negligible loss on question answering, retrieval, reasoning and code tasks, at contexts up to 170K tokens.

**Breaks when:** the context is used once. Scoring costs an extra pass over the whole context, which only pays back across several queries.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)

### RocketKV: coarse eviction, then fine selection {#rocketkv}

**Paper:** Behnam et al., 2025 · [arXiv 2502.14051](https://arxiv.org/abs/2502.14051) · code [NVlabs/RocketKV](https://github.com/NVlabs/RocketKV)

**Phase:** prefill (stage 1) and decode (stage 2)

**Mechanism:** two stages. First, a SnapKV-style permanent eviction trims the prompt's cache. Second, at every decode step, a hybrid sparse attention picks the top-k tokens: it groups keys into pages, keeps each page's elementwise min and max key, and estimates scores with reduced head and sequence dimensions before loading the chosen pages.

**Reported:** (checked against the paper's abstract) compared with the full KV cache on an A100: compression up to 400×, end-to-end speedup up to 3.7× and decode-phase peak memory up to 32.6% lower, with negligible accuracy loss on long-context tasks.

**Breaks when:** stage 1 drops something a later turn needs. For multi-turn use the paper proposes a variant that keeps all tokens and only constrains selection.

**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)
