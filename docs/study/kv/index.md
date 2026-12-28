---
title: "Part 1 · The KV cache: start here"
description: >-
  A course that teaches the KV cache from a 30-line decoder cache up to production operation and
  current research, with a map that tracks your progress in this browser.
---

# Part 1 · The KV cache

<p class="lede">Every token a model reads leaves behind a key and a value in every layer. Serving an LLM is, more than anything, managing that residue. Part 1 teaches it from a 30-line cache to a fleet.</p>

<div data-widget="curriculum"></div>

!!! tip "New to transformers?"
    Start with [How attention and the transformer work](00-attention-and-transformers.md). It
    explains queries, keys and values with a hand-worked example and an interactive lab, shows
    the block around attention, and ends exactly where K01 begins: why keys and values can be
    cached.

!!! tip "Prefer to watch first?"
    [Speed metrics in motion](metrics.md) explains TTFT, TPOT, ITL and goodput, and six techniques that
    move them, in clips of about 20 seconds.

## The ladder

The order is the argument.

**Level 0** answers why a cache exists at all. You decode without one, build one, size it, and see
that decode is limited by memory traffic rather than arithmetic. Everything after this assumes it.

**Level 1** shrinks what each token leaves behind, before serving even starts. It comes first
among the optimizations because bytes you never create need no managing later. This is where head
sharing, latent compression and layer sharing live.

**Level 2** manages the cache that remains inside one GPU: paging, prefix reuse, scheduling when
blocks run out. These methods are lossless, so they come before lossy compression. Production
reaches for the lossless ones first.

**Level 3** makes the cache smaller at a price: evict tokens, quantize, apply low-rank
projections, merge layers. Now you can judge the price, because you know what the lossless
options already bought.

**Level 4** goes beyond one GPU's memory: tiers from HBM down to networked SSD, and cache that
moves between machines. A tier only pays once there is reuse to keep, and reuse is a Level 2
idea. That is why it sits here.

**Level 5** combines everything. You choose a strategy for a workload, operate it, and debug it.

The grouping follows the five directions in the survey by Xu, Khaira and Singh, [KV Cache
Optimization Strategies for Scalable and Efficient LLM Inference](https://arxiv.org/abs/2603.20397)
(section 2.4): eviction, compression, hybrid memory, new attention, and combinations. For a second
axis of token-level, model-level and system-level work, see the taxonomy in
[awesome-kv-cache-management](https://github.com/treeai-lab/awesome-kv-cache-management), which
accompanies the survey [arXiv 2412.19442](https://arxiv.org/abs/2412.19442). The
[KV research](../../sota/index.md) section maps both onto the modules.

## Which module answers your problem?

If you came here with a symptom rather than a syllabus, start from the row that matches it.

<figure class="ie-fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Problem-to-module map. Capacity: the cache does not fit, go to K03, then K05 to K08. Bandwidth: decode is slow while compute sits idle, go to K04. Fragmentation: memory is free but unusable, go to K09. Duplication: the same prompt is stored once per user, go to K10. Scheduling: blocks run out in the middle of generation, go to K11. Long context: the context outgrows one GPU, go to K12 to K14, then K15 and K16.">
<text x="12" y="22" class="t-b">Problem</text><text x="178" y="22" class="t-b">What you see</text><text x="505" y="22" class="t-b">Go to</text>
<line x1="10" y1="32" x2="710" y2="32" class="rule"/>
<rect x="10" y="42" width="152" height="40" rx="5" class="memory"/><text x="86" y="67" text-anchor="middle" class="t-b">Capacity</text>
<text x="178" y="60">The cache does not fit; out of memory</text><text x="178" y="76" class="t-sm">at long context or large batch</text>
<a href="03-kv-memory-math.html"><text x="505" y="60">K03 size it</text></a><a href="05-mqa-gqa.html"><text x="505" y="76" class="t-sm">K05–K08 shrink it</text></a>
<rect x="10" y="90" width="152" height="40" rx="5" class="compute"/><text x="86" y="115" text-anchor="middle" class="t-b">Bandwidth</text>
<text x="178" y="108">Decode is slow while compute sits idle</text><text x="178" y="124" class="t-sm">high TPOT, low tensor-core use</text>
<a href="04-why-decode-is-memory-bound.html"><text x="505" y="115">K04 memory-bound decode</text></a>
<rect x="10" y="138" width="152" height="40" rx="5" class="waste"/><text x="86" y="163" text-anchor="middle" class="t-b">Fragmentation</text>
<text x="178" y="156">Memory is free but cannot be used</text><text x="178" y="172" class="t-sm">reserved tails, scattered holes</text>
<a href="09-fragmentation-and-paging.html"><text x="505" y="163">K09 paged KV</text></a>
<rect x="10" y="186" width="152" height="40" rx="5" class="shared"/><text x="86" y="211" text-anchor="middle" class="t-b">Duplication</text>
<text x="178" y="204">The same prompt is stored per user</text><text x="178" y="220" class="t-sm">system prompts, few-shot examples</text>
<a href="10-prefix-caching.html"><text x="505" y="211">K10 prefix caching</text></a>
<rect x="10" y="234" width="152" height="40" rx="5" class="box"/><text x="86" y="259" text-anchor="middle" class="t-b">Scheduling</text>
<text x="178" y="252">Blocks run out in mid-generation</text><text x="178" y="268" class="t-sm">preemption, queueing, TTFT spikes</text>
<a href="11-cache-pressure.html"><text x="505" y="259">K11 cache pressure</text></a>
<rect x="10" y="282" width="152" height="40" rx="5" class="box"/><text x="86" y="307" text-anchor="middle" class="t-b">Long context</text>
<text x="178" y="300">The context outgrows one GPU</text><text x="178" y="316" class="t-sm">100K+ tokens, many long chats</text>
<a href="12-eviction.html"><text x="505" y="300">K12–K14 evict, compress</text></a><text x="505" y="316" class="t-sm">K15–K16 tiers, across machines</text>
</svg>
<figcaption><b>Six problems, one cache.</b> Each row names a symptom you can observe and the
module that explains it. Capacity is about how many bytes exist; bandwidth is about how fast you
read them; the next four are about how those bytes are placed, shared, scheduled and kept.</figcaption>
</figure>

## How to use this course

Every module has the same shape, so you always know where you are.

| Section | What it is for |
|---|---|
| The question | The problem, stated before any fix. If you can already answer it, skim the module. |
| Intuition first | A picture or an analogy, with no formulas yet. |
| Work it by hand | Tiny numbers you can check with a pencil. |
| The mechanism | The general rule, now that the example makes sense. |
| Build it | Code from this repository, with tests behind every number. |
| In production | What engines do, and what it costs. |
| Where research is going | The papers that push on this idea, and what they trade away. |
| Check yourself | Questions to answer without looking back. |
| Takeaways | What to remember. |

At the top of each module you tick the objectives. That is self-assessment, nothing more. Press
"Mark complete" at the end only when you can do every objective without the page open.

Your progress stays in this browser. Nothing is sent anywhere. To move it to another browser or
machine, export it from the map above and import it there.

New words are defined where they first appear, and all of them are collected in the
[Glossary](glossary.md), with the other names you may have met for them (such as "attention
intensity" for arithmetic intensity).

## Finish K00

The hub is module K00. When you can do the three things below, mark it complete, and the map
opens K01.

<div data-widget="progress" data-module="K00"></div>

<div data-widget="checkpoint" data-module="K00"></div>

## What Part 2 will cover

Part 1 stays inside the cache. Part 2 follows the rest of the request: its lifecycle, the GPU it
runs on, kernels, engines, weight quantization, speculative decoding, parallelism and
autoscaling. A rough [preview](../../path/index.md) is already on the site, and it is being
rebuilt.

## Deep dives and practice

- [MLA by hand](../mla_by_hand.md): the latent cache worked through with small numbers.
- [Deep-dive explanation](../explanation.md): from tokens to the KV cache in one long read.
- [Interview questions](../interview_questions.md): practice, once a module is done.

## Sources this course is built on

- **Xu, Khaira, Singh, KV Cache Optimization Strategies for Scalable and Efficient LLM
  Inference** ([arXiv 2603.20397](https://arxiv.org/abs/2603.20397)): the five-direction taxonomy
  and the scenario guide.
- **Kiely, Inference Engineering**: cache mechanics, the bottleneck arithmetic, storage tiers and
  cache-aware routing.
- **[awesome-kv-cache-management](https://github.com/treeai-lab/awesome-kv-cache-management)**:
  the token, model and system taxonomy, from the survey [arXiv 2412.19442](https://arxiv.org/abs/2412.19442).
- **[kvcache.ai blog](https://kvcache.ai/)** (Mooncake and KTransformers): budgets, SSD offloading
  and prefix reuse with linear attention.
- **[Sebastian Raschka, LLMs-from-scratch, ch04/03_kv-cache](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache)**:
  the shape of a first from-scratch cache. The code here is written independently.
- **[100-days-of-inference](https://github.com/elizabetht/100-days-of-inference)**: used only as
  a coverage checklist. Nothing is taken from it.

All of it is paraphrased and cited, never copied.
