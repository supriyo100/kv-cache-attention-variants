---
title: "Part 1 · The KV cache: start here"
description: >-
  A course that teaches the KV cache from a 30-line decoder cache up to production operation and
  current research, with a map that tracks your progress in this browser.
---

# Part 1 · The KV cache

<p class="lede">Every token a model reads leaves behind a key and a value in every layer. Serving an LLM is, more than anything, managing that residue. Part 1 teaches it from a 30-line cache to a fleet.</p>

<div data-widget="curriculum"></div>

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

## What Part 2 will cover

Part 1 stays inside the cache. Part 2 follows the rest of the request: its lifecycle, the GPU it
runs on, kernels, engines, weight quantization, speculative decoding, parallelism and
autoscaling. A rough [preview](../../path/index.md) is already on the site, and it is being
rebuilt.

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

## Deep dives and practice

- [MLA by hand](../mla_by_hand.md): the latent cache worked through with small numbers.
- [Deep-dive explanation](../explanation.md): from tokens to the KV cache in one long read.
- [Interview questions](../interview_questions.md): practice, once a module is done.

## Finish K00

The hub is module K00. When you can do the three things below, mark it complete, and the map
opens K01.

<div data-widget="progress" data-module="K00"></div>

<div data-widget="checkpoint" data-module="K00"></div>
