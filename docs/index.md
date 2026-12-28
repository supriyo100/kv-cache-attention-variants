---
template: home.html
title: The KV cache, from first principles to production
description: >-
  Learn the KV cache as one story: why it exists, how big it gets, how GQA and MLA shrink it, how
  paging and prefix caching manage it, when to evict, quantize or offload it, and how to run it in
  production. With worked numbers, diagrams and tested code.
hide:
  - navigation
  - toc
---

## Start from a symptom

You don't have to read in order. If something is wrong today, begin with the row that matches it.

| What you see | What is going on | Start at |
|---|---|---|
| Out of memory at long context or large batch | The cache outgrew the space the weights left | [K03 · How big is the cache?](study/kv/03-kv-memory-math.md) |
| Slow tokens while compute sits idle | Decode waits on memory bandwidth | [K04 · Why decode is memory-bound](study/kv/04-why-decode-is-memory-bound.md) |
| Free GPU memory, but requests still queue | Memory is reserved or fragmented | [K09 · Fragmentation and paged KV](study/kv/09-fragmentation-and-paging.md) |
| Slow first token on prompts you've served before | The shared prefix is computed again each time | [K10 · Prefix caching](study/kv/10-prefix-caching.md) |
| Requests paused or restarted under load | The block pool ran dry | [K11 · Scheduling under KV pressure](study/kv/11-cache-pressure.md) |
| Worse answers after a memory optimization | A lossy method dropped something that mattered | [K18 · Production runbook](study/kv/18-production-runbook.md) |

## Go further

[Follow one request](path/index.md)
:   Part 2, in preview. The whole engine around the cache: prefill and decode, scheduling,
    FlashAttention, long context and scaling out. There is a [picture version](story.md) too.

[Speed metrics in motion](study/kv/metrics.md)
:   Short animations of TTFT, TPOT, ITL and goodput, and of six techniques that move them.

[Practice](lab/index.md)
:   [Calculators and simulators](lab/tools.md) that run in your browser, [notebooks](lab/notebooks.md),
    and [interview questions](study/interview_questions.md).

[Research](sota/index.md)
:   What each published KV method gives up, and [which one fits which workload](sota/scenarios.md).

[Reference](study/kv/glossary.md)
:   The glossary, [comparison tables](compare/index.md) and [every diagram](gallery.md) in one place.

## How to read a number on this site

Every result carries one of three labels. <span class="tag measured">measured</span> means it was
run, and the hardware is named. <span class="tag theory">theoretical</span> means it follows from
a formula on the page with datasheet inputs. <span class="tag trend">expected trend</span> means
it's the qualitative direction that published work reports, with no number of our own. No
benchmark here is invented. Where a result needs a GPU we don't have, the code is provided and
the result is left blank.
