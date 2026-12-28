---
title: "K11 · When blocks run out: scheduling under KV pressure"
description: >-
  Paging lets requests grow on demand, so the pool can run dry mid-request. Admit by free blocks,
  pick a preemption victim, recompute or swap its KV, and bound decode stalls with chunked
  prefill. Worked numbers for Llama-3-8B on one H100, a scheduler simulation, and the engine knobs.
---

# K11 · When blocks run out: scheduling under KV pressure

<p class="lede">K09 stopped reserving the worst case, and K10 started keeping finished prefixes around. Both bets pay most of the time. When they don't, a running request needs one more block and the pool is empty. The scheduler then has to decide who waits, who loses their cache, and how to keep everyone else's tokens flowing. Those decisions move latency more than any kernel does.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/batching_slots.webm" poster="../../assets/video/batching_slots.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: eight requests in four slots. Static batching takes 19 steps with 68 percent of slots busy, and request E waits 12 steps. Continuous batching takes 16 steps with 81 percent busy, and E waits 3 steps."></video>
<figcaption><b>Static against continuous batching.</b> With static batching, finished slots <span class="k-waste">sit idle</span> until the longest request ends. With continuous batching a waiting request <span class="k-shared">takes the slot at once</span>. That keeps the GPU full, and it is also why the memory pool can run out while requests are still growing. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K11"></div>

## The question

When the KV pool is nearly full, how should a server decide which requests to admit, which to
pause, and how to bring a paused one back, without stalling the requests that are already
decoding? You meet it as symptoms: a rising preemption counter, time-to-first-token (TTFT) that
climbs with load, and inter-token latency (ITL) spikes whenever a long prompt arrives.

Not sure the problem is here? Read TTFT and TPOT together first: the
[diagnosis table in K04](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot) says which one points
at the scheduler and which at the bytes per step. The definitions of TTFT, TPOT and ITL are in
[K04](04-why-decode-is-memory-bound.md#the-question) and the [glossary](glossary.md).

## Intuition first

Think of the block pool as seats in a restaurant where every party keeps growing. Seating a party
by headcount ("we have 64 tables") ignores how much room each needs. Seat by free space instead,
and keep a little slack, because the parties already seated will grow.

When the room is still full and a seated party needs one more chair, someone has to leave. The
cheapest party to move is the one that arrived last: it has the least work done. You can send it
out and redo its work later (**recompute**), or hold its things in the back room and bring them
back (**swap** to CPU memory).

Long prompts cause a different problem. A 4,000-token prefill in one iteration makes every
decoding user wait for it. **Chunked prefill** cuts long prompts into pieces and runs each piece
alongside the decodes, so no iteration grows past a token budget.

One request's whole life, from arrival to the moment its blocks go back to the pool. The loop in the
middle runs once per token:

![A request from arrival to block reuse, with the decode loop in the middle](../../assets/excalidraw/panels/serving_scheduler/01.svg){ .xpanel }

The derivations are in [Step 9 · Scheduling](../../path/09-scheduling.md). This page sizes the
pressure for a real model and maps it to engine settings.

## Work it by hand

Llama-3-8B, blocks of *B* = 16, a pool of **4,096 blocks** (65,536 token slots, the default of
our simulator). Every request has a 2,000-token prompt.

- **Admission.** The prompt plus the first generated token need ⌈2,001 / 16⌉ = **126** blocks.
  ⌊4,096 / 126⌋ = **32** requests can be admitted, leaving 4,096 − 32 × 126 = **64** free blocks.
  That headroom is 64 × 2 MiB = **128 MiB**.
- **Growth.** 126 blocks hold 2,016 slots, so each request starts with 2,016 − 2,001 = **15**
  free slots in its last block. Every request takes a new block at decode step 16 and another at
  step 32: 32 blocks per round, so the 64 free blocks are gone after two rounds. At step **48**
  a request needs a block, finds none, and the scheduler must preempt: about **47** decode steps
  of headroom. Stepping the real allocator (and the scheduler) gives the same step 48.
- **Chunked prefill.** With a token budget of τ = 512 and 64 running decodes, each iteration has
  512 − 64 = 448 tokens left for prompts. A 4,096-token prompt needs ⌈4,096 / 448⌉ = **10**
  iterations, and no iteration ever processes more than 512 tokens.

The fill-up is the point: admitting by free blocks says nothing about the blocks running requests
will need next. That is why engines keep a watermark of free blocks, and why preemption exists.

### Calculate it: the cost of one preemption

Llama-3-8B on one H100, BF16. The victim has a 2,000-token prompt and has generated 200 tokens,
so *T* = 2,200 tokens of context.

1. **Recompute.** Re-prefill all 2,200 tokens. The weights alone cost 2 · P · T =
   2 × 8 × 10<sup>9</sup> × 2,200 = **3.52 × 10<sup>13</sup> FLOPs**. At the 989 TFLOP/s BF16
   peak: 3.52 × 10<sup>13</sup> / 9.89 × 10<sup>14</sup> = **35.6 ms**, at best.
2. **Swap.** Its KV is 2,200 × 131,072 = **288,358,400 bytes** (275 MiB). Out to CPU memory and
   back over PCIe Gen5 x16 at 64 GB/s: 2 × 288,358,400 / 6.4 × 10<sup>10</sup> = **9.0 ms**, at
   best.
3. **Read it.** On paper, swap is about 4× cheaper for this victim. In practice vLLM V1 recomputes
   by default, and its docs give the reason: "recomputation has lower overhead in the V1
   architecture". Recompute needs no CPU memory and no copy-engine scheduling, and the vLLM paper
   found swapping slow with small blocks, because many small transfers waste PCIe bandwidth
   (Kwon et al., §7.3).
4. **Which way the length tilts it.** Both costs above grow linearly with *T*, so in this simple
   model *T* cancels. Attention adds a term that grows like *T*² to recompute but not to swap, and
   each transfer has a fixed setup cost. So recompute wins for short contexts or slow links, and
   swap for long ones. [K15](15-offloading-and-tiers.md) computes the crossover properly.

**Now you try.** vLLM's token budget depends on the GPU and the entry point. `vllm serve` on an
H100 defaults to 8,192 tokens per iteration; on an A100 or a GPU under 70 GiB it defaults to 2,048.
With 128 requests decoding, how many iterations does a 4,096-token prompt take in each case?

??? success "Answer"
    The decodes take 128 tokens of the budget. On the H100, 8,192 − 128 = 8,064 tokens are left,
    so ⌈4,096 / 8,064⌉ = **1** iteration: the whole prompt fits beside the decodes. On the A100,
    2,048 − 128 = 1,920, so ⌈4,096 / 1,920⌉ = **3** iterations. With τ = 512 and 64 decodes
    it took 10.

## The mechanism

**Iteration-level scheduling** (Orca, Yu et al., OSDI 2022). Every iteration, finished requests
leave and waiting requests join:

$$
\mathcal{R}_{t+1} = (\mathcal{R}_t \setminus \mathcal{F}_t) \cup \mathcal{A}_t .
$$

Take four requests in four slots that finish after 20, 500, 50 and 1,000 tokens:

<figure class="ie-fig">
<svg viewBox="0 0 720 294" role="img" aria-label="Four requests A, B, C and D finish after 20, 500, 50 and 1,000 tokens. With static batching their slots sit idle until D finishes at iteration 1,000: 2,430 of 4,000 slot-iterations are idle. With continuous batching request E takes A's slot at iteration 21, F takes C's at 51 and G takes B's at 501, so no slot waits for D.">
<text x="10" y="22" class="t-b">Static batching: the batch ends when its longest request ends</text>
<text x="80" y="46" text-anchor="end" class="t-mono">A · 20</text>
<rect x="90" y="34" width="12.0" height="16" class="memory"/>
<rect x="102.0" y="34" width="588.0" height="16" class="waste"/>
<text x="80" y="68" text-anchor="end" class="t-mono">B · 500</text>
<rect x="90" y="56" width="300.0" height="16" class="memory"/>
<rect x="390.0" y="56" width="300.0" height="16" class="waste"/>
<text x="80" y="90" text-anchor="end" class="t-mono">C · 50</text>
<rect x="90" y="78" width="30.0" height="16" class="memory"/>
<rect x="120.0" y="78" width="570.0" height="16" class="waste"/>
<text x="80" y="112" text-anchor="end" class="t-mono">D · 1000</text>
<rect x="90" y="100" width="600.0" height="16" class="memory"/>
<text x="690" y="132" text-anchor="end" class="t-sm">idle slot-iterations: 980 + 500 + 950 = 2,430 of 4,000 (61%)</text>
<text x="10" y="156" class="t-b">Continuous batching: a freed slot refills at the next iteration</text>
<text x="80" y="180" text-anchor="end" class="t-mono">A · 20</text>
<rect x="90" y="168" width="12.0" height="16" class="memory"/>
<rect x="102.0" y="168" width="588.0" height="16" class="shared"/>
<text x="110.0" y="180" class="t-sm">E takes A's slot at iteration 21</text>
<text x="80" y="202" text-anchor="end" class="t-mono">B · 500</text>
<rect x="90" y="190" width="300.0" height="16" class="memory"/>
<rect x="390.0" y="190" width="300.0" height="16" class="shared"/>
<text x="398.0" y="202" class="t-sm">G joins at iteration 501</text>
<text x="80" y="224" text-anchor="end" class="t-mono">C · 50</text>
<rect x="90" y="212" width="30.0" height="16" class="memory"/>
<rect x="120.0" y="212" width="570.0" height="16" class="shared"/>
<text x="128.0" y="224" class="t-sm">F joins at iteration 51</text>
<text x="80" y="246" text-anchor="end" class="t-mono">D · 1000</text>
<rect x="90" y="234" width="600.0" height="16" class="memory"/>
<path d="M90,252 L690,252" class="ln"/><path d="M90,252 L90,257" class="ln"/><text x="90" y="270" text-anchor="middle" class="t-sm">0</text><path d="M240,252 L240,257" class="ln"/><text x="240" y="270" text-anchor="middle" class="t-sm">250</text><path d="M390,252 L390,257" class="ln"/><text x="390" y="270" text-anchor="middle" class="t-sm">500</text><path d="M540,252 L540,257" class="ln"/><text x="540" y="270" text-anchor="middle" class="t-sm">750</text><path d="M690,252 L690,257" class="ln"/><text x="690" y="270" text-anchor="middle" class="t-sm">1000</text>
<text x="390" y="286" text-anchor="middle" class="t-sm">decode iterations (one token per running request per iteration)</text>
</svg>
<figcaption><b>Static against continuous, four slots.</b> Under static batching the
<span class="k-waste">finished slots wait</span> for the longest request. Under iteration-level
scheduling (Orca) each freed slot takes a <span class="k-shared">new request</span> at the next
iteration, so the batch stays full and the KV blocks of finished requests go straight back to work.</figcaption>
</figure>

**Admission by free blocks.** Admit request *r* only if its prompt fits with a watermark *W* of
blocks kept free for growth, in arrival order (FCFS), so a big request at the head of the queue is
not starved by small ones:

$$
\Big\lceil \tfrac{T_{p,r} + 1}{B} \Big\rceil \;\le\; N_{\text{free}} - W .
$$

![Why "some memory is free" is not a safe reason to admit a request](../../assets/excalidraw/panels/serving_scheduler/05.svg){ .xpanel }

**When a decode needs a block and none is free:**

1. Evict cached prefixes nobody is using (reference count 0, K10). This costs future hits only.
2. Otherwise preempt a running request. Our simulator, like vLLM, takes the most recently admitted
   one: it has done the least work and the requests nearly done keep going.
3. **Recompute:** free all its blocks and put it back at the front of the queue with
   prompt + generated tokens as its new prompt. **Swap:** copy its blocks to CPU memory and copy
   them back before it runs again.

Those are the common choices. The full menu, and what each one costs the user:

![The pool is full: eight responses the scheduler can choose from](../../assets/excalidraw/panels/serving_scheduler/04.svg){ .xpanel }

**Chunked prefill** (Sarathi-Serve, Agrawal et al., [arXiv 2403.02310](https://arxiv.org/abs/2403.02310)).
Each iteration has a token budget τ. Decodes take one token each; prompt chunks fill the rest.
A *T*<sub>p</sub>-token prompt needs ⌈*T*<sub>p</sub> / (τ − *B*<sub>dec</sub>)⌉ iterations, and
every iteration processes at most τ tokens, so its time, and every decoding user's ITL, is
bounded by roughly the time of τ tokens. Mixing compute-bound prompt chunks into
bandwidth-bound decode iterations also uses compute that decode alone leaves idle (K04).

<figure class="ie-fig ie-anim">
<video src="../../assets/video/chunked_prefill.webm" poster="../../assets/video/chunked_prefill.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: request A streams tokens when request B arrives with a 4,096-token prompt. Prefilled at once, B freezes A for 76 ms and gets its first token after 72 ms. In chunks of up to 512 tokens per step, A's longest gap is 9 ms and B's first token comes after 77 ms."></video>
<figcaption><b>One long prompt, two schedules.</b> Reading B's <span class="k-compute">whole prompt at once</span> stops A's <span class="k-memory">tokens</span>. Splitting it into chunks keeps A streaming and costs B a few milliseconds of TTFT. <span class="tag theory">theoretical</span> Run by <code>scheduler.simulate</code>, Llama-3-8B on an H100. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

## Build it

[`scheduler.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/scheduler.py)
simulates static, continuous and chunked scheduling over a paged pool, and times every iteration
with the roofline model from K04. Admission and preemption are a few lines each:

```python
# admission: the prompt's blocks are allocated up front, first come first served
need = blocks_for(r.prompt + 1)
if need > free:
    break                                   # FCFS: don't skip ahead

# a decoding request needs one more block and none is free: preempt the newest
while free == 0:
    victim = running[-1]                    # most recently admitted
    running.remove(victim)
    free += victim.blocks
    victim.prompt = victim.prompt + victim.generated   # recompute everything
    ...
```

```text
$ uv run python -c "from inference_lab import scheduler as S; t = S.poisson_trace(200, rate=20.0, seed=3); [print(p, r.preemptions, round(r.itl_p99 * 1e3, 1)) for p in ('continuous', 'chunked') for r in [S.simulate(t, p)]]"
continuous 26 54.2
chunked 0 8.7
```

<span class="tag theory">theoretical</span> The full comparison (Llama-3-8B, one H100, 4,096
blocks of 16, at most 64 running, τ = 512, 200 Poisson arrivals at 20 requests/s, seed 3). The
roofline gives upper bounds on speed; the comparison between policies is the point.

| Trace | Policy | Throughput (tok/s) | TTFT mean (s) | ITL p99 (ms) | Preemptions |
|---|---|---|---|---|---|
| prompts 128–2,048 | static | 2,614 | 4.41 | 6.9 | 0 |
| prompts 128–2,048 | continuous, prefill-first | 3,791 | 0.62 | 54.2 | 26 |
| prompts 128–2,048 | continuous + chunked prefill | 4,313 | 0.03 | 8.7 | 0 |
| prompts 1,024–4,096 | continuous, prefill-first | 1,981 | 7.24 | 81.1 | 16 |
| prompts 1,024–4,096 | continuous + chunked prefill | 2,611 | 4.12 | 9.1 | 27 |

Prefill-first scheduling puts every prefill between some user's tokens, so its p99 ITL is 54.2 ms
against 8.7 ms with chunks. With long prompts chunked prefill still bounds ITL (9.1 ms against
81.1 ms), but the pool is saturated: TTFT is queueing, and the scheduler preempts 27 times. At
that load the fix is fewer bytes per token (Level 1, K13), not a smarter scheduler.

Every number here is pinned in `tests/test_kv_track_numbers.py` (`test_k11_*`). The notebook
[11 · Continuous batching simulation](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/11_continuous_batching_simulation.ipynb)
plots the runs, and `sota_07_chunked_prefill` ([S07](../../sota/techniques.md),
[notebooks](../../lab/notebooks.md)) sweeps the token budget. Or watch the slots refill yourself:

<div data-widget="batching"></div>

## In production

All three engines batch continuously and chunk long prompts. They differ in defaults and in how
they react to pressure.

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | [`--max-num-seqs`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | depends on GPU and entry point: `vllm serve` 1024 on H100/H200 (≥ 70 GiB, not A100), 256 on A100 and GPUs under 70 GiB | most sequences per iteration: caps how many caches grow at once |
| vLLM | `--max-num-batched-tokens` | depends on GPU and entry point: `vllm serve` 8192 on H100/H200, 2048 on A100 and GPUs under 70 GiB; 16384 on ≥ 160 GiB GPUs and for the offline `LLM` class on H100 | the token budget τ per iteration |
| vLLM | `--enable-chunked-prefill` | `True` | split prompts to fit the remaining token budget |
| vLLM | `--long-prefill-token-threshold` | 0 (no cap) | prompts longer than this count as long for chunked prefill |
| vLLM | `--scheduling-policy` | `fcfs` | admission order |
| vLLM | preemption mode | not exposed | the docs give `RECOMPUTE` as the default mode, not `SWAP` |
| SGLang | [`--max-running-requests`](https://docs.sglang.io/advanced_features/server_arguments.html) | `None` | most running requests |
| SGLang | `--chunked-prefill-size` | `None` (set at startup; −1 disables) | largest prompt chunk |
| SGLang | `--max-prefill-tokens` | 16384 | most tokens in one prefill batch |
| SGLang | `--schedule-conservativeness` | 1.0 | higher admits less eagerly; the docs advise raising it when requests are retracted often |
| TensorRT-LLM | [`SchedulerConfig.capacity_scheduler_policy`](https://nvidia.github.io/TensorRT-LLM/latest/legacy/performance/performance-tuning-guide/useful-runtime-flags.html) | `GUARANTEED_NO_EVICT` | a started request is never paused; `MAX_UTILIZATION` packs more requests and may pause some when the KV cache fills |
| TensorRT-LLM | `max_batch_size` · `max_num_tokens` | 2048 · 8192 | most requests and most tokens per iteration |
| TensorRT-LLM | `enable_chunked_prefill` | `False` | split long prompts |
| HF transformers | [`ContinuousBatchingConfig.max_batch_tokens`](https://huggingface.co/docs/transformers/main/en/continuous_batching) | 8192 (lowered if memory is short) | the token budget per forward pass |
| HF transformers | `ContinuousBatchingConfig.safety_margin` | 0.15 with the FIFO scheduler | stop admitting prefills when free blocks fall below this fraction |
| HF transformers | `ContinuousBatchingConfig.cpu_offload_space` | 0.0 (off) | GiB of pinned CPU memory to swap evicted blocks to, instead of recomputing |

Versions: the vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
vLLM's batch defaults read from `EngineArgs.get_batch_defaults` in `vllm/engine/arg_utils.py` on
`main` (`SchedulerConfig`'s 128 / 2048 are only the fallback for an unknown entry point).
TensorRT-LLM policy semantics from its *Useful Runtime Options* guide; defaults read from
`tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI: tensorrt-llm 1.2.1).

**What to watch.** The preemption counter is the first warning sign: requests are being admitted
faster than the pool can grow them. In vLLM it is `vllm:num_preemptions` ("Cumulative number of
preemption from the engine"), with a per-request histogram `vllm:request_num_preemptions`, and the
log line "… is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache
space". Read it next to `vllm:kv_cache_usage_perc` (near 1) and `vllm:num_requests_waiting`
(growing). vLLM's optimization guide suggests a higher
`gpu_memory_utilization`, a lower `max_num_seqs` or `max_num_batched_tokens`, or more tensor or
pipeline parallelism.

**Failure modes.**

- **Preemption cascades.** Recomputing a long victim needs a big prefill, which needs blocks,
  which preempts someone else. Watermarks and batch limits damp this.
- **Starvation.** Without FCFS or aging, small requests can overtake a large one forever.
- **Unbounded queues.** Past saturation, TTFT grows without limit. Rejecting early (HTTP 429) is a
  feature.
- **Prefill bursts.** A burst of 100K-token prompts can fill the chunk budget for seconds.
  Disaggregating prefill from decode is the structural fix ([K16](16-kv-across-machines.md#the-mechanism)).

## Where research is going

- **Stall-free batching.** Sarathi-Serve's chunked prefill is now the default in vLLM. Reported by
  Agrawal et al.: 2.6× higher serving capacity for Mistral-7B on one A100 than vLLM at the time,
  under tail-latency constraints.
- **Offload to cut queueing.** [LayerKV](../../sota/hybrid-memory.md#layerkv) offloads layers of
  the cache so requests wait less for blocks.
- **Recompute part, transfer the rest.** [KVPR](../../sota/hybrid-memory.md#kvpr) splits a
  request's KV into a part to recompute and a part to load, so both run at once ([K15](15-offloading-and-tiers.md#the-mechanism)).
- **Reject early, place well.** [Mooncake](../../sota/hybrid-memory.md#mooncake) predicts load and
  rejects requests it can't serve within SLO, instead of preempting later ([K16](16-kv-across-machines.md)).

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2022 | Orca (Yu et al., OSDI) | iteration-level scheduling: a finished request's slot refills next iteration |
| 2023 | vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | blocks grow on demand, so preemption by swap or recompute becomes part of the scheduler ([card](../../sota/hybrid-memory.md#pagedattention)) |
| 2024 | Sarathi-Serve ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310)) | chunked prefill under a token budget: decode never waits for a whole prompt |
| 2024 | LayerKV ([card](../../sota/hybrid-memory.md#layerkv)), KVPR ([card](../../sota/hybrid-memory.md#kvpr)) | move part of the cache off the GPU instead of preempting whole requests |
| 2025 | vLLM V1 | chunked prefill on by default, and recompute rather than swap as the default preemption mode |

Settled: continuous batching with chunked prefill and admission by blocks. Open: how to predict
output length well enough to admit without preempting, and when moving KV beats recomputing it
([K15](15-offloading-and-tiers.md#work-it-by-hand)).

## Check yourself

??? question "A pool of 4,096 blocks of 16, every request has a 2,000-token prompt. How many requests are admitted, and about how many decode steps until the first preemption?"
    Each needs ⌈2,001 / 16⌉ = 126 blocks (2,016 slots), so **32** are admitted with **64** blocks
    left, and each has 15 spare slots. New blocks are taken at steps 16 and 32, 32 at a time, so
    the pool is empty after step 32 and the first preemption comes at step **48**: about 47
    decode steps of headroom.
    Practice: [Q58](../interview_questions.md#q58), [Q60](../interview_questions.md#q60).

??? question "Token budget 512, 64 decodes running. How many iterations does a 4,096-token prompt take, and why does that protect ITL?"
    512 − 64 = 448 prompt tokens per iteration, so **10** iterations. No iteration processes more
    than 512 tokens, so no decoding user waits longer than one 512-token iteration for its next
    token. Prefill-first would run all 4,096 at once. Practice: [Q42](../interview_questions.md#q42).

??? question "A victim with 2,200 tokens of Llama-3-8B context on an H100: recompute or swap, on paper?"
    Recompute at peak: 3.52 × 10<sup>13</sup> FLOPs / 989 TFLOP/s = **35.6 ms**. Swap out and in
    over PCIe Gen5 at 64 GB/s: 2 × 275 MiB = **9.0 ms**. Swap wins on paper; vLLM V1 still
    recomputes, because it needs no CPU memory or copy scheduling. Practice:
    [Q32](../interview_questions.md#q32).

??? question "Judgement: `vllm:num_preemptions` climbs steadily at peak hours while KV usage sits near 1. What do you change first?"
    The pool is overcommitted: admission lets in more growth than it can serve. First lower
    `--max-num-seqs` (fewer caches growing at once) or raise the pool (`--gpu-memory-utilization`,
    FP8 KV in K13). If waiting requests then pile up, you need more memory per replica or more
    replicas, not a different scheduler. Practice: [Q41](../interview_questions.md#q41),
    [Q59](../interview_questions.md#q59).

## Takeaways

- Admit by free blocks with a watermark, not by request count: running requests keep growing.
- When the pool runs dry, preempt the newest request; vLLM V1 recomputes it, other engines can swap.
- Recompute versus swap depends on context length and link speed; for one 2,200-token Llama-3-8B victim, swap is about 4× cheaper on paper.
- Chunked prefill caps every iteration at the token budget, so long prompts no longer spike everyone's ITL.
- A rising preemption counter is the first warning sign of an overcommitted pool.

<div data-widget="checkpoint" data-module="K11"></div>
