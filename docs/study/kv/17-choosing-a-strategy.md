---
title: "K17 · Choosing a strategy"
description: >-
  Given a workload, which KV techniques, in which order? A 10-step triage, the order of reach
  from free to expensive, three tiers of cost, and three workloads worked end to end: 128K
  document QA on 8 H100s, a support bot with a shared system prompt, and an 8B model on a 24 GB card.
---

# K17 · Choosing a strategy

<p class="lede">Sixteen modules gave you a toolbox: smaller heads, latents, windows, pages, shared prefixes, schedulers, eviction, quantization, low rank, tiers, routing. A real workload never needs all of them, and the wrong one can cost you accuracy you can't get back. This module is about the order you reach for them, and how to tell when to stop.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/strategy_picker.webm" poster="../../assets/video/strategy_picker.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: on 8 GPUs with 640 GB together the weights take 141 GB and one 128K document 43 GB of cache, so 10 documents fit before memory runs out. With the cache in 8 bits, 20 fit."></video>
<figcaption><b>A strategy is a walk, not a recipe.</b> Compute a number, see what <span class="k-waste">runs out</span> first, fix that, and compute again. This is workload (a) below: 128K-token documents for Llama-3-70B on eight H100s, keeping 10% of the memory free. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K17"></div>

## The question

Given a workload, which KV techniques do you use, and in which order?

Kiely (*Inference Engineering*, §5.3.4) points out that "long context" is a circular idea: a
sequence counts as long once its KV cache starts causing trouble. Depending on the model, the
hardware, the engine and the traffic, that can start at 32K, 64K or 128K tokens. So the answer is
never a fixed recipe. It is a walk: compute a few numbers, find the first resource that runs out,
fix that with the cheapest lever that works, and compute again.

You meet this question as a design review ("we need 128K context on our 70B, what do we change?")
or as a bill ("cut the GPU count by 40% without a quality regression"). Either way, the wrong first
move is to reach for the most interesting paper.

## Intuition first

Every technique in Part 1 lives on one layer of the serving stack. Some change what each token
caches (the model). Some change how much of it is kept and where (the cache). Some change how
attention reads it (the kernel). Some change when and where requests run (the runtime).

<figure class="ie-fig">
<svg viewBox="0 0 720 362" role="img" aria-label="The inference route stack in four layers. Model, what each token caches: GQA and MQA, MLA, cross-layer attention and windows, hybrids such as Jamba and Qwen3-Next; all need training. Cache, how much is kept and where: paging, prefix reuse and offloading to tiers G2 to G4 are lossless; FP8 or INT4 KV, eviction and low rank are lossy. Kernel, how attention reads it: FlashAttention and the paged-attention kernel are lossless; low-bit KV kernels and sparse fetch such as Quest are lossy. Runtime, when and where it runs: batching, admission, chunked prefill, affinity routing, prefill/decode split and context parallelism, all lossless.">
<text x="10" y="20" class="t-b">The inference route stack: every KV technique lives on one layer</text>
<rect x="10" y="34" width="700" height="64" rx="6" class="box"/>
<text x="22" y="62" class="t-b">Model</text>
<text x="22" y="80" class="t-sm">what each token caches</text>
<rect x="178" y="52" width="69" height="28" rx="4" class="compute"/>
<text x="212.5" y="70" text-anchor="middle" class="t-sm">GQA / MQA</text>
<rect x="255" y="52" width="32" height="28" rx="4" class="compute"/>
<text x="271" y="70" text-anchor="middle" class="t-sm">MLA</text>
<rect x="295" y="52" width="87" height="28" rx="4" class="compute"/>
<text x="338.5" y="70" text-anchor="middle" class="t-sm">CLA, windows</text>
<rect x="390" y="52" width="173" height="28" rx="4" class="compute"/>
<text x="476.5" y="70" text-anchor="middle" class="t-sm">Hybrids: Jamba, Qwen3-Next</text>
<rect x="10" y="106" width="700" height="64" rx="6" class="box"/>
<text x="22" y="134" class="t-b">Cache</text>
<text x="22" y="152" class="t-sm">how much is kept, and where</text>
<rect x="178" y="124" width="51" height="28" rx="4" class="memory"/>
<text x="203.5" y="142" text-anchor="middle" class="t-sm">Paging</text>
<rect x="237" y="124" width="87" height="28" rx="4" class="memory"/>
<text x="280.5" y="142" text-anchor="middle" class="t-sm">Prefix reuse</text>
<rect x="332" y="124" width="99" height="28" rx="4" class="memory"/>
<text x="381.5" y="142" text-anchor="middle" class="t-sm">Offload, G2–G4</text>
<rect x="439" y="124" width="93" height="28" rx="4" class="waste"/>
<text x="485.5" y="142" text-anchor="middle" class="t-sm">FP8 / INT4 KV</text>
<rect x="540" y="124" width="63" height="28" rx="4" class="waste"/>
<text x="571.5" y="142" text-anchor="middle" class="t-sm">Eviction</text>
<rect x="611" y="124" width="63" height="28" rx="4" class="waste"/>
<text x="642.5" y="142" text-anchor="middle" class="t-sm">Low rank</text>
<rect x="10" y="178" width="700" height="64" rx="6" class="box"/>
<text x="22" y="206" class="t-b">Kernel</text>
<text x="22" y="224" class="t-sm">how attention reads it</text>
<rect x="178" y="196" width="99" height="28" rx="4" class="memory"/>
<text x="227.5" y="214" text-anchor="middle" class="t-sm">FlashAttention</text>
<rect x="285" y="196" width="87" height="28" rx="4" class="memory"/>
<text x="328.5" y="214" text-anchor="middle" class="t-sm">Paged kernel</text>
<rect x="380" y="196" width="118" height="28" rx="4" class="waste"/>
<text x="439" y="214" text-anchor="middle" class="t-sm">Low-bit KV kernel</text>
<rect x="506" y="196" width="136" height="28" rx="4" class="waste"/>
<text x="574" y="214" text-anchor="middle" class="t-sm">Sparse fetch (Quest)</text>
<rect x="10" y="250" width="700" height="64" rx="6" class="box"/>
<text x="22" y="278" class="t-b">Runtime</text>
<text x="22" y="296" class="t-sm">when and where it runs</text>
<rect x="178" y="268" width="63" height="28" rx="4" class="memory"/>
<text x="209.5" y="286" text-anchor="middle" class="t-sm">Batching</text>
<rect x="249" y="268" width="69" height="28" rx="4" class="memory"/>
<text x="283.5" y="286" text-anchor="middle" class="t-sm">Admission</text>
<rect x="326" y="268" width="106" height="28" rx="4" class="memory"/>
<text x="379" y="286" text-anchor="middle" class="t-sm">Chunked prefill</text>
<rect x="440" y="268" width="112" height="28" rx="4" class="memory"/>
<text x="496" y="286" text-anchor="middle" class="t-sm">Affinity routing</text>
<rect x="560" y="268" width="93" height="28" rx="4" class="memory"/>
<text x="606.5" y="286" text-anchor="middle" class="t-sm">P/D split, CP</text>
<rect x="10" y="336" width="14" height="14" rx="2" class="compute"/><text x="30" y="348" class="t-sm">needs training (cost tiers b, c)</text>
<rect x="252" y="336" width="14" height="14" rx="2" class="memory"/><text x="272" y="348" class="t-sm">serving-only, lossless</text>
<rect x="434" y="336" width="14" height="14" rx="2" class="waste"/><text x="454" y="348" class="t-sm">serving-only, lossy: eval gate</text>
</svg>
<figcaption><b>Four layers, three prices.</b> <span class="k-compute">Model-layer</span> changes need
training: GQA and MLA (K05, K06), cross-layer sharing and windows (K07), hybrids (K08).
<span class="k-memory">Lossless serving levers</span> change where and when bytes live: paging (K09),
prefix reuse (K10), scheduling (K11), tiers (K15), routing and P/D (K16).
<span class="k-waste">Lossy serving levers</span> change the bytes themselves: eviction and selection
(K12), quantization (K13), low rank (K14). Only the last group can silently change an answer.
The sketch below names the problem each layer solves.</figcaption>
</figure>

Two rules fall out of the picture. **Fix the layer that is actually short.** Paging cannot shrink one
request's cache, and quantization cannot fix a queue. And **prefer the lossless chip on a layer
before the lossy one**, because a lossless lever can only cost you speed, never an answer.

![Five layers of the serving stack and the class of problem each one owns](../../assets/excalidraw/panels/serving_stack/07.svg){ .xpanel }

For the scenario view of the same question (eight workloads from the survey, each with what fits
and what to avoid), read [Which method for which workload](../../sota/scenarios.md). This page
does not repeat it. It gives you the walk and the arithmetic that put a workload into one of those
eight boxes.

## Work it by hand

### The 10-step triage

Walk the steps in order. Each one asks a question, computes one number, and points at the module
that teaches it. Stop at the first step whose number says "no": that is the problem to fix. The
last column runs the walk for workload (a) below, 128K-token document QA on Llama-3-70B with
tensor parallelism over 8 H100s.

| Step | Ask | Compute | Module | Workload (a) |
|---|---|---|---|---|
| 1 · Fit the weights | Do the weights fit, per GPU? | params × bytes ÷ GPUs | [K03](03-kv-memory-math.md) | 141.2 GB ÷ 8 = **17.65 GB** per GPU: yes |
| 2 · Size the KV | How many bytes does one token cost? One request? | 2 · L · H<sub>kv</sub> · d<sub>h</sub> · s, × tokens | [K03](03-kv-memory-math.md) | **327,680 B**; one 128K request **42.95 GB** |
| 3 · Capacity | How many requests fit after weights and reserve? | (0.9 · HBM − weights) ÷ KV per request | [K03](03-kv-memory-math.md), [K05](05-mqa-gqa.md)–[K08](08-state-instead-of-cache.md) | 434.8 GB free: **10** requests (BF16), **20** with FP8 KV |
| 4 · Fragmentation | Is memory lost to reservations or holes? | waste ≤ (block − 1) × bytes per token | [K09](09-fragmentation-and-paging.md) | paged, block 16: at most **4.9 MB** per request |
| 5 · Attention IO | Does attention move more bytes than the cache itself? | T × T score tile per head | [K04](04-why-decode-is-memory-bound.md), [K09](09-fragmentation-and-paging.md) | one head's 128K × 128K BF16 scores would be **34.4 GB**: use fused (Flash) kernels, never materialise |
| 6 · Bandwidth | What TPOT do the bytes allow? | (weights + batch × KV) ÷ HBM bandwidth | [K04](04-why-decode-is-memory-bound.md) | **21.3 ms** floor at batch 10 |
| 7 · Scheduling | Are requests queued or preempted for blocks? | admission in blocks, preemptions per minute | [K11](11-cache-pressure.md) | admit by blocks, cap at 10; chunked prefill on |
| 8 · Long context | Does one request outgrow one GPU or one node? | KV per request vs pool | [K07](07-layers-and-windows.md), [K12](12-eviction.md)–[K16](16-kv-across-machines.md) | 42.95 GB fits the 434.8 GB pool: no CP needed |
| 9 · TTFT | Is the first token late? | queue + prefill | [K04 diagnosis](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot) | prefill alone **5.19 s** at peak: reuse prefixes, chunk |
| 10 · TPOT | Are later tokens slow? | step 6, measured | [K04 diagnosis](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot) | bound by bytes; FP8 doubles batch at the same 21.3 ms |

The same ten questions as a flow you can walk with a finger:

![Ten questions in order, each with the fix to reach for](../../assets/excalidraw/panels/serving_stack/08.svg){ .xpanel }

Steps 1–3 are capacity, 4–6 are how well the bytes are used, 7–8 are who gets the bytes, and 9–10
are what the user feels. For 9 and 10, read the two numbers together with the
[diagnosis table in K04](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot): a high TTFT with a
fine TPOT points at the queue and prefill; a high TPOT points at bytes per step.

### Workload (a): 128K document QA, Llama-3-70B on 8 H100s

This is interview question [Q47](../interview_questions.md#q47). The documents are long, the answers
short, and the answers must be right. In the survey's terms it is
[prefill-heavy](../../sota/scenarios.md#s6) and close to
[accuracy-critical](../../sota/scenarios.md#s7). (The original Llama-3-70B was trained to 8K tokens;
Llama-3.1-70B has the same shapes and a 128K window, so read the model as that.)

1. **Fit and size.** Weights 141.2 GB, 17.65 GB per GPU. KV 327,680 B per token, so one 128K
   document is 131,072 × 327,680 B = **42.95 GB**.
2. **Capacity.** K03's rule keeps 10% in reserve: 0.9 × 640 − 141.2 = 434.8 GB for KV, which holds
   1,326,904 tokens: **10** concurrent documents. FP8 KV (K13) doubles that to **20**.
3. **Bandwidth.** At batch 10, every decode step streams the weights once plus ten caches. Across
   8 × 3.35 TB/s that is a TPOT floor of **21.3 ms**. With FP8 KV at batch 20, the bytes per step
   are the same, so the floor is the same 21.3 ms and throughput doubles.
4. **TTFT.** Prefilling 128K tokens takes 41.5 s of one H100 at peak, **5.19 s** split ideally over
   eight. That is the real problem. Two lossless levers: [prefix caching](10-prefix-caching.md),
   because users ask several questions about the same document, and
   [chunked prefill](11-cache-pressure.md#the-mechanism), so a new document does not freeze the
   decodes already running. If traffic is large, [P/D disaggregation](16-kv-across-machines.md)
   moves prefill to its own pool.
5. **Lossy?** Eviction (K12) is out: a document QA question can be about any sentence, and a
   needle evicted during prefill is gone. FP8 KV is the one lossy step worth testing, behind the
   eval gate in [In production](#in-production).

**Decision.** Paged KV with prefix caching and chunked prefill (all lossless), batch capped at 10 by
block admission. Then FP8 KV for 20, only if the eval gate passes.

### Workload (b): a support bot with a 2K system prompt

This is [Q31](../interview_questions.md#q31): 1,000 concurrent chats on Llama-3-8B, all starting
with the same 2,000-token system prompt, each running for several turns. The survey's
[multi-turn scenario](../../sota/scenarios.md#s5).

1. **Duplication.** The shared prompt is 2,000 × 131,072 B = **250 MiB**. Stored once per user it is
   1,000 × 250 MiB = **244.1 GiB**, more than three H100s of pure copies. Stored once in a prefix cache it is
   250 MiB.
2. **Prefill saved.** Every hit skips 2,000 tokens of prefill, about **32.4 ms** per request on an
   H100 at peak, straight off TTFT.
3. **Across replicas.** Each turn resends the whole conversation. K16's chat trace showed what routing
   is worth: **89.4%** hit rate with session affinity against **76.4%** with round-robin, at the same
   cache size.
4. **What to avoid.** Permanent eviction keyed to the current turn (H2O-style): the next turn may ask
   about what was dropped.

**Decision.** Prefix caching with the static text first and volatile text (names, timestamps) last
([K10](10-prefix-caching.md)), and session-affinity or prefix-aware routing
([K16](16-kv-across-machines.md)). Both are lossless and need no model change.

### Workload (c): an 8B model on a 24 GB card

A single-user assistant on one workstation card, Llama-3-8B, long documents. The survey's
[edge scenario](../../sota/scenarios.md#s4): no fast second tier, memory is a wall.

1. **Fit.** BF16 weights take 16.0 GB. With a 10% reserve, 0.9 × 24 − 16.0 = **5.6 GB** is left for KV.
2. **Size.** Llama-3-8B already uses GQA with 8 KV heads (K05): 131,072 B per token. 5.6 GB holds
   **42,724** tokens. A 128K document needs **17.2 GB**: no.
3. **Quantize.** KIVI-2 (K13) stores keys per channel and values per token at 2 bits, about 3
   effective bits with its scales: **24,576 B** per token. Now 5.6 GB holds **227,864** tokens, and the
   128K document takes **3.22 GB**.
4. **Bound it.** For a chat that keeps growing, add a hard cap: attention sinks plus a
   4,096-token window (StreamingLLM, K12). The cache then stays at **0.537 GB** in BF16, or about
   **100.7 MB** at KIVI-2, however long the conversation runs.

**Decision.** A GQA model, KIVI-2 and a sink-plus-window cap. Both of the last two are lossy, so both
go through the eval gate, on long-document tasks specifically. The window also means the model
forgets anything older than 4,096 tokens that is not a sink: say so in the product.

**Now you try.** Workload (a) again, but the team wants **40** concurrent 128K documents on the same
8 H100s. Which lever gets there, and what does it cost?

??? success "Answer"
    BF16 fits 10 and FP8 fits 20, so even FP8 KV is 2× short. You need 40 × 42.95 GB =
    1,718 GB of BF16 KV, or 859 GB at FP8, against a 434.8 GB pool. The options: more GPUs (four
    nodes at BF16, two at FP8: cost, no risk); prefix sharing if many requests hit the same documents
    (free, if the traffic allows it); a 4-bit KV (cost: a harder eval gate); or a model with a smaller
    KV, such as an MLA model (cost: a model change, tier (b) or (c) below). Eviction is the wrong
    lever for document QA. Practice: [Q47](../interview_questions.md#q47).

## The mechanism

### The order of reach

Reach for levers in this order, and stop as soon as the numbers fit:

1. **The architecture you were given.** Read off H<sub>kv</sub>, d<sub>h</sub>, L, any window or
   latent. It sets bytes per token, and nothing below changes it. If you are choosing the model,
   this is the biggest lever you will ever have (K05–K08).
2. **Lossless memory management.** Paging removes reservation waste (K09), prefix reuse removes
   duplication (K10), scheduling decides who holds blocks (K11). None of them change a single
   output token.
3. **Tiers, if reuse exists and the link is above the crossover.** Offloading pays only when the
   parked KV comes back (multi-turn, shared documents, agents) and when loading it beats recomputing
   it (K15's crossover). Across machines, the same logic gives routing and P/D hand-off (K16).
4. **Lossy methods, only behind an eval gate.** Quantization (K13), eviction and selection (K12),
   low rank and merging (K14). Each trades accuracy for bytes; the gate decides whether the trade is
   invisible for your product.

### Three tiers of cost

The order of reach sorts levers by risk. Sort them by what they cost to adopt, and you get three
tiers:

| Tier | What changes | Examples | Cost to adopt | Risk |
|---|---|---|---|---|
| (a) Serving-only, no retraining | engine configuration | paging, prefix reuse, scheduling, KV quantization, offload | a flag and a load test | none for the lossless ones; the eval gate for KV quantization |
| (b) Architecture change with uptraining | the checkpoint, converted then briefly retrained | MHA → GQA (K05), MHA → MLA (K06) | a training run and a full eval | quality shifts everywhere, not only at long context |
| (c) New architecture | the model family | hybrids such as Jamba and Qwen3-Next (K08) | pretraining, or adopting someone else's model | new serving code paths: recurrent state breaks token-granular prefix caching (K08) |

Tier (a) is where most production wins come from, because it can be rolled back in minutes. Tiers
(b) and (c) are decided when the model is chosen, not during an incident.

### How combinations interact

Combinations are where two techniques cover each other's wall ([Combinations](../../sota/combination.md),
survey §3.5). Two interactions matter most.

**Quantization and eviction compound the error.** Eviction chooses tokens by attention scores.
Quantize the keys first, and the scores used to choose are already distorted, so the wrong tokens
may be kept, and the kept ones are then stored at low precision too. [Q-Hitter](../../sota/combination.md#q-hitter)
exists because of this: it scores tokens by importance *and* by how well they quantize. When you
stack two lossy methods, evaluate the stack, not each method alone.

**Quantization and offloading multiply the effective bandwidth.** A link moves bytes, not tokens.
Quantize the KV before it moves, and every byte carries more tokens. The toy 7B's 100K-token prefix
reloads from CPU memory over PCIe Gen5 at 64 GB/s in:

| KV format | Reload time | Effective tokens per second over the link |
|---|---|---|
| FP16 | **102.4 ms** | 1× |
| FP8 | **51.2 ms** | 2× |
| INT4 (no scale metadata) | **25.6 ms** | 4× |

That is the idea behind [FlexGen](../../sota/combination.md#flexgen) (4-bit KV and weights, placed
across GPU, CPU and disk), [ShadowKV](../../sota/combination.md#shadowkv) (a low-rank key on the GPU,
values fetched sparsely from the CPU) and [TailorKV](../../sota/combination.md#tailorkv) (quantize the
layers that spread attention, offload and select in the layers that concentrate it). It also lowers
K15's crossover: fewer bytes per token means loading beats recomputing on slower links.

## Build it

There is no new code in this module: every number above comes from functions earlier modules
built and tested. Workload (a) in five calls:

```text
$ uv run python -c "from inference_lab import kv_math as K, disagg as D; m, h = K.LLAMA3_70B, K.H100_SXM; print('weights/GPU GB', K.weight_bytes(m) / 8 / 1e9); print('KV per 128K GB', round(K.kv_cache_bytes(m, 131072) / 1e9, 2)); [print(d, 'requests', K.max_concurrent_tokens(m, h, n_gpus=8, kv_dtype=d) // 131072) for d in ('bf16', 'fp8')]; print('prefill s (TP-8, peak)', round(D.prefill_time(m, h, 131072) / 8, 2)); q = K.step_cost(m, 10, 1, 131072)[1]; print('TPOT floor ms', round(q / (8 * h.bandwidth_tbs * 1e12) * 1e3, 1))"
weights/GPU GB 17.65
KV per 128K GB 42.95
bf16 requests 10
fp8 requests 20
prefill s (TP-8, peak) 5.19
TPOT floor ms 21.3
```

The functions: `kv_bytes_per_token`, `kv_cache_bytes` and `max_concurrent_tokens` from
[`kv_math.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kv_math.py)
(K03), `step_cost` (K04), `prefill_time` from `disagg.py` (K16), `load_s_per_token` from
`tiers.py` (K15) and `bytes_per_elem` from `quant.py` (K13).

<span class="tag theory">theoretical</span> Peak FLOP/s, nominal bandwidth, ideal tensor-parallel
scaling and a 10% reserve: bounds, not measurements. Every number on this page is pinned in
`tests/test_kv_track_numbers.py` (`test_k17_*`).

## In production

**The eval gate.** Before any lossy method reaches users, it passes the same check Kiely
(*Inference Engineering*, §5.1.3) gives for quantized weights. There are three kinds of check,
each compared with the unmodified baseline:

1. **Perplexity** on held-out text. Cheap and fast; it catches gross damage, not subtle damage.
2. **Public benchmarks** of the kind your product needs (general knowledge, code, long-context
   retrieval such as needle-in-a-haystack or RULER for KV methods).
3. **Your own product evals**: real prompts, scored the way your product is judged.

The bar is a difference you cannot tell from run-to-run noise. Kiely's book frames quantization as
a scale, not a yes-or-no choice, and the same holds for the KV cache. Try FP8 before 4-bit, and try
quantizing the KV of most layers before all of them.
For KV methods, add one check the weight-quantization literature does not need: **evaluate at the
context lengths you serve**. Eviction and low-bit keys hurt most at long context, which a short-prompt
benchmark never reaches.

**Roll out one lever at a time.** Change one knob, compare TTFT, TPOT, preemptions and the eval
scores, then change the next. Two changes at once make a regression impossible to attribute, and
combinations can interact (above). The knob names and the metrics to watch are in
[K18 · Production runbook](18-production-runbook.md).

**Failure modes.**

- **Solving the wrong layer.** Quantizing the KV to fix a TTFT problem that was really a cold prefix
  cache. Walk the triage first.
- **Benchmarks that are too short.** A lossy method that passes at 4K and fails at 64K.
- **A lossy method in an accuracy-critical path.** Legal, medical, financial and long-chain
  reasoning workloads: the survey (§5.7) recommends lossless memory management only.

## Where research is going

- **Combinations that know about each other.** [Q-Hitter](../../sota/combination.md#q-hitter) picks
  tokens that are both important and easy to quantize; [TailorKV](../../sota/combination.md#tailorkv)
  picks per layer. Open: a general way to predict how two lossy methods interact without
  evaluating every pair.
- **Compression that survives the next question.** [KVzip](../../sota/eviction.md#kvzip) compresses
  without knowing the query, so one cache serves later turns; RocketKV's multi-turn variant keeps
  every token. Settled: query-keyed permanent eviction is a poor fit for chat.
- **Choosing the architecture for the cache.** [MLA](../../sota/new-attention.md#mla) and hybrids
  such as [Kimi Linear](../../sota/new-attention.md#kimi-linear) move the problem into tier (b) or
  (c). Open: how much exact retrieval the hybrids keep at a million tokens.
- **A cluster-wide KV layer.** [Mooncake](../../sota/hybrid-memory.md#mooncake) and
  [LMCache](../../sota/hybrid-memory.md#lmcache) make tiers and routing a shared service, so the
  order of reach applies across a fleet instead of one engine.

## Check yourself

??? question "Calculate: 1,000 chats share a 2,000-token system prompt on Llama-3-8B. What does prefix caching save in memory, and in prefill per request?"
    The prompt's KV is 2,000 × 131,072 B = **250 MiB**. Unshared, 1,000 copies are **244.1 GiB**;
    shared, one copy. Each hit skips 2,000 tokens of prefill, about **32.4 ms** on an H100 at peak.
    Practice: [Q31](../interview_questions.md#q31).

??? question "Calculate: Llama-3-8B on a 24 GB card with a 10% reserve. How many tokens fit in BF16 KV, and with KIVI-2?"
    0.9 × 24 − 16.0 = 5.6 GB free. At 131,072 B per token: **42,724** tokens. At KIVI-2's 24,576 B
    per token (about 3 effective bits): **227,864** tokens, enough for a 128K document (3.22 GB).

??? question "Judgement: a contract-analysis agent reasons over 100-page agreements. A colleague proposes H2O eviction plus 2-bit KV to double the batch. Accept?"
    Reject. This is accuracy-critical reasoning: one dropped clause or a distorted key can change
    the conclusion, and the error compounds across a long chain of steps. The survey (§5.7)
    recommends hybrid-memory methods that leave the cache exact, and advises against eviction and
    compression here. Stacking two lossy methods also compounds their errors. Get the batch from the
    lossless levers first: paging, prefix reuse for shared templates, a CPU tier for idle sessions,
    more GPUs. FP8 KV is the most you would test, and only if the eval gate on long contracts shows
    no difference. Practice: [Q63](../interview_questions.md#q63).

??? question "Why does paging come before quantization in the order of reach, if quantization saves more memory?"
    Paging is lossless and changes no output, so its only risk is speed. It removes reservation waste
    that can be most of the pool (K09). Quantization changes the bytes attention reads, so it needs an
    eval gate. Spend the free capacity first; then decide whether you still need the lossy kind.

??? question "Judgement: a 1M-token product on 80 GB GPUs. Where do you start?"
    At step 8 of the triage, after steps 1–3 say no single GPU holds the cache. Lossless first:
    context parallelism pools memory (K16) but moves the bottleneck to the links. Then shrink the cache
    itself: FP8 KV, and if you can choose the model, MLA or a hybrid with few full-attention layers
    (tiers (b), (c)). Practice: [Q50](../interview_questions.md#q50) and
    [Q62](../interview_questions.md#q62).

## Takeaways

- Walk the 10 steps in order and fix the first one that fails; the rest may never matter.
- Reach for the model you have, then lossless memory management, then tiers, and only then lossy methods behind an eval gate.
- Serving-only levers can be rolled back in minutes; architecture changes are decided when the model is chosen, not during an incident.
- Stacked lossy methods compound their errors; quantization before offloading multiplies the link's effective bandwidth.
- For accuracy-critical reasoning, stay lossless: buy capacity with paging, prefix reuse, tiers and GPUs.

<div data-widget="checkpoint" data-module="K17"></div>
