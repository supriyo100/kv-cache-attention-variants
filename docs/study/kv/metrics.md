---
title: "TTFT, TPOT, ITL, throughput and goodput, explained with short animations"
description: >-
  What each LLM serving metric measures, how to calculate it, and which technique moves it: smaller
  KV caches, batch size, continuous batching, chunked prefill, prefix caching and speculative
  decoding, each in an animation of about 20 seconds.
---

# Speed metrics in motion

<p class="lede">People say a model is "fast" and mean different things: the first word came quickly, the
words kept flowing, or the server handled a crowd. Each has its own number. Learn the numbers first, then
watch six techniques move them.</p>

Each clip is about 20 seconds long, has no sound, and loops. Times marked
<span class="tag theory">theoretical</span> are calculated from model shapes and datasheet speeds.
They are lower bounds, so a real server is slower, but the comparisons show which way each metric moves.

## The numbers one user feels

<figure class="ie-fig ie-anim">
<video src="../../assets/video/metrics_timeline.webm" poster="../../assets/video/metrics_timeline.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: one request waits 40 ms in the queue, spends 120 ms in prefill, then emits eight tokens. TTFT is 160 ms. The seven gaps are 25 ms except one of 95 ms, so TPOT is 35 ms, the whole answer takes 405 ms, and the user sees 28.6 tokens per second."></video>
<figcaption><b>Five numbers from one request.</b> TTFT covers the <span class="k-waste">queue</span> and the <span class="k-compute">prefill</span>. After that, every gap between <span class="k-memory">tokens</span> is an ITL, and TPOT is their average. The times are an example. The 95 ms stall barely shows in the average, which is why p99 ITL is watched too. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

| Metric | What it answers | How to calculate it | What it is made of |
|---|---|---|---|
| **TTFT**, time to first token | How long until something appears? | first token − arrival | queue wait + prefill |
| **ITL**, inter-token latency | How long is this pause? | one gap between two tokens | one decode step, plus anything that interrupts it |
| **TPOT**, time per output token | How fast does the text flow? | (last − first token) ÷ (N − 1) | the average ITL |
| **TPS**, tokens per second for one user | The same, as a speed | 1000 ÷ TPOT in ms | |
| **E2E**, end-to-end latency | How long is the whole answer? | TTFT + (N − 1) × TPOT | everything |

**p99** means the value that 99% of measurements stay under. Averages hide rare stalls, and users
notice stalls, so set targets on p99 TTFT and p99 ITL as well as the averages.

## The numbers the whole server delivers

**Throughput** is output tokens per second across all users. **Goodput** counts only the requests that
met their latency targets. A server can raise throughput while its goodput falls, and this clip shows how.

<figure class="ie-fig ie-anim">
<video src="../../assets/video/batch_tradeoff.webm" poster="../../assets/video/batch_tradeoff.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: as the batch grows from 1 to 64, time per token rises from 4.9 to 15.0 ms while total throughput rises from 203 to 4,257 tokens per second. With a 10 ms target, batch 64 misses it and batch 32, at 9.9 ms and 3,230 tokens per second, has the best goodput."></video>
<figcaption><b>Throughput against TPOT.</b> A bigger batch shares each read of the weights, so the GPU produces <span class="k-compute">more tokens in total</span> while each user waits <span class="k-memory">longer per token</span>. Goodput counts only what meets the target. <span class="tag theory">theoretical</span> Llama-3-8B on an H100, 4,096 cached tokens per request. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

The arithmetic for batch 32: one step reads 16 GB of weights and 32 × 4,096 × 131,072 bytes of cache,
about 33.2 GB in all. At 3.35 TB/s that takes 9.9 ms, which is the TPOT. The step makes 32 tokens,
so throughput is 32 ÷ 9.9 ms ≈ 3,230 tokens per second. [K04](04-why-decode-is-memory-bound.md) derives this.

## Techniques that shorten TTFT

TTFT is queue plus prefill, so there are two ways to cut it: compute less of the prompt, or wait less.

### Prefix caching: compute less

<figure class="ie-fig ie-anim">
<video src="../../assets/video/prefix_ttft.webm" poster="../../assets/video/prefix_ttft.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: the first user's 2,200-token prompt is computed in full, for a TTFT of 36.9 ms. The second user reuses the 2,000 shared tokens and computes only 200, for a TTFT of 4.9 ms. Both then wait 4.9 ms per token."></video>
<figcaption><b>A prefix hit moves TTFT, not TPOT.</b> The second user skips the <span class="k-shared">shared tokens</span> and computes only their own. Decode still reads the whole cache at every step, so the tokens arrive no faster. <span class="tag theory">theoretical</span> Llama-3-8B on an H100, with no queue. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

[K10](10-prefix-caching.md) shows how the blocks are matched and shared.

### Continuous batching: wait less

<figure class="ie-fig ie-anim">
<video src="../../assets/video/batching_slots.webm" poster="../../assets/video/batching_slots.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: eight requests in four slots. Static batching takes 19 steps with 68 percent of slots busy, and request E waits 12 steps. Continuous batching takes 16 steps with 81 percent busy, and E waits 3 steps."></video>
<figcaption><b>Static against continuous batching.</b> With static batching, finished slots <span class="k-waste">sit idle</span> until the longest request ends. With continuous batching a waiting request <span class="k-shared">takes the slot at once</span>, which raises throughput and shortens the queue part of TTFT. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

[K11](11-cache-pressure.md) covers admission, and what happens when memory runs out.

## Techniques that steady ITL

### Chunked prefill: stop long prompts from freezing everyone

<figure class="ie-fig ie-anim">
<video src="../../assets/video/chunked_prefill.webm" poster="../../assets/video/chunked_prefill.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: request A streams tokens when request B arrives with a 4,096-token prompt. Prefilled at once, B freezes A for 76 ms and gets its first token after 72 ms. In chunks of up to 512 tokens per step, A's longest gap is 9 ms and B's first token comes after 77 ms."></video>
<figcaption><b>One long prompt, two schedules.</b> Reading B's <span class="k-compute">whole prompt at once</span> stops A's <span class="k-memory">tokens</span>. Splitting it into chunks keeps A streaming and costs B a few milliseconds of TTFT. <span class="tag theory">theoretical</span> Run by <code>scheduler.simulate</code>, Llama-3-8B on an H100. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

The mean hides this. A's TPOT is 6.0 ms with the whole prompt at once and 5.4 ms with chunks, a small
difference. Its worst gap is 76 ms against 9 ms. [K11](11-cache-pressure.md#the-mechanism) explains the token budget.

## Techniques that lower TPOT

In decode, the GPU mostly waits for bytes. Either read fewer bytes per step, or get more tokens from each step.

### A smaller cache: read fewer bytes

<figure class="ie-fig ie-anim">
<video src="../../assets/video/tpot_bytes.webm" poster="../../assets/video/tpot_bytes.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: bytes read per decode step for 16 requests of 4,096 tokens. Weights are 16 GB each time. The cache is 34.4 GB with MHA, 8.6 GB with GQA and 4.3 GB with GQA in FP8, and time per token falls from 15.0 to 7.3 to 6.1 ms."></video>
<figcaption><b>TPOT is a bandwidth bill.</b> Each step reads the weights once and every request's <span class="k-memory">cache</span>, so a smaller cache gives faster tokens until the weights dominate. <span class="tag theory">theoretical</span> Llama-3-8B shape on an H100, from the roofline model. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

See [K05](05-mqa-gqa.md) for sharing heads, [K06](06-mla.md) for compression and
[K13](13-quantization.md) for 8-bit caches. Eviction works the same way: [K12](12-eviction.md) drops tokens,
so there are fewer to read.

### Speculative decoding: get more tokens per step

<figure class="ie-fig ie-anim">
<video src="../../assets/video/spec_decode.webm" poster="../../assets/video/spec_decode.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: an ordinary decoder makes one token per large-model pass, 5 tokens in the time shown. With speculative decoding a small model drafts four tokens and the large model checks them in one pass, making 13 tokens in the same time."></video>
<figcaption><b>Several tokens per large pass.</b> A <span class="k-shared">small model</span> drafts four tokens and the <span class="k-compute">large model</span> checks them together. It keeps the drafts up to the first <span class="k-waste">rejection</span> and adds one token of its own. <span class="tag theory">theoretical</span> It assumes 80% of guesses are right and a draft token costs 10% of a large pass. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

The gain shrinks when guesses are often wrong, or when a large batch already keeps the GPU's compute
busy. [Step 12](../../path/12-scaling-out.md) has the formula and the proof that the output stays the same.

## Which technique moves which metric

| Technique | TTFT | TPOT | ITL spikes | Throughput | Main cost |
|---|---|---|---|---|---|
| Prefix caching | **shorter** on a hit | same | fewer long prefills | higher | memory for kept prefixes |
| Continuous batching | **shorter** queue | can rise as slots fill | long prompts can cause them | **higher** | a scheduler that runs every step |
| Chunked prefill | slightly longer for the long prompt | slightly higher while chunks run | **much smaller** | about the same | a token budget to tune |
| Smaller cache per token (GQA, MLA, FP8) | shorter queue under load | **lower** | same | **higher**, more requests fit | chosen with the model, or an accuracy check |
| Bigger batch | shorter queue | higher | same | **higher** | goodput falls past the target |
| Speculative decoding | same | **lower** | tokens arrive in bursts | higher at small batch | a draft model, and wasted guesses |

Bold marks the main reason to use the technique. The directions are an <span class="tag trend">expected trend</span>;
the size of each effect depends on your traffic, so measure before and after.

## Read your own dashboard

- **High TTFT, normal TPOT:** look at queue time and prompt length. Try prefix caching, then admission and batching.
- **Normal TTFT, high TPOT:** too many bytes per step. Shrink the cache or the batch.
- **Good averages, unhappy users:** check p99 ITL. Long prompts are probably interrupting decode, so chunk them.
- **High throughput, low goodput:** the batch is past your latency target.

The [diagnosis table in K04](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot) and the
[runbook in K18](18-production-runbook.md) take each of these further.
