---
title: "K04 · Why decode is memory-bound"
description: >-
  Count the FLOPs and bytes of one decode step for Llama-3-8B on an H100, compare its arithmetic
  intensity with the ridge point, and see why batching amortizes weight reads but never KV reads.
---

# K04 · Why decode is memory-bound

<p class="lede">An H100 can do 989 trillion BF16 operations a second. Decoding one sequence of Llama-3-8B uses a tiny fraction of that, and adding more sequences helps less and less. The tensor cores are not the problem. They are waiting for memory.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/tpot_bytes.webm" poster="../../assets/video/tpot_bytes.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: bytes read per decode step for 16 requests of 4,096 tokens. Weights are 16 GB each time. The cache is 34.4 GB with MHA, 8.6 GB with GQA and 4.3 GB with GQA in FP8, and time per token falls from 15.0 to 7.3 to 6.1 ms."></video>
<figcaption><b>Every token waits for bytes.</b> Each step reads the weights once and every request's <span class="k-memory">cache</span>, so a smaller cache gives faster tokens until the weights dominate. <span class="tag theory">theoretical</span> 16 requests of 4,096 tokens on the Llama-3-8B shape and an H100, from the roofline model this page builds. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K04"></div>

## The question

Why does a decode step leave the GPU's compute mostly idle, and why does batching more sequences
stop helping? The answer sets your time per output token (TPOT), and it is why almost every
technique in Part 1 is about moving fewer bytes.

!!! info "Words this page uses"
    **Latency.** *TTFT*, time to first token: from the request's arrival to the first token, so
    queue wait plus prefill (the first token comes from the prefill's last logits).
    *TPOT*, time per output token: the gap between tokens after the first. *ITL*, inter-token
    latency: the same gap, measured token by token and usually reported as a percentile. *TPS*,
    tokens per second for one stream: 1000 ÷ TPOT in ms, so 25 ms gives 40 tokens/s. *E2E*
    latency for N output tokens: TTFT + (N − 1) × TPOT.

    **Work and speed.** *FLOPs* (lower-case s) counts operations; *FLOPS* or FLOP/s is a rate.
    1 TFLOPS = 1,000 GFLOPS. 1 TFLOP of work at 100 TFLOPS takes 10 ms.

    **Arithmetic intensity** is FLOPs done per byte moved. Some notes call it "AI", or
    "attention intensity" when the operation is attention; this site writes it out, because AI
    also means artificial intelligence. The intensity at which a GPU is equally limited by
    compute and memory is the *ridge point* (some notes say "balanced AI").

    **Memory.** *VRAM* is the GPU's own memory; on datacenter GPUs it is *HBM*, stacked beside the
    chip. *SRAM* is the small on-chip memory that kernels tile into, far faster than HBM. The
    *memory wall* is the gap that has opened between them: compute has grown much faster than
    memory bandwidth, so more and more work waits on bytes. The [Glossary](glossary.md) has the
    rest.

<figure class="ie-fig ie-anim">
<video src="../../assets/video/metrics_timeline.webm" poster="../../assets/video/metrics_timeline.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: one request waits 40 ms in the queue, spends 120 ms in prefill, then emits eight tokens. TTFT is 160 ms. The seven gaps are 25 ms except one of 95 ms, so TPOT is 35 ms, the whole answer takes 405 ms, and the user sees 28.6 tokens per second."></video>
<figcaption><b>Five numbers from one request.</b> TTFT covers the <span class="k-waste">queue</span> and the <span class="k-compute">prefill</span>. After that, every gap between <span class="k-memory">tokens</span> is an ITL, and TPOT is their average. The times are an example. The 95 ms stall barely shows in the average, which is why p99 ITL is watched too. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

Every metric, with the technique that moves it, is on [Speed metrics in motion](metrics.md).

## Intuition first

Think of a chef (the compute) and a narrow pantry door (the memory bus). For every dish, the
chef must carry in the whole recipe book (the weights) and that customer's own notes (their KV
cache). Cooking takes seconds; the carrying takes minutes.

Batching lets one trip with the recipe book serve many dishes. That helps a lot at first. But
each customer's notes still need their own trip, and those notes grow with every word of the
conversation. Past some batch size the door is busy almost entirely with notes, and adding
customers adds trips one for one.

The pantry door is one level of a ladder. Every step down holds more and moves less per second:

<figure class="ie-fig">
<div data-widget="memhier"></div>
<figcaption><b>The memory hierarchy, fastest first.</b> Decode streams the weights and the KV
cache from <span class="k-memory">HBM</span> every step; kernels such as FlashAttention work in the
<span class="k-compute">on-chip SRAM</span> to avoid extra HBM trips. Below HBM, every tier is
slower by roughly an order of magnitude, which is the price K15 weighs when it moves cache off
the GPU. Values are orders of magnitude, not a datasheet: an H100 SXM, for example, has 80 GB of
HBM at 3.35 TB/s.</figcaption>
</figure>

A GPU has a balance point between the two, called the *ridge*. Below it, a step is limited by
bytes. Above it, by arithmetic. For an H100 in BF16 the ridge is 989 TFLOP/s ÷ 3.35 TB/s ≈
**295 FLOP per byte**, the same figure Kiely uses (§2.4.1). A step must do about 295 operations
for every byte it moves to keep the tensor cores busy.

Two hardware ceilings and one property of the workload decide which side you are on. The numbers
here are a made-up GPU, chosen to be easy:

![Compute ceiling, memory ceiling, and the arithmetic intensity that decides which one you hit](../../assets/excalidraw/panels/roofline/01.svg){ .xpanel }

Drawn as a picture, both ceilings make a roof. The sketch uses an A100, whose ridge is about 200;
the H100 on this page has its ridge at 295 and the same shape. Decode attention, P1 to P3, sits far
down the slope:

![The roof for a toy GPU, an A100 and an H100, with decode and prefill placed on it](../../assets/excalidraw/panels/roofline/03.svg){ .xpanel }

## Work it by hand

Llama-3-8B (8.0 B parameters, 131,072 KV bytes per token from [K03](03-kv-memory-math.md)),
every sequence at 4,096 tokens of context, on an H100. One decode step adds one token to each
of B sequences.

**Bytes**: the weights once, 2 × 8.0 × 10<sup>9</sup> = 16 GB, plus each sequence's cache,
4,096 × 131,072 = 536,870,912 bytes (0.5 GiB) per sequence.

**FLOPs**: 2 per parameter per token through the weights, plus attention over the context.

The model in [`kv_math.step_cost`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kv_math.py)
gives, for intensity = FLOPs ÷ bytes:

| Batch B | Intensity (FLOP/byte) | Bound | KV share of bytes | TPOT lower bound | Tokens/s |
|---|---|---|---|---|---|
| 1 | 1.1 | memory | 3% | 4.94 ms | 203 |
| 8 | 7.2 | memory | 21% | 6.06 ms | 1,320 |
| 64 | 23.1 | memory | 68% | 15.0 ms | 4,257 |
| 256 | 30.3 | memory | 90% | 45.8 ms | 5,588 |

Every row is far below 295. Read the bytes column with the batch. At B = 1, the weights are 97%
of the traffic. Batching shares them, so intensity climbs. By B = 256, the per-sequence caches
are 90% of the bytes and intensity has almost stopped moving: each new sequence brings its own
0.5 GiB to read.

Going from 64 to 256 sequences multiplies the batch by 4. Throughput rises from 4,257 to 5,588
tokens per second, about 1.31×. Every user's step time triples, from 15.0 to 45.8 ms.

### Calculate it: a roofline on two made-up GPUs

The roofline needs only two numbers per GPU. Take a GPU with 1,000 TFLOPS and 500 GB/s.

1. Ridge = 1,000 × 10<sup>12</sup> FLOP/s ÷ 500 × 10<sup>9</sup> B/s = **2,000 FLOP per byte**.
2. At intensity 10, the bus allows 10 × 500 GB/s = 5,000 GFLOPS = **5 TFLOPS**. At 100 it
   allows 50 TFLOPS, at 500 it allows 250. All three are below the ridge, so all three are
   memory-bound: 0.5%, 5% and 25% of peak.

Now cut the compute tenfold: 100 TFLOPS, same 500 GB/s.

1. Ridge = 100 × 10<sup>12</sup> ÷ 500 × 10<sup>9</sup> = **200 FLOP per byte**.
2. At intensity 10 the bus still allows **5 TFLOPS**, now 5% of peak. The tenfold faster chip
   bought nothing at intensity 10. Doubling the intensity to 20 does: 10 TFLOPS.
3. A kernel measured at 4.5 TFLOPS is **4.5% of peak** but **90% of the roof** (4.5 ÷ 5). It is
   a good kernel on a memory-bound workload. Judge a kernel against the roof, and the workload
   against the ridge.

Raising intensity is the lever. Storing the KV in FP8 instead of BF16, for example, halves the bytes
attention reads per FLOP, which doubles its intensity and the roof with it.

<div data-widget="roofline-play"></div>

??? success "Now you try: an H100 (989 TFLOPS, 3,350 GB/s) at the B = 1 intensity of 1.1 from the table. What does the roof allow?"
    Ridge = 989,000 ÷ 3,350 ≈ **295** FLOP per byte. Roof = 1.1 × 3,350 GB/s = 3,685 GFLOPS ≈
    **3.69 TFLOPS**, about 0.37% of peak. Pick the H100 preset in the playground to check.

## The mechanism

For one decode step with B sequences of context T, P parameters, s-byte weights and m bytes of KV
per token:

$$
F \approx 2PB + 4\,L\,H_q\,d_h\,B\,T,
\qquad
Q \approx sP + B\,(T+1)\,m .
$$

The intensity $I = F/Q$ has two limits.

- **Small batch.** The weights dominate $Q$, so $I \approx 2PB / sP = B$ in BF16. One sequence
  gives $I \approx 1$.
- **Large batch.** The weights vanish from $Q$, and $B$ cancels:

$$
I_\infty = \frac{2P + 4\,L\,H_q\,d_h\,T}{(T+1)\,m}.
$$

For Llama-3-8B at T = 4,096 that is (1.6 × 10<sup>10</sup> + 4 × 32 × 32 × 128 × 4,096) ÷
(4,097 × 131,072) ≈ **33.8** FLOP/byte. No batch size, however large, crosses the ridge of 295.
This is the key result: **batching amortizes weight reads, but not KV reads.**

The two halves of that result, one sketch each. First the KV half: for decode attention the sequence
length cancels, and only the ratio of query heads to K/V heads is left:

![Decode attention does H_q / H_kv FLOPs per byte, whatever the context length](../../assets/excalidraw/panels/roofline/04.svg){ .xpanel }

Then the weights half, on an A100. Every extra sequence reuses the same weight read, so the intensity
is simply the batch size:

![Batching lifts the weight multiplications to the compute roof at a batch of about 200](../../assets/excalidraw/panels/roofline/05.svg){ .xpanel }

Since the step is memory-bound, time is bytes over bandwidth:

$$
\text{TPOT} \;\ge\; \frac{sP + B\,(T+1)\,m}{\text{HBM bandwidth}} .
$$

At B = 1, that is about 16.5 GB ÷ 3.35 TB/s = 4.94 ms. Real kernels reach part of peak
bandwidth, so measured TPOT is higher; the bound tells you which bytes to cut.

Prefill is the opposite case, and the shapes show why. Look at the score step of one head:

<figure class="ie-fig">
<svg viewBox="0 0 720 260" role="img" aria-label="Score step of one head. Prefill: T queries times T keys gives a T by T tile; FLOPs 2 T squared d_h, bytes about 2 times T d_h times 2 for Q and K in BF16, intensity about T over 2, which is 2,048 FLOP per byte at T 4096, above the H100 ridge. Decode: one query times T keys gives a 1 by T row; FLOPs 2 T d_h, bytes T d_h times 2 for K, intensity about 1, far below the ridge.">
<text x="180" y="22" text-anchor="middle" class="t-b">Prefill: T queries at once</text>
<text x="540" y="22" text-anchor="middle" class="t-b">Decode: one query</text>
<rect x="40" y="70" width="30" height="130" class="compute"/><text x="55" y="215" text-anchor="middle" class="t-sm">Q: T × d_h</text>
<text x="85" y="140" text-anchor="middle">×</text>
<rect x="100" y="40" width="130" height="24" class="memory"/><text x="165" y="56" text-anchor="middle" class="t-sm">Kᵀ: d_h × T</text>
<rect x="100" y="70" width="130" height="130" class="compute"/><text x="165" y="140" text-anchor="middle" class="t-b">T × T</text>
<text x="165" y="215" text-anchor="middle" class="t-sm">scores</text>
<text x="250" y="100" class="t-sm">FLOPs ≈ 2 · T² · d_h</text>
<text x="250" y="118" class="t-sm">bytes ≈ 2 · T · d_h · 2</text>
<text x="250" y="136" class="t-sm">(read Q and K, BF16)</text>
<text x="250" y="160" class="t-b">≈ T / 2 FLOP/byte</text>
<text x="250" y="178" class="t-sm">T = 4,096: 2,048, above 295</text>
<line x1="360" y1="36" x2="360" y2="240" class="rule"/>
<rect x="400" y="120" width="30" height="8" class="compute"/><text x="415" y="145" text-anchor="middle" class="t-sm">q: 1 × d_h</text>
<text x="445" y="128" text-anchor="middle">×</text>
<rect x="460" y="90" width="130" height="24" class="memory"/><text x="525" y="106" text-anchor="middle" class="t-sm">Kᵀ: d_h × T</text>
<rect x="460" y="120" width="130" height="8" class="memory"/><text x="525" y="145" text-anchor="middle" class="t-sm">scores: 1 × T</text>
<text x="600" y="170" class="t-sm">FLOPs ≈ 2 · T · d_h</text>
<text x="600" y="188" class="t-sm">bytes ≈ T · d_h · 2</text>
<text x="600" y="206" class="t-b">≈ 1 FLOP/byte</text>
<text x="600" y="224" class="t-sm">for any T</text>
<text x="360" y="254" text-anchor="middle" class="t-sm">Same keys, same bytes per key. Prefill reuses each key for T queries; decode uses it once.</text>
</svg>
<figcaption><b>The tile versus the row.</b> In prefill every key loaded from HBM meets T
queries, so the work per byte grows with T and the step is <span class="k-compute">compute-bound</span>.
In decode it meets one query, so attention stays near 1 FLOP per byte and is <span
class="k-memory">memory-bound</span> at any length. Score step only, for one query head reading its own keys; GQA lets g query heads share each key, which multiplies the decode figure by g (K05). The softmax and
the value step behave the same way.</figcaption>
</figure>

[Step 2 · Prefill and decode](../../path/02-prefill-and-decode.md) runs the same model at a
2,048-token context and adds prefill to the roofline. [Step 3 · What attention costs](../../path/03-attention-cost.md)
counts the bytes of the attention kernel itself.

<figure class="ie-fig ie-anim">
<video src="../../assets/video/batch_tradeoff.webm" poster="../../assets/video/batch_tradeoff.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: as the batch grows from 1 to 64, time per token rises from 4.9 to 15.0 ms while total throughput rises from 203 to 4,257 tokens per second. With a 10 ms target, batch 64 misses it and batch 32, at 9.9 ms and 3,230 tokens per second, has the best goodput."></video>
<figcaption><b>Throughput against TPOT.</b> A bigger batch shares each read of the weights, so the GPU produces <span class="k-compute">more tokens in total</span> while each user waits <span class="k-memory">longer per token</span>. Goodput counts only what meets the target. <span class="tag theory">theoretical</span> Llama-3-8B on an H100, 4,096 cached tokens per request. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

## Build it

```python
from inference_lab import kv_math as K

for b in (1, 8, 64, 256):
    f, q = K.step_cost(K.LLAMA3_8B, batch=b, new_tokens=1, context=4096)
    t, bound = K.roofline_time(f, q, K.H100_SXM)
    print(b, round(f / q, 1), bound, f"{t * 1e3:.2f} ms")
```

```text
1 1.1 memory 4.94 ms
8 7.2 memory 6.06 ms
64 23.1 memory 15.04 ms
256 30.3 memory 45.81 ms
```

`tests/test_kv_track_numbers.py` pins the four intensities, the ridge of 295, the 33.8 ceiling
and the TPOT bounds. `roofline_time` is the first-order model: a step takes the longer of
FLOPs ÷ peak compute and bytes ÷ peak bandwidth. It ignores activations and kernel overheads.

## In production

This is why "just increase the batch" stops working. A larger batch raises total tokens per
second only while the weights are a big part of the bytes. Once the caches dominate, each extra
sequence adds almost its full share of step time, and every user waits longer for each token.
The batch you run is then set by your TPOT target, not by the GPU.

It also tells you what helps. Anything that moves fewer bytes per token lowers the bound
directly:

- **Smaller KV per token**, built into the model: head sharing and latent compression (Level 1).
- **Fewer bytes per value or fewer tokens read**: quantization and eviction (Level 3).
- **Weight quantization** shrinks the sP term, which matters most at small batch (Part 2).

And Level 2 attacks the other side: fitting more sequences into memory, so the batch your TPOT
allows is actually reachable.

**Turn TPOT into what a user waits for.** A reply of N tokens arrives after
TTFT + (N − 1) × TPOT, where TTFT = queue wait + prefill. With no queue, a 500 ms prefill gives a
500 ms TTFT; with a 25 ms TPOT, 200 tokens take
500 + 199 × 25 = **5,475 ms** and 100 tokens take 500 + 99 × 25 = **2,975 ms**; the stream runs
at 1000 ÷ 25 = **40 tokens/s**. At 30 ms per token, 100 more tokens cost 3 s, which is why TPOT
targets are written in milliseconds.

<div data-widget="latency-budget"></div>

<a id="diagnose-ttft-tpot"></a>
**Read the two numbers together.** Which one is high tells you where to look:

| You see | Suspect first | Go to |
|---|---|---|
| TTFT 4 s, TPOT 20 ms | Prefill or the queue: long prompts recomputed every time, or requests waiting behind a full cache | [K10](10-prefix-caching.md) to reuse prefixes, [K11](11-cache-pressure.md) for admission and chunked prefill |
| TTFT 300 ms, TPOT 100 ms | Decode reads too many bytes per step: a large KV per token, long contexts or a batch too big for the bandwidth | this page for the bound, [K05](05-mqa-gqa.md) and [K06](06-mla.md) for a smaller KV, [K13](13-quantization.md) for fewer bytes per value |
| Both high | Memory pressure: too little room for KV, so the scheduler queues and preempts | [K03](03-kv-memory-math.md) to size it, [K11](11-cache-pressure.md) |

Metrics to watch: TPOT (or inter-token latency) as batch grows, and
achieved HBM bandwidth against peak. If bandwidth is near peak and TPOT is too high, only fewer
bytes will help.

## Where research is going

Because decode is bound by bytes, most KV research is about reading fewer of them per step.
[Quest](../../sota/eviction.md#quest) keeps the whole cache but reads only the pages a query
needs. [KIVI](../../sota/compression.md#kivi) reads 2-bit keys and values. [MLA](../../sota/new-attention.md#mla)
caches one small latent instead of full keys and values. [ShadowKV](../../sota/combination.md#shadowkv)
keeps a low-rank key cache on the GPU and fetches only selected values. The bandwidth win of each
is settled in its paper's setting; what is still open is how they combine and what accuracy they
cost at very long context.

## Check yourself

??? question "In BF16, roughly what intensity does a decode step reach at batch 16 if the KV is negligible?"
    About **16** FLOP/byte: at small batch $I \approx 2PB/sP = B$ when s = 2. Still nearly 20×
    below the H100 ridge of 295.

??? question "The large-batch ceiling at T = 4,096 is about 33.8. Does it go up or down at T = 8,192? Why?"
    Down. The denominator (T + 1)·m grows in proportion to T, while only part of the numerator
    (the attention FLOPs) does. Longer contexts make decode *more* memory-bound, which is why
    long-context serving hurts so much.

??? question "Judgement: your service misses its TPOT target at batch 128. The GPU shows 20% compute utilization. Do you buy a GPU with more FLOP/s?"
    No. Low compute utilization during decode is the expected signature of a memory-bound step;
    more FLOP/s buys nothing. Cut bytes per token (FP8 KV, a GQA or MLA model, weight
    quantization), lower the batch, or buy bandwidth (an H200 has more HBM bandwidth than an H100
    at the same compute).

??? question "Why does batching help the weight GEMMs but not attention?"
    The weights are the same for every sequence, so one read serves the whole batch. The KV cache
    is different for every sequence, so attention reads B separate caches. There is nothing to
    share, and its intensity stays near constant however large B gets.

Practice: [Q6 · Decode TPOT lower bound](../interview_questions.md#q6-hard-worked-calculation-worked-what-is-the-decode-tpot-lower-bound),
[Q35 · Roofline basics](../interview_questions.md#q35-easy-roofline-basics-toy-gpu-numbers),
[Q39 · Batching, GEMMs and attention](../interview_questions.md#q39-hard-why-does-batching-help-weight-gemms-but-not-attention),
[Q40 · Which fix applies?](../interview_questions.md#q40-medium-memory-bound-vs-compute-bound-which-fix-applies).

## Takeaways

- Decode intensity is about the batch size at small batch, and it saturates far below the ridge: about 33.8 FLOP/byte for Llama-3-8B at 4K context against 295 on an H100.
- Batching amortizes weight reads, not KV reads; once the caches dominate the bytes, more batch mostly means slower tokens.
- TPOT is bounded below by bytes moved ÷ HBM bandwidth. Cut the bytes to cut the bound.
- Low compute utilization in decode is normal. More FLOP/s does not fix a memory-bound step.

<div data-widget="checkpoint" data-module="K04"></div>
