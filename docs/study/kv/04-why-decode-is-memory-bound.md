---
title: "K04 · Why decode is memory-bound"
description: >-
  Count the FLOPs and bytes of one decode step for Llama-3-8B on an H100, compare its arithmetic
  intensity with the ridge point, and see why batching amortizes weight reads but never KV reads.
---

# K04 · Why decode is memory-bound

<p class="lede">An H100 can do 989 trillion BF16 operations a second. Decoding one sequence of Llama-3-8B uses a tiny fraction of that, and adding more sequences helps less and less. The tensor cores are not the problem. They are waiting for memory.</p>

<div data-widget="progress" data-module="K04"></div>

## The question

Why does a decode step leave the GPU's compute mostly idle, and why does batching more sequences
stop helping? The answer sets your time per output token (TPOT), and it is why almost every
technique in Part 1 is about moving fewer bytes.

## Intuition first

Think of a chef (the compute) and a narrow pantry door (the memory bus). For every dish, the
chef must carry in the whole recipe book (the weights) and that customer's own notes (their KV
cache). Cooking takes seconds; the carrying takes minutes.

Batching lets one trip with the recipe book serve many dishes. That helps a lot at first. But
each customer's notes still need their own trip, and those notes grow with every word of the
conversation. Past some batch size the door is busy almost entirely with notes, and adding
customers adds trips one for one.

A GPU has a balance point between the two, called the *ridge*. Below it, a step is limited by
bytes. Above it, by arithmetic. For an H100 in BF16 the ridge is 989 TFLOP/s ÷ 3.35 TB/s ≈
**295 FLOP per byte**, the same figure Kiely uses (§2.4.1). A step must do about 295 operations
for every byte it moves to keep the tensor cores busy.

![Roofline: why decode is memory-bound and prefill is compute-bound](../../assets/excalidraw/roofline.svg){ .excalidraw }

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
| 8 | 7.2 | memory | | | |
| 64 | 23.1 | memory | 68% | 15.0 ms | 4,257 |
| 256 | 30.3 | memory | 90% | 45.8 ms | 5,588 |

Every row is far below 295. Read the bytes column with the batch. At B = 1, the weights are 97%
of the traffic. Batching shares them, so intensity climbs. By B = 256, the per-sequence caches
are 90% of the bytes and intensity has almost stopped moving: each new sequence brings its own
0.5 GiB to read.

Going from 64 to 256 sequences multiplies the batch by 4. Throughput rises from 4,257 to 5,588
tokens per second, about 1.31×. Every user's step time triples, from 15.0 to 45.8 ms.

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

Since the step is memory-bound, time is bytes over bandwidth:

$$
\text{TPOT} \;\ge\; \frac{sP + B\,(T+1)\,m}{\text{HBM bandwidth}} .
$$

At B = 1, that is about 16.5 GB ÷ 3.35 TB/s = 4.94 ms. Real kernels reach part of peak
bandwidth, so measured TPOT is higher; the bound tells you which bytes to cut.

[Step 2 · Prefill and decode](../../path/02-prefill-and-decode.md) runs the same model at a
2,048-token context and adds prefill to the roofline. [Step 3 · What attention costs](../../path/03-attention-cost.md)
counts the bytes of the attention kernel itself.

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
allows is actually reachable. Metrics to watch: TPOT (or inter-token latency) as batch grows, and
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
