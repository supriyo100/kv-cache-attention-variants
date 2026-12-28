---
title: "K09 · Fragmentation and paged KV"
description: >-
  Where KV memory goes when every request gets one contiguous slab: reservation waste, external
  and internal fragmentation. Size the waste for Llama-3-8B on an H100, then see how fixed-size
  blocks and a block table (PagedAttention) bound it to less than one block per sequence.
---

# K09 · Fragmentation and paged KV

<p class="lede">Level 1 made each token's cache smaller. Level 2 asks a different question: of the GPU memory you set aside for the cache, how much actually holds a token? With one contiguous slab per request, most of it doesn't. The server rejects requests while gigabytes sit free. Paging fixes this, and it is the reason every modern engine has a block size.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/paged_blocks.webm" poster="../../assets/video/paged_blocks.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: three requests get blocks from a pool of 12 four-token blocks through their block tables. A finishes and its blocks return to the free list. D has B's prompt and points at B's blocks with reference count 2. When D writes into the shared half-full block it is copied first."></video>
<figcaption><b>Memory in small blocks.</b> Each request's block table lists which blocks it owns, wherever they are in the pool, so the only empty slots are in last blocks. A finished request returns its blocks. A copy of a request raises <span class="k-shared">reference counts</span> instead of copying, and the first write into a shared, partly filled block <span class="k-waste">copies it</span>. Driven by <code>paged.PagedKVCache</code>. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K09"></div>

## The question

How much of the KV pool is wasted when each request reserves one contiguous region, and how far
does allocating fixed-size blocks on demand cut that waste? You meet this as a symptom: the GPU
shows free memory, `nvidia-smi` is nowhere near full of tokens, and the server still queues or
rejects requests.

## Intuition first

A request doesn't know how long its answer will be. A contiguous allocator has to plan for the
worst case, so it reserves the prompt plus `max_tokens` slots up front. Three kinds of waste
follow, and they are different problems with different fixes:

- **Reservation waste.** The slab is sized for the worst case. Most requests stop early, so the
  tail of the slab is reserved for the request's whole life and never used.
- **External fragmentation.** Requests reserve different sizes and finish at different times, so
  free memory breaks into holes. There can be enough free memory in total, but no single hole is
  big enough for the next request.
- **Internal fragmentation.** Once memory comes in blocks of *B* tokens, a sequence's last block
  is only partly full. The waste is less than one block per sequence.

Paging is the operating system's answer, reused. Split each sequence's cache into **logical
blocks** of *B* tokens. Keep a **block table** per sequence that maps logical block *i* to any
free **physical block** in one shared pool. Allocate a new block only when the last one fills.
Every allocation is the same size, so every free block is as good as any other: external
fragmentation disappears, reservation disappears with on-demand growth, and only the partial last
block is left.

So paging does not end fragmentation. It **removes external fragmentation and leaves internal
fragmentation**, fewer than *B* empty slots per sequence. And it does not make the cache smaller.
It is one of three separate decisions about the KV cache, and the other two belong to other
modules:

<figure class="ie-fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Three layers of decisions about the KV cache. The model decides how much KV there is: GQA and MQA, MLA, windows, KV precision, modules K05 to K07 and K13. The pager decides where it lives: PagedAttention's block table and free list, and prefix sharing, modules K09 and K10. The kernel decides how it is read: FlashAttention tiles the scores in on-chip SRAM, and paged kernels gather blocks through the table. They compose; none replaces another.">
<rect x="10" y="12" width="700" height="62" rx="6" class="memory"/>
<text x="24" y="36" class="t-b">1 · The model decides how much KV</text>
<text x="24" y="56" class="t-sm">bytes per token: GQA/MQA (K05), MLA latent (K06), windows and CLA (K07), KV precision (K13)</text>
<text x="696" y="36" text-anchor="end" class="t-mono">2 · L · H_kv · d_h · s</text>
<rect x="10" y="86" width="700" height="62" rx="6" class="shared"/>
<text x="24" y="110" class="t-b">2 · The pager decides where it lives</text>
<text x="24" y="130" class="t-sm">PagedAttention: fixed blocks, a block table per sequence, one free list (K09); prefix sharing by refcount (K10)</text>
<text x="696" y="110" text-anchor="end" class="t-mono">table[p / B] · B + p mod B</text>
<rect x="10" y="160" width="700" height="62" rx="6" class="compute"/>
<text x="24" y="184" class="t-b">3 · The kernel decides how it is read</text>
<text x="24" y="204" class="t-sm">FlashAttention: tiles of Q·Kᵀ in on-chip SRAM, the T × T scores never reach HBM; paged kernels gather blocks</text>
<text x="696" y="184" text-anchor="end" class="t-mono">HBM bytes per step</text>
<text x="360" y="242" text-anchor="middle" class="t-sm">They compose. Paging does not shrink the cache, GQA does not place it, FlashAttention does neither.</text>
</svg>
<figcaption><b>Three layers, three questions.</b> The <span class="k-memory">model</span> sets how
many bytes each token costs, the <span class="k-shared">pager</span> sets where those bytes sit, and
the <span class="k-compute">kernel</span> sets how many times they cross the memory bus.</figcaption>
</figure>

This module is the middle layer. The kernel layer, FlashAttention, is in
[Step 10 · FlashAttention](../../path/10-flashattention.md).

Three different problems hide behind "we ran out of memory". Only the first two are fragmentation;
the third is [K10](10-prefix-caching.md):

![External fragmentation, internal fragmentation and duplication, each with its own fix](../../assets/excalidraw/panels/kv_memory_management/01.svg){ .xpanel }

Here is the same small pool under both schemes. Request E fits only in the paged one:

![One slab per request against blocks on demand, on a 32-cell pool](../../assets/excalidraw/panels/paged_attention/01.svg){ .xpanel }

The full derivations are in [Step 6 · Fragmentation](../../path/06-fragmentation.md) and
[Step 7 · Paged KV](../../path/07-paged-kv.md). This page sizes the waste on a real GPU and
follows it into engine settings.

## Work it by hand

**Internal waste.** A sequence of *T* tokens in blocks of *B* holds ⌈*T*/*B*⌉ blocks and leaves
*w* = (−*T*) mod *B* empty slots. With *B* = 16:

- *T* = 17: two blocks, 32 slots, **15** empty. That is the worst case, *B* − 1.
- *T* = 18: **14** empty. Two blocks, 32 slots for 18 tokens; the second block holds 2 tokens and
  14 empty slots. The allocator widget under Build it has this as a preset.
- *T* = 32: two full blocks, **0** empty.

If lengths are spread evenly modulo *B*, the mean waste is (*B* − 1)/2 = 7.5 slots per sequence.

The same 33 tokens at three block sizes:

![Small blocks waste less but need longer tables; large blocks do the opposite](../../assets/excalidraw/panels/kv_memory_management/08.svg){ .xpanel }

**Address translation.** Token *p* lives in logical block ⌊*p*/*B*⌋ at offset *p* mod *B*. For
*p* = 37 and *B* = 16: block **2**, offset **5**. The block table says which physical block that
is. A 32K-token sequence needs 32,768 / 16 = 2,048 table entries; at 4 bytes each that is
**8 KiB**, against gigabytes of KV.

**One trace, two allocators.** [Step 6](../../path/06-fragmentation.md#experiment) replays 300
requests (seed 1) through a 65,536-slot pool. The contiguous allocator admits **127** requests and
turns away **169** while enough total memory is free: external fragmentation, counted. Its mean
utilization is **65.5%**. The paged allocator at *B* = 16 admits **274** at **99.4%**. Change only
the block size and the same trace gives:

| Block size *B* | Admitted (of 300) | Mean utilization | Internal waste, whole pool (slots, mean over time) |
|---|---|---|---|
| 8 | 281 | 99.7% | 135 |
| 16 | 274 | 99.4% | 268 |
| 32 | 262 | 98.7% | 539 |
| 64 | 255 | 97.3% | 1,121 |
| 128 | 239 | 94.9% | 2,132 |

The waste column is the whole pool's, averaged over time, not one sequence's. It roughly doubles
with each doubling of *B*, because each running sequence wastes about (*B* − 1)/2 slots: 7.5 at
*B* = 16, 63.5 at *B* = 128, times however many sequences are running. Even at
*B* = 128 the paged pool beats the contiguous one by a wide margin.

### Calculate it: Llama-3-8B on one H100

Llama-3-8B shape (from `kv_math.MODELS`), BF16, *B* = 16. One request has a 500-token prompt,
`max_tokens = 2048`, and stops after 200 tokens.

1. **Bytes per token.** 2 · L · H<sub>kv</sub> · d<sub>h</sub> · s = 2 × 32 × 8 × 128 × 2 =
   131,072 bytes = 128 KiB (K03).
2. **One block.** 16 × 128 KiB = **2 MiB**, across all layers. Worst-case internal waste is
   15 × 128 KiB = **1.875 MiB** per sequence; the mean is 7.5 × 128 KiB = **960 KiB**.
3. **The pool.** K03's H100 budget: 80 GB × 0.9 − 16 GB of weights = 56 × 10<sup>9</sup> bytes,
   so 56 × 10<sup>9</sup> / 131,072 = **427,246** token slots, or ⌊427,246 / 16⌋ = **26,702**
   blocks.
4. **Contiguous.** Each request reserves 500 + 2,048 = **2,548** slots = 2,548 × 128 KiB =
   **318.5 MiB**. ⌊427,246 / 2,548⌋ = **167** requests fit, and only in the best case, with no
   external fragmentation; the experiment above shows how far real arrivals fall short. Over its life the request uses on
   average (500 + 200/2) / 2,548 = **23.5%** of its slab.
5. **Paged.** At its largest the request holds 700 tokens: ⌈700 / 16⌉ = **44** blocks, with
   44 × 16 − 700 = **4** empty slots. ⌊26,702 / 44⌋ = **606** requests fit even if every one is
   at its peak.
6. **Compare.** 606 / 167 ≈ **3.6×** more concurrent requests from the same memory, and the
   only waste left is 4 slots per request.

**Now you try.** Llama-3-70B (327,680 bytes per token) on four H100s with the same 10% reserve.
A request has a 1,000-token prompt, `max_tokens = 4096`, and stops after 500 tokens. How many
requests fit contiguously, and how many paged at *B* = 16?

??? success "Answer"
    One block is 16 × 327,680 = **5 MiB**. The pool is 4 × 80 GB × 0.9 − 141.2 GB of weights =
    146.8 × 10<sup>9</sup> bytes, or **447,998** tokens = **27,999** blocks. Contiguous: each
    request reserves 5,096 slots, so ⌊447,998 / 5,096⌋ = **87**. Paged: 1,500 tokens need
    ⌈1,500 / 16⌉ = **94** blocks, so ⌊27,999 / 94⌋ = **297**, about **3.4×** more.

## The mechanism

For sequence *r* and token position *p*, with block size *B*:

$$
\text{block}(p) = \lfloor p/B \rfloor,\qquad
\text{offset}(p) = p \bmod B,\qquad
\text{slot}(r, p) = \text{table}_r[\lfloor p/B \rfloor]\cdot B + (p \bmod B).
$$

![Two sequences, their block tables, and where each block really sits](../../assets/excalidraw/panels/paged_attention/03.svg){ .xpanel }

A sequence of *T* tokens holds ⌈*T*/*B*⌉ blocks and wastes (−*T*) mod *B* < *B* slots. A pool of
*M* bytes for a model with *m* bytes per token holds ⌊*M* / (*B* · *m*)⌋ blocks.

**The allocator.** A free list of physical block ids and a reference count per block:

- **Admit.** Allocate ⌈*T*<sub>prompt</sub>/*B*⌉ blocks for the prompt.
- **Decode.** When the last block fills, pop one block off the free list and append its id to the
  table. Nothing is copied: the sequence grows by one table entry.
- **Fork.** For parallel sampling or beam search, the child copies the parent's table and every
  block's reference count goes up by one.
- **Copy-on-write.** Before writing into a block whose count is above 1, copy it and point the
  writer at the copy. Only the first writer copies; the other sequence then owns the original
  alone.
- **Free.** Decrement every block in the table. A block whose count reaches 0 goes back to the
  free list.

**The kernel.** Attention can no longer read K and V with one base pointer and a stride. For each
logical block it loads the physical id from the table and reads that block, which is contiguous
inside: one coalesced read of *B* · H<sub>kv</sub> · d<sub>h</sub> · s bytes per layer for K, and
the same for V. The cost is one table lookup per block and less freedom in tile shapes.
[Step 7](../../path/07-paged-kv.md#what-it-costs-in-the-kernel) shows the gather loop.

**Why the survey calls it hybrid memory.** Xu et al. (arXiv 2603.20397, §3.3) open their hybrid
memory section with PagedAttention: "a widely adopted hybrid memory strategy begins with
treating KV storage like paged virtual memory". The fit is that blocks are a unit you can move,
and the vLLM paper swaps blocks to CPU memory when it preempts a request. Our view: the core
contribution is *allocation*, inside one GPU. It removes fragmentation and makes sharing possible,
and the CPU tier is a recovery path. That is why it sits here in Level 2, and tiers come in K15.

## Build it

[`paged.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/paged.py)
is the allocator: `BlockAllocator` (free list and reference counts) and `PagedKVCache` with
`add`, `append_token`, `fork`, `free` and `physical_slot`. The decode step is the whole idea in a
few lines:

```python
def append_token(self, seq_id):
    s = self.seqs[seq_id]
    if s.tokens % self.B == 0:            # last block full (or empty table): grow by one block
        b = self.alloc.allocate()
        s.table.append(b)
        s.tokens += 1
        return b
    last = s.table[-1]
    if self.alloc.refcount[last] > 1:     # shared partial block: copy before writing
        new = self.alloc.allocate()
        self.alloc.decref(last)
        s.table[-1] = new
        self.alloc.copies += 1
    s.tokens += 1
```

[`fragmentation.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/fragmentation.py)
replays one trace through a first-fit contiguous pool and a paged pool and returns a `Stats`
record:

```text
$ uv run python -c "from inference_lab import fragmentation as F; t = F.make_trace(300, seed=1); print(F.simulate(t, 65536, 'contiguous').admitted, F.simulate(t, 65536, 'paged').admitted)"
127 274
```

Every number on this page is pinned in `tests/test_kv_track_numbers.py` (`test_k09_*`). The
notebooks [07 · External and internal fragmentation](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/07_external_internal_fragmentation.ipynb)
and [08 · Paged KV allocator simulation](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/08_paged_kv_allocator_simulation.ipynb)
plot the same experiments. Or drive the allocator yourself: admit requests, run decode steps,
finish some, and watch the free blocks scatter while every request still fits. The button
"Example: B = 16, one 18-token request" replays the hand example: 2 blocks, 32 slots, 14 empty.

<div data-widget="allocator"></div>

## In production

Every serving engine pages its cache. PagedAttention (Kwon et al., SOSP 2023,
[arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) introduced it with vLLM. In its Fig. 2,
reported by Kwon et al., existing systems stored token states in only 20.4% to 38.2% of their KV
memory, and vLLM in 96.3%, so its waste was under 4%. The abstract calls this "near-zero waste".
The same paper explains the default block size: 16 was "large enough to efficiently utilize the
GPU and small enough to avoid significant internal fragmentation in most workloads" (§7.2).

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | [`--block-size`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | unset → 16 (`CacheConfig.DEFAULT_BLOCK_SIZE`) | tokens per block: internal waste per sequence and sharing granularity |
| vLLM | `--gpu-memory-utilization` | 0.92 | fraction of the GPU this instance may use; the KV pool is what is left after weights and activations |
| vLLM | `--kv-cache-memory-bytes` | `None` | set the KV pool per GPU in bytes directly, instead of from the utilization fraction |
| SGLang | [`--page-size`](https://docs.sglang.io/advanced_features/server_arguments.html) | 1 | tokens per page; 1 means token-granular allocation |
| SGLang | `--mem-fraction-static` | computed at startup (0.88 if GPU memory can't be detected) | fraction of memory for weights plus the KV pool |
| SGLang | `--max-total-tokens` | `None` (from the memory fraction) | cap the KV pool in tokens |
| TensorRT-LLM | [`KvCacheConfig.tokens_per_block`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | 32 | tokens per block |
| TensorRT-LLM | `KvCacheConfig.free_gpu_memory_fraction` | 0.9 | fraction of the memory left after weights that goes to the KV pool |
| TensorRT-LLM | `KvCacheConfig.max_tokens` | `None` | cap the pool in tokens; with the fraction set too, the smaller wins |
| HF transformers | [`ContinuousBatchingConfig.block_size`](https://huggingface.co/docs/transformers/main/en/continuous_batching) | 256 | tokens per block in the paged cache used by `generate_batch` |
| HF transformers | `ContinuousBatchingConfig.max_memory_percent` | not stated | fraction of free GPU memory for the KV cache |

Versions: the vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
vLLM's block-size default is read from its `CacheConfig` API page. TensorRT-LLM defaults are read
from `tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI: tensorrt-llm 1.2.1). Note the two
"fraction" knobs mean different things: vLLM's counts the whole GPU, TensorRT-LLM's counts what is
free after the weights.

**What to watch.** `vllm:kv_cache_usage_perc` ("KV-cache usage. 1 means 100 percent usage") is
the pool's fill level. On a paged engine it tracks real tokens closely; if it sits near 1 while
throughput is low, the pool is too small, not fragmented.

**Failure modes.**

- **Paging without on-demand growth.** An engine that allocates all `max_tokens` blocks at
  admission still pays reservation waste. Paging only pays with growth one block at a time.
- **Running out mid-request.** On-demand growth means a running request can find the pool empty.
  That is the price of not reserving, and K11 handles it.
- **Many tiny sequences.** At thousands of short requests, (*B* − 1)/2 slots each adds up. Smaller
  blocks or token-granular pages (SGLang's default page size of 1) win there.
- **Custom kernels.** Every attention kernel (prefill, decode, speculative verification) must
  read through block tables. A kernel that assumes contiguous K/V can't be dropped in.

## Where research is going

- **Keep virtual memory contiguous instead.** vAttention (Prabhu et al.,
  [arXiv 2405.04437](https://arxiv.org/abs/2405.04437)) reserves a contiguous *virtual* KV tensor
  and maps physical pages underneath with CUDA virtual-memory APIs, so unmodified kernels work.
  Reported by Prabhu et al.: up to 1.23× throughput over PagedAttention-based kernels of
  FlashAttention and FlashInfer. vTensor (Xu et al., [arXiv 2407.15309](https://arxiv.org/abs/2407.15309))
  takes the same route and decouples memory management from the kernels.
- **One pool for everything.** eLLM (Xu et al., [arXiv 2506.15155](https://arxiv.org/abs/2506.15155))
  puts activations and KV in one elastic pool, borrowing the memory-ballooning idea from operating
  systems, with CPU memory as overflow. Reported by Xu et al.: 2.32× higher decoding throughput
  and 3× larger batches for 128K-token inputs. All three sit in the
  system-level memory-management branch of the three-level taxonomy ([research map](../../sota/index.md#three-levels)).
- **From allocation to tiers.** The survey's hybrid-memory direction moves blocks out of HBM:
  [PagedAttention card](../../sota/hybrid-memory.md#pagedattention),
  [LayerKV card](../../sota/hybrid-memory.md#layerkv), and K15.
- **Pages per layer type.** Hybrid models keep different tokens in different layers (K07, K08), so
  engines now page per group of layers ([NoPE + RoPE card](../../sota/new-attention.md#nope-rope)).

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2022 | Orca (Yu et al., OSDI) | iteration-level scheduling, but each request still reserves a contiguous slab for its maximum length |
| 2023 | PagedAttention / vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | fixed-size blocks, block tables, copy-on-write; reported by Kwon et al.: 96.3% of KV memory holds token states ([card](../../sota/hybrid-memory.md#pagedattention)) |
| 2024 | vAttention ([arXiv 2405.04437](https://arxiv.org/abs/2405.04437)), vTensor ([arXiv 2407.15309](https://arxiv.org/abs/2407.15309)) | contiguous virtual memory over physical pages, so kernels need no block tables |
| 2025 | eLLM ([arXiv 2506.15155](https://arxiv.org/abs/2506.15155)) | one elastic pool for activations and KV, with CPU memory as overflow |
| 2025–26 | hybrid KV cache managers in vLLM and SGLang | separate page pools per layer type for sliding-window and state layers (K07, K08) |

Settled: paging the cache is universal, and block sizes of 16 to 256 tokens make internal waste
small. Open: whether kernels should see block tables or contiguous virtual memory, and how one
pool should serve layers that keep different tokens.

## Check yourself

??? question "Llama-3-8B, B = 16: how big is one block, and how much can one sequence waste at most?"
    One block is 16 × 131,072 = **2 MiB** across all layers. The worst case is 15 empty slots,
    15 × 128 KiB = **1.875 MiB** per sequence, however long the sequence grows. Practice:
    [Q28](../interview_questions.md#q28).

??? question "A sequence holds 54 tokens in blocks of 16. How many blocks, where is token 37, and how many slots are empty?"
    ⌈54 / 16⌉ = **4** blocks. Token 37 is in logical block 37 // 16 = **2** at offset 37 mod 16 =
    **5**; the table maps block 2 to a physical id. The last block holds 6 tokens, so
    **10** slots are empty. Practice: [Q29](../interview_questions.md#q29).

??? question "Two parallel samples share a 6-token last block. Both write their next token. How many copies happen?"
    **One.** The first writer sees reference count 2, copies the block and moves to the copy, which
    drops the original's count to 1. The second writer then owns the original alone and writes in
    place. Practice: [Q30](../interview_questions.md#q30), [Q56](../interview_questions.md#q56).

??? question "Judgement: your GPU shows 30% free memory but the server rejects requests. Paging is on. What do you check?"
    On a paged engine, free memory is usable by any request, so this is not external
    fragmentation. Check whether the free memory is outside the KV pool at all (the utilization
    fraction leaves it for activations and other processes), and whether admission is blocked by a
    batch limit rather than by blocks. Raise the pool's share or the batch limit, then watch
    `vllm:kv_cache_usage_perc`. Practice: [Q26](../interview_questions.md#q26),
    [Q53](../interview_questions.md#q53).

More practice: [Q52 · Three KV memory problems](../interview_questions.md#q52),
[Q54 · Growing without copying](../interview_questions.md#q54),
[Q55 · Choosing the block size](../interview_questions.md#q55).

## Takeaways

- A contiguous slab per request wastes memory three ways: reservation, external holes, and the partial last block.
- Paging removes the first two and bounds the third to less than one block per sequence: at most 1.875 MiB for Llama-3-8B at *B* = 16.
- On one H100 the same Llama-3-8B pool serves about 3.6× more of our example requests paged than contiguous.
- Block size trades internal waste against table size and kernel efficiency; 16 to 256 tokens are all in use today.
- Paging fixes allocation, not size: the cache per token is what Level 1 decided.

<div data-widget="checkpoint" data-module="K09"></div>
