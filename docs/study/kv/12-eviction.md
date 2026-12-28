---
title: "K12 · Evict and select tokens"
description: >-
  Keep a budget of tokens and drop the rest: attention sinks (StreamingLLM), heavy hitters (H2O),
  the prompt's tail as a voter (SnapKV), per-head and per-layer budgets (Ada-KV, PyramidKV), and
  selection that evicts nothing (Quest). Worked numbers for Llama-3-8B, a needle experiment, and
  the engine knobs as of 2026-10.
---

# K12 · Evict and select tokens

<p class="lede">A 32K-token prompt leaves 4 GiB of Llama-3-8B cache behind, and every decode step reads all of it. Yet most of each step's attention lands on a handful of those tokens. Eviction keeps the handful and frees the rest. It is the biggest lever in Part 1, and the only one that can lose the answer for good.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/evict_compress.webm" poster="../../assets/video/evict_compress.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: a 16-token cache shrunk two ways. H2O eviction keeps a recent window of 4 and the 4 tokens with the most attention, dropping 8. Quantization keeps all 16 and stores each number in BF16, then FP8, then 2-bit KIVI, 19 percent of the BF16 bytes."></video>
<figcaption><b>Keep a few tokens, on a 16-token toy.</b> The bars are the attention each token received. H2O keeps the <span class="k-compute">recent window</span> and the <span class="k-shared">heaviest hitters</span> and <span class="k-waste">drops the rest</span> for good. Below, quantization (K13) keeps all 16 tokens and shrinks each entry instead. Computed by <code>eviction.h2o</code>. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K12"></div>

## The question

If you may keep only *B* of a request's *T* cached tokens, which ones should you keep, who decides
(the prompt, the past queries, or the current query), and what breaks when the guess is wrong?
You meet it as a bill: long-context requests that fit one or two per GPU, and decode steps that
spend their time reading cache that attention barely uses. You also meet it as a bug report:
"the model forgot the clause on page 3".

## Intuition first

Attention is a weighted average, and the weights are very uneven. A few tokens take most of the
mass: the first tokens of the sequence, which soak up surplus attention whatever they say
("attention sinks"), the last few tokens, and a few content tokens that the current text is
about. Everything else gets crumbs. Drop the crumbs and the average barely moves.

The policies differ in how they find the few:

- **StreamingLLM** doesn't look. It keeps the sinks and a recent window. Cheap, stable, blind.
- **H2O** keeps the tokens that past queries attended to most ("heavy hitters").
- **SnapKV** asks the end of the prompt, which usually holds the question, to vote once.
- **Quest** keeps everything and lets each new query pick which pages to *read*. That is
  selection, not eviction: it saves bandwidth, not memory.

<figure class="ie-fig">
<svg viewBox="0 0 760 270" role="img" aria-label="A 24-token context with needles at positions 7 and 15. StreamingLLM keeps two sinks and the last six tokens and drops both needles. H2O keeps three heavy hitters including both needles plus the last four tokens. SnapKV lets the last four prompt tokens vote and keeps two pooled clusters of three around the needles. Quest keeps all 24 tokens in pages of four and reads only the two pages that contain the needles.">
<text x="10" y="20" class="t-b">One 24-token prompt, a budget of about 8 tokens; the needles (●) sit at positions 7 and 15</text>
<text x="10" y="58" class="t-b">StreamingLLM</text><text x="10" y="74" class="t-sm">sinks + recent window</text>
<rect x="196" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="218" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="240" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="262" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="284" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="306" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="328" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="350" y="44" width="20" height="30" rx="3" class="waste"/>
<circle cx="360" cy="59" r="4" class="f-ink2"/>
<rect x="372" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="394" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="416" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="438" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="460" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="482" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="504" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="526" y="44" width="20" height="30" rx="3" class="waste"/>
<circle cx="536" cy="59" r="4" class="f-ink2"/>
<rect x="548" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="570" y="44" width="20" height="30" rx="3" class="free"/>
<rect x="592" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="614" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="636" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="658" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="680" y="44" width="20" height="30" rx="3" class="memory"/>
<rect x="702" y="44" width="20" height="30" rx="3" class="memory"/>
<text x="10" y="110" class="t-b">H2O</text><text x="10" y="126" class="t-sm">heavy hitters + recent</text>
<rect x="196" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="218" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="240" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="262" y="96" width="20" height="30" rx="3" class="memory"/>
<rect x="284" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="306" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="328" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="350" y="96" width="20" height="30" rx="3" class="memory"/>
<circle cx="360" cy="111" r="4" class="f-ink2"/>
<rect x="372" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="394" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="416" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="438" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="460" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="482" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="504" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="526" y="96" width="20" height="30" rx="3" class="memory"/>
<circle cx="536" cy="111" r="4" class="f-ink2"/>
<rect x="548" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="570" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="592" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="614" y="96" width="20" height="30" rx="3" class="free"/>
<rect x="636" y="96" width="20" height="30" rx="3" class="memory"/>
<rect x="658" y="96" width="20" height="30" rx="3" class="memory"/>
<rect x="680" y="96" width="20" height="30" rx="3" class="memory"/>
<rect x="702" y="96" width="20" height="30" rx="3" class="memory"/>
<text x="10" y="162" class="t-b">SnapKV</text><text x="10" y="178" class="t-sm">prompt tail votes, pooled</text>
<rect x="196" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="218" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="240" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="262" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="284" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="306" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="328" y="148" width="20" height="30" rx="3" class="memory"/>
<rect x="350" y="148" width="20" height="30" rx="3" class="memory"/>
<circle cx="360" cy="163" r="4" class="f-ink2"/>
<rect x="372" y="148" width="20" height="30" rx="3" class="memory"/>
<rect x="394" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="416" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="438" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="460" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="482" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="504" y="148" width="20" height="30" rx="3" class="memory"/>
<rect x="526" y="148" width="20" height="30" rx="3" class="memory"/>
<circle cx="536" cy="163" r="4" class="f-ink2"/>
<rect x="548" y="148" width="20" height="30" rx="3" class="memory"/>
<rect x="570" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="592" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="614" y="148" width="20" height="30" rx="3" class="free"/>
<rect x="636" y="148" width="20" height="30" rx="3" class="compute"/>
<rect x="658" y="148" width="20" height="30" rx="3" class="compute"/>
<rect x="680" y="148" width="20" height="30" rx="3" class="compute"/>
<rect x="702" y="148" width="20" height="30" rx="3" class="compute"/>
<text x="10" y="214" class="t-b">Quest</text><text x="10" y="230" class="t-sm">keep all, read top pages</text>
<rect x="196" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="218" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="240" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="262" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="284" y="200" width="20" height="30" rx="3" class="shared"/>
<rect x="306" y="200" width="20" height="30" rx="3" class="shared"/>
<rect x="328" y="200" width="20" height="30" rx="3" class="shared"/>
<rect x="350" y="200" width="20" height="30" rx="3" class="shared"/>
<circle cx="360" cy="215" r="4" class="f-ink2"/>
<rect x="372" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="394" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="416" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="438" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="460" y="200" width="20" height="30" rx="3" class="shared"/>
<rect x="482" y="200" width="20" height="30" rx="3" class="shared"/>
<rect x="504" y="200" width="20" height="30" rx="3" class="shared"/>
<rect x="526" y="200" width="20" height="30" rx="3" class="shared"/>
<circle cx="536" cy="215" r="4" class="f-ink2"/>
<rect x="548" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="570" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="592" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="614" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="636" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="658" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="680" y="200" width="20" height="30" rx="3" class="box"/>
<rect x="702" y="200" width="20" height="30" rx="3" class="box"/>
<path d="M196,236 L282,236" class="ln"/>
<path d="M284,236 L370,236" class="ln"/>
<path d="M372,236 L458,236" class="ln"/>
<path d="M460,236 L546,236" class="ln"/>
<path d="M548,236 L634,236" class="ln"/>
<path d="M636,236 L722,236" class="ln"/>
<text x="196" y="262" class="t-sm">position 0</text><text x="722" y="262" text-anchor="end" class="t-sm">23 (newest)</text>
</svg>
<figcaption><b>Four policies, one prompt.</b> <span class="k-memory">Kept</span> tokens stay in
the cache; empty cells are dropped; a <span class="k-waste">needle</span> that a policy drops is
lost for good. SnapKV's <span class="k-compute">observation window</span> votes and is kept.
Quest drops nothing and <span class="k-shared">reads</span> only the pages whose key bounds
score highest for the current query.</figcaption>
</figure>

The policies side by side, on one model at 32K tokens. The first two are trained into the model; the
rest drop tokens from a model that was not trained for it:

![Keeping fewer tokens: windows, attention sinks, H2O, SnapKV and PyramidKV](../../assets/excalidraw/panels/kv_cache_sota_map/03.svg){ .xpanel }

The other terms of the memory formula have sketches like this one on the
[SOTA map](../../beyond/sota_map.md).

The three base policies are derived step by step, with a measured table, in
[Step 11 · Long context](../../path/11-long-context.md#kv-eviction-keep-a-budget-of-tokens). This
page adds budgets, selection, the numbers for a real model, and the engine knobs.

## Work it by hand

**Give the budget to the head that needs it (Ada-KV).** Two heads, eight tokens each, a total
budget of 4. Head 1 concentrates: attention [0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02].
Head 2 spreads: 0.125 on every token.

- Uniform split, 2 + 2: head 1 keeps 0.86 + 0.02 = 0.88 of its mass, head 2 keeps
  2 × 0.125 = 0.25. Total kept: **1.13** (of 2).
- Ada-KV takes the 4 largest scores across both heads at once: 0.86, then three 0.125s.
  That is **[1, 3]**: head 1 keeps 0.86, head 2 keeps 0.375. Total kept: **1.235**.

Head 1's second slot bought 0.02; the same slot buys 0.125 in head 2. Ada-KV moves slots to where
they buy the most mass, and that bounds the error eviction adds to the attention output.

**Give the budget to the layer that needs it (PyramidKV).** 32 layers, an average of 128 tokens
per layer (4,096 in total), first layer 4× the last. Weights fall linearly from 4 to 1, so they
average 2.5 and sum to 32 × 2.5 = 80. Layer 0 gets 4,096 × 4 / 80 = 204.8 and layer 31 gets
4,096 × 1 / 80 = 51.2. Rounding down and handing the remainder to the earliest layers gives
**205** for layer 0, 131 and 125 for the middle layers 15 and 16, and **51** for layer 31: still
4,096 in total, a ratio of 205 / 51 = 4.02. Lower layers attend broadly; upper layers have
already focused, so they need fewer tokens.

**What goes wrong: the needle.** The test context in `eviction.needle_context` has 1,024 tokens
and 8 "needles" between positions 168 and 869 that future queries look for; they hold **95.8%**
of those queries' attention. With a budget of 128, StreamingLLM keeps tokens 0–3 and 900–1023, so
it keeps none of the needles. Relative error of the attention output, measured:

| Policy (budget 128 of 1,024) | Output error |
|---|---|
| StreamingLLM (4 sinks + 124 recent) | 1.028 |
| H2O (64 heavy hitters + 64 recent) | 0.048 |
| SnapKV (32-query observation window) | 0.051 |

The content-blind policy loses everything the queries wanted. The two that read attention find
the needles, *because the queries that voted looked for the same thing as the queries that came
later*. Change the later question and that guarantee is gone.

### Calculate it: a 32K prompt on one H100

Llama-3-8B in BF16: 131,072 bytes per token (K03). A 32,768-token prompt, 1,024 generated tokens,
and an eviction budget of 1,024 prompt tokens per head and layer (SnapKV-style, applied once at the
end of prefill). Generated tokens are not evicted.

1. **Full cache.** *T* = 32,768 + 1,024 = 33,792 tokens. 33,792 × 131,072 =
   **4,429,185,024 bytes = 4.125 GiB** per request.
2. **After eviction.** 1,024 + 1,024 = 2,048 tokens. 2,048 × 131,072 = **256 MiB**:
   33,792 / 2,048 = **16.5×** smaller.
3. **How many fit.** K09's H100 budget holds 427,246 token slots. Full: ⌊427,246 / 33,792⌋ =
   **12** requests. Evicted: ⌊427,246 / 2,048⌋ = **208**.
4. **What each decode step reads.** The prompt part of the cache, at 3.35 TB/s: 32,768 × 131,072
   / 3.35 × 10<sup>12</sup> = **1.28 ms** per request per step before eviction, and 1,024 ×
   131,072 / 3.35 × 10<sup>12</sup> = **0.04 ms** after.

The memory and the bandwidth fall together, which is what makes eviction so tempting. The price is
in step 2: 31,744 prompt tokens are gone, and no later question can bring them back.

**Now you try.** Llama-3-70B on 4 × H100 (327,680 bytes per token, 447,998 token slots), a
131,072-token prompt, 2,048 generated tokens, and a budget of 2,048 prompt tokens. How big is
each request's cache before and after, and how many requests fit?

??? success "Answer"
    Before: (131,072 + 2,048) × 327,680 bytes = 133,120 × 320 KiB = **40.625 GiB**;
    ⌊447,998 / 133,120⌋ = **3** requests. After: (2,048 + 2,048) × 320 KiB = **1.25 GiB**;
    ⌊447,998 / 4,096⌋ = **109** requests.

## The mechanism

Write one head's attention at decode step *t* as
$o_t = \sum_{i \le t} a_{t,i}\, v_i$ with $a_{t,i} = \operatorname{softmax}_i(q_t^\top k_i / \sqrt{d_h})$.
Eviction keeps a set $S$ with $|S| \le B$ and computes the softmax over $S$ only. The output error
is small when $\sum_{i \notin S} a_{t,i}$ is small, so every policy is an estimate of which tokens
future queries will weigh.

| Policy | Score used to keep a token | Decided | Permanent? |
|---|---|---|---|
| StreamingLLM | position: first *s* (sinks) and last *w* | every step | yes |
| H2O | accumulated attention $\sum_{\tau} a_{\tau,i}$ over past queries, plus a recent window | every step | yes |
| SnapKV | attention from the last *w* prompt queries, max-pooled over neighbours, plus the window itself | once, end of prefill | yes |
| Quest | upper bound of $q_t^\top k$ over a page from per-page elementwise min and max keys | every step, per query | no |

**Budgets.** A per-head budget $B_h$ and a per-layer budget $B_\ell$ need not be equal.
Ada-KV picks the top $\sum_h B_h$ scores across all heads of a layer jointly, so concentrated heads
give slots to dispersed ones. PyramidKV makes $B_\ell$ fall with depth. Both keep the total
fixed, so the bytes saved are the same; only the error changes. The awesome-kv-cache-management
taxonomy calls these "budget allocation", layer-wise and head-wise, as distinct from "selection".

**Selection without eviction.** Quest stores, for each page of keys, $m = \min_i k_i$ and
$M = \max_i k_i$ elementwise. For a query $q$, $\sum_j \max(q_j m_j, q_j M_j)$ bounds every score
in the page from above. Attention reads only the top-*K* pages. Nothing is dropped, so the next
query can choose different pages. Memory stays at *T* tokens; bytes read per step fall to
*K* pages.

**Cost.** Scoring is cheap next to attention, but two engineering costs are real. Per-head budgets
make the cache ragged, so kernels and paged layouts must handle a different length per head.
H2O-style scores need the attention matrix, which fused kernels such as FlashAttention never
write out; SnapKV only needs a small window of it once, which is why it is the most common
starting point.

## Build it

[`eviction.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/eviction.py)
reduces each policy to its selection rule, and adds the two budget allocators from this page:

```python
def adakv_budgets(scores: Tensor, total: int) -> list[int]:
    h, t = scores.shape                      # one attention distribution per head
    top = scores.flatten().topk(total).indices
    return torch.bincount(top // t, minlength=h).tolist()   # slots won by each head


def pyramid_budgets(layers: int, mean: int, ratio: float) -> list[int]:
    w = [ratio + (1 - ratio) * i / (layers - 1) for i in range(layers)]   # ratio ... 1
    total = layers * mean
    b = [int(total * x / sum(w)) for x in w]
    for i in range(total - sum(b)):          # remainder to the earliest layers
        b[i] += 1
    return b
```

The needle experiment from "Work it by hand", end to end:

```text
$ uv run python -c "from inference_lab import eviction as E; k, v, d, _ = E.needle_context(); qo, qf = E.queries_toward(d, 32, seed=5), E.queries_toward(d, 16, seed=6); keep = {'streaming': E.streaming(1024, 128), 'h2o': E.h2o(E.attention_probs(qo, k), 128, 64), 'snapkv': E.snapkv(qo, k, 128)}; [print(n, round(E.output_error(qf, k, v, i), 3)) for n, i in keep.items()]"
streaming 1.028
h2o 0.048
snapkv 0.051
```

<span class="tag measured">measured</span> on synthetic data (CPU, deterministic seeds). Every
number on this page is pinned in `tests/test_kv_track_numbers.py` (`test_k12_*`), and the
allocators in `tests/test_inference_lab.py`. The notebook `sota_05_kv_eviction`
([S05](../../sota/techniques.md#s05-kv-eviction), [notebooks](../../lab/notebooks.md)) sweeps the
budget.

## In production

Eviction is rarely on by default in serving engines, and for a good reason: it changes answers.
The engines expose fixed windows that the *model* was trained with (K07), and lately a few
prototype or architecture-specific paths. Research-grade policies live in libraries.

**VRAM utilization is not throughput.** A pool that is 95% full is not serving more than one that
is 85% full if the extra blocks hold idle or soon-evicted tokens; tokens per second come from the
scheduler and the bytes read per step, so judge an eviction policy by throughput and quality, not
by how full memory looks ([K11](11-cache-pressure.md)).

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs and `main`):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | token eviction policy | not exposed | the cache keeps every token of a running request (preemption frees whole requests, K11) |
| vLLM | [`--disable-sliding-window`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `False` | turns a model's own sliding window off; the window itself comes from the model config |
| vLLM | `--sparse-indexer-topk-backend` | `auto` | kernel for the trained-in top-*k* selector of DeepSeek Sparse Attention (DSA) models; selection, not eviction |
| SGLang | [`--enable-hisparse`](https://docs.sglang.io/advanced_features/hisparse_guide.html) | `False` | HiSparse: full KV in CPU pinned memory, a small "hot" GPU buffer, top-*k* swapped in each decode step; DSA-architecture models, decode instance of a prefill/decode split only |
| SGLang | `--hisparse-config` | `None` | JSON with `top_k`, `device_buffer_size`, `host_to_device_ratio` (no defaults in the docs; their example uses 2,048 and 6,144) |
| SGLang | [`--swa-full-tokens-ratio`](https://docs.sglang.io/advanced_features/server_arguments.html) | 0.8 | pool split between sliding-window and full layers (K07) |
| TensorRT-LLM | [`KvCacheConfig.max_attention_window`](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/KvCacheConfig.html) | `None` | per-layer window: only the last tokens are stored |
| TensorRT-LLM | `KvCacheConfig.sink_token_length` | `None`, deprecated | ignored on the PyTorch backend: "StreamingLLM is not supported by the PyTorch attention kernels" |
| TensorRT-LLM | `sparse_attention_config=RocketSparseAttentionConfig(...)` | `None` (prototype) | RocketKV: `prompt_budget` 2048, `window_size` 32, `kernel_size` 63, `topk` 64, page size 4 |
| TensorRT-LLM | `kv_cache_compression_config=TriAttentionKvCacheCompressionConfig(...)` | `None` (prototype) | periodic decode-time eviction: keep `budget` 2048 tokens every `beta` 128 generated tokens, prompt kept on top; needs an offline calibration file |
| HF transformers + [kvpress](https://github.com/NVIDIA/kvpress) | `pipeline("kv-press-text-generation")` with e.g. `SnapKVPress(compression_ratio=…)` | no compression | prefill-time eviction; also `StreamingLLMPress`, `ObservedAttentionPress` (H2O's paper), `AdaKVPress`, `PyramidKVPress`, `KVzipPress` |

Versions: the vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang
0.5.21). TensorRT-LLM fields and defaults read from `tensorrt_llm/llmapi/llm_args.py` on `main`
(latest PyPI: tensorrt-llm 1.2.1). kvpress from its README on `main`; it documents
Hugging Face transformers only.

**What to watch.** There is no engine metric for "the answer was evicted". Watch quality instead:
run needle-in-a-haystack and multi-turn evals (RULER, LongBench) at the context lengths you serve,
and compare against the full cache. Watch per-request cache size and decode step time to confirm
the saving is real.

**Failure modes.**

- **The later question.** SnapKV-style eviction keys on the prompt's tail. In a multi-turn chat,
  the next turn asks about something else, and the tokens are gone (survey §5.5 advises
  query-agnostic methods such as KVzip there).
- **Prefix caching interacts badly.** A prompt cache pruned for one question can't be shared as
  the prefix of the next request (K10). TensorRT-LLM's TriAttention sidesteps this by always
  keeping prompt tokens and evicting only generated ones.
- **Ragged heads.** Per-head budgets need kernels that accept a different length per head.
- **Accuracy-critical work.** The survey (§5.7) is blunt: eviction and compression trade accuracy
  for memory, so avoid them where reasoning precision matters.

## Where research is going

- **Better scores, no attention matrix.** [KVzip](../../sota/eviction.md#kvzip) scores tokens by how
  well the cache can rebuild the context, independent of any one question; Expected Attention
  estimates future attention from statistics instead of past scores.
- **Budgets that adapt.** [Ada-KV](../../sota/eviction.md#ada-kv) per head and
  [PyramidKV](../../sota/eviction.md#pyramidkv) per layer. Reported by PyramidKV: full-cache
  LongBench performance while keeping 12% of the KV cache.
- **Evict coarsely, then select finely.** [RocketKV](../../sota/eviction.md#rocketkv) and
  [Quest](../../sota/eviction.md#quest). Reported by Quest: up to 2.23× self-attention speedup.
- **Train the selection in.** DeepSeek Sparse Attention and Native Sparse Attention learn which
  tokens to read; engines now ship kernels for them rather than for post-hoc eviction.

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2023 | H2O ([arXiv 2306.14048](https://arxiv.org/abs/2306.14048), [card](../../sota/eviction.md#h2o)) | evict by accumulated attention: a few heavy hitters carry most of the mass |
| 2023 | StreamingLLM ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453), [card](../../sota/eviction.md#streamingllm)) | keep the attention sinks; a fixed-size cache streams forever |
| 2024 | SnapKV ([arXiv 2404.14469](https://arxiv.org/abs/2404.14469), [card](../../sota/eviction.md#snapkv)) | evict once after prefill, by the prompt tail's vote |
| 2024 | Quest, PyramidKV, Ada-KV ([cards](../../sota/eviction.md#quest)) | selection without eviction; budgets per layer and per head |
| 2025 | KVzip, RocketKV ([cards](../../sota/eviction.md#kvzip)) | query-agnostic scores; two-stage evict-then-select |
| 2026 | TensorRT-LLM RocketKV and TriAttention configs, SGLang HiSparse | selection and eviction reach engines, still as prototypes or for sparse-attention models |

Settled: attention is concentrated enough that small budgets work for single questions. Open:
eviction that survives the *next* question, and doing it inside paged, fused kernels.

## Check yourself

??? question "Two heads of 8 tokens: one puts 0.86 on a single token and 0.02 on the rest, the other is uniform. Budget 4. What does Ada-KV give each head, and how much attention mass is kept?"
    Take the 4 largest scores across both heads: 0.86, 0.125, 0.125, 0.125, so **[1, 3]**.
    Kept mass 0.86 + 0.375 = **1.235**, against 0.88 + 0.25 = 1.13 for a 2 + 2 split.
    Practice: [Q46](../interview_questions.md#q46).

??? question "Llama-3-8B, 32K prompt, 1K output. Eviction keeps 1,024 prompt tokens. How much cache per request, and how many requests fit on one H100?"
    2,048 tokens × 128 KiB = **256 MiB** instead of 4.125 GiB; ⌊427,246 / 2,048⌋ = **208**
    requests instead of 12.

??? question "Why does StreamingLLM score 1.03 on the needle test while H2O scores 0.048?"
    The needles sit between positions 168 and 869. StreamingLLM keeps only positions 0–3 and
    900–1023, so it drops every needle, and they held 95.8% of the queries' attention. H2O reads
    attention, sees the needles drawing it, and keeps them.

??? question "Judgement: a legal-document chatbot asks follow-up questions about the same 100-page contract. Would you turn on SnapKV-style eviction to fit more users?"
    No, or only with care. Eviction keyed on the first question drops clauses a follow-up will ask
    about, and the loss is silent. Prefer lossless levers first (prefix caching of the contract,
    K10; FP8 KV, K13), then a query-agnostic method or selection that keeps the full cache
    (Quest-style), and validate with multi-turn evals. Practice: [Q46](../interview_questions.md#q46),
    [Q47](../interview_questions.md#q47).

## Takeaways

- Eviction cuts memory and bandwidth together: 16.5× for a 32K Llama-3-8B prompt with a 1,024-token budget.
- Every policy guesses which tokens future queries need; attention-aware guesses (H2O, SnapKV) beat position alone on retrieval.
- Budgets matter as much as scores: give slots to dispersed heads and to lower layers.
- Selection (Quest) keeps everything and reads less; it saves bandwidth, not capacity, and never loses a token.
- Eviction is lossy and silent; engines keep it off by default, so validate on multi-turn and needle evals before you ship it.

<div data-widget="checkpoint" data-module="K12"></div>
