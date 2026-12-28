---
title: "K05 · Share heads: MQA and GQA"
description: >-
  Let several query heads read one key/value head. Compute the saving for Llama-3-8B (512 KiB to
  128 KiB to 16 KiB per token), see why decode stays memory-bound, and why tensor parallelism
  can quietly undo the saving.
---

# K05 · Share heads: MQA and GQA

<p class="lede">K03 left you with a puzzle: a 70B model with a smaller cache per token than a 7B one. The answer is one design choice. The 70B lets eight query heads share each key and value head, so it caches 8 KV heads where it computes 64 query heads. This module is that choice: what it saves, what it costs, and where it stops saving.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/gqa_groups.webm" poster="../../assets/video/gqa_groups.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: 32 query heads stay in place while the key/value heads they read go from 32 (MHA, 512 KiB per token) to 8 (GQA-8, 128 KiB, 4 times smaller) to 1 (MQA, 16 KiB, 32 times smaller)."></video>
<figcaption><b>Query heads stay; K/V heads are shared.</b> The Llama-3-8B shape: 32 <span class="k-compute">query heads</span> read 32, then 8, then 1 <span class="k-memory">key/value head</span>. The cache per token shrinks by the same factor. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K05"></div>

## The question

How much cache do you save when query heads share key/value heads, and what do you give up? You
meet this when you pick a model for long context (the KV heads decide how many users fit), and
when you shard a model across GPUs and the KV pool grows less than you expected.

## Intuition first

In multi-head attention (MHA) every query head has its own key head and value head. Each head
asks a different question (its query), and each gets its own private index to search (its keys)
and its own answers (its values). The cache stores every index and every answer.

Multi-query attention (MQA) keeps all the questions but gives every head the *same* index and
answers. Grouped-query attention (GQA) sits in between: heads come in groups, and each group shares
one key head and one value head. The questions stay diverse; only what is stored is shared.

![MQA wiring: 32 query heads, one shared K/V head](../../assets/excalidraw/panels/mqa/01.svg){ .xpanel }

![GQA-8 wiring: four query heads read each K/V head](../../assets/excalidraw/panels/gqa/02.svg){ .xpanel }

**See it with numbers.** Below, four query heads read the same three cached keys (MQA). Each head
computes softmax(q K<sup>T</sup> / √d), and because each head brings its own q, each gets its own
attention row. Change a query and only that head's row moves. Change a shared key and every row
moves together: that is the diversity MQA gives up. So GQA and MQA are not lossless. They keep
query-side diversity and lose key/value diversity, and how much that costs is an empirical
question (the Quality note under The mechanism).

<figure class="ie-fig ie-anim">
<video src="../../assets/video/mqa_share.webm" poster="../../assets/video/mqa_share.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: four query heads first read four separate key/value copies, then one shared copy, which is 4 times less cache. Each head still gets its own attention percentages over the same three tokens: 46, 22, 32; 22, 46, 32; 33, 33, 33; and 18, 52, 30."></video>
<figcaption><b>Same keys, different questions.</b> Four <span class="k-compute">queries</span> read one shared set of <span class="k-memory">keys</span>, and each spreads its attention differently. These are the starting numbers of the calculator below, so you can change them yourself. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="gqa-diversity"></div>

Drag the group count from MHA to MQA in the spectrum diagram and watch the cache shrink:
[D06 · GQA group-sharing spectrum, MHA → MQA](../../assets/diagrams/D06_gqa_spectrum.html){ .diagram }

The derivation, with shapes, is in [Session 4 · MQA](../../sessions/04_mqa.md) and
[Session 5 · GQA](../../sessions/05_gqa.md). The comparison table across all four variants is in
[Step 5 · MHA, MQA, GQA, MLA](../../path/05-attention-variants.md). This page does the numbers and
the production consequences.

## Work it by hand

Take the Llama-3-8B shape: L = 32 layers, H<sub>q</sub> = 32 query heads, d<sub>h</sub> = 128,
BF16 (s = 2 bytes). Only H<sub>kv</sub> changes between the three variants.

| Variant | H<sub>kv</sub> | Bytes per token = 2 · L · H<sub>kv</sub> · d<sub>h</sub> · s | Size | Saving vs MHA |
|---|---|---|---|---|
| MHA | 32 | 2 × 32 × 32 × 128 × 2 = 524,288 | 512 KiB | 1× |
| GQA-8 (what Llama-3-8B ships) | 8 | 2 × 32 × 8 × 128 × 2 = 131,072 | 128 KiB | 4× |
| MQA | 1 | 2 × 32 × 1 × 128 × 2 = 16,384 | 16 KiB | 32× |

The saving is exactly H<sub>q</sub> / H<sub>kv</sub>: 32 / 8 = 4 and 32 / 1 = 32. Each GQA group
has g = H<sub>q</sub> / H<sub>kv</sub> = 4 query heads.

<figure class="ie-fig ie-anim">
<video src="../../assets/video/cache_shrink.webm" poster="../../assets/video/cache_shrink.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: KV bytes per token for the Llama-3-8B shape in BF16, drawn to scale. MHA 524,288; GQA-8 131,072, 4 times smaller; MQA 16,384, 32 times smaller; MLA 36,864, 14.2 times smaller."></video>
<figcaption><b>The table, to scale.</b> Each bar is the <span class="k-memory">KV cache per token</span> for the Llama-3-8B shape, from <code>kv_math.kv_bytes_per_token_variant</code>. Sharing K/V heads shrinks it by H<sub>q</sub> / H<sub>kv</sub>. The last bar, MLA, is the next module: a <span class="k-shared">latent</span> plus a small <span class="k-compute">RoPE key</span>. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

**Does sharing make decode compute-bound?** For one decode step of one sequence, attention does
about 4 · H<sub>q</sub> · d<sub>h</sub> · T FLOPs per layer and reads 2 · H<sub>kv</sub> ·
d<sub>h</sub> · T · s bytes of cache. With s = 2 the ratio is H<sub>q</sub> / H<sub>kv</sub>:
1 FLOP/byte for MHA, 4 for GQA-8, 32 for MQA. The H100's ridge is 295 (K04). All three stay far
on the memory-bound side. GQA makes each step read fewer bytes; it does not change what the step is
limited by.

### The sharing ratio: r = 4 is common, not a rule

Some notes call g the **sharing ratio** r = H<sub>q</sub> / H<sub>kv</sub>, and call r = 4 a
"golden rule" ([glossary](glossary.md#shrinking-the-cache)). It is a common choice, not a law.
Llama-3-8B uses r = 4 (32 / 8), Llama-3-70B uses r = 8 (64 / 8), and MQA is r = H<sub>q</sub>.
Take the toy 7B from [K03](03-kv-memory-math.md#calculate-it-a-toy-7b-at-100k-tokens-every-unit-written-out): L = 32,
H<sub>q</sub> = 32, d<sub>h</sub> = 64, FP16 (s = 2), one 100K-token sequence. Then
H<sub>kv</sub> = 32 / r, and the cache is 2 · L · H<sub>kv</sub> · d<sub>h</sub> · s · 100,000:

| r = H<sub>q</sub> / H<sub>kv</sub> | H<sub>kv</sub> | Bytes per token | KV at 100K tokens | What it is |
|---|---|---|---|---|
| 1 | 32 | 2 × 32 × 32 × 64 × 2 = 262,144 | **26.2 GB** | MHA |
| 2 | 16 | 131,072 | **13.1 GB** | GQA |
| 4 | 8 | 65,536 | **6.55 GB** | GQA, the toy's own shape |
| 8 | 4 | 32,768 | **3.28 GB** | GQA, Llama-3-70B's ratio |
| 32 | 1 | 8,192 | **0.82 GB** | MQA |

Each doubling of r halves the cache. Quality does not fall on a straight line: the GQA paper's
result is that a handful of KV heads keeps most of MHA's quality, while one head (MQA) loses more.
So choose r by measuring quality, not by the rule.

![The whole range on the toy 7B: 32 K/V heads down to 1](../../assets/excalidraw/panels/gqa/01.svg){ .xpanel }

On the 40 GB card from K03, that choice decides whether one 100K-token request fits at all:

![The same 100K tokens with 32, 16, 8, 4 and 1 K/V heads](../../assets/excalidraw/panels/vram_budget_a100/03.svg){ .xpanel }

### Calculate it: Llama-3-70B, 32 chats of 8K tokens

Llama-3-70B (from `kv_math.MODELS`): L = 80, H<sub>q</sub> = 64, H<sub>kv</sub> = 8,
d<sub>h</sub> = 128, BF16 KV (s = 2). How much KV do 32 concurrent 8K-token chats hold, and what
would MHA have cost?

1. **Formula.** Bytes per token = 2 · L · H<sub>kv</sub> · d<sub>h</sub> · s.
2. **Substitute (GQA-8).** 2 × 80 × 8 × 128 × 2 = **327,680 bytes per token** (320 KiB).
3. **Same shape as MHA** (H<sub>kv</sub> = H<sub>q</sub> = 64): 2 × 80 × 64 × 128 × 2 =
   **2,621,440 bytes per token** (2.5 MiB). The ratio is 64 / 8 = **8×**.
4. **Tokens in flight.** 32 chats × 8,192 tokens = 262,144 tokens.
5. **Total (GQA-8).** 327,680 B × 262,144 = 85,899,345,920 bytes = **80 GiB**. With MHA it would be
   8 × 80 = **640 GiB** (687 GB), more than eight 80 GB GPUs hold in total, for cache alone.

**Now you try.** Same model, same 32 chats of 8K, but as MQA (H<sub>kv</sub> = 1). Bytes per
token, and the total?

??? success "Answer"
    2 × 80 × 1 × 128 × 2 = **40,960 bytes** (40 KiB) per token. Times 262,144 tokens:
    10,737,418,240 bytes = **10 GiB**, a 64× saving over MHA and 8× over GQA-8.

<figure class="ie-fig ie-anim">
<video src="../../assets/video/tpot_bytes.webm" poster="../../assets/video/tpot_bytes.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: bytes read per decode step for 16 requests of 4,096 tokens. Weights are 16 GB each time. The cache is 34.4 GB with MHA, 8.6 GB with GQA and 4.3 GB with GQA in FP8, and time per token falls from 15.0 to 7.3 to 6.1 ms."></video>
<figcaption><b>TPOT is a bandwidth bill.</b> Each step reads the weights once and every request's <span class="k-memory">cache</span>, so a smaller cache gives faster tokens until the weights dominate. <span class="tag theory">theoretical</span> Llama-3-8B shape on an H100, from the roofline model. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

## The mechanism

Query head *i* reads key/value head ⌊*i* / g⌋:

$$
o_i = \mathrm{softmax}\!\left(\frac{q_i K_{\lfloor i/g \rfloor}^\top}{\sqrt{d_h}}\right) V_{\lfloor i/g \rfloor},
\qquad g = \frac{H_q}{H_{kv}},
\qquad \text{KV bytes per token} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot s.
$$

Shapes for Llama-3-8B: W<sub>q</sub> is 4096 × 4096, so q is (B, T, 32, 128). W<sub>k</sub> and
W<sub>v</sub> are 4096 × 1024, so k and v are (B, T, 8, 128). That (B, T, 8, 128) tensor is what
you cache. To run a plain attention kernel you expand it to 32 heads per step ("repeat_kv"):
(B, T, 8, 128) → (B, T, 8, 4, 128) → (B, T, 32, 128). A fused kernel skips the copy and indexes
`kv_head = q_head // g`.

![Lining up 8 stored heads with 32 query heads: copy, or index](../../assets/excalidraw/panels/gqa/04.svg){ .xpanel }

Two facts follow. The cache is set by H<sub>kv</sub> alone, so MHA → GQA-8 → MQA is a straight
line on the K03 formula. And the projection weights for K and V shrink by the same factor, so the
model gets slightly smaller too.

Here are the shapes drawn to scale for a small model with d<sub>model</sub> = 2048 and 32 heads of
64. Only W<sub>K</sub> and W<sub>V</sub> change; W<sub>Q</sub> keeps all 32 heads.

<figure class="ie-fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Projection weights drawn to scale for d_model 2048 and 32 heads of 64. MHA: W_Q, W_K and W_V are each 2048 by 2048 squares. MQA: W_Q is still 2048 by 2048, but W_K and W_V are 2048 by 64, thin strips one thirty-second as wide. K and V weights fall from 8,388,608 to 262,144, and the cache per token per layer from 4,096 numbers to 128.">
<text x="10" y="20" class="t-b">Same scale: 2,048 = 100 px. Each matrix maps x (1 × 2,048) to the heads it serves.</text>
<text x="10" y="96" class="t-b">MHA</text><text x="10" y="112" class="t-sm">H<tspan baseline-shift="sub" font-size="8">kv</tspan> = 32</text>
<rect x="90" y="46" width="100" height="100" class="compute"/><text x="140" y="100" text-anchor="middle" class="t-mono">W_Q</text>
<rect x="220" y="46" width="100" height="100" class="memory"/><text x="270" y="100" text-anchor="middle" class="t-mono">W_K</text>
<rect x="350" y="46" width="100" height="100" class="memory"/><text x="400" y="100" text-anchor="middle" class="t-mono">W_V</text>
<text x="140" y="162" text-anchor="middle" class="t-sm">2,048 × 2,048</text>
<text x="270" y="162" text-anchor="middle" class="t-sm">2,048 × 2,048</text>
<text x="400" y="162" text-anchor="middle" class="t-sm">2,048 × 2,048</text>
<text x="480" y="78" class="t-sm">K and V weights: 2 × 2,048 × 2,048</text>
<text x="480" y="94" class="t-b">= 8,388,608</text>
<text x="480" y="116" class="t-sm">cache per token per layer:</text>
<text x="480" y="132" class="t-b">2 × 32 × 64 = 4,096 numbers</text>
<path d="M10,182 L710,182" class="rule"/>
<text x="10" y="242" class="t-b">MQA</text><text x="10" y="258" class="t-sm">H<tspan baseline-shift="sub" font-size="8">kv</tspan> = 1</text>
<rect x="90" y="194" width="100" height="100" class="compute"/><text x="140" y="248" text-anchor="middle" class="t-mono">W_Q</text>
<rect x="220" y="194" width="3.125" height="100" class="memory"/><text x="230" y="248" class="t-mono">W_K</text>
<rect x="350" y="194" width="3.125" height="100" class="memory"/><text x="360" y="248" class="t-mono">W_V</text>
<text x="230" y="266" class="t-sm">2,048 × 64</text>
<text x="360" y="266" class="t-sm">2,048 × 64</text>
<text x="480" y="226" class="t-sm">K and V weights: 2 × 2,048 × 64</text>
<text x="480" y="242" class="t-b">= 262,144 (32× fewer)</text>
<text x="480" y="264" class="t-sm">cache per token per layer:</text>
<text x="480" y="280" class="t-b">2 × 1 × 64 = 128 numbers</text>
</svg>
<figcaption><b>MQA shrinks W<sub>K</sub> and W<sub>V</sub>, not W<sub>Q</sub>.</b> The
<span class="k-compute">query</span> projection keeps all 32 heads, so the questions stay diverse.
The <span class="k-memory">key and value</span> projections, and with them the cache, shrink 32×.
(Some notes use d<sub>model</sub> = 512 with 32 heads of 64; then W<sub>Q</sub> is 512 × 2,048,
which is not square. 2,048 keeps the picture honest.)</figcaption>
</figure>

**Quality.** The GQA paper (Ainslie et al., [arXiv 2305.13245](https://arxiv.org/abs/2305.13245))
reports that an MHA checkpoint can be uptrained into GQA with about 5% of the original
pre-training compute, and that GQA then gets close to MHA quality at a speed close to MQA. MQA
saves the most and loses the most; most open models since Llama 2 70B use GQA with 8 KV heads.
Sharing is not free: every head in a group reads the same keys and values, so the model loses
key/value diversity even though it keeps every query head.

![What MQA loses, and who ships it](../../assets/excalidraw/panels/mqa/08.svg){ .xpanel }

![From an MHA checkpoint to GQA: average each group, then train briefly](../../assets/excalidraw/panels/gqa/07.svg){ .xpanel }

![Choosing the group size: quality against cache](../../assets/excalidraw/panels/gqa/08.svg){ .xpanel }

## Build it

[`kv_math.kv_bytes_per_token_variant`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kv_math.py)
keeps L, H<sub>q</sub> and d<sub>h</sub> and swaps the variant:

```python
def kv_bytes_per_token_variant(m, variant, dtype="bf16", groups=None):
    s = DTYPE_BYTES[dtype]
    if variant == "mha":
        h = m.q_heads
    elif variant == "mqa":
        h = 1
    elif variant == "gqa":
        h = groups if groups is not None else m.kv_heads
    ...
    return m.layers * 2 * h * m.head_dim * s
```

```text
$ uv run python -c "from inference_lab import kv_math as K; print([int(K.kv_bytes_per_token_variant(K.LLAMA3_8B, v)) for v in ('mha', 'gqa', 'mqa')])"
[524288, 131072, 16384]
```

The three numbers are pinned in `tests/test_kv_track_numbers.py::test_k05_gqa_saving`. In
PyTorch you don't need to write repeat_kv yourself: `F.scaled_dot_product_attention(q, k, v,
enable_gqa=True)` accepts k and v with fewer heads (the `enable_gqa` argument is in the PyTorch 2.13 installed here, checked 2026-10-11).
[Session 5](../../sessions/05_gqa.md#numeric-equivalence-check) checks the two boundary cases:
GQA with one group caches one head, like MQA, and GQA with H<sub>q</sub> groups caches every
head, like MHA.

## In production

**Tensor parallelism and KV heads.** Engines split attention heads across the GPUs of a
tensor-parallel group. Each GPU holds the KV heads for its query heads. That works cleanly while
the TP degree is at most H<sub>kv</sub>. A KV head can't be split, so beyond that point each KV
head is *replicated*.

Llama-3-70B has 8 KV heads (L = 80, d<sub>h</sub> = 128):

- TP = 8: one KV head per GPU, 2 × 80 × 1 × 128 × 2 = **40,960 bytes (40 KiB) per token per GPU**,
  and 8 × 40 = 320 KiB across the group, which is the whole 327,680-byte cache from K03.
- TP = 16: still one KV head per GPU, still **40 KiB per token per GPU**, but now 16 × 40 =
  **640 KiB** per token across the group. Every KV head lives on two GPUs.

So going from TP = 8 to TP = 16 halves the weights per GPU but leaves the KV per token per GPU
where it was. The usual fix is TP = 8 per replica plus more replicas (data parallel). This is
interview [Q12](../interview_questions.md#q12).

**Caching after expansion.** The most common porting bug is to cache K and V *after* repeat_kv.
The model runs, the outputs are right, and the cache is g times bigger than it should be (4× for
Llama-3-8B). Check the cache tensor's head dimension against `num_key_value_heads` in the
model's `config.json`.

**Use it.** The number of KV heads is fixed by the checkpoint; no engine flag changes it. What
you control is how heads are split across GPUs. As of 2026-10 (checked 2026-10-11 against each
project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| HF transformers | `num_key_value_heads` in the model config ([LlamaConfig](https://huggingface.co/docs/transformers/main/en/model_doc/llama)) | `num_attention_heads` (MHA) | H<sub>kv</sub> itself: 1 is MQA, H<sub>q</sub> is MHA, anything between is GQA. Set at training time; read from `config.json` when serving |
| PyTorch | `F.scaled_dot_product_attention(..., enable_gqa=…)` | `False` | lets K and V keep H<sub>kv</sub> heads, so you cache the unexpanded tensors |
| vLLM | [`--tensor-parallel-size`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | 1 | KV heads per GPU = H<sub>kv</sub> / TP; above H<sub>kv</sub> heads are replicated |
| vLLM | `--data-parallel-size` | 1 | more replicas instead of wider TP; each holds its own KV pool |
| SGLang | [`--tp-size`](https://docs.sglang.io/advanced_features/server_arguments.html) | 1 | as vLLM's TP size |
| SGLang | `--attn-dp-size` | 1 | data-parallel attention groups inside the TP group, so attention (and its KV) is not split by TP |
| TensorRT-LLM | [`tensor_parallel_size`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) (LLM API) | 1 | as above |
| TensorRT-LLM | `enable_attention_dp` | `False` | attention data parallel, as SGLang's `--attn-dp-size` |
| any engine | number of KV heads | not exposed | comes from the checkpoint |

The vLLM and SGLang pages print no version; the latest PyPI releases that day were vllm 0.31.0 and
sglang 0.5.21. The TensorRT-LLM reference was built from commit c76f4a8; defaults for
`tensor_parallel_size` and `enable_attention_dp` are from `tensorrt_llm/llmapi/llm_args.py` on
`main`.

**What to watch.** The engine's startup log of KV capacity (blocks or tokens) should match
2 · L · H<sub>kv</sub> · d<sub>h</sub> · s per token for the KV heads *on that GPU*. If it is
lower by your TP / H<sub>kv</sub> factor, heads are replicated.

## Where research is going

- **Smarter groups.** Standard GQA groups adjacent heads and mean-pools them. QCQA searches for
  which query heads to group (Joshi et al., [arXiv 2406.10247](https://arxiv.org/abs/2406.10247));
  reported by the authors on Llama-2-7B: about 20% higher accuracy than GQA at a similar cache size
  without fine-tuning. Weighted GQA learns per-head weights instead of a plain mean
  (Chinnakonduru and Mohapatra, [arXiv 2407.10855](https://arxiv.org/abs/2407.10855)); reported by
  the authors on T5: an average 0.53% improvement over GQA. Both sit in the "intra-layer grouping"
  branch of the awesome-kv-cache-management taxonomy. See the [GQA card](../../sota/new-attention.md#gqa).
- **Compress instead of share.** MLA stores one latent that every head can read in its own way
  ([MLA card](../../sota/new-attention.md#mla), K06).
- **Share across layers, not just heads.** CLA lets adjacent layers use one cache, and stacks with
  GQA ([CLA card](../../sota/new-attention.md#cla), K07).
- **Retrofit.** Converting a trained model to fewer KV heads (GQA uptraining) or to a latent
  ([partial RoPE and MHA2MLA](../../sota/new-attention.md#partial-rope)) is the practical path when
  you can't pretrain.

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2017 | Transformer (Vaswani et al., [arXiv 1706.03762](https://arxiv.org/abs/1706.03762)) | MHA: every head caches its own K and V |
| 2019 | MQA (Shazeer, [arXiv 1911.02150](https://arxiv.org/abs/1911.02150)) | one K/V head for all query heads; the cache shrinks by H<sub>q</sub> ([GQA card](../../sota/new-attention.md#gqa)) |
| 2023 | GQA (Ainslie et al., [arXiv 2305.13245](https://arxiv.org/abs/2305.13245)) | groups in between; reported by the authors: uptraining from MHA with about 5% of pre-training compute |
| 2023 | Mistral 7B ([arXiv 2310.06825](https://arxiv.org/abs/2310.06825)), Llama 2 70B | GQA with 8 KV heads in shipped open models, the default since |
| 2024 | MLA (DeepSeek-V2), CLA | compress instead of share ([MLA card](../../sota/new-attention.md#mla)); share across layers too ([CLA card](../../sota/new-attention.md#cla)) |
| 2024 | QCQA, Weighted GQA | learn *which* heads to group and how to merge them |

Settled: GQA with about 8 KV heads is the default for dense models. Open: how to choose groups
from the data, and how far below 8 heads you can go before quality pays.

## Check yourself

??? question "Llama-3-8B with 4 KV heads instead of 8. Bytes per token, and the cache for one 32K conversation?"
    2 × 32 × 4 × 128 × 2 = **65,536 bytes** (64 KiB) per token. Times 32 × 1,024 tokens:
    2,147,483,648 bytes = **2 GiB**, half of the 4 GiB the real GQA-8 model needs (K03).

??? question "A 128K-token request on the Llama-3-8B shape: how much KV with MHA, GQA-8 and MQA?"
    Multiply each per-token size by 131,072 tokens: MHA 512 KiB → **64 GiB**; GQA-8 128 KiB →
    **16 GiB**; MQA 16 KiB → **2 GiB**. Only the last two fit beside 16 GB of weights on an 80 GB
    card.

??? question "Your port of a GQA model uses 4× the memory you expected, and outputs are correct. Where do you look first?"
    At what you cache. If K and V are stored after repeat_kv, the cache holds H<sub>q</sub> heads
    instead of H<sub>kv</sub>, which is g = 4 times too many for Llama-3-8B. Cache the unexpanded
    (B, T, 8, 128) tensors and expand per step, or index the shared head inside the kernel.
    Practice: [Q11](../interview_questions.md#q11).

??? question "Judgement: you serve Llama-3-70B on 16 GPUs. TP = 16, or two replicas of TP = 8?"
    Usually two replicas of TP = 8. With 8 KV heads, TP = 16 replicates every KV head, so the KV
    per token per GPU stays at 40 KiB and the group stores 640 KiB per token instead of 320 KiB.
    TP = 8 also keeps the all-reduce inside one node. Choose TP = 16 only if a single replica's
    latency target needs it. Practice: [Q12](../interview_questions.md#q12), and
    [Q8](../interview_questions.md#q8) for choosing H<sub>kv</sub> in the first place.

More practice: [Q7 · MQA and quality](../interview_questions.md#q7),
[Q9 · Is GQA attention compute-bound?](../interview_questions.md#q9),
[Q10 · Convert MHA to GQA](../interview_questions.md#q10).

## Takeaways

- The cache scales with KV heads, not query heads: GQA-8 cuts Llama-3-8B's cache 4× (512 → 128 KiB per token), MQA 32×.
- Sharing keys and values keeps query diversity; that is why GQA keeps quality close to MHA.
- GQA raises decode attention intensity only to H<sub>q</sub> / H<sub>kv</sub>, far below the ridge, so decode stays memory-bound.
- Tensor parallelism beyond H<sub>kv</sub> replicates KV heads; prefer TP ≤ H<sub>kv</sub> plus replicas.
- Cache K and V before expanding them, never after.

<div data-widget="checkpoint" data-module="K05"></div>
