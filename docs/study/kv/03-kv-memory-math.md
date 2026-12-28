---
title: "K03 · How big is the cache?"
description: >-
  Derive KV bytes per token from the model shape, apply it to Llama-2-7B, 13B, a GQA 70B and
  DeepSeek-V3, check what fits on a GPU, and size the KV budget an engine reserves.
---

# K03 · How big is the cache?

<p class="lede">Your 7B model loads fine on a 24 GB card. Then a user pastes a long document and the server runs out of memory. The weights did not grow. The cache did, by the same number of bytes for every token.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/cache_growth.webm" poster="../../assets/video/cache_growth.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: a 40 GB card drawn to scale. Weights take 14 GB and other uses about 4 GB. One conversation grows to 100,000 tokens and 6.55 GB of cache. Three such conversations fit; the fourth, at 26.2 GB of cache in total, does not."></video>
<figcaption><b>The weights stay the same; the cache grows.</b> The teaching 7B of this page on a 40 GB card, to scale. Each 100,000-token conversation adds 6.55 GB of <span class="k-memory">cache</span>, so the fourth one runs out of memory. This page works out both numbers. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K03"></div>

## The question

How many bytes does one token leave behind in the cache, and how many tokens fit on your GPU after
the weights? This is the number behind every out-of-memory error at long context, and behind how
many users one GPU can serve at once.

## Intuition first

Every token you keep leaves one key vector and one value vector in every layer, for every KV
head. Nothing about that depends on what the token says. So the cache is a fixed cost per token,
times the number of tokens. A model has a "price per token" in bytes, and the context length is
the quantity you buy.

## Work it by hand

The price per token is 2 (a key and a value) × L layers × H<sub>kv</sub> KV heads × d<sub>h</sub>
values per head × s bytes per value.

**Llama-2-7B**, BF16 (s = 2): L = 32, H<sub>kv</sub> = 32, d<sub>h</sub> = 128.

2 × 32 × 32 × 128 × 2 = **524,288 bytes** = exactly **0.5 MiB per token**.

So 48K tokens (48 × 1,024) cost 48 × 1,024 × 0.5 MiB = **24 GiB**. That is more than the 24 GB
of an RTX 4090 before you load a single weight. At 128K tokens the cache is **64 GiB**.

**Two more Llama-2 shapes**, as in the survey's Fig. 3:

| Model | L | H<sub>kv</sub> | d<sub>h</sub> | Bytes per token (BF16) | MiB per token |
|---|---|---|---|---|---|
| Llama-2-7B | 32 | 32 | 128 | 2 × 32 × 32 × 128 × 2 = 524,288 | 0.50 |
| Llama-2-13B | 40 | 40 | 128 | 2 × 40 × 40 × 128 × 2 = 819,200 | 0.78 |
| 70B with GQA | 80 | 8 | 128 | 2 × 80 × 8 × 128 × 2 = 327,680 | 0.31 |

The 70B row is the surprise. It has 10× the parameters of 7B but a *smaller* cache per token,
because 8 KV heads replace 64. That is grouped-query attention, the subject of K05.

**Two modern shapes.** Llama-3-8B has 8 KV heads: 2 × 32 × 8 × 128 × 2 = **131,072 bytes**.
DeepSeek-V3 uses MLA and caches one compressed latent of 512 values plus one 64-wide RoPE key
per layer, with no separate K and V: 61 × (512 + 64) × 2 = **70,272 bytes**, across 61 layers.

**What fits on one H100.** Llama-3-8B has 8.0 B parameters, so 16 GB of BF16 weights. Keep 10%
of the 80 GB for activations and workspace. What remains is 0.9 × 80 − 16 = 56 GB, and
56 × 10<sup>9</sup> / 131,072 rounds down to **427,246 tokens**.

**What an engine reserves.** Kiely (*Inference Engineering*, §5.3.2) gives a B200 example: 180
GB of memory, 100 GB taken by weights and buffers, and the engine told to give 80% of the rest to
KV. That is 0.8 × (180 − 100) = **64 GB** of KV cache.

### Calculate it: a toy 7B at 100K tokens, every unit written out

A common teaching shape: L = 32 layers, H<sub>q</sub> = 32 query heads, H<sub>kv</sub> = 8 KV
heads, d<sub>h</sub> = 64, FP16 (s = 2), one 100K-token request (100,000 tokens).

1. One layer, one token: 2 (K and V) × 8 heads × 64 = **1,024 values**, × 2 bytes =
   **2,048 B**. (Not 512 + 512 = "1,012": it is 512 + 512 = 1,024.)
2. All layers: 2,048 × 32 = **65,536 B per token**. That is exactly **64 KiB**, but 65.5 KB.
3. The request: 65,536 × 100,000 = **6,553,600,000 B = 6.55 GB = 6.10 GiB**.

!!! warning "The KB-versus-KiB trap"
    "64 KB per token × 100K tokens = 6.4 GB" mixes two units. 64 is the count in KiB (1,024
    bytes), and 6.4 GB treats it as KB (1,000 bytes). Do the sum in bytes and convert once at the
    end: 6.55 GB, or 6.10 GiB. The 2.4% gap between KiB and KB grows to 7.4% between GiB and GB,
    which is enough to turn "fits" into an out-of-memory error.

Change one factor at a time and the size moves with it, as K05 will explain:

| Attention | H<sub>kv</sub> | Bytes per token | 100K tokens |
|---|---|---|---|
| MHA | 32 | 262,144 | 26.2 GB |
| GQA (this model) | 8 | 65,536 | 6.55 GB |
| MQA | 1 | 8,192 | 0.82 GB |

And the batch multiplies it. Every sequence keeps its own cache:

| Sequences at 100K | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| KV cache | 6.55 GB | 26.2 GB | 52.4 GB | 104.9 GB |

Pick "Toy 7B" in the calculator below to check each line; it also adds 14 GB of FP16 weights on
an A100 40GB, which is where [In production](#in-production) picks the example up.

??? success "Now you try: same model, batch 4, on an A100 40GB. Does it fit?"
    No. The weights are 7 × 10<sup>9</sup> × 2 = 14 GB, and four 100K caches are 4 × 6.55 =
    26.2 GB. Together that is 40.2 GB, more than the 40 GB card before any activations,
    workspace or runtime. Batch 2 (14 + 13.1 = 27.1 GB) leaves room for them.

## The mechanism

$$
\text{KV bytes per token} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot s,
\qquad
\text{KV bytes} = \text{KV bytes per token} \times \sum_{\text{sequences}} \text{tokens}.
$$

For MLA the first factor changes shape: $L \cdot (d_c + d_R) \cdot s$, because one latent of
width $d_c$ and one shared RoPE key of width $d_R$ replace $2 \cdot H_{kv} \cdot d_h$.

The budget side is just as simple. An engine takes the memory left after weights and buffers and
reserves a fraction $f$ of it:

$$
\text{KV budget} = f \cdot (\text{HBM} - \text{weights and buffers}),
\qquad
\text{tokens that fit} = \left\lfloor \frac{\text{KV budget}}{\text{KV bytes per token}} \right\rfloor .
$$

Every factor in the first equation is a lever, and the rest of Part 1 pulls them one at a time.

### What limits a prefill

The cache is not the only thing a long prompt needs. A prefill of T tokens must pass three checks,
and the first one that fails is your limit.

<figure class="ie-fig">
<svg viewBox="0 0 720 230" role="img" aria-label="Three limits a prefill must pass in turn. One, context: T must not exceed the model's maximum length. Two, memory: weights plus KV for T tokens plus activations, including a T by T score tile per head if attention is not fused; at T 4096 in BF16 that tile is 33.6 MB, or 32 MiB, per head. Three, compute: attention FLOPs grow with T squared, so long prompts take long to prefill.">
<rect x="10" y="40" width="212" height="150" rx="6" class="box"/>
<text x="116" y="64" text-anchor="middle" class="t-b">1 · Context limit</text>
<text x="116" y="90" text-anchor="middle">T ≤ T_max</text>
<text x="116" y="114" text-anchor="middle" class="t-sm">the model's max_position_embeddings,</text>
<text x="116" y="130" text-anchor="middle" class="t-sm">or the engine's max_model_len</text>
<text x="116" y="160" text-anchor="middle" class="t-sm">fails: request rejected</text>
<line x1="226" y1="115" x2="244" y2="115" class="ln"/><polygon points="244,110 253,115 244,120" class="f-ink2"/>
<rect x="256" y="40" width="212" height="150" rx="6" class="memory"/>
<text x="362" y="64" text-anchor="middle" class="t-b">2 · Memory</text>
<text x="362" y="90" text-anchor="middle">weights + KV(T) + activations</text>
<text x="362" y="114" text-anchor="middle" class="t-sm">KV: 4,096 × 128 KiB = 512 MiB (Llama-3-8B)</text>
<text x="362" y="130" text-anchor="middle" class="t-sm">unfused T × T scores: 4,096² × 2 B</text>
<text x="362" y="146" text-anchor="middle" class="t-sm">= 33.6 MB (32 MiB) per head, per layer</text>
<text x="362" y="172" text-anchor="middle" class="t-sm">fails: out of memory</text>
<line x1="472" y1="115" x2="490" y2="115" class="ln"/><polygon points="490,110 499,115 490,120" class="f-ink2"/>
<rect x="502" y="40" width="208" height="150" rx="6" class="compute"/>
<text x="606" y="64" text-anchor="middle" class="t-b">3 · Compute</text>
<text x="606" y="90" text-anchor="middle">attention FLOPs ∝ T²</text>
<text x="606" y="114" text-anchor="middle" class="t-sm">Q Kᵀ alone is 2 · T² · d_h per head;</text>
<text x="606" y="130" text-anchor="middle" class="t-sm">the linear layers grow only with T</text>
<text x="606" y="160" text-anchor="middle" class="t-sm">fails: slow time to first token</text>
<text x="360" y="220" text-anchor="middle" class="t-sm">A fused kernel such as FlashAttention never stores the T × T tile, which is why limit 2 is usually the KV and not the scores.</text>
</svg>
<figcaption><b>Three limits on a long prompt.</b> Context length is a rule, memory is a
<span class="k-memory">capacity</span> question, and compute is a <span class="k-compute">time</span>
question: prefill is compute-bound, decode (K04) is not.</figcaption>
</figure>

<figure class="ie-fig">
<svg viewBox="0 0 760 210" role="img" aria-label="The KV size formula split into six factors, each pointing to the module that shrinks it: layers K07, KV heads K05, two times head dim K06, bytes per value K13, tokens kept K12 and K07, where the bytes live K15">
<text x="380" y="24" text-anchor="middle" class="t-b">KV bytes = L · H<tspan baseline-shift="sub" font-size="10">kv</tspan> · 2·d<tspan baseline-shift="sub" font-size="10">h</tspan> · s · tokens, stored somewhere</text>
<rect x="15" y="46" width="112" height="54" rx="6" class="memory"/><text x="71" y="70" text-anchor="middle" class="t-b">L</text><text x="71" y="88" text-anchor="middle" class="t-sm">layers</text>
<rect x="139" y="46" width="112" height="54" rx="6" class="memory"/><text x="195" y="70" text-anchor="middle" class="t-b">H_kv</text><text x="195" y="88" text-anchor="middle" class="t-sm">KV heads</text>
<rect x="263" y="46" width="112" height="54" rx="6" class="memory"/><text x="319" y="70" text-anchor="middle" class="t-b">2 · d_h</text><text x="319" y="88" text-anchor="middle" class="t-sm">K and V width</text>
<rect x="387" y="46" width="112" height="54" rx="6" class="memory"/><text x="443" y="70" text-anchor="middle" class="t-b">s</text><text x="443" y="88" text-anchor="middle" class="t-sm">bytes per value</text>
<rect x="511" y="46" width="112" height="54" rx="6" class="memory"/><text x="567" y="70" text-anchor="middle" class="t-b">tokens</text><text x="567" y="88" text-anchor="middle" class="t-sm">tokens kept</text>
<rect x="635" y="46" width="112" height="54" rx="6" class="shared"/><text x="691" y="70" text-anchor="middle" class="t-b">where</text><text x="691" y="88" text-anchor="middle" class="t-sm">HBM, CPU, SSD</text>
<line x1="71" y1="100" x2="71" y2="128" class="ln"/><line x1="195" y1="100" x2="195" y2="128" class="ln"/>
<line x1="319" y1="100" x2="319" y2="128" class="ln"/><line x1="443" y1="100" x2="443" y2="128" class="ln"/>
<line x1="567" y1="100" x2="567" y2="128" class="ln"/><line x1="691" y1="100" x2="691" y2="128" class="ln"/>
<text x="71" y="146" text-anchor="middle" class="t-b">K07</text><text x="71" y="164" text-anchor="middle" class="t-sm">share across</text><text x="71" y="180" text-anchor="middle" class="t-sm">layers</text>
<text x="195" y="146" text-anchor="middle" class="t-b">K05</text><text x="195" y="164" text-anchor="middle" class="t-sm">MQA / GQA</text>
<text x="319" y="146" text-anchor="middle" class="t-b">K06</text><text x="319" y="164" text-anchor="middle" class="t-sm">MLA latent</text>
<text x="443" y="146" text-anchor="middle" class="t-b">K13</text><text x="443" y="164" text-anchor="middle" class="t-sm">quantize</text>
<text x="567" y="146" text-anchor="middle" class="t-b">K12 · K07</text><text x="567" y="164" text-anchor="middle" class="t-sm">evict, window</text>
<text x="691" y="146" text-anchor="middle" class="t-b">K15</text><text x="691" y="164" text-anchor="middle" class="t-sm">offload to tiers</text>
<text x="380" y="202" text-anchor="middle" class="t-sm">Level 1 shrinks the first three before serving; Level 3 pays to shrink s and tokens; Level 4 moves the bytes.</text>
</svg>
<figcaption><b>The formula is the course's spine.</b> Each <span class="k-memory">factor</span>
of the KV size is attacked by a later module. The last box is not a factor: it is <span
class="k-shared">where the bytes live</span>, which decides how fast you can read them back.</figcaption>
</figure>

!!! warning "Reading the survey's Eq. 1 and Fig. 3 correctly"
    The survey's Eq. 1 says the bytes per element are "typically 4 for float32". Serving does
    not use FP32 for the cache. It uses BF16 or FP16 (2 bytes) or FP8 (1 byte). FP32 would double
    every number on this page: Llama-2-7B would cost 1 MiB per token instead of 0.5. The survey's
    own Fig. 3 numbers are FP16, and they match the table above.

    Two more details. The figure's "MB" and "GB" are binary units: 0.50 MB per token is 0.5 MiB.
    And its caption says the 7B cache at 128K (64 GB) exceeds an A100-80GB. On its own it does
    not: 64 GiB is 68.7 GB, under 80. With the 13.4 GB of BF16 weights it comes to 82.1 GB, and
    *then* it does not fit. Always add the weights.

Try your own model and context below. The calculator uses the same formula.

<div data-widget="kvcalc"></div>

## Build it

[`src/inference_lab/kv_math.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kv_math.py)
holds the formula, the model shapes and both budgets:

```python
def kv_bytes_per_token(m: ModelShape, dtype: str = "bf16") -> float:
    s = DTYPE_BYTES[dtype]
    if m.attention == "mla":
        return m.layers * (m.mla_latent + m.mla_rope) * s
    return m.layers * 2 * m.kv_heads * m.head_dim * s


def kv_budget_bytes(hbm_gb: float, weights_gb: float, fraction: float) -> float:
    return fraction * (hbm_gb - weights_gb) * 1e9
```

`max_concurrent_tokens(m, gpu)` does the H100 sum above with a 10% reserve. Every number on this
page is pinned in `tests/test_kv_track_numbers.py`:

```text
$ uv run pytest tests/test_kv_track_numbers.py -q -k k03
```

The notebook [05 · KV cache memory calculator](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/05_kv_cache_memory_calculator.ipynb)
plots the same curves. [Step 4 · The KV cache](../../path/04-kv-cache.md) turns the H100 token
count into concurrent sequences per context length, and [Session 2](../../sessions/02_kv_cache_memory_math.md)
explains why only K and V are cached, never Q.

## In production

Engines do not ask you for a token count. They ask what share of memory the cache may take, then
measure the rest themselves. The knob has a different name and a different base in each engine:

| Engine | Knob | What the fraction is of |
|---|---|---|
| TensorRT-LLM | `KvCacheConfig(free_gpu_memory_fraction=…)` | GPU memory still free after the model loads |
| vLLM | `--gpu-memory-utilization` | the whole GPU's memory for this instance; weights and activations come out of it. `--kv-cache-memory-bytes` sets the KV size directly and overrides it |
| SGLang | `--mem-fraction-static` | memory for weights plus the KV pool |

Kiely's 64 GB example is the TensorRT-LLM style: a fraction of what is left. The same 0.8
means something else in vLLM, because there it is a share of the total. Read the docs of the
engine you run before copying a number between them. (Checked 2026-10-11 against the
TensorRT-LLM latest docs, *KV cache*, built from commit c76f4a8, latest PyPI release 1.2.1;
the vLLM latest engine-arguments page, latest PyPI release 0.31.0; and the SGLang server-arguments
page, latest PyPI release 0.5.21. None of the three pages printed a version, so the release
numbers are from PyPI on the same day.)

**Where 40 GB goes.** Take the toy 7B from [Work it by hand](#work-it-by-hand) on an A100 40GB at
100K tokens. The weights are 14 GB and the cache is 6.55 GB. The rest of the card is not all
free for KV: activations, the CUDA workspace that attention and GEMM kernels need, and the
runtime and allocator take their share, roughly 4 GB in this drawing. That leaves about 15 GB
for more context or more sequences, not the 26 GB that "40 − 14" suggests.

![Where 40 GB goes: weights, cache, activations, workspace, runtime](../../assets/excalidraw/panels/vram_budget_a100/01.svg){ .xpanel }

**Check the weights first.** If the weights alone do not fit, no cache setting helps. In FP16 every
billion parameters costs 2 GB, so a 20B model already fills this card:

![Weights first: parameters × bytes against 40 GB](../../assets/excalidraw/panels/vram_budget_a100/02.svg){ .xpanel }

**Then count the conversations.** Each one brings its own cache, so the batch multiplies the 6.55 GB
until it crosses the 22 GB that is left after weights and overhead:

![One, two, four and eight 100K-token conversations against the budget](../../assets/excalidraw/panels/vram_budget_a100/04.svg){ .xpanel }

**Or turn it around.** Divide the memory left by the cache of one conversation to get the largest batch.
Shorter conversations or fewer KV heads raise it:

![The largest batch that fits, by KV heads and by context length](../../assets/excalidraw/panels/vram_budget_a100/05.svg){ .xpanel }

The whole zoomable sheet, with the bandwidth and compute checks, is in
[Session 2 · KV-cache memory](../../sessions/02_kv_cache_memory_math.md).

**Full memory is not a busy GPU.** An engine reserves its KV pool at startup, so `nvidia-smi`
shows 90 to 95% of memory in use whether one request is running or a hundred. That is headroom
by design, not a sign of load. Memory, bandwidth and compute are three separate gauges:

<figure class="ie-fig">
<svg viewBox="0 0 720 190" role="img" aria-label="Three gauges for one workload, Llama-3-8B decoding 64 sequences of 4,096 tokens on an H100 with the engine reserving 90 percent of memory. Memory in use: 90 percent. HBM bandwidth: at the bound, near 100 percent in the first-order model. Tensor-core compute: 7.8 percent.">
<text x="360" y="20" text-anchor="middle" class="t-sm">One workload: Llama-3-8B, 64 sequences × 4,096 tokens, H100, engine reserving 90% of memory</text>
<text x="12" y="58" class="t-b">VRAM in use</text><rect x="200" y="42" width="420" height="22" class="free"/><rect x="200" y="42" width="378" height="22" class="memory"/><text x="630" y="58">90%</text>
<text x="12" y="76" class="t-sm">capacity: can it stay resident?</text>
<text x="12" y="108" class="t-b">HBM bandwidth</text><rect x="200" y="92" width="420" height="22" class="free"/><rect x="200" y="92" width="420" height="22" class="memory"/><text x="630" y="108">≈ 100%</text>
<text x="12" y="126" class="t-sm">bytes per second: the bound</text>
<text x="12" y="158" class="t-b">Tensor-core compute</text><rect x="200" y="142" width="420" height="22" class="free"/><rect x="200" y="142" width="33" height="22" class="compute"/><text x="630" y="158">7.8%</text>
<text x="12" y="176" class="t-sm">FLOPs per second</text>
</svg>
<figcaption><b>Three gauges, three questions.</b> VRAM answers "does it fit?", bandwidth "how
fast can I read it?", compute "how fast can I do the maths?". In K04's first-order model this
step is memory-bound, so bandwidth sits at the bound while compute reaches 23.1 FLOP per byte ×
3.35 TB/s ÷ 989 TFLOPS ≈ 7.8% of peak. Real kernels reach less than peak bandwidth, so measure.</figcaption>
</figure>

What to watch: the engine logs its KV capacity at startup, in blocks or tokens. That number,
divided by your typical context length, is how many requests can be in flight before the
scheduler starts queueing or preempting. Kiely's warning applies: the budget fills quickly, and
then something has to be evicted.

## Where research is going

Every research direction in the survey's taxonomy attacks one box of the figure above. Head
sharing and latent compression ([GQA](../../sota/new-attention.md#gqa),
[MLA](../../sota/new-attention.md#mla)) shrink H<sub>kv</sub> and d<sub>h</sub> at training time.
Quantization ([KIVI](../../sota/compression.md#kivi)) shrinks s. Eviction
([H2O](../../sota/eviction.md#h2o)) shrinks the token count. Offloading
([FlexGen](../../sota/combination.md#flexgen)) changes where the bytes live. The architectural
levers are settled practice in new models; how far you can push s and the token count without
losing accuracy is still open.

## Check yourself

??? question "Llama-3-8B, BF16 KV. How much cache does one 32K-token conversation hold?"
    131,072 bytes per token × 32 × 1,024 tokens = 4,294,967,296 bytes = exactly **4 GiB**.
    (131,072 is 2<sup>17</sup> and 32K is 2<sup>15</sup>, so the product is 2<sup>32</sup>.)

??? question "Same model with an FP8 KV cache. How many tokens fit on the H100 now?"
    FP8 is 1 byte, so a token costs 65,536 bytes, half as much. The 56 GB of free memory holds
    56 × 10<sup>9</sup> / 65,536 ≈ **854,492** tokens, twice as many. The weights stay BF16, so
    the free memory is unchanged.

??? question "Why does a 70B GQA model have a smaller cache per token than a 7B MHA model?"
    The cache scales with L × H<sub>kv</sub>, not with the parameter count. The 70B has 80 × 8 =
    640 layer-heads of KV; the 7B has 32 × 32 = 1,024. Parameters live in the weight matrices,
    which are read but not cached.

??? question "Judgement: a vendor quotes a 1M-token context for a 7B MHA model on one 80 GB GPU. What do you ask?"
    At 0.5 MiB per token, 1M tokens (10<sup>6</sup>) of BF16 KV is 500,000 MiB, about 488 GiB
    or 524 GB: more than six times the card. So
    either the KV is shared, compressed or offloaded, or the model is not plain MHA, or the
    context is spread across many GPUs. Ask which, and what accuracy it costs at full length.

Practice: [Q2 · How many 8K chats fit on one A100-80GB?](../interview_questions.md#q2-medium-worked-calculation-worked-how-many-8k-chats-fit-on-one-a100-80gb),
[Q3 · 7B, 100K tokens, A100-40GB](../interview_questions.md#q3-medium-7b-model-100k-token-request-a100-40gb-does-it-fit),
[Q4 · Which term does each technique attack?](../interview_questions.md#q4-medium-which-term-of-the-kv-formula-does-each-technique-attack),
[Q5 · 1M-token context](../interview_questions.md#q5-medium-sales-promises-1m-token-context-is-it-feasible).

## Takeaways

- KV bytes per token = 2 · L · H<sub>kv</sub> · d<sub>h</sub> · s; total cache = that × tokens kept. Memorize it.
- Llama-2-7B pays 0.5 MiB per token in BF16, so 48K tokens alone fill a 24 GB card.
- Always add the weights before you say a context "fits".
- Engine memory knobs have different bases: TensorRT-LLM's fraction is of free memory, vLLM's of the whole GPU.
- Each factor of the formula is a lever, and each later module pulls one.

<div data-widget="checkpoint" data-module="K03"></div>
