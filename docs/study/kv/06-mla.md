---
title: "K06 · Compress: Multi-head Latent Attention"
description: >-
  MLA caches one small latent per token instead of per-head keys and values. Compare DeepSeek-V3's
  70,272 bytes per token with Llama-3-70B's 327,680, see why absorption makes decode read only
  the latent, and why RoPE needs a separate small key.
---

# K06 · Compress: Multi-head Latent Attention

<p class="lede">GQA shrinks the cache by making heads share. That costs every head its own view of the past. DeepSeek took another route: store one short vector per token and let each of 128 heads decode its own keys and values from it. The cache ends up smaller than Llama-3-70B's GQA cache, with all 128 heads kept.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/mla_latent.webm" poster="../../assets/video/mla_latent.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: one token would take 32,768 numbers per layer with 128 separate heads. MLA compresses it to 512 plus 64, 576 numbers, 57 times fewer. The cache holds one such row per token, and all 128 heads read the rows directly. DeepSeek-V3 caches 70,272 bytes per token; Llama-3-70B with GQA caches 327,680."></video>
<figcaption><b>One compressed copy per token.</b> MLA stores a <span class="k-shared">512-number latent</span> and a <span class="k-compute">64-number position key</span>, where 128 separate heads would store 32,768 numbers. Every head then reads the compressed rows directly. Shapes from DeepSeek-V3. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K06"></div>

## The question

What exactly does Multi-head Latent Attention (MLA) cache, how many bytes is that per token, and
what does it cost to read it back? You need this to plan capacity for DeepSeek-V2/V3 or Kimi K2,
and to know why an MLA model served without an MLA kernel can lose most of its advantage.

## Intuition first

Think of the per-head keys and values as many *views* of the same token. MHA stores every view.
GQA stores fewer views and makes heads share them. MLA stores the token once, in a compressed
form (the latent), plus the recipe for each view (the up-projection weights). The recipes are
weights, read once per step for the whole batch, not per token. So the per-token cost is just the
latent.

![What is cached: 576 numbers instead of 32,768](../../assets/excalidraw/panels/mla/02.svg){ .xpanel }

The trick that makes it fast is **absorption**: the recipe for keys can be folded into the query,
and the recipe for values into the output projection. Attention then runs directly against the
cached latents, and nobody ever rebuilds the full keys and values.

One thing gets in the way: position. RoPE rotates each key by its position, and that rotation
sits right between the two matrices you want to fold together. MLA's fix is to carry position in
a small separate key. Start with [RoPE by hand](../rope_by_hand.md) if the rotation is new to you,
then read [MLA + RoPE](../rope_by_hand.md#mla-rope) for exactly how the two collide.

**The main exercise is [MLA by hand](../mla_by_hand.md).** It works each idea with four-number
examples, then walks through every equation of DeepSeek-V2 §2.1 with the real shapes. This page
summarizes it and adds the serving view. Play with the sizes here:

<div data-widget="mlacalc"></div>

## Work it by hand

**DeepSeek-V3** has L = 61 layers. Each layer caches a latent of d<sub>c</sub> = 512 numbers and
one rotated key of d<sub>R</sub> = 64 numbers shared by all heads. In BF16:

61 × (512 + 64) × 2 = 61 × 576 × 2 = **70,272 bytes per token**.

**Llama-3-70B** (GQA, 8 KV heads, L = 80, d<sub>h</sub> = 128): 2 × 80 × 8 × 128 × 2 =
**327,680 bytes per token**.

So DeepSeek-V3, a 671B-parameter model with 128 query heads, caches 327,680 / 70,272 ≈ **4.66×**
less per token than Llama-3-70B. For one 32K-token conversation: 70,272 × 32,768 =
2,302,672,896 bytes ≈ **2.14 GiB** against 327,680 × 32,768 = **10 GiB**.

**Against MHA of the same shape.** An MHA layer with 128 heads of 128 would cache 2 × 128 × 128 =
32,768 numbers per token. MLA caches 576, which is 32,768 / 576 ≈ **56.9×** less. In cache size
that is the same as GQA with 576 / (2 × 128) = **2.25** KV heads, yet every query head keeps its
own key and value view.

![GQA shares heads; MLA compresses what every head reads](../../assets/excalidraw/panels/mla/08.svg){ .xpanel }

Both bytes-per-token figures are pinned in `tests/test_kv_track_numbers.py`
(`test_k03_mla_and_gqa_per_token`), and the ratios in `test_k06_mla_vs_gqa`.

### Four ways to store one token in one layer

Put the four variants side by side on one shape: H = 32 query heads of d<sub>h</sub> = 128, and
for MLA a latent of d<sub>c</sub> = 512 plus a RoPE key of d<sub>R</sub> = 64. Count the numbers
one layer caches for one token:

| | MHA | GQA-8 | MQA | MLA |
|---|---|---|---|---|
| Query heads | 32 | 32 | 32 | 32 |
| KV heads | 32 | 8 | 1 | none: one latent, read by all heads |
| What is cached | K and V per head | K and V per group | one K, one V | latent c<sup>KV</sup> + k<sup>R</sup> |
| Positional component | RoPE inside every cached K head | same, per KV head | same, one head | separate k<sup>R</sup> (64 wide, shared); the latent carries no position |
| Numbers per token per layer | 2 × 32 × 128 = **8,192** | 2 × 8 × 128 = **2,048** | 2 × 1 × 128 = **256** | 512 + 64 = **576** |
| Bytes in BF16 | 16,384 | 4,096 | 512 | 1,152 |
| Smaller than MHA by | 1× | 4× | 32× | 8,192 / 576 ≈ **14.2×** |

<figure class="ie-fig">
<svg viewBox="0 0 720 200" role="img" aria-label="Numbers cached per token per layer, drawn to scale, for 32 heads of 128: MHA 8,192, GQA-8 2,048, MQA 256, MLA 576 (a 512 latent plus a 64 RoPE key).">
<text x="10" y="20" class="t-b">Numbers cached per token per layer (H = 32, d_h = 128, d_c = 512, d_R = 64), to scale</text>
<text x="150" y="54" text-anchor="end" class="t-b">MHA</text>
<rect x="160" y="40" width="520" height="22" class="memory"/><text x="672" y="56" text-anchor="end" class="t-mono">8,192</text>
<text x="150" y="92" text-anchor="end" class="t-b">GQA-8</text>
<rect x="160" y="78" width="130" height="22" class="memory"/><text x="298" y="94" class="t-mono">2,048</text>
<text x="150" y="130" text-anchor="end" class="t-b">MQA</text>
<rect x="160" y="116" width="16.25" height="22" class="memory"/><text x="186" y="132" class="t-mono">256</text>
<text x="150" y="168" text-anchor="end" class="t-b">MLA</text>
<rect x="160" y="154" width="32.50" height="22" class="shared"/>
<rect x="192.50" y="154" width="4.06" height="22" class="compute"/>
<text x="208" y="170" class="t-mono">576 = 512 latent + 64 RoPE key</text>
<text x="10" y="194" class="t-sm">Bytes are these numbers × 2 in BF16. MLA caches more than MQA, but every head keeps its own key and value view.</text>
</svg>
<figcaption><b>The cache per token, one layer.</b> GQA and MQA shrink the <span class="k-memory">K/V
heads</span>; MLA stores a <span class="k-shared">latent</span> plus a small
<span class="k-compute">rotated key</span>, 576 numbers, between GQA-8 and MQA.</figcaption>
</figure>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/cache_shrink.webm" poster="../../assets/video/cache_shrink.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: KV bytes per token for the Llama-3-8B shape in BF16, drawn to scale. MHA 524,288; GQA-8 131,072, 4 times smaller; MQA 16,384, 32 times smaller; MLA 36,864, 14.2 times smaller."></video>
<figcaption><b>The same comparison for a whole model, in bytes.</b> The Llama-3-8B shape (32 layers) in BF16: MHA 512 KiB per token, GQA-8 128 KiB, MQA 16 KiB, and MLA with d<sub>c</sub> = 4 d<sub>h</sub> and d<sub>R</sub> = d<sub>h</sub>/2 (DeepSeek-V2's ratios) 36 KiB: a <span class="k-shared">latent</span> and a <span class="k-compute">RoPE key</span>, between GQA-8 and MQA. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

**Compression is not an inverse.** The smallest example is in
[MLA by hand § 2](../mla_by_hand.md#the-same-toy-with-row-vectors-not-an-inverse): the token
x = [1, 2, 3, 4] goes down to c = [8, 1] and back up to x̂ = [8, 1, 9, −1], which is not x.
With d<sub>c</sub> = 2, the down- and up-projections together have rank at most 2, so they cannot
return every 4-number input. MLA never asks them to: training makes the latent good for
attention, not for rebuilding the hidden state.

### Calculate it: how many 128K-token DeepSeek-V3 requests fit in a 64 GB KV budget?

Use DeepSeek-V3 from `kv_math.MODELS` (L = 61, d<sub>c</sub> = 512, d<sub>R</sub> = 64, BF16) and
the 64 GB KV budget from Kiely's B200 example in K03.

1. **Formula.** Bytes per token = L · (d<sub>c</sub> + d<sub>R</sub>) · s.
2. **Substitute.** 61 × (512 + 64) × 2 = 61 × 576 × 2 = **70,272 bytes per token**.
3. **One 128K request** (131,072 tokens). 70,272 × 131,072 = 9,210,691,584 bytes = **8.578125 GiB**.
4. **Requests that fit.** 64 × 10<sup>9</sup> / 9,210,691,584 = 6.95, so **6** full-length requests.
5. **The same budget for Llama-3-70B** (327,680 B per token): one 128K request is
   327,680 × 131,072 = **40 GiB**, and 64 × 10<sup>9</sup> / 42,949,672,960 = 1.49, so **1** request.

**Now you try.** Store DeepSeek-V3's latent and RoPE key in FP8 (s = 1). How many 128K requests fit
in the same 64 GB?

??? success "Answer"
    Bytes per token halve to 61 × 576 × 1 = 35,136. One request is 35,136 × 131,072 =
    4,605,345,792 bytes, and 64 × 10<sup>9</sup> / 4,605,345,792 = 13.9, so **13** requests.

## The mechanism

Per token *t* with hidden state **h**<sub>t</sub>, MLA computes (DeepSeek-V2,
[arXiv 2405.04434](https://arxiv.org/abs/2405.04434), Eqs. 9–11 and 14–17):

$$
\mathbf{c}^{KV}_t = W^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c},\qquad
\mathbf{k}^C_{t,i} = W^{UK}_i \mathbf{c}^{KV}_t,\qquad
\mathbf{v}^C_{t,i} = W^{UV}_i \mathbf{c}^{KV}_t,\qquad
\mathbf{k}^R_t = \mathrm{RoPE}_t(W^{KR}\mathbf{h}_t) \in \mathbb{R}^{d_R}.
$$

Only $\mathbf{c}^{KV}_t$ and $\mathbf{k}^R_t$ are cached, so

$$
\text{KV bytes per token} = L \cdot (d_c + d_R) \cdot s .
$$

**Absorption.** The content score of head *i* is
$\mathbf{q}^{C\top}_{t,i} W^{UK}_i \mathbf{c}^{KV}_j$. Group it as
$(W^{UK\top}_i \mathbf{q}^C_{t,i})^\top \mathbf{c}^{KV}_j$: map the query into latent space once,
then dot it with every cached latent. Values work the same way: $W^{UV}_i$ moves past the
attention sum and merges with $W^O$. Decode becomes MQA-like, with all 128 heads reading one
576-wide key ([c<sup>KV</sup>; k<sup>R</sup>]) and one 512-wide value (c<sup>KV</sup>) per token.

![Absorption: move the up-projections off the cached tokens](../../assets/excalidraw/panels/mla/04.svg){ .xpanel }

**Why the RoPE key is separate.** If you rotated the content key, the score would become
$\mathbf{c}^{Q\top} W^{UQ\top}_i R_{n-m} W^{UK}_i \mathbf{c}^{KV}_j$. The rotation $R_{n-m}$
depends on the gap between the two tokens and sits between $W^{UQ}$ and $W^{UK}$, so the product
can't be precomputed once. So the content path stays unrotated and
absorbable, and a small 64-wide rotated key, shared by all heads, carries position. The score is
the sum of the two dot products. Derivation: [MLA by hand §6–7](../mla_by_hand.md#6-rope-and-why-it-breaks-absorption),
and [RoPE by hand · MLA + RoPE](../rope_by_hand.md#mla-rope).

![Why RoPE gets in the way, and the separate 64-wide key that fixes it](../../assets/excalidraw/panels/mla/05.svg){ .xpanel }

The complete dataflow, with every matrix shape, is on the zoomable sheet in
[Session 6 · MLA](../../sessions/06_mla.md).

**Arithmetic intensity.** Absorbed decode for DeepSeek's shape (128 heads, 576-wide keys, 512-wide
values) does 2 × 128 × (576 + 512) FLOPs per cached token per layer and reads 576 × 2 bytes:
about **242 FLOP/byte**, close to the H100's ridge of 295 (pinned in
`tests/test_mla_widgets.py::test_meters`). GQA-8 decode attention sits near 4 (K05). MLA turns
decode attention from clearly memory-bound into nearly balanced.

## Build it

[`inference_lab.mla`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/mla.py)
implements the explicit and the absorbed forward pass, and
`tests/test_mla_by_hand.py::test_absorption_matches_explicit_keys_and_values` checks that they
agree. `test_rope_on_the_content_key_blocks_absorption` shows the break when RoPE goes on the
content key. The per-token size comes from the same function as every other model:

```python
def kv_bytes_per_token(m, dtype="bf16"):
    s = DTYPE_BYTES[dtype]
    if m.attention == "mla":
        return m.layers * (m.mla_latent + m.mla_rope) * s
    return m.layers * 2 * m.kv_heads * m.head_dim * s
```

```text
$ uv run pytest tests/test_mla_by_hand.py tests/test_mla_widgets.py -q
```

The notebook [`sota_02_mla_absorption`](../../lab/notebooks.md) times both forms. The longer
walk-through of absorption is in [Step 5 · MHA, MQA, GQA, MLA](../../path/05-attention-variants.md#mla-change-what-is-cached).

## In production

**Kernels decide whether you get the saving.** An engine that rebuilds full K and V from the
latent at every decode step pays the up-projection for every cached token and reads far more
bytes than the cache holds; MLA's advantage disappears. DeepSeek released
[FlashMLA](https://github.com/deepseek-ai/FlashMLA), a decode kernel for the absorbed form, and
vLLM and SGLang ship MLA attention backends. When you serve an MLA model, check in the startup log
that the KV cache is sized as L · (d<sub>c</sub> + d<sub>R</sub>) per token, not as per-head K and V.

**Tensor parallelism doesn't split the latent.** The latent is shared by all heads, so if you
split heads across 8 GPUs, every GPU still needs the whole latent cache. Engines therefore serve
DeepSeek models with data-parallel attention (each GPU owns different requests) and expert
parallelism for the MoE layers. See [Step 5 · Failure modes](../../path/05-attention-variants.md#failure-modes-and-production-notes).

**Prefill is different.** For a long prompt, rebuilding K and V once and running ordinary
attention can be cheaper than the absorbed form, so engines often use the explicit form in
prefill and the absorbed form in decode ([Q18](../interview_questions.md#q18)).

**Use it.** MLA is switched on by the checkpoint (DeepSeek-V2/V3, Kimi K2); no flag turns a GQA
model into MLA. What you choose is the kernel, the KV precision and how attention is parallelized.
As of 2026-10 (checked 2026-10-11 against each project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | [`--attention-backend`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | auto | which attention kernel reads the latent cache; "auto" lets vLLM choose for the model and GPU |
| vLLM | `--kv-cache-dtype` | `auto` (model dtype) | bytes per cached number, s in L · (d<sub>c</sub> + d<sub>R</sub>) · s |
| vLLM | `--data-parallel-size`, `--enable-expert-parallel` | 1, `False` | each data-parallel rank holds whole latent caches for its own requests; experts go expert-parallel |
| vLLM | `--decode-context-parallel-size` | 1 | shards the decode KV cache across ranks (useful because splitting heads can't split the latent) |
| SGLang | [`--attention-backend`](https://docs.sglang.io/advanced_features/server_arguments.html) | `None` (auto) | choices include `flashmla` and `trtllm_mla` |
| SGLang | `--attn-dp-size` | 1 | data-parallel attention inside the TP group (replaces the deprecated `--enable-dp-attention`) |
| SGLang | `--dcp-size` | not set | decode context parallelism for MLA models |
| SGLang | `--kv-cache-dtype` | `auto` | as vLLM; FP8 and FP4 options |
| TensorRT-LLM | [`enable_attention_dp`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | `False` | attention data parallel |
| TensorRT-LLM | `KvCacheConfig.dtype` | `auto` | includes `fp8_ds_mla`, a packed FP8 cache for sparse MLA |
| any engine | d<sub>c</sub>, d<sub>R</sub> | not exposed | come from the checkpoint |

Versions: vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
TensorRT-LLM reference built from commit c76f4a8, defaults read from `llm_args.py` on `main`.

**What to watch:** KV bytes per token at startup, and TPOT at several batch sizes and context
lengths, measured against a GQA baseline on the same hardware. If TPOT grows with context much
faster than the cache size predicts, the engine is probably not using the absorbed path.

## Where research is going

- **Converting existing models.** You can't flip a trained GQA or MHA model into MLA, but you can
  convert and fine-tune. MHA2MLA keeps RoPE only on some dimensions (partial RoPE) and compresses
  the rest with SVD; TransMLA converts GQA models. Reported by Ji et al. (MHA2MLA,
  [arXiv 2502.14837](https://arxiv.org/abs/2502.14837)): Llama-2-7B KV cache reduced by 92.19%
  with a 0.5% LongBench drop. See the [partial RoPE card](../../sota/new-attention.md#partial-rope).
- **Where position lives.** The [decoupled RoPE card](../../sota/new-attention.md#decoupled-rope)
  covers the 64-wide key; the [NoPE + RoPE card](../../sota/new-attention.md#nope-rope) asks
  whether some layers need position at all.
- **MLA inside hybrids.** Kimi Linear uses MLA for the minority of layers that keep a full cache,
  and a fixed-size state for the rest ([Kimi Linear card](../../sota/new-attention.md#kimi-linear),
  K08).

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2024 | DeepSeek-V2 ([arXiv 2405.04434](https://arxiv.org/abs/2405.04434)) | MLA: cache a 512-wide latent plus a 64-wide RoPE key; reported by DeepSeek-AI: 93.3% less KV cache than DeepSeek 67B ([MLA card](../../sota/new-attention.md#mla)) |
| 2024 | DeepSeek-V3 | the same latent and RoPE widths across 61 layers: 70,272 bytes per token |
| 2025 | FlashMLA | an open decode kernel for the absorbed form |
| 2025 | MHA2MLA, TransMLA | convert trained MHA and GQA models with partial RoPE and SVD ([partial RoPE card](../../sota/new-attention.md#partial-rope)) |
| 2025 | Kimi Linear | MLA keeps the full cache in one layer of four; the rest carry a state ([Kimi Linear card](../../sota/new-attention.md#kimi-linear)) |

Settled: MLA is a production architecture with dedicated kernels. Open: how cheaply existing
models can be converted, and how far the latent can be quantized ([MLA card](../../sota/new-attention.md#mla)).

## Check yourself

??? question "Derive: why can a cached RoPE key be reused at every later step without re-rotating?"
    The key is stored as $R_n \mathbf{k}$. A later query at position *m* is rotated to
    $R_m \mathbf{q}$, and the score is $(R_m\mathbf{q})^\top R_n\mathbf{k} = \mathbf{q}^\top R_m^\top R_n \mathbf{k} = \mathbf{q}^\top R_{n-m}\mathbf{k}$.
    Only the gap matters, and the stored key already carries its own position. Full derivation:
    [RoPE by hand](../rope_by_hand.md). Practice: [Q20](../interview_questions.md#q20), [Q21](../interview_questions.md#q21).

??? question "A GQA model with DeepSeek-V3's 61 layers and d<sub>h</sub> = 128 should cache as little as MLA. How many KV heads may it have?"
    MLA caches 576 numbers per token per layer; a GQA layer caches 2 × H<sub>kv</sub> × 128. Solve
    256 · H<sub>kv</sub> = 576: H<sub>kv</sub> = **2.25**. So MLA's cache is that of GQA with
    between two and three KV heads, while all 128 query heads keep their own key and value view.

??? question "Why is MLA's cache 576 numbers per layer and not 512?"
    512 is the content latent c<sup>KV</sup>. The other 64 are the decoupled RoPE key
    k<sup>R</sup>, shared by all heads, which carries position because RoPE can't sit inside the
    absorbed path. Practice: [Q13](../interview_questions.md#q13), [Q16](../interview_questions.md#q16).

??? question "Judgement: you serve DeepSeek-V3 and your engine's MLA backend is unavailable on your GPUs. What do you expect?"
    The engine falls back to rebuilding K and V per step, or to a slower path. Capacity stays
    good, because the cache is still the latent, but decode reads and computes far more per token
    and TPOT rises with context much faster. Measure before committing; compare against a GQA model
    on the same hardware. Practice: [Q19d](../interview_questions.md#q19d), [Q17](../interview_questions.md#q17).

More practice: [Q14 · DeepSeek-V2 at 128K](../interview_questions.md#q14),
[Q15 · Absorption](../interview_questions.md#q15),
[Q19 · Convert Llama to MLA](../interview_questions.md#q19),
[Q19a](../interview_questions.md#q19a), [Q19b](../interview_questions.md#q19b),
[Q19c](../interview_questions.md#q19c).

## Takeaways

- MLA caches one latent plus one small RoPE key per token per layer: L · (d<sub>c</sub> + d<sub>R</sub>) · s, 70,272 bytes for DeepSeek-V3.
- That is about 4.66× less per token than Llama-3-70B's GQA cache, with all 128 heads keeping their own view.
- Absorption makes decode read only the latent; without an MLA kernel you lose most of the gain.
- RoPE can't go through the absorbed path, so position rides in a separate 64-wide key.
- The latent isn't split by tensor parallelism; DeepSeek models are served with data-parallel attention.

<div data-widget="checkpoint" data-module="K06"></div>
