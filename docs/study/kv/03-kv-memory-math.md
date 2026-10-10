---
title: "K03 · How big is the cache?"
description: >-
  Derive KV bytes per token from the model shape, apply it to Llama-2-7B, 13B, a GQA 70B and
  DeepSeek-V3, check what fits on a GPU, and size the KV budget an engine reserves.
---

# K03 · How big is the cache?

<p class="lede">Your 7B model loads fine on a 24 GB card. Then a user pastes a long document and the server runs out of memory. The weights did not grow. The cache did, by the same number of bytes for every token.</p>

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
