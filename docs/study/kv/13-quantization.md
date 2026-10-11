---
title: "K13 · Quantize the cache"
description: >-
  Store every cached number in fewer bits: FP8 in one flag, 2-bit KIVI with keys per channel and
  values per token, dense-and-sparse outliers (KVQuant), and the metadata that sets the real bit
  count. Worked numbers for Llama-3-8B on one H100 and the engine knobs as of 2026-10.
---

# K13 · Quantize the cache

<p class="lede">Eviction (K12) keeps fewer tokens and can lose the answer. Quantization keeps every token and stores each one in fewer bits. FP8 halves the cache with one flag and is the closest thing to a free lunch in this course. Below 8 bits the cache fights back: a few key channels are huge, and they ruin naive rounding.</p>

<div data-widget="progress" data-module="K13"></div>

## The question

How many bits does each cached number need, how should numbers be grouped so that one scale fits
them all, and what does the metadata cost? You meet it when a model doesn't fit at the context
you need, or when switching the KV dtype doubled your concurrency and someone asks whether 4 bits
would double it again.

## Intuition first

Quantization rounds each number to one of $2^b$ levels spread between a group's minimum and
maximum. The rounding error is at most half a step, and the step is the group's range divided by
$2^b - 1$. So the question is never "how many bits" alone. It is "how wide is the range inside each
group".

<figure class="ie-fig ie-anim">
<video src="../../assets/video/evict_compress.webm" poster="../../assets/video/evict_compress.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: a 16-token cache shrunk two ways. H2O eviction keeps a recent window of 4 and the 4 tokens with the most attention, dropping 8. Quantization keeps all 16 and stores each number in BF16, then FP8, then 2-bit KIVI, 19 percent of the BF16 bytes."></video>
<figcaption><b>Eviction against quantization.</b> Eviction (K12) drops whole tokens and what they knew. Quantization keeps every token and stores each number in fewer bytes: FP8 halves the cache, 2-bit KIVI with groups of 32 is 0.375 bytes per number including scales, <span class="k-memory">24,576 bytes per token</span> for Llama-3-8B as in the table below. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

Keys have a few **outlier channels**: the same few of the $d_h$ dimensions are large for every
token. Group a key by token (one scale per token per group of channels) and every group contains
an outlier, so every step is huge and the ordinary channels round to mush. Group by channel
instead (one scale per channel per group of tokens) and the outliers inflate only their own
channel's scale. That is KIVI's whole trick: **keys per channel, values per token**.

KVQuant adds a second trick: pull the few biggest numbers out, keep them exact in a small sparse
list, and quantize the well-behaved rest.

![KV cache SOTA map: technique ② fewer bytes per element, with FP16, FP8, INT4 (KIVI) and NVFP4 worked out for a Llama-3-8B shape](../../assets/excalidraw/kv_cache_sota_map.svg){ .excalidraw }

The derivation and a measured table that adds TurboQuant (rotate, then use one fixed codebook) are
in [Step 11 · Long context](../../path/11-long-context.md#kv-quantization-why-keys-and-values-are-grouped-differently).
This page sizes the gain for real models and maps it to engine settings.

## Work it by hand

All numbers below use `quant.synthetic_kv`: 512 tokens, $d_h$ = 128, keys with 4 outlier channels
at about ±15 (the pattern KIVI reports), Gaussian values. Errors are relative Frobenius errors.

**Why keys go per channel.** At 2 bits there are 3 steps per group. Measured over all groups, the
mean step is **4.71** when a group is 32 channels of one token, and **1.42** when it is 32 tokens
of one channel: the outlier channels sit in half of the per-token groups and stretch them. The
error follows the step:

| Data | Bits | Per-token groups | Per-channel groups |
|---|---|---|---|
| keys | 2 | 0.756 | 0.145 |
| keys | 3 | 0.262 | 0.062 |
| values | 2 | 0.395 | 0.393 |

Per-channel keys are 5× better at 2 bits. Values have no outlier channels, so the grouping barely
matters for error. KIVI still groups values per token, which also lets a value be quantized the
moment its token arrives; keys must wait for a group of tokens, so the newest tokens sit in a small
full-precision window.

**Pull out the outliers (dense-and-sparse).** Quantize each 128-channel key row with one scale
at 3 bits: error **0.474**. Now keep the largest 4% of entries exact, 2,621 of 65,536, and
quantize the rest: error **0.065**, **7.3×** lower. Why 4%? The 4 outlier channels hold
4 × 512 = 2,048 entries, 3.1% of the matrix. Keep only 1% and some outliers stay in the dense part:
error 0.391. The sparse list isn't free: a 16-bit value plus a 32-bit index per entry is
0.04 × 48 = **1.92** extra bits per element at 4%, and **0.48** at the 1% KVQuant uses, which
is why it combines a small sparse list with per-channel, pre-RoPE keys.

**Non-uniform levels.** The survey's KVQuant example: a key vector [0.02, 0.03, 0.05, 0.07, 10.0]
at 3 bits. Uniform levels from 0.02 to 10.0 are (10.0 − 0.02) / 7 = 1.426 apart, so all four
small numbers round to the same level. KVQuant places levels where the data is (dense near zero,
sparse near the outlier), fitted per layer offline.

**Count the metadata.** Each group of *g* numbers stores a 16-bit scale and a 16-bit zero-point.
Effective bits per element = $b + 32/g$. KIVI-2 with groups of 32: 2 + 32 / 32 = **3 bits**
(0.375 bytes). Four bits with groups of 128: 4 + 32 / 128 = **4.25 bits**.

### Calculate it: Llama-3-8B on one H100

BF16 KV is 131,072 bytes per token (K03). The H100 budget from K09 leaves
80 GB × 0.9 − 16 GB of BF16 weights = **56 × 10<sup>9</sup> bytes** for KV.

| KV format | Bits per element | Bytes per token | Token slots | 32K-token requests | KV read per 32K request per step |
|---|---|---|---|---|---|
| BF16 | 16 | 131,072 | 427,246 | 13 | 4 GiB |
| FP8 (`--kv-cache-dtype fp8`) | 8 | 65,536 | 854,492 | 26 | 2 GiB |
| KIVI-2, groups of 32 | 3 | 131,072 × 3 / 16 = 24,576 | 2,278,645 | 69 | 0.75 GiB |

Step by step for KIVI-2: 24,576 B/token; 56 × 10<sup>9</sup> / 24,576 = **2,278,645** slots;
⌊2,278,645 / 32,768⌋ = **69** requests. This ignores KIVI's 32-token full-precision window,
32 × 131,072 = 4 MiB per request. FP8 doubles capacity and halves what every decode step reads;
2-bit KIVI gives 5.3× the requests of BF16, if your kernels fuse the dequantization.

**Now you try.** Llama-3-70B on 4 × H100 (327,680 bytes per token in BF16, 447,998 token slots).
What is FP8's bytes per token, how many 128K-token requests fit in BF16 and in FP8, and what does
4-bit with groups of 128 cost per token?

??? success "Answer"
    FP8: 327,680 / 2 = **163,840** bytes per token. Slots double to 895,996, so
    ⌊447,998 / 131,072⌋ = **3** requests in BF16 and ⌊895,996 / 131,072⌋ = **6** in FP8.
    4-bit, groups of 128: 4.25 bits, 327,680 × 4.25 / 16 = **87,040** bytes per token.

<div data-widget="kvcalc"></div>

Switch "KV dtype" between BF16, FP8 and INT4 to watch the batch you can fit change.

## The mechanism

**Asymmetric uniform quantization** of a group $x$ with $b$ bits:

$$
\Delta = \frac{\max x - \min x}{2^b - 1}, \qquad
q = \operatorname{round}\!\Big(\frac{x - \min x}{\Delta}\Big) \in \{0, \dots, 2^b - 1\}, \qquad
\hat x = q\,\Delta + \min x ,
$$

with $|x - \hat x| \le \Delta/2$. For a key cache $K \in \mathbb{R}^{T \times d_h}$ per head:

- **Per-token** groups are slices $K_{t,\,c:c+g}$: one $(\min, \Delta)$ per token per $g$ channels.
- **Per-channel** groups are slices $K_{t:t+g,\,c}$: one $(\min, \Delta)$ per channel per $g$
  tokens. A group can only be quantized once $g$ tokens exist, hence KIVI's residual window
  of up to $g$ recent tokens in full precision.

**Dense-and-sparse** splits $K = D + S$: $S$ holds the top fraction of $|K|$ exactly (sparse,
value plus index), $D$ is quantized. Attention computes $q^\top \hat D + q^\top S$.

**Pre-RoPE keys.** RoPE rotates pairs of channels by position, which mixes a large channel with
its partner and smears the outlier structure across positions. KVQuant quantizes keys *before*
RoPE and reapplies the rotation after dequantizing (K06 and
[RoPE by hand](../rope_by_hand.md#what-this-means-for-the-kv-cache)).

**FP8.** E4M3 and E5M2 are floating-point formats: the spacing grows with magnitude, so one
per-tensor (or per-head) scale is enough at 8 bits. E4M3 has more mantissa (precision), E5M2 more
exponent (range).

"FP16" and "BF16" are both 2-byte formats, so they cost the same in the cache; they are not the same
format. Largest values follow from the bits: FP16 (2 − 2<sup>−10</sup>) × 2<sup>15</sup> = 65,504;
E5M2 (2 − 2<sup>−2</sup>) × 2<sup>15</sup> = 57,344; E4M3 1.75 × 2<sup>8</sup> = 448, because the
OCP variant used for KV gives up infinities to keep one more exponent value.

<figure class="ie-fig">
<svg viewBox="0 0 470 274" style="max-width:620px" role="img" aria-label="Bit layouts. FP16: 1 sign, 5 exponent, 10 mantissa bits, 2 bytes, largest value 65,504. BF16: 1, 8, 7, 2 bytes, the range of FP32 with less precision. FP8 E4M3: 1, 4, 3, 1 byte, largest 448. FP8 E5M2: 1, 5, 2, 1 byte, largest 57,344.">
<text x="10" y="20" class="t-b">Bit layouts: sign · exponent · mantissa (one box = one bit)</text>
<text x="10" y="49" class="t-b">FP16</text><text x="10" y="65" class="t-sm">1-5-10, 2 bytes</text>
<rect x="110" y="34" width="20" height="22" class="box"/>
<rect x="132" y="34" width="20" height="22" class="memory"/>
<rect x="154" y="34" width="20" height="22" class="memory"/>
<rect x="176" y="34" width="20" height="22" class="memory"/>
<rect x="198" y="34" width="20" height="22" class="memory"/>
<rect x="220" y="34" width="20" height="22" class="memory"/>
<rect x="242" y="34" width="20" height="22" class="shared"/>
<rect x="264" y="34" width="20" height="22" class="shared"/>
<rect x="286" y="34" width="20" height="22" class="shared"/>
<rect x="308" y="34" width="20" height="22" class="shared"/>
<rect x="330" y="34" width="20" height="22" class="shared"/>
<rect x="352" y="34" width="20" height="22" class="shared"/>
<rect x="374" y="34" width="20" height="22" class="shared"/>
<rect x="396" y="34" width="20" height="22" class="shared"/>
<rect x="418" y="34" width="20" height="22" class="shared"/>
<rect x="440" y="34" width="20" height="22" class="shared"/>
<text x="110" y="72" class="t-sm">5 exponent bits: largest 65,504</text>
<text x="10" y="103" class="t-b">BF16</text><text x="10" y="119" class="t-sm">1-8-7, 2 bytes</text>
<rect x="110" y="88" width="20" height="22" class="box"/>
<rect x="132" y="88" width="20" height="22" class="memory"/>
<rect x="154" y="88" width="20" height="22" class="memory"/>
<rect x="176" y="88" width="20" height="22" class="memory"/>
<rect x="198" y="88" width="20" height="22" class="memory"/>
<rect x="220" y="88" width="20" height="22" class="memory"/>
<rect x="242" y="88" width="20" height="22" class="memory"/>
<rect x="264" y="88" width="20" height="22" class="memory"/>
<rect x="286" y="88" width="20" height="22" class="memory"/>
<rect x="308" y="88" width="20" height="22" class="shared"/>
<rect x="330" y="88" width="20" height="22" class="shared"/>
<rect x="352" y="88" width="20" height="22" class="shared"/>
<rect x="374" y="88" width="20" height="22" class="shared"/>
<rect x="396" y="88" width="20" height="22" class="shared"/>
<rect x="418" y="88" width="20" height="22" class="shared"/>
<rect x="440" y="88" width="20" height="22" class="shared"/>
<text x="110" y="126" class="t-sm">8 exponent bits, FP32's range; less precision</text>
<text x="10" y="157" class="t-b">FP8 E4M3</text><text x="10" y="173" class="t-sm">1-4-3, 1 byte</text>
<rect x="110" y="142" width="20" height="22" class="box"/>
<rect x="132" y="142" width="20" height="22" class="memory"/>
<rect x="154" y="142" width="20" height="22" class="memory"/>
<rect x="176" y="142" width="20" height="22" class="memory"/>
<rect x="198" y="142" width="20" height="22" class="memory"/>
<rect x="220" y="142" width="20" height="22" class="shared"/>
<rect x="242" y="142" width="20" height="22" class="shared"/>
<rect x="264" y="142" width="20" height="22" class="shared"/>
<text x="110" y="180" class="t-sm">more precision: largest 448</text>
<text x="10" y="211" class="t-b">FP8 E5M2</text><text x="10" y="227" class="t-sm">1-5-2, 1 byte</text>
<rect x="110" y="196" width="20" height="22" class="box"/>
<rect x="132" y="196" width="20" height="22" class="memory"/>
<rect x="154" y="196" width="20" height="22" class="memory"/>
<rect x="176" y="196" width="20" height="22" class="memory"/>
<rect x="198" y="196" width="20" height="22" class="memory"/>
<rect x="220" y="196" width="20" height="22" class="memory"/>
<rect x="242" y="196" width="20" height="22" class="shared"/>
<rect x="264" y="196" width="20" height="22" class="shared"/>
<text x="110" y="234" class="t-sm">more range: largest 57,344</text>
<rect x="110" y="254" width="14" height="12" class="box"/><text x="130" y="264" class="t-sm">sign</text><rect x="174" y="254" width="14" height="12" class="memory"/><text x="194" y="264" class="t-sm">exponent (range)</text><rect x="304" y="254" width="14" height="12" class="shared"/><text x="324" y="264" class="t-sm">mantissa (precision)</text>
</svg>
<figcaption><b>Same size, different trade.</b> FP16 and BF16 are both 2 bytes: FP16 spends its bits
on <span class="k-shared">precision</span>, BF16 on <span class="k-memory">range</span>. The two
FP8 formats make the same choice at 1 byte. For the KV cache what matters first is the byte count:
FP8 halves it.</figcaption>
</figure>

**Half the bytes, twice the intensity.** Decode reads every cached byte once per step (K04), so
its arithmetic intensity is FLOPs over bytes read. FP8 KV halves the bytes and leaves the FLOPs
alone: a step that does 10 GFLOP of attention while reading 1 GB of BF16 KV runs at
10 / 1 = **10 FLOP/byte**; the same step on FP8 KV reads 0.5 GB, so 10 / 0.5 = **20 FLOP/byte**.
That is still far below the H100's ridge of 295, so the step is still memory-bound. It just
finishes in about half the time, because the bound is the bytes. (The toy 7B from K03 drops from
6.55 GB to 3.28 GB at 100K tokens.)

**Where the time goes.** Decode reads every cached byte (K04), so fewer bytes is a direct speedup
*if* dequantization happens inside the attention kernel, in registers. An unfused path that writes
dequantized BF16 back to memory reads the cache twice and can be slower than no quantization.

## Build it

[`quant.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/quant.py)
has the uniform quantizer, the KIVI layout, TurboQuant, and the dense-and-sparse split from this
page:

```python
def dense_sparse(x: Tensor, bits: int, dim: int, outlier_frac: float = 0.01) -> Tensor:
    n = max(1, round(outlier_frac * x.numel()))
    thresh = x.abs().flatten().kthvalue(x.numel() - n + 1).values
    mask = x.abs() >= thresh                         # the outliers: kept exact
    return torch.where(mask, x, quantize(x.masked_fill(mask, 0.0), bits, dim))
```

```text
$ uv run python -c "from inference_lab import quant as Q; k, _ = Q.synthetic_kv(); print('per-token', round(Q.rel_error(Q.quantize(k, 3, dim=1), k), 3)); print('dense-sparse 4%', round(Q.rel_error(Q.dense_sparse(k, 3, dim=1, outlier_frac=0.04), k), 3))"
per-token 0.474
dense-sparse 4% 0.065
```

<span class="tag measured">measured</span> on synthetic keys (CPU). Real models have real
outliers, so the ratios transfer only qualitatively. Every number on this page is pinned in
`tests/test_kv_track_numbers.py` (`test_k13_*`); `dense_sparse` itself in
`tests/test_inference_lab.py`. The notebook `sota_04_kv_quant_kivi_turboquant`
([S04](../../sota/techniques.md#s04-kv-quantization-turboquant-and-kivi),
[notebooks](../../lab/notebooks.md)) compares KIVI and TurboQuant.

## In production

FP8 KV is a supported, one-flag change in all three engines. Lower bit widths are arriving, mostly
as NVFP4 (4-bit floats with a shared scale per 16 values) on Blackwell-class GPUs. Kiely
(*Inference Engineering*, §5.1) ranks the KV cache as moderately sensitive to quantization: more
than weights and activations, less than the attention computation itself. Because every later
token reads it, its errors compound along the sequence. The same section notes the bonus: a
smaller cache also helps prefix caching (K10) and moving KV between machines (K16).

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs and `main`):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | [`--kv-cache-dtype`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `auto` (model dtype; some models such as DeepSeek-V3.2 default to fp8) | `fp8` (= `fp8_e4m3`) or `fp8_e5m2` halves bytes per token; the list also has `nvfp4`, `int8_per_token_head`, `int4_per_token_head` and `turboquant_*` variants |
| vLLM | [scales](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html) | 1.0 when not calibrated | per-tensor or (FlashAttention backend only) per-head K/V scales, calibrated with llm-compressor and loaded from the checkpoint |
| vLLM | `--kv-cache-dtype-skip-layers` | `[]` | layers kept in the model dtype, by index or by type (e.g. `sliding_window`) |
| SGLang | [`--kv-cache-dtype`](https://docs.sglang.io/advanced_features/server_arguments.html) | `auto` | `fp8_e4m3`, `fp8_e5m2`; `nvfp4` and `fp4_mx_block16` need CUDA 12.8+ and PyTorch 2.8+ |
| SGLang | `--quantization-param-path` | `None` | JSON of KV scaling factors; without it FP8 scales are 1.0, "which may cause accuracy issues" |
| TensorRT-LLM | [`KvCacheConfig.dtype`](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/KvCacheConfig.html) | `auto` (keeps the checkpoint's own KV quantization) | `fp8`, `fp8_ds_mla` (packed FP8 for sparse MLA) or `nvfp4` |
| TensorRT-LLM | `kv_cache_compression_config=ColdPageQuantizationCompressionConfig()` | `None` (prototype) | quantizes host and disk KV pages to NVFP4; the active GPU cache is unchanged |
| HF transformers | [`cache_implementation="quantized"`](https://huggingface.co/docs/transformers/main/en/kv_cache#quantized-cache) | off (`DynamicCache`) | `QuantizedCache`: backend `quanto` (int2/int4) or `hqq` (int2/4/8); `nbits` 4, `q_group_size` 64, `residual_length` 128 tokens kept in full precision |

Versions: vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21).
TensorRT-LLM fields read from `tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI:
tensorrt-llm 1.2.1). transformers defaults read from `QuantizedCache.__init__` in
`cache_utils.py` on `main`.

![SOTA models and engines: what frontier open models cache per token, the SOTA toolbox, a worked 32K-token example, a reference serving stack, and which tool to reach for per symptom](../../assets/excalidraw/sota.svg){ .excalidraw }

**What to watch.** The capacity gain shows up at once: vLLM logs the KV cache size in tokens at
startup, and `vllm:kv_cache_usage_perc` falls for the same load. The accuracy cost does not show
up in any engine metric. Measure it: perplexity, needle-in-a-haystack and your own long-context
evals, at the context lengths you serve, against BF16 KV.

**Failure modes.**

- **Uncalibrated scales.** FP8 with every scale at 1.0 works for many models and fails quietly for
  some. Calibrate, or at least compare outputs on a fixed eval set.
- **Error grows with length.** A small error in every key shifts softmax weights over more tokens
  as the context grows. Test at 32K or 128K, not at 2K.
- **Unfused dequantization.** Low-bit formats without a fused kernel can be slower than BF16.
- **Layers that don't tolerate it.** vLLM's `--kv-cache-dtype-skip-layers` exists because some
  layers (sliding-window ones, or ones your evals flag) are better left in the model dtype.

## Where research is going

- **Plug-and-play 2-bit.** [KIVI](../../sota/compression.md#kivi) is the survey's pick for
  "minimal model modification" (§5.2): tuning-free and outlier-aware. Reported by KIVI: 2.6× less
  peak memory and 2.35×–3.47× throughput on Llama, Falcon and Mistral.
- **Spend precision where it matters.** [KVQuant](../../sota/compression.md#kvquant): pre-RoPE,
  non-uniform, dense-and-sparse; KVTuner searches a precision per layer for keys and values.
- **Make outliers disappear.** [TurboQuant](../../sota/compression.md#turboquant) rotates vectors so
  one fixed codebook fits all. vLLM's dtype list now includes `turboquant_*` options.
- **Combine with eviction.** [Q-Hitter](../../sota/combination.md#q-hitter) keeps tokens that are
  important *and* easy to quantize; [TailorKV](../../sota/combination.md#tailorkv) quantizes some
  layers and offloads others.

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2024 | KVQuant ([arXiv 2401.18079](https://arxiv.org/abs/2401.18079), [card](../../sota/compression.md#kvquant)) | per-channel pre-RoPE keys, non-uniform levels, a sparse list of exact outliers |
| 2024 | KIVI ([arXiv 2402.02750](https://arxiv.org/abs/2402.02750), [card](../../sota/compression.md#kivi)) | tuning-free 2-bit: keys per channel, values per token, a full-precision window |
| 2025 | TurboQuant ([arXiv 2504.19874](https://arxiv.org/abs/2504.19874), [card](../../sota/compression.md#turboquant)) | random rotation plus one data-oblivious codebook; only a norm per vector |
| 2025 | KVTuner, CommVQ ([research map](../../sota/index.md)) | per-layer precision search; vector quantization that commutes with RoPE |
| by 2026-10 | vLLM, SGLang, TensorRT-LLM | FP8 KV standard in all three; NVFP4 KV and quantized cold tiers in current releases |

Settled: FP8 KV is safe for most models with calibrated scales. Open: 2–4-bit KV that holds up
on long reasoning chains, and kernels that make it faster rather than just smaller.

## Check yourself

??? question "KIVI-2 with groups of 32 and FP16 scale and zero-point: how many bits per element really, and how many bytes per token for Llama-3-8B?"
    2 + 32 / 32 = **3 bits** = 0.375 bytes per element. 131,072 × 3 / 16 = **24,576** bytes per
    token, 5.3× less than BF16.

??? question "Why are keys quantized per channel and values per token?"
    Keys have outlier channels that are large for every token, so a per-token group always
    contains one and its step is huge (mean 2-bit step 4.71 against 1.42 per channel on our data).
    Values have no such channels, so grouping barely changes their error, and per-token groups let
    a value be quantized as soon as its token arrives.
    Practice: [Q45](../interview_questions.md#q45).

??? question "Dense-and-sparse with 4% exact entries cut the error 7.3×. Why not keep 10%?"
    Each exact entry costs a 16-bit value and an index, about 48 bits: 4% already adds 1.92 bits
    per element, more than half of a 3-bit budget. Keep just enough to cover the real outliers
    (3.1% of entries here); KVQuant uses 1% together with per-channel keys.

??? question "Judgement: you need 2× concurrency on a Llama-3-70B deployment by Friday. FP8 KV or 2-bit KIVI?"
    FP8. It is one engine flag (`--kv-cache-dtype fp8`), it doubles token slots (3 → 6
    128K-token requests on 4 × H100), every engine has fused kernels for it, and its error is
    small with calibrated scales. 2-bit needs a kernel your engine may not have and long-context
    evals you haven't run. Practice: [Q45](../interview_questions.md#q45),
    [Q47](../interview_questions.md#q47).

## Takeaways

- FP8 KV halves bytes per token and doubles concurrency; with calibrated scales it is the safe default.
- Below 8 bits, grouping decides the error: keys per channel, values per token.
- Keep the few real outliers exact (dense-and-sparse), but count their index bits.
- Effective bits include metadata: 2-bit with groups of 32 is 3 bits.
- Smaller is only faster when dequantization is fused into attention; measure accuracy at the context lengths you serve.

<div data-widget="checkpoint" data-module="K13"></div>
