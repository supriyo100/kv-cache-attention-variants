---
title: "K14 · Low rank and merging"
description: >-
  Store fewer dimensions per token (low rank: Palu, ShadowKV) or one vector for two layers
  (merging: MiniCache). Eckart–Young, why pre-RoPE keys compress and values don't, MLA as low rank
  trained in, and worked numbers for Llama-3-8B and Llama-3-70B.
---

# K14 · Low rank and merging

<p class="lede">Quantization (K13) keeps every number and stores it in fewer bits. Low rank keeps every token and stores fewer numbers per token, because the cached keys of a layer live in a much smaller subspace than their width suggests. Merging goes one step further and notices that neighbouring layers cache nearly the same thing. Both are lossy, and RoPE stands in the way of both.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/lowrank_merge.webm" poster="../../assets/video/lowrank_merge.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: a table of 4,096 tokens by 128 channels, 524,288 numbers, is replaced by 32 numbers per token and one shared basis, 135,168 numbers or 26 percent. Then the vectors of two layers turn into one shared direction and two lengths, 130 numbers instead of 256."></video>
<figcaption><b>Two ways to store fewer numbers.</b> Low rank swaps the <span class="k-memory">full table</span> for a <span class="k-shared">narrow one plus a shared basis</span>. Merging lets two layers share one direction and keeps each layer's own length. Sizes are for one head of 4,096 tokens at rank 32; the basis is drawn taller than its true scale. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K14"></div>

## The question

How many numbers does a token's key really need, how do you find out, and what does it cost to
rebuild the full key at attention time? You meet it when FP8 isn't enough, you can't retrain the
model, and someone points out that DeepSeek caches a 576-number latent per token per layer while
your Llama caches 2,048.

## Intuition first

Picture one layer's keys for a long prompt as a tall matrix: one row per token, one column per
channel. If the rows were random, you would need every column. They aren't. Keys are projections
of hidden states that share structure, so most of the matrix is explained by a few directions.
Keep those directions (a thin matrix of coordinates per token, plus a small basis shared by all
tokens) and you have most of the matrix in a fraction of the numbers. That is a **rank-*r*
approximation**, and the singular value decomposition (SVD) finds the best one.

**Merging** looks along depth instead. In the middle and upper layers, a token's state changes
slowly from one layer to the next. Store one direction for the pair and each layer's own length,
and two layers cost little more than one.

<figure class="ie-fig">
<svg viewBox="0 0 760 260" role="img" aria-label="Left: a dense 4096 by 128 key matrix is approximated by a 4096 by 32 matrix times a 32 by 128 matrix, storing 25.8 percent of the numbers. Right: two vectors, a = (3, 4) and b = (0, 2), are merged into one unit direction halfway between them; each is restored as that direction times its own length, 5 and 2.">
<text x="10" y="20" class="t-b">Low rank: store two thin factors</text>
<rect x="20" y="40" width="96" height="176" rx="3" class="memory"/>
<text x="68" y="132" text-anchor="middle" class="t-mono">K</text><text x="68" y="234" text-anchor="middle" class="t-sm">T × d = 4096 × 128</text>
<text x="140" y="134" text-anchor="middle" class="t-b">≈</text>
<rect x="160" y="40" width="24" height="176" rx="3" class="shared"/>
<text x="172" y="132" text-anchor="middle" class="t-mono">A</text><text x="172" y="234" text-anchor="middle" class="t-sm">T × r</text>
<text x="200" y="134" text-anchor="middle" class="t-b">×</text>
<rect x="216" y="40" width="96" height="24" rx="3" class="shared"/>
<text x="264" y="57" text-anchor="middle" class="t-mono">B</text><text x="264" y="82" text-anchor="middle" class="t-sm">r × d, r = 32</text>
<text x="216" y="130" class="t-sm">stored: 4096·32 + 32·128</text><text x="216" y="148" class="t-sm">= 135,168 of 524,288</text><text x="216" y="166" class="t-b">≈ 25.8%</text>
<path d="M380,30 L380,240" class="rule"/>
<text x="400" y="20" class="t-b">Merging: one direction, two lengths</text>
<path d="M470,225 L572,89" class="ln s-memory" stroke-width="2"/><circle cx="572" cy="89" r="3.5" class="f-memory"/>
<text x="580" y="93" class="t-mono">a = (3, 4), |a| = 5</text>
<path d="M470,225 L470,157" class="ln s-compute" stroke-width="2"/><circle cx="470" cy="157" r="3.5" class="f-compute"/>
<text x="462" y="161" text-anchor="end" class="t-mono">b = (0, 2)</text><text x="462" y="177" text-anchor="end" class="t-mono">|b| = 2</text>
<path d="M470,225 L530.21,44.3707" class="ln-d"/>
<circle cx="523.759" cy="63.7238" r="3.5" class="f-shared"/><circle cx="491.503" cy="160.49" r="3.5" class="f-shared"/>
<text x="524.21" y="36.3707" text-anchor="middle" class="t-sm">shared direction (0.316, 0.949)</text>
<text x="513.759" y="67.7238" text-anchor="end" class="t-mono">5·d</text>
<text x="501.503" y="164.49" class="t-mono">2·d</text>
<circle cx="470" cy="225" r="2.5" class="f-ink2"/>
<text x="560" y="214" class="t-sm">angle between a and b: 36.87°</text><text x="560" y="232" class="t-sm">each restored vector is off by</text><text x="560" y="250" class="t-sm">2 sin(36.87° / 4) = 32% of its length</text>
</svg>
<figcaption><b>Two ways to store fewer numbers.</b> Left: a <span class="k-memory">dense</span>
key matrix replaced by two thin <span class="k-shared">factors</span>; at rank 32 they hold
25.8% of the numbers. Right: MiniCache-style merging of a token's vectors from two layers
(<span class="k-memory">a</span> and <span class="k-compute">b</span>) into one shared direction;
each is <span class="k-shared">restored</span> with its own length.</figcaption>
</figure>

You have met trained-in low rank already: [MLA (K06)](06-mla.md) caches a 512-number latent
instead of full keys and values. This module is the after-the-fact version, applied to a model
that was trained with ordinary attention.

If rank is new to you, do the four-number version first:
[MLA by hand § 2](../mla_by_hand.md#the-same-toy-with-row-vectors-not-an-inverse) compresses
[1, 2, 3, 4] to two numbers, [8, 1], and rebuilds [8, 1, 9, −1]. Any rebuild through *d*<sub>c</sub>
numbers has rank at most *d*<sub>c</sub>, so it keeps a subspace and drops the rest. Everything on
this page is that idea with *d*<sub>c</sub> = *r* and real keys.

## Work it by hand

**The storage ratio.** One head's keys for 4,096 tokens, $d_h$ = 128, rank 32. Dense:
4,096 × 128 = 524,288 numbers. Factored: 4,096 × 32 + 32 × 128 = 135,168. Ratio 135,168 /
524,288 = **0.258**, about **3.88×** smaller. The basis (32 × 128) is shared by every token, so for
long prompts the ratio tends to *r* / *d* = 0.25.

**How much rank is enough?** `lowrank.synthetic_lowrank(256, 64, rank=8)` plants a rank-8 matrix
plus 1% noise. The fraction of energy (sum of squared singular values) kept by rank *r*:

| Rank *r* | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Energy kept | 0.225 | 0.405 | 0.669 | 1.000 | 1.000 |

`rank_for_energy(x, 0.99)` returns **8**: the planted rank. Real keys are not this clean; ShadowKV
reports that *pre-RoPE* keys are close to low rank and values are not. Our synthetic data only shows
the mechanism; the claim about real keys is the paper's.

**Merge two vectors (SLERP).** Layer *l* caches a = (3, 4), layer *l*+1 caches b = (0, 2).

1. Lengths and directions: |a| = 5, â = (0.6, 0.8); |b| = 2, b̂ = (0, 1).
2. Angle: cos ω = â · b̂ = 0.8, so ω = 36.87°.
3. Halfway on the sphere (t = 0.5): d = (â + b̂) / |â + b̂| = (0.6, 1.8) / 1.897 =
   **(0.316, 0.949)**.
4. Store d once, plus 5 and 2. Restore: 5d = (1.58, 4.74), 2d = (0.63, 1.90).

Each restored vector is off by 2 sin(ω / 4) = **32%** of its length. That is why MiniCache only
merges pairs that are already close and leaves the rest unmerged. Storage for a merged pair with
$d_h$ = 128: 128 + 2 numbers instead of 256, **50.8%**.

### Calculate it: ShadowKV-style keys for Llama-3-8B at 32K

Llama-3-8B, BF16, a 32,768-token prompt. ShadowKV's paper sets rank 160 (with chunks of 8 and 48
outliers). Treat one layer's pre-RoPE keys as a *T* × 1,024 matrix (8 KV heads × 128).

1. **Dense keys.** 32 layers × 32,768 × 1,024 × 2 bytes = **2 GiB**, half of the 4 GiB cache.
2. **Ratio.** (32,768 × 160 + 160 × 1,024) / (32,768 × 1,024) = 0.15625 + 0.00488 =
   **0.1611**.
3. **Low-rank keys.** 2,048 MiB × 0.1611 = **330 MiB**.
4. **Values.** Not low rank, so ShadowKV moves them, 2 GiB, to CPU memory and fetches only the
   chunks each step selects (K15).

The GPU now holds 330 MiB of keys (plus landmarks and outliers) instead of 4 GiB: about
4,096 / 330 = **12.4×** less. The cost moved: every step rebuilds selected keys from the factors
and fetches values over the link.

**Now you try.** Llama-3-70B (80 layers, 8 KV heads × 128 = 1,024 key channels per layer) at
131,072 tokens, rank 160. How big are the dense keys and the low-rank keys?

??? success "Answer"
    Dense: 80 × 131,072 × 1,024 × 2 bytes = **20 GiB**. Ratio: 160 / 1,024 + 160 / 131,072 =
    0.15625 + 0.00122 = 0.15747. Low rank: 20,480 MiB × 0.15747 = **3,225 MiB**, about 3.15 GiB.

## The mechanism

**Eckart–Young.** Write $K = U \Sigma V^\top$ with singular values
$\sigma_1 \ge \sigma_2 \ge \dots$. Among all matrices of rank $r$, the truncated SVD
$K_r = U_{:, :r} \Sigma_{:r} V_{:, :r}^\top$ is the closest in Frobenius norm, and

$$
\lVert K - K_r \rVert_F^2 = \sum_{i > r} \sigma_i^2, \qquad
\text{energy kept} = \frac{\sum_{i \le r} \sigma_i^2}{\sum_i \sigma_i^2}.
$$

Cache $A = U_{:, :r}\Sigma_{:r}$ ($T \times r$) and $B = V_{:, :r}^\top$ ($r \times d$): storage
$(Tr + rd) / (Td)$ of the dense matrix.

**Trained in versus after the fact.**

- **MLA** (K06) learns a down-projection $W^{DKV}$ to a 512-wide latent during training and
  absorbs the up-projection into the query, so attention never rebuilds keys.
- **Palu** factors an existing $W_K \approx W_A W_B$ by SVD, caches $x W_A$, and rebuilds
  $K = (x W_A) W_B$, in groups of heads and with a per-layer rank search.
- **ShadowKV** factors the prompt's pre-RoPE key cache itself with SVD at prefill.

**RoPE breaks the shortcut.** RoPE multiplies each key by a position-dependent rotation $R_m$
*after* projection. A score is $q^\top R_m (x W_A W_B)^\top$-shaped, with $R_m$ between the
query and the factors, so $W_B$ cannot be folded into the query once for all positions (the
absorption trick of K06 fails; [Q16](../interview_questions.md#q16)). Post-hoc methods therefore
compress **pre-RoPE** keys and rotate after rebuilding them, which costs a reconstruction per step.
MLA's fix is [decoupled RoPE](../../sota/new-attention.md#decoupled-rope): a small separate
rotated key (64 numbers) next to the unrotated latent. See also
[RoPE by hand](../rope_by_hand.md#mla-rope).

**Cross-layer merging (MiniCache).** For token *i* and adjacent layers *l*, *l*+1, store the
SLERP direction

$$
d_i = \frac{\sin((1-t)\,\omega)}{\sin \omega}\,\hat a_i + \frac{\sin(t\,\omega)}{\sin \omega}\,\hat b_i,
\qquad \cos\omega = \hat a_i^\top \hat b_i ,
$$

plus $\lVert a_i \rVert$ and $\lVert b_i \rVert$, and restore $a_i \approx \lVert a_i\rVert d_i$.
At $t = 0.5$ each restored vector is off by $2\sin(\omega/4)$ of its length, so pairs with a
large angle are retained unmerged. MiniCache merges from the middle of the network down to the
last layer, where adjacent layers agree most.

## Build it

[`lowrank.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/lowrank.py)
is the whole module in five short functions:

```python
def lowrank(x: Tensor, rank: int) -> Tensor:
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vh[:rank]          # best rank-r approximation


def slerp_merge(a: Tensor, b: Tensor, t: float = 0.5) -> tuple[Tensor, Tensor, Tensor]:
    na, nb = a.norm(), b.norm()
    ua, ub = a / na, b / nb
    omega = torch.arccos(torch.clamp(ua @ ub, -1.0, 1.0))
    if omega < 1e-7:
        return ua, na, nb
    d = (torch.sin((1 - t) * omega) * ua + torch.sin(t * omega) * ub) / torch.sin(omega)
    return d / d.norm(), na, nb                          # restore with d * na, d * nb
```

```text
$ uv run python -c "from inference_lab import lowrank as LR; x = LR.synthetic_lowrank(256, 64, rank=8); print([round(LR.energy_kept(x, r), 3) for r in (1, 2, 4, 8, 16)], LR.rank_for_energy(x, 0.99))"
[0.225, 0.405, 0.669, 1.0, 1.0] 8
```

`tests/test_lowrank.py` pins Eckart–Young (the squared error equals the dropped singular values),
the storage ratio and the merge; `tests/test_kv_track_numbers.py` (`test_k14_*`) pins every
number on this page.

## In production

None of the three engines exposes post-hoc low rank or cross-layer merging. What they ship is the
trained-in version: MLA models (DeepSeek-V2/V3, Kimi K2) run with a latent cache automatically, and
models built with cross-layer KV sharing declare it in their config. Post-hoc methods live in
research code and in kvpress.

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs and `main`):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | post-hoc low rank or layer merging | not exposed | — |
| vLLM | MLA latent cache | automatic for MLA models | caches $d_c + d_R$ = 576 numbers per token per layer (K06) |
| vLLM | [`--kv-sharing-fast-prefill`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `False` | in KV-sharing models such as YOCO, lets some layers skip prefill tokens; the sharing itself comes from the model |
| SGLang | post-hoc low rank or layer merging | not exposed | MLA models use their latent cache |
| TensorRT-LLM | post-hoc low rank or layer merging | not exposed | the two `kv_cache_compression_config` options are eviction (TriAttention) and cold-page NVFP4 quantization |
| TensorRT-LLM | [`KvCacheConfig.dtype="fp8_ds_mla"`](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/KvCacheConfig.html) | `auto` | packed FP8 latent cache for sparse MLA models (K13 on top of K06) |
| HF transformers + [kvpress](https://github.com/NVIDIA/kvpress) | `ThinKPress` | no compression | prunes key *channels* by importance, the closest kvpress gets to low rank |
| HF transformers + kvpress | `MergingPress`, `CAMPress` | no compression | merge evicted *tokens* into kept ones (merging along the sequence, not across layers) |

Versions: vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21).
TensorRT-LLM fields read from `tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI:
tensorrt-llm 1.2.1). kvpress from its README on `main`.

**What to watch.** If you run a post-hoc method yourself: energy kept per layer at your chosen rank
(it varies a lot between layers), decode step time (reconstruction is extra work per step), and
long-context accuracy against the uncompressed model.

**Failure modes.**

- **One rank for every layer.** Sensitive layers need more rank; Palu searches it per layer.
- **Post-RoPE compression.** Rotated keys are much less low-rank; compress before RoPE.
- **Values compressed like keys.** ShadowKV reports values are not low rank; it offloads them
  instead.
- **Merging shallow layers.** Early layers disagree; MiniCache starts in the middle of the network.

## Where research is going

- **Low rank after training.** [Palu](../../sota/compression.md#palu): reported by Palu, 50%
  KV cache compression with up to 1.89× speedup on the RoPE attention module.
- **Low rank plus offloading.** [ShadowKV](../../sota/combination.md#shadowkv): reported by
  ShadowKV, up to 6× larger batches and 3.04× throughput on an A100.
- **Merge along depth.** [MiniCache](../../sota/compression.md#minicache): reported by MiniCache,
  up to 5.02× compression together with 4-bit quantization; xKV shares one low-rank subspace across
  a group of layers.
- **Convert to the trained-in form.** [MLA](../../sota/new-attention.md#mla) and
  [conversion to MLA](../../sota/new-attention.md#partial-rope) (TransMLA) turn a GQA checkpoint
  into a latent-cache model with a short fine-tune.

![Compression papers by year, with MiniCache, Palu and xKV](../../assets/excalidraw/panels/kv_cache_evolution/02.svg){ .xpanel }

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2024 | DeepSeek-V2 ([arXiv 2405.04434](https://arxiv.org/abs/2405.04434), [card](../../sota/new-attention.md#mla)) | low rank trained in: cache a latent, absorb the up-projection, decouple RoPE |
| 2024 | MiniCache ([arXiv 2405.14366](https://arxiv.org/abs/2405.14366), [card](../../sota/compression.md#minicache)) | merge adjacent layers by SLERP, keep each layer's norm |
| 2024 | Palu ([arXiv 2407.21118](https://arxiv.org/abs/2407.21118), [card](../../sota/compression.md#palu)) | SVD-factor existing K/V projections, cache the latent |
| 2024 | ShadowKV ([arXiv 2410.21465](https://arxiv.org/abs/2410.21465), [card](../../sota/combination.md#shadowkv)) | low-rank pre-RoPE keys on GPU, values on CPU, sparse fetch |
| 2025 | TransMLA ([arXiv 2502.07864](https://arxiv.org/abs/2502.07864)), xKV ([arXiv 2503.18893](https://arxiv.org/abs/2503.18893)) | convert GQA to MLA; share a low-rank subspace across layers |

Settled: pre-RoPE keys compress well and values don't; trained-in latents beat post-hoc factors at
serving time. Open: post-hoc methods with fused kernels that engines would ship.

## Check yourself

??? question "Keys for 4,096 tokens, d = 128, rank 32. What fraction of the numbers do you store?"
    (4,096 × 32 + 32 × 128) / (4,096 × 128) = 135,168 / 524,288 = **0.258**, about 3.88×
    smaller. For long prompts it approaches r / d = 0.25.

??? question "Why do ShadowKV and KVQuant work on pre-RoPE keys?"
    RoPE rotates channel pairs by a position-dependent angle, which mixes channels and destroys the
    low-rank (and outlier-channel) structure the methods rely on. They compress the keys before
    rotation and apply RoPE after reconstruction. Practice: [Q16](../interview_questions.md#q16).

??? question "Merge a = (3, 4) and b = (0, 2) at t = 0.5. What is stored, and how far off is each restored vector?"
    The direction (0.316, 0.949) and the lengths 5 and 2. The angle is 36.87°, so each restored
    vector is off by 2 sin(36.87° / 4) = **32%** of its length: too far to merge in practice.

??? question "Judgement: your team proposes post-hoc low rank (Palu-style) on a Llama-3-70B deployment to fit longer contexts. What do you ask first?"
    Whether FP8 KV (K13) and prefix caching (K10) are already on, since they are lossless or
    nearly so and supported by the engine. Then: which kernel rebuilds RoPE keys inside attention
    (none of the three engines ships one), what rank each layer needs at your accuracy target, and
    whether a model with a trained-in latent (MLA) or a converted checkpoint would serve better.
    Practice: [Q17](../interview_questions.md#q17), [Q19](../interview_questions.md#q19).

## Takeaways

- Keys live in a small subspace: the truncated SVD keeps the most energy for a given rank (Eckart–Young).
- Rank 160 of 1,024 key channels stores 16% of Llama-3-8B's keys at 32K; values are not low rank, so ShadowKV offloads them.
- RoPE blocks absorption, so post-hoc methods compress pre-RoPE keys and pay a reconstruction per step.
- MLA is low rank trained in; it is what engines actually ship.
- Merging adjacent layers keeps one direction and two norms; it only works where layers already agree.

<div data-widget="checkpoint" data-module="K14"></div>
