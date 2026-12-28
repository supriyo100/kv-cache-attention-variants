---
title: "RoPE by hand: the two rotation rules, and what they mean for the KV cache"
description: >-
  Rotary position embeddings derived from two facts about rotations, worked with a 30-degree
  example, extended to many frequencies, and followed into the KV cache: why keys are cached after
  rotation, why moving tokens needs care, NoPE layers, and why MLA needs a decoupled key.
---

# RoPE by hand

<p class="lede">Every RoPE model rotates each key by its position before it goes into the cache. Two facts about rotations explain why that works, and the same two facts explain what you can and can't do with those cached keys later: move them, reuse them, quantize them or absorb weights into them. This page derives both facts on paper, then follows them into the cache.</p>

!!! note "Sources and conventions"
    The algebra is from **RoFormer** (Su et al., arXiv [2104.09864](https://arxiv.org/abs/2104.09864)):
    Eq. 14 (the rotary transform), Eq. 15 (the block-diagonal matrix with
    $\theta_i = 10000^{-2(i-1)/d}$), Eq. 16 (the relative-position identity) and Eq. 34 (the
    elementwise implementation). Vectors are **columns**, and $R_\theta$ rotates
    counter-clockwise by $\theta$. Every number on this page is checked by
    [`tests/test_rope_by_hand.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/tests/test_rope_by_hand.py).

## Rule 1: transposing a rotation reverses it

In two dimensions, the rotation by angle $\theta$ is

$$
R_\theta = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}.
$$

Transpose it, and the two sines swap places:

$$
R_\theta^\top = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix}
= \begin{pmatrix} \cos(-\theta) & -\sin(-\theta) \\ \sin(-\theta) & \cos(-\theta) \end{pmatrix}
= R_{-\theta},
$$

because cosine is even ($\cos(-\theta) = \cos\theta$) and sine is odd ($\sin(-\theta) = -\sin\theta$).
So $R_\theta^\top = R_{-\theta}$: the transpose rotates back. For example $R_{37°}^\top = R_{-37°}$.

RoPE rotates the token at position $m$ by $m\theta$. Write $R_m$ for that rotation. Rule 1 says
$R_m^\top = R_{-m}$.

![One pair of numbers is a point in the plane, and RoPE turns it](../assets/excalidraw/panels/rope/02.svg){ .xpanel }

## Rule 2: rotation angles add

Rotating by $\beta$ and then by $\alpha$ is one rotation by $\alpha + \beta$:

$$
R_\alpha R_\beta =
\begin{pmatrix} \cos\alpha\cos\beta - \sin\alpha\sin\beta & -(\sin\alpha\cos\beta + \cos\alpha\sin\beta) \\
\sin\alpha\cos\beta + \cos\alpha\sin\beta & \cos\alpha\cos\beta - \sin\alpha\sin\beta \end{pmatrix}
= R_{\alpha+\beta},
$$

which is the angle-addition formula for cosine and sine. For example $R_{20°} R_{50°} = R_{70°}$.
With Rule 1: $R_m^\top R_n = R_{-m} R_n = R_{n-m}$.

## Combine them: the score sees only the gap

RoPE rotates the query at position $m$ and the key at position $n$, then takes their dot product:

$$
s_{m,n} = (R_m q)^\top (R_n k) = q^\top R_m^\top R_n\, k = q^\top R_{n-m}\, k .
$$

This is RoFormer's Eq. 16. The positions enter only through $n - m$. The pair (2, 5) and the pair
(10, 13) both get the factor $R_3$, so with the same $q$ and $k$ they get the same score.

Absolute position is not thrown away. Each vector is still rotated by its own position. It just
can't affect the score except through the gap.

![The proof in five steps, and two pairs of positions with the same gap](../assets/excalidraw/panels/rope/05.svg){ .xpanel }

## A worked example: 30° per position

Let one position be worth 30°. Take $q = [1, 0]$ at position $m = 2$ and $k = [0, 1]$ at
position $n = 5$.

- The query turns by 2 × 30° = 60°: $R_{60°} q = [\cos 60°, \sin 60°] = [0.5,\ 0.866]$.
- The key turns by 5 × 30° = 150°: $R_{150°} k = [-\sin 150°, \cos 150°] = [-0.5,\ -0.866]$.
- Score: 0.5 × (−0.5) + 0.866 × (−0.866) = −0.25 − 0.75 = **−1**.

Now the other way. The gap is 3 positions, 90°. $R_{90°} k = [-1, 0]$, and
$q^\top R_{90°} k = 1 \times (-1) + 0 \times 0 =$ **−1**. Same answer, as Eq. 16 promised: the 60°
and the 150° only matter through their 90° difference.

## Properties of a rotation

| Property | Statement | Why it matters for attention |
|---|---|---|
| Orthogonal | $R^\top R = I$ | Lengths are preserved: $\lVert R q \rVert = \lVert q \rVert$. RoPE changes direction, never size. |
| Inverse is transpose | $R_\theta^{-1} = R_\theta^\top = R_{-\theta}$ | Rule 1. Undoing a rotation is free. |
| Composition | $R_\alpha R_\beta = R_{\alpha+\beta}$ | Rule 2. Gives the relative-position identity. |
| Identity at zero | $R_0 = I$ | Position 0 leaves the vector unchanged. |
| Determinant 1 | $\det R = \cos^2\theta + \sin^2\theta = 1$ | A pure rotation, no reflection or scaling. |

The test checks these on the full $d = 8$ block matrix of the next section, including
$R_3^\top R_{11} = R_8$.

## From 2D to d dimensions

A head has $d$ dimensions, not 2. RoPE splits them into $d/2$ pairs and rotates pair $i$ at its
own rate $\theta_i$ (RoFormer Eq. 15):

$$
R_{\Theta,m} = \mathrm{diag}\big(R(m\theta_1),\ R(m\theta_2),\ \dots,\ R(m\theta_{d/2})\big),
\qquad \theta_i = 10000^{-2(i-1)/d}.
$$

Each 2 × 2 block obeys Rules 1 and 2 on its own, so the whole matrix does too:
$R_{\Theta,m}^\top R_{\Theta,n} = R_{\Theta,n-m}$, and the score is a sum of one gap-dependent term
per pair.

For $d = 8$ the four rates are $10000^{0} = 1$, $10000^{-1/4} = 0.1$, $10000^{-1/2} = 0.01$ and
$10000^{-3/4} = 0.001$ radians per token. The first pair spins fast and the last one barely moves.
Fast pairs tell neighbours apart. Slow pairs tell "near" from "far" over long distances. Together
they avoid the ambiguity any single frequency would have, as the next section shows.

![64 pairs in one head, each turning at its own speed](../assets/excalidraw/panels/rope/03.svg){ .xpanel }

Drag the positions on the dial below. Shift both tokens by the same amount: the score doesn't
move.

<div data-widget="ropedial"></div>

**Long-term decay is a bound, not a promise.** RoFormer §3.4.3 shows that with this choice of
$\theta_i$ an *upper bound* on the size of the score shrinks as the gap grows. Individual scores
can still rise with distance; the decay describes the envelope, not every query–key pair.

## Fast and slow pairs: θ, 2θ, 4θ {#fast-and-slow-pairs}

Take θ = 30° per token and three pairs that rotate at 30°, 60° and 120° per token. For a
query–key pair with angle φ between them, one pair contributes $\lVert q\rVert\,\lVert k\rVert\cos(\varphi + \text{gap} \times \text{rate})$
to the score. With φ = 0, the factor $\cos(\text{gap} \times \text{rate})$ is:

| Rate per token | gap 1 | gap 2 | gap 3 | gap 6 | gap 12 | Wavelength (360° / rate) |
|---|---|---|---|---|---|---|
| 30° (θ) | 0.87 | 0.50 | 0.00 | −1.00 | 1.00 | 12 tokens |
| 60° (2θ) | 0.50 | −0.50 | −1.00 | 1.00 | 1.00 | 6 tokens |
| 120° (4θ) | −0.50 | −0.50 | 1.00 | 1.00 | 1.00 | 3 tokens |

Read it by rows.

- **The fast pair (120°)** changes the most per token: one step already takes it from 1.00 to
  −0.50. But with φ = 0 it folds gap 2 onto gap 1 (240° looks like −120° to cosine, so both read
  −0.50), and it wraps after 3 tokens, so gaps 3, 6 and 12 all read 1.00, the same as gap 0. Only
  the sine part, which matters when φ ≠ 0, tells gap 1 from gap 2 (sin 120° ≠ sin 240°). On its own
  it can't tell 3 tokens from 300.
- **The slow pair (30°)** changes gently between neighbours (0.87 → 0.50) but takes 12 tokens to
  come back around. It gives a coarse, unambiguous sense of "how far" over a longer range.
- **Together** they behave like the hands of a clock: the hour hand alone is vague, the minute hand
  alone repeats every hour, and both together give each time a unique reading. Gap 6 reads −1.00
  on the slow pair but 1.00 on the others; gap 12 reads 1.00 on all three, which is where this
  small example finally aliases.

An honest caveat: the cosine table assumes φ = 0. With φ ≠ 0 the sine part matters too, so gap
+g and gap −g score differently. A full 2-D rotation is periodic (it repeats every wavelength), but
it is not symmetric around zero.

**The real schedule.** With $\theta_i = 10000^{-2(i-1)/d}$ the first pair turns 1 radian per token,
a wavelength of 2π ≈ 6.28 tokens. For $d = 128$ the last pair turns
$10000^{-126/128} \approx 1.15 \times 10^{-4}$ radians per token, a wavelength of about
5.4 × 10<sup>4</sup> tokens (54,410). In between, 62 more hands, each slower than the last.

![Wavelength of every pair at base 10,000 and 500,000, against the trained length](../assets/excalidraw/panels/rope/06.svg){ .xpanel }

**Why this matters for the cache.** A cached key already carries both its fast (local) and slow
(long-range) phases. Past the trained length, the fast pairs show nothing new: they wrapped
hundreds or thousands of times during training and have seen every angle. Only the slow pairs, whose
wavelength is longer than the training context, reach angles never seen in training. That is
why NTK-aware scaling and YaRN rescale mainly the slow pairs and leave the fast ones alone:
see `dynamic_ntk_rope_cache` and `yarn_rope_cache` in
[`src/kv_cache_variants/rope.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/kv_cache_variants/rope.py),
and [K07](kv/07-layers-and-windows.md#the-mechanism).

## How it is implemented

Nobody builds the $d \times d$ block matrix. Because each block only mixes its own two numbers,
RoFormer's Eq. 34 writes the rotation elementwise:

$$
R_{\Theta,m}\,x = x \odot \cos(m\Theta) + \tilde{x} \odot \sin(m\Theta),
\qquad \tilde{x} = [-x_2,\ x_1,\ -x_4,\ x_3,\ \dots],
$$

where $\cos(m\Theta)$ repeats each pair's cosine twice. That is two multiplies and an add per
number: O(d) instead of O(d<sup>2</sup>).

The repo's [`rope.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/kv_cache_variants/rope.py)
does this in `build_rope_cache` (the cos/sin tables) and `apply_rotary` (the update, with an
`offset` for the decode position). It pairs dimension *j* with *j + d/2* ("rotate half") rather
than neighbours. That is the same rotation on permuted dimensions, which
`tests/test_mla_widgets.py::test_rotate_half_is_the_same_rotation_on_a_permuted_layout` checks.
Load a checkpoint with the wrong layout and every score is wrong while every shape is right.

![The rotate-half code with the shape of every tensor](../assets/excalidraw/panels/rope/07.svg){ .xpanel }

## What this means for the KV cache {#what-this-means-for-the-kv-cache}

1. **RoPE goes on Q and K, never on V.** Values carry content to the output; position only shapes
   the attention weights.
2. **Engines cache keys after rotation, once.** A key stored as $R_n k$ stays valid for every later
   query: the query at $m$ scores $(R_m q)^\top R_n k = q^\top R_{n-m} k$. Nothing in the cache
   is re-rotated as decoding moves on, and each step rotates only its new query and key
   (pinned by `test_cached_keys_are_rotated_once`).
3. **Moving a token inside the cache needs care.** A rotated key is tied to its position. If you
   give tokens new positions, you need pre-RoPE keys or a correcting rotation by the shift. StreamingLLM
   assigns positions by slot in the cache ([K07](kv/07-layers-and-windows.md#the-mechanism),
   [StreamingLLM card](../sota/eviction.md#streamingllm)). Reusing a cached chunk at a new
   offset, outside the prefix, has to fix positions the same way (K10, [LMCache card](../sota/hybrid-memory.md#lmcache)).
4. **Compress before you rotate.** Rotation mixes each pair of channels by a position-dependent
   angle, which smears the per-channel structure. KVQuant quantizes keys per channel *before*
   RoPE ([KVQuant card](../sota/compression.md#kvquant), K13), and ShadowKV keeps a low-rank copy
   of pre-RoPE keys ([ShadowKV card](../sota/combination.md#shadowkv), K14).
5. **RoPE blocks MLA's absorption,** which is why MLA carries position in a separate key (see
   [MLA + RoPE](#mla-rope) below, and [K06](kv/06-mla.md)).
6. **RoPE doesn't shrink the cache.** It changes the values in each key, not how many keys or
   how many numbers each one has.

![Only Q and K are rotated, and a cached key is rotated once](../assets/excalidraw/panels/rope/08.svg){ .xpanel }

## NoPE + RoPE {#nope-rope}

A NoPE layer uses no position encoding: $R = I$ at every position. Its score is just $q^\top k$.

- Shift every position by the same amount: the score doesn't change.
- Move the key from position 5 to position 40 with the query at 2: the score *still* doesn't
  change. A NoPE layer has no distance signal at all. Order reaches it only through the causal
  mask and through hidden states built by earlier layers.
- RoPE, by contrast, gives the same score for the same gap, (2, 5) and (9, 12), and a different
  score for a different gap, (2, 40).

`test_nope_score_has_no_position_signal` checks the score statements, running NoPE (identity) and
RoPE through the same scoring function. `test_nope_attention_weights_ignore_where_identical_keys_sit`
checks them at the softmax level: one query over 41 keys where the keys at positions 5 and 40 are
identical gets equal weights for the two under NoPE and different weights under RoPE.

Hybrids interleave the two kinds: RoPE layers, often with a local window, and NoPE layers with
global attention. Yang et al., "Rope to Nope and Back Again" ([arXiv 2501.18795](https://arxiv.org/abs/2501.18795)),
study this design, and Meta describes Llama 4's interleaved attention layers without positional
embeddings as iRoPE. See the [NoPE + RoPE card](../sota/new-attention.md#nope-rope).

What it means for the cache:

- A NoPE layer's cached keys never need re-rotation when tokens are re-positioned (sliding
  windows, sinks, reuse at a new offset). Only the RoPE layers do.
- Its behaviour past the trained length is different: there are no unseen angles, because there
  are no angles. Long-range behaviour then depends on how attention spreads over many keys, not
  on rotation.
- The card's caveat applies: the hidden states feeding a NoPE layer were built by causal RoPE
  layers, so reuse at a new offset is only approximately position-free.

## MLA + RoPE {#mla-rope}

MLA caches a small latent $c^{KV}$ and rebuilds per-head keys as $W^{UK} c^{KV}$. At decode it
wants to *absorb* $W^{UK}$ into the query, so that attention runs directly on the latent ([K06](kv/06-mla.md)).
Put RoPE on those keys and the content score becomes

$$
(R_m W^{UQ} c^Q)^\top (R_n W^{UK} c^{KV}) = c^{Q\top} W^{UQ\top} R_{n-m} W^{UK} c^{KV} .
$$

$R_{n-m}$ sits between $W^{UQ}$ and $W^{UK}$ and changes with every pair of positions, so the
product can't be precomputed. Absorption breaks.

**The decoupled fix.** Keep the latent path free of RoPE and carry position in a separate small key
$k^R$ of width $d_R = 64$, shared by all heads and rotated as usual. The cache per token per layer
is then $c^{KV}$ ($d_c = 512$) plus $k^R$ ($d_R = 64$), and

$$
\text{KV bytes per token} = L \cdot (d_c + d_R) \cdot s .
$$

For DeepSeek-V3: 61 × (512 + 64) × 2 = 61 × 576 × 2 = **70,272 bytes**, the same number pinned
in `tests/test_kv_track_numbers.py::test_k03_mla_and_gqa_per_token` (and re-pinned in
`test_mla_cache_is_latent_plus_decoupled_rope_key`). The full derivation, with every shape, is
[MLA by hand §6](mla_by_hand.md#6-rope-and-why-it-breaks-absorption) and
[§7](mla_by_hand.md#7-the-decoupled-rope-key); see also the
[decoupled RoPE card](../sota/new-attention.md#decoupled-rope).

**Converting an existing model.** A trained MHA or GQA model has RoPE on every key dimension.
Partial RoPE keeps rotation on the dimensions that matter most for the score and removes it from
the rest; those position-free dimensions can then be compressed into a latent and absorbed.
MHA2MLA and TransMLA take this route: [partial RoPE card](../sota/new-attention.md#partial-rope).

## Interview drill

??? question "1. Show on a whiteboard that RoPE encodes relative position."
    $(R_m q)^\top(R_n k) = q^\top R_m^\top R_n k$. Rule 1 gives $R_m^\top = R_{-m}$; Rule 2 gives
    $R_{-m} R_n = R_{n-m}$. So the score is $q^\top R_{n-m} k$, a function of the gap only.
    Bank: [Q20](interview_questions.md#q20).

??? question "2. 30° per position, q = [1, 0] at position 2, k = [0, 1] at position 5. Which rotation does the score see, and what is the score?"
    $R_{90°}$, because the gap is 3 × 30°. $R_{90°}k = [-1, 0]$, so the score is **−1**, the same
    as rotating q by 60° and k by 150° and taking the dot product. Bank: [Q20](interview_questions.md#q20).

??? question "3. A teammate re-applies RoPE to the whole cached K at every decode step. What is wrong?"
    Cached keys are already rotated by their own positions and stay valid forever, because only
    the gap enters the score. Rotate only the new query and key at each step. Re-rotating all T keys
    is O(T) wasted work per layer per token, and rotating already-rotated keys gives wrong scores.
    Bank: [Q21](interview_questions.md#q21).

??? question "4. You evict tokens and want to renumber the survivors 0, 1, 2, … What must you do with their keys?"
    Their keys carry their old positions. Either store keys before RoPE and rotate them at the new
    positions, or apply a correcting rotation by each key's shift. NoPE layers need neither.
    Bank: [Q21](interview_questions.md#q21).

??? question "5. Does RoPE make the KV cache smaller?"
    No. It changes the numbers inside each key, not how many keys there are or how wide they are.
    In MLA it even adds 64 numbers per token per layer (the decoupled key). Cache size comes from
    the K03 formula. Bank: [Q21](interview_questions.md#q21), and [Q22](interview_questions.md#q22)
    for the frequency spectrum.

## Go further

- RoFormer, [arXiv 2104.09864](https://arxiv.org/abs/2104.09864): Eqs. 14–16 and 34, and §3.4.3
  for the long-term-decay bound.
- [Session 7 · RoPE](../sessions/07_rope.md): incremental rotation matches full recompute, and the
  context-extension code.
- Interactive explainers, for intuition only: [RoPE, played plain](https://playplain.com/rope),
  playplain.com (accessed 2026-10-11), and [Rotary Position Embeddings (RoPE), interactive 3D simulator](https://www.mysimulator.uk/ai-ml/transformer-architecture),
  mysimulator.uk (accessed 2026-10-11).
