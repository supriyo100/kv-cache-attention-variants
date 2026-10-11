---
title: "Low-rank key-value joint compression (MLA), by hand: DeepSeek-V2 equation by equation"
description: >-
  Multi-head Latent Attention worked by hand: compress 4 numbers into 2, see why decompression is
  lossy (rank), why one latent serves both keys and values, how weight absorption avoids rebuilding
  K and V, why RoPE breaks absorption, and the decoupled RoPE key, with every equation of
  DeepSeek-V2 Section 2.1 broken down with real shapes.
hide:
  - toc
---

# Low-rank key-value joint compression, by hand

<p class="lede">MLA is DeepSeek-V2's answer to the KV-cache bottleneck. The paper names its core
idea in one phrase: <b>low-rank key-value joint compression</b>. This page takes the phrase one
word at a time, works each idea with numbers small enough to check by hand, and then walks
through every equation of the paper's Section 2.1 with the real model's shapes.</p>

!!! note "Sources and conventions"
    Equations and numbers come from **DeepSeek-V2** (arXiv [2405.04434](https://arxiv.org/abs/2405.04434)):
    Section 2.1, Table 1, Section 3.1.2 (hyperparameters), and Appendices C (full formulas) and D
    (ablations). The RoPE algebra comes from **RoFormer** (arXiv [2104.09864](https://arxiv.org/abs/2104.09864)),
    Eqs. 15–16. As in the paper, vectors are **columns** and weights multiply on the left
    ($\mathbf{k} = W\mathbf{h}$). Every number on this page is checked by
    [`tests/test_mla_by_hand.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/tests/test_mla_by_hand.py).
    The small examples use weights chosen by hand, not trained ones.

<ol class="vs-map">
<li><a href="#1-the-problem-mha-caches-every-head">The problem<small>Eqs. 1–8</small></a></li>
<li><a href="#2-low-rank-4-numbers-in-2-cached">Low-rank<small>4 → 2 by hand</small></a></li>
<li><a href="#3-key-value-joint-one-latent-for-both">Key-value, joint<small>Eqs. 9–11</small></a></li>
<li><a href="#4-queries-are-compressed-too-for-training">Queries too<small>Eqs. 12–13</small></a></li>
<li><a href="#5-absorption-never-rebuild-k-and-v">Absorption<small>no K, V at decode</small></a></li>
<li><a href="#6-rope-and-why-it-breaks-absorption">RoPE, and why it breaks absorption<small>RoFormer Eqs. 14–16, 34</small></a></li>
<li><a href="#7-the-decoupled-rope-key">Decoupled RoPE<small>Eqs. 14–19</small></a></li>
<li><a href="#8-what-the-paper-reports">What the paper reports<small>Table 1, App. D</small></a></li>
<li><a href="#9-mla-gqa-and-the-rest-of-the-stack">MLA vs GQA, and when to use it<small>decisions</small></a></li>
</ol>

Start with the whole idea in motion, then take it apart below. Step through, flip the decode path
and the position encoding, and add tokens to the cache tape.

<div data-widget="mlatape"></div>

## 1. The problem: MHA caches every head

Standard multi-head attention projects each token's hidden state $\mathbf{h}_t \in \mathbb{R}^{d}$
into a query, a key and a value for all $n_h$ heads, then slices them per head:

$$
\mathbf{q}_t = W^{Q}\mathbf{h}_t,\quad \mathbf{k}_t = W^{K}\mathbf{h}_t,\quad \mathbf{v}_t = W^{V}\mathbf{h}_t
\qquad [\mathbf{k}_{t,1};\dots;\mathbf{k}_{t,n_h}] = \mathbf{k}_t
$$

$$
\mathbf{o}_{t,i} = \sum_{j=1}^{t} \operatorname{Softmax}_j\!\left(\frac{\mathbf{q}_{t,i}^{\top}\mathbf{k}_{j,i}}{\sqrt{d_h}}\right)\mathbf{v}_{j,i},
\qquad \mathbf{u}_t = W^{O}[\mathbf{o}_{t,1};\dots;\mathbf{o}_{t,n_h}]
$$

| Eq. | What it does | Shape at DeepSeek-V2 size ($d = 5120$, $n_h = d_h = 128$) | Cached? |
|---|---|---|---|
| 1–3 | project $\mathbf{h}_t$ to q, k, v | $W^{Q}, W^{K}, W^{V}$: $16{,}384 \times 5{,}120$ | k, v: **yes** |
| 4–6 | slice into $n_h$ heads | $\mathbf{k}_{t,i} \in \mathbb{R}^{128}$, 128 of them | |
| 7 | attention per head over all $j \le t$ | reads every cached $\mathbf{k}_{j,i}, \mathbf{v}_{j,i}$ | |
| 8 | concatenate heads, output projection | $W^{O}$: $5{,}120 \times 16{,}384$ | |

Every past token's keys and values are needed again at every decode step, so they are cached:
$2 n_h d_h = 32{,}768$ numbers per token per layer, $2 n_h d_h l = 1{,}966{,}080$ per token over
60 layers (3.75 MiB in BF16). That cache, not the weights, limits batch size and context length.

![What each variant caches (after DeepSeek-V2, Figure 3)](../assets/plates/mla_cached.svg){ .plate }

MHA, GQA and MQA shrink the cache by keeping **fewer key/value heads**. MLA keeps all 128 heads'
worth of keys and values *expressible*, but caches one small vector from which they can all be
derived.

## 2. Low-rank: 4 numbers in, 2 cached

Take a toy hidden state with $d = 4$ and a down-projection to $d_c = 2$:

$$
\mathbf{h} = \begin{bmatrix}1\\2\\3\\4\end{bmatrix},\qquad
W^{DKV} = \begin{bmatrix}0.1 & 0.3 & -2 & 0.5\\ 0.2 & 0.1 & 0.4 & 0.1\end{bmatrix}\ (2\times 4)
$$

$$
\mathbf{c} = W^{DKV}\mathbf{h} =
\begin{bmatrix}0.1 + 0.6 - 6 + 2\\ 0.2 + 0.2 + 1.2 + 0.4\end{bmatrix} =
\begin{bmatrix}-3.3\\ 2.0\end{bmatrix}
$$

The cache now holds 2 numbers where it held 4. (If the $-2$ was meant to be $-0.2$, the first latent
is $2.1$; the test checks both.)

**Can we get the 4 numbers back?** Use a second pair of matrices that makes the arithmetic easy
to follow:

![Low-rank by hand: compress, cache, reconstruct](../assets/plates/lowrank.svg){ .plate }

The reconstruction $\hat{\mathbf{h}} = W^{U}W^{D}\mathbf{h}$ goes through a $4 \times 4$ matrix
built from a $4 \times 2$ and a $2 \times 4$:

$$
\operatorname{rank}\left(W^{U}W^{D}\right) \le d_c = 2
$$

A rank-2 map can only output vectors in a 2-dimensional subspace, so it cannot return every
4-number input. That is what **low-rank** means: the cache is smaller because the model commits
to a subspace. Training does not ask for $\hat{\mathbf{h}} = \mathbf{h}$. It learns
$W^{DKV}$ so that the keys and values built from $\mathbf{c}$ still produce good attention.

Try it: change $\mathbf{h}$, then press one of the two "Add" buttons. Those vectors are in the
null space of $W^{D}$, so $\mathbf{h}$ changes and $\mathbf{c}$ does not.

<div data-widget="mlatoy"></div>

### The same toy with row vectors: not an inverse

**A convention to watch.** This page writes a token as a column $\mathbf{h}$ and multiplies on
the left: $\mathbf{c} = W^{DKV}\mathbf{h}$ with $W^{DKV}$ of shape $2 \times 4$ (out × in). Many
notes write the token as a row $\mathbf{x}$ and multiply on the right, $\mathbf{c} = \mathbf{x}D$,
with $D$ of shape $4 \times 2$ (in × out). PyTorch mixes the two: `nn.Linear(4, 2)` stores its
`.weight` as $2 \times 4$, like this page, and computes `x @ weight.T`. The numbers are the same,
transposed. Check which one a source uses before you copy a shape.

In row form, write $D = (W^{D})^\top$ and $U = (W^{U})^\top$, where $W^{D}$ and $W^{U}$ are the
hand-picked column-form matrices of the figure and the widget above (the toy's stand-ins for
$W^{DKV}$ and an up-projection, not the $W^{DKV}$ of the first example):

$$
D = \begin{bmatrix}1 & 0\\ 0 & 1\\ 1 & 1\\ 1 & -1\end{bmatrix}\ (4\times 2),
\qquad
U = \begin{bmatrix}1 & 0 & 1 & 0\\ 0 & 1 & 1 & -1\end{bmatrix}\ (2\times 4).
$$

Compress $\mathbf{x} = [1, 2, 3, 4]$, then rebuild:

$$
\mathbf{c} = \mathbf{x}D = [\,1 + 3 + 4,\ 2 + 3 - 4\,] = [8, 1],
\qquad
\hat{\mathbf{x}} = \mathbf{c}U = [\,8,\ 1,\ 8 + 1,\ -1\,] = [8, 1, 9, -1] \ne \mathbf{x}.
$$

$U$ is **not an inverse** of $D$, and no $2 \times 4$ matrix could be one: the product $DU$ is
$4 \times 4$ with rank at most $d_c = 2$, and the identity has rank 4. Every input with the same
$\mathbf{c}$ rebuilds to the same $\hat{\mathbf{x}}$. For example
$\mathbf{x} + [1, 1, -1, 0] = [2, 3, 2, 4]$ also gives $\mathbf{c} = [8, 1]$. (That is the first
"Add" button in the widget.) This is the smallest worked example of low rank. K14 applies the same
idea after training, to real keys: [K14 · Low rank and merging](kv/14-low-rank-and-merging.md).

## 3. Key-value, joint: one latent for both

Section 2.1.2 of the paper, "Low-Rank Key-Value Joint Compression":

$$
\mathbf{c}_t^{KV} = W^{DKV}\mathbf{h}_t \quad (9) \qquad
\mathbf{k}_t^{C} = W^{UK}\mathbf{c}_t^{KV} \quad (10) \qquad
\mathbf{v}_t^{C} = W^{UV}\mathbf{c}_t^{KV} \quad (11)
$$

| Eq. | Symbol | Meaning | Shape at V2 size |
|---|---|---|---|
| 9 | $W^{DKV}$ | down-projection, shared by K and V | $d_c \times d$ = $512 \times 5{,}120$ |
| 9 | $\mathbf{c}_t^{KV}$ | the compressed latent: **the only content that is cached** | $512$ |
| 10 | $W^{UK}$ | up-projection for keys | $d_h n_h \times d_c$ = $16{,}384 \times 512$ |
| 11 | $W^{UV}$ | up-projection for values | $16{,}384 \times 512$ |

**Key-value:** keys and values get their own up-projections, so they can be different (and in
general need not even have the same size). **Joint:** they come from the *same* latent.
Stacking Eqs. 10 and 11 shows it in one line:

$$
\begin{bmatrix}\mathbf{k}_t^{C}\\ \mathbf{v}_t^{C}\end{bmatrix}
= \begin{bmatrix}W^{UK}\\ W^{UV}\end{bmatrix}\mathbf{c}_t^{KV},
\qquad \begin{bmatrix}W^{UK}\\ W^{UV}\end{bmatrix} \in \mathbb{R}^{2 d_h n_h \times d_c}
$$

All $2 n_h d_h = 32{,}768$ key and value numbers of a token lie in one 512-dimensional
subspace, and the factor 2 in MHA's cache disappears:

| What a token stores per layer | Formula | V2 numbers |
|---|---|---|
| MHA: keys and values for every head | $2 n_h d_h$ | 32,768 |
| hypothetical separate latents for K and for V | $2 d_c$ | 1,024 |
| MLA joint latent (Eq. 9) | $d_c$ | **512** |
| MLA as deployed (plus the RoPE key, §7) | $d_c + d_h^R$ | **576** |

## 4. Queries are compressed too, for training

Eqs. 12–13 apply the same idea to queries:

$$
\mathbf{c}_t^{Q} = W^{DQ}\mathbf{h}_t \quad (12)\qquad \mathbf{q}_t^{C} = W^{UQ}\mathbf{c}_t^{Q} \quad (13)
\qquad W^{DQ} \in \mathbb{R}^{d'_c \times d},\ W^{UQ} \in \mathbb{R}^{d_h n_h \times d'_c},\ d'_c = 1{,}536
$$

Queries are never cached, so this **does not shrink the KV cache**. The paper does it to reduce
activation memory during training. It matters at decode for one reason: the absorbed query in §5
is built from $\mathbf{c}_t^{Q}$.

## 5. Absorption: never rebuild K and V

Read naively, Eqs. 10–11 say: at each decode step, rebuild every past token's keys and values
from the cache. For 100K cached tokens that is 100K up-projections per layer per step, exactly
the memory traffic MLA set out to remove. Associativity of matrix multiplication removes it.

**Keys.** Split $W^{UK}$ into per-head blocks $W^{UK}_i \in \mathbb{R}^{d_h \times d_c}$. The
content score of head $i$ between the new token $t$ and a cached token $j$ is

$$
\mathbf{q}_{t,i}^{C\top}\mathbf{k}_{j,i}^{C}
= \mathbf{q}_{t,i}^{C\top} W^{UK}_i\,\mathbf{c}_j^{KV}
= \big(\underbrace{W^{UK\top}_i\,\mathbf{q}_{t,i}^{C}}_{\tilde{\mathbf{q}}_{t,i}\ \in\ \mathbb{R}^{d_c}}\big)^{\top}\mathbf{c}_j^{KV}
$$

Transform the one new query instead of the many cached keys, then score the latents directly.
Because $\mathbf{q}_{t,i}^{C} = W^{UQ}_i\mathbf{c}_t^{Q}$, the product $W^{UK\top}_i W^{UQ}_i$ can be
precomputed once per head: that is "absorbing $W^{UK}$ into the query projection" (the paper
writes $W^{Q}$ in §2.1.2 and $W^{UQ}$ in Appendix C; both mean the query side).

**Values.** With attention weights $p_{t,j,i}$,

$$
\mathbf{o}_{t,i} = \sum_j p_{t,j,i}\, W^{UV}_i \mathbf{c}_j^{KV}
= W^{UV}_i \underbrace{\Big(\sum_j p_{t,j,i}\,\mathbf{c}_j^{KV}\Big)}_{\bar{\mathbf{c}}_{t,i}\ \in\ \mathbb{R}^{d_c}}
,\qquad
\mathbf{u}_t = \sum_i W^{O}_i W^{UV}_i\, \bar{\mathbf{c}}_{t,i}
$$

Attend over latents first, up-project once per head, and fold $W^{O}_i W^{UV}_i$ into one matrix:
"absorbing $W^{UV}$ into $W^{O}$". The test runs both forms on random weights and gets the same
attention weights and the same output.

| | explicit (rebuild) | absorbed |
|---|---|---|
| per cached token per step | up-project to 128 heads × (128 + 128) | nothing |
| score dot-product length per head | $d_h = 128$ (+ 64 RoPE) | $d_c = 512$ (+ 64 RoPE) |
| memory read per cached token | the 576 cached numbers | the same 576 numbers |

Absorption trades bytes for FLOPs: each score is a longer dot product, but nothing is rebuilt and
the bytes read per token stay at 576. That raises arithmetic intensity, which is why absorbed MLA
decode sits near the GPU ridge point while GQA decode sits far below it (see
[path step 5](../path/05-attention-variants.md#mla-change-what-is-cached)). Prefill is
compute-bound and builds K and V for many tokens at once, so it can use the explicit form.

![MLA dataflow: contract to a latent, expand only inside the math](../assets/plates/mla.svg){ .plate }

## 6. RoPE, and why it breaks absorption

### RoPE in one minute

The original Transformer **adds** position to the input once: $\mathbf{x}_m = \text{token
embedding} + \text{PE}(m)$, and everything downstream inherits it. RoPE (RoFormer, §3.2) instead
**rotates** position into the query and the key, at the first step of self-attention, right
before the score $\mathbf{q}^{\top}\mathbf{k}$ is taken. Values are not rotated.

$$
\mathbf{q}_m = R^{d}_{\Theta,m}\,W_q\mathbf{x}_m,\qquad
\mathbf{k}_n = R^{d}_{\Theta,n}\,W_k\mathbf{x}_n \qquad (14)
$$

$R^{d}_{\Theta,m}$ (Eq. 15) is block-diagonal: it splits the $d$ dimensions into $d/2$ pairs and
turns pair $i$ by the angle $m\theta_i$, with $\theta_i = 10000^{-2(i-1)/d}$. Early pairs turn
fast, late pairs barely move, like the hands of a clock.

$$
R^{d}_{\Theta,m} = \operatorname{diag}\!\left(
\begin{bmatrix}\cos m\theta_1 & -\sin m\theta_1\\ \sin m\theta_1 & \cos m\theta_1\end{bmatrix},\ \dots,\
\begin{bmatrix}\cos m\theta_{d/2} & -\sin m\theta_{d/2}\\ \sin m\theta_{d/2} & \cos m\theta_{d/2}\end{bmatrix}
\right) \qquad (15)
$$

Three ways to tell attention where a token sits, in the order they appeared:

| | Learned absolute PE | Sinusoidal PE | RoPE |
|---|---|---|---|
| Formula | $\mathbf{x}_m = \mathbf{e}_m + \mathbf{p}_m$, $\mathbf{p}_m$ a trained row | $\mathbf{x}_m = \mathbf{e}_m + \text{PE}(m)$, fixed sin/cos | $\mathbf{q}_m = R_m W_q\mathbf{x}_m$, $\mathbf{k}_n = R_n W_k\mathbf{x}_n$ |
| Where | once, on the input | once, on the input | every layer, on q and k only (not v) |
| How | addition | addition | multiplication by a rotation (norm kept, $R$ is orthogonal) |
| Extra trainable parameters | yes: a max-length × $d$ table | none | none |
| Relative distance $n - m$ | not explicit: the model must learn to recover it from two absolute codes | not explicit: recoverable in principle, but mixed with content by the projections | explicit: the score is a function of $n - m$ (Eq. 16) |
| Positions beyond training | none: the table has no row for them | defined, but never seen, so quality falls off | offsets longer than any seen in training still degrade |
| Far-apart tokens | no built-in trend | no built-in trend | score bound decays with distance (§3.4.3) |

The move from left to right removes two weaknesses. A learned table is **extra parameters that
must generalize**, and it can only generalize to positions it was trained on. In both additive
schemes **relative distance is not explicit**: the score $\mathbf{q}_m^{\top}\mathbf{k}_n$ mixes
content and absolute position, and the network has to learn to extract $n - m$. RoPE puts
position where the score is computed, so $n - m$ is built into the dot product, with no
parameters at all.

The *positions beyond training* row is why the **positional range is limited** in practice. Sinusoidal PE can be computed
for position 100,000, but a model trained on 4K tokens has not learned what it means. RoPE moves
the problem from absolute positions to offsets without removing it. Long-context models therefore
rescale the RoPE frequencies (Position Interpolation, NTK-aware scaling, YaRN). DeepSeek-V2 applies
YaRN to its decoupled key $\mathbf{k}^R$ to reach 128K tokens (§3.1.4). Absorption is unaffected,
because the content key carries no RoPE.

Nobody builds the $d \times d$ matrix. Eq. 34 does the same thing elementwise:

$$
R^{d}_{\Theta,m}\mathbf{x} = \mathbf{x}\otimes\cos(m\boldsymbol\theta) +
[-x_2,\ x_1,\ -x_4,\ x_3,\ \dots]\otimes\sin(m\boldsymbol\theta) \qquad (34)
$$

with each $\cos m\theta_i$ and $\sin m\theta_i$ repeated for both members of its pair. Libraries
such as Hugging Face `transformers` (`rotate_half`) pair dimension $i$ with $i + d/2$ instead of
with its neighbour. That is the same rotation on a permuted layout, so the scores are identical.
RoPE also works with linear attention (RoFormer Eq. 19): rotate $\phi(\mathbf{q})$ and
$\varphi(\mathbf{k})$ and leave the denominator unrotated.

<div data-widget="ropedial"></div>

### Why it breaks absorption

The key property (Eq. 16) is that only the offset survives:

$$
\mathbf{q}_m^{\top}\mathbf{k}_n = (R_m W_q \mathbf{x}_m)^{\top}(R_n W_k \mathbf{x}_n)
= \mathbf{x}_m^{\top} W_q^{\top} R_{n-m} W_k\, \mathbf{x}_n
$$

Now apply RoPE to MLA's content key. The score becomes

$$
\mathbf{c}_t^{Q\top}\; W^{UQ\top}_i\, R_{j-t}\, W^{UK}_i \;\mathbf{c}_j^{KV}
$$

A rotation that depends on the pair of positions sits **between** $W^{UQ}_i$ and $W^{UK}_i$. There
is no single matrix to precompute: the product differs for every offset, and matrix
multiplication does not commute, so $R$ cannot be moved out of the way. DeepSeek-V2 §2.1.3
draws the consequence: the keys of all prefix tokens would have to be recomputed at every step.
The test builds RoFormer's $R$ and confirms the product is the same for equal offsets but
different across offsets.

The **RoPE on the content key** setting of the explorer at the top of the page shows this break.

## 7. The decoupled RoPE key

The fix keeps position information out of the compressed path entirely and carries it in a
small separate key and query:

$$
\mathbf{q}_t^{R} = \operatorname{RoPE}(W^{QR}\mathbf{c}_t^{Q})\ (14)\qquad
\mathbf{k}_t^{R} = \operatorname{RoPE}(W^{KR}\mathbf{h}_t)\ (15)
$$

$$
\mathbf{q}_{t,i} = [\mathbf{q}_{t,i}^{C};\ \mathbf{q}_{t,i}^{R}]\ (16)\qquad
\mathbf{k}_{t,i} = [\mathbf{k}_{t,i}^{C};\ \mathbf{k}_{t}^{R}]\ (17)
$$

$$
\mathbf{o}_{t,i} = \sum_{j=1}^{t}\operatorname{Softmax}_j\!\left(\frac{\mathbf{q}_{t,i}^{\top}\mathbf{k}_{j,i}}{\sqrt{d_h + d_h^R}}\right)\mathbf{v}_{j,i}^{C}\ (18)
\qquad \mathbf{u}_t = W^{O}[\mathbf{o}_{t,1};\dots;\mathbf{o}_{t,n_h}]\ (19)
$$

| Eq. | Symbol | Meaning | Shape at V2 size |
|---|---|---|---|
| 14 | $W^{QR}$, $\mathbf{q}_t^{R}$ | per-head RoPE queries, from the query latent | $d_h^R n_h \times d'_c$ = $8{,}192 \times 1{,}536$; 64 per head |
| 15 | $W^{KR}$, $\mathbf{k}_t^{R}$ | **one** RoPE key shared by all heads, from $\mathbf{h}_t$ | $d_h^R \times d$ = $64 \times 5{,}120$; **cached** |
| 16–17 | $[\cdot\,;\cdot]$ | concatenate content and position parts | $128 + 64 = 192$ per head |
| 18 | $\sqrt{d_h + d_h^R}$ | softmax scale uses the full 192 width | $\sqrt{192}$ |
| 19 | $W^{O}$ | output projection (absorbs $W^{UV}$) | $5{,}120 \times 16{,}384$ |

The score splits into two dot products, $\mathbf{q}_{t,i}^{C\top}\mathbf{k}_{j,i}^{C} + \mathbf{q}_{t,i}^{R\top}\mathbf{k}_{j}^{R}$.
The first has no rotation, so it absorbs as in §5; the second is small and rotated as usual.
Appendix C marks exactly two vectors as cached: $\mathbf{c}_t^{KV}$ and $\mathbf{k}_t^{R}$.

$$
\text{KV cache per token} = (d_c + d_h^R)\,l = (512 + 64) \times 60 = 34{,}560 \text{ elements} \;=\; 67.5\ \text{KiB in BF16}
$$

That is 1.76% of MHA's 1,966,080, and since $d_c = 4d_h$ and $d_h^R = d_h/2$, it equals
$\tfrac{9}{2}d_h l$: the cache of GQA with **2.25 groups** (Table 1).

### Try other sizes

<div data-widget="mlacalc"></div>

## 8. What the paper reports

<span class="tag trend">paper's results</span> These are DeepSeek-V2's measurements, not ours:

- **Table 1:** MLA caches $(d_c + d_h^R)l \approx \tfrac{9}{2}d_h l$ elements per token, rated
  "Stronger" in capability than MHA ($2n_hd_hl$, "Strong"), GQA ($2n_gd_hl$, "Moderate") and MQA
  ($2d_hl$, "Weak").
- **Appendix D.1:** at 7B (dense, 1.33T tokens) MHA beats GQA and MQA on four hard benchmarks.
- **Appendix D.2:** in MoE models at about 16B and 250B total parameters, MLA scores better than
  MHA while needing 14% and 4% of its KV cache.
- **Headline:** against DeepSeek 67B, V2 cuts the KV cache by **93.3%**, raises maximum generation
  throughput **5.76×**, and saves **42.5%** of training cost. The 93.3% compares two different
  models, not MLA against an MHA version of V2.

## 9. MLA, GQA and the rest of the stack

| | GQA | MLA |
|---|---|---|
| Strategy | share K/V heads | compress what is stored |
| Cached per token per layer | K, V for $n_g$ heads: $2 n_g d_h$ | latent + RoPE key: $d_c + d_h^R$ |
| Each query head sees | its group's shared K/V | its own K/V view ($W^{UK}_i$, $W^{UV}_i$) |
| Decode arithmetic intensity | $\approx n_h / n_g$, far below the ridge | ≈ 242 FLOP/B absorbed (derived), near the ridge |
| Retrofit from MHA | mean-pool heads, uptrain ~5% | joint SVD + partial RoPE (MHA2MLA), or TransMLA from GQA |
| Kernels | any (SDPA `enable_gqa`, FlashAttention) | MLA-aware (FlashMLA, engine MLA backends) |

Keep three layers apart: **MLA changes what is cached**, PagedAttention changes
[how the cache is allocated](../path/07-paged-kv.md), and FlashAttention changes
[how attention reads it](../path/10-flashattention.md). They compose; none replaces another.

**When MLA pays off:** long contexts or many concurrent sequences, where the cache is the limit;
decode that is memory-bound on KV reads; and a serving engine with MLA kernels. It does not make
attention free, does not compress losslessly, and needs either an MLA-trained model or a
conversion that is validated for quality.

See the trade-off for one sequence or a batch. Every variant's cache grows linearly with tokens;
what changes is the slope:

<div data-widget="mlarace"></div>

**Adopting it:**

1. *Serving an MLA model* (DeepSeek-V2/V3, Kimi K2): pick an engine with an MLA backend, check that
   it caches only the latent and the RoPE key, and measure KV bytes per token, TPOT, throughput
   at several concurrencies, and quality. Library pointers: [Explanation → implementation, § 4](../implementation.md#4-mla-and-absorption).
2. *Converting an MHA or GQA model:* swapping in small random projections does not work; use a
   conversion method and uptrain. See the [retrofit table in session 06](../sessions/06_mla.md#retrofitting-an-existing-model-mha2mla-and-transmla).

## Go further

- Reference code: `inference_lab.mla.absorbed_forward` (absorbed decode on the course's MLA module,
  tested equal to the explicit form) and the notebook [`sota_02_mla_absorption`](../lab/notebooks.md).
- Session [06 MLA](../sessions/06_mla.md) and [path step 5](../path/05-attention-variants.md).
- The hand-drawn MLA sheet: [what is cached](../sessions/06_mla.md#sheet-mla@1) ·
  [absorption](../sessions/06_mla.md#sheet-mla@3) · [why RoPE breaks it](../sessions/06_mla.md#sheet-mla@4) ·
  [toy example with real numbers](../sessions/06_mla.md#sheet-mla@11).
- Interview practice: [MLA questions Q13–Q19d](interview_questions.md#3-mla-multi-head-latent-attention).
