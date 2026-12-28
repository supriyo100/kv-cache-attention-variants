---
title: "K00 · How attention and the transformer work"
description: >-
  The background Part 1 assumes: what a transformer does with a row of tokens, how queries, keys
  and values turn into attention weights (worked by hand), what the block around attention does,
  and exactly why the keys and values can be cached.
---

# K00 · How attention and the transformer work

<p class="lede">Part 1 is about one data structure, the KV cache. To see why it exists you need a clear picture of the machine that produces it: a stack of identical blocks that let tokens read from each other, then think on their own. This page builds that picture, from a 60-second sketch to a hand-worked attention example, then shows exactly where the keys and values come from.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/attention_read.webm" poster="../../assets/video/attention_read.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: in the sentence Time flies fast, the word fast sends its query to the key of each word so far. The matches are 4, 8 and 4, which become weights of 11, 79 and 11 percent, and the output is that mix of the three values. The keys and values do not change for the next word."></video>
<figcaption><b>One word reads the others.</b> The <span class="k-compute">query</span> of “fast” is compared with the <span class="k-memory">key</span> of every word so far. The matches become weights, and the weights mix the <span class="k-memory">values</span>. The same three words are worked out with a pencil further down. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

!!! info "Where this page fits"
    Read it before [K01](01-decoding-without-a-cache.md) if "query, key, value" or "residual
    stream" are new words. If they are not, tick the objectives, mark it complete at the end and
    go on. It is based on the accompanying visual explainer
    [Transformers Explained](../../papers/transformers-explained.html), and every term is also in
    the [Glossary](glossary.md).

<div data-widget="progress" data-module="K00"></div>

## The 60-second picture

Picture the prompt as a row of people, one per token, each holding a notepad of d<sub>model</sub>
numbers. A transformer layer does two things to that row:

1. **Talk.** Everyone broadcasts a question and a label. Each person compares their question with
   everyone else's labels and copies a weighted mix of the matching people's notes. This is
   **attention**: information moves *between* positions.
2. **Think.** Each person then rewrites their own notepad alone, without looking at anyone. This is
   the **MLP** (also called the feed-forward network): computation *within* one position.

Stack 32 to 100 of these layers. At the end, ask the last person to guess the next word. That is a
large language model. Almost everything else on this page (scaling by √d<sub>k</sub>,
normalisation, residual connections, positions, multiple heads) exists to make that loop train
well at depth and run fast at scale.

What it bought, and what it cost, compared with the recurrent networks it replaced:

| | Recurrent network (RNN, LSTM) | Transformer |
|---|---|---|
| How far apart are token 1 and token 1,000? | 999 sequential steps, so gradients fade | One attention hop |
| Training on a sequence | One step at a time | All positions in one matrix multiply |
| Cost of looking back over T tokens | Grows with T | Grows with T² (every pair) |
| Memory of the past | A fixed-size state | Everything in the window, which is exactly the KV cache |

That last row is why this course exists. The transformer keeps every past token's keys and values
around, so its memory grows with the context. Part 1 is about paying for that memory.

<div class="transformer-explainer-embed" style="margin: 2rem 0; border: 1px solid var(--md-default-fg-color--lightest); border-radius: 8px; overflow: hidden; background: var(--md-default-bg-color); box-shadow: 0 4px 12px rgba(0,0,0,0.06);">
  <div style="display: flex; justify-content: space-between; align-items: center; padding: 0.6rem 1rem; background: var(--md-code-bg-color, #f5f5f5); border-bottom: 1px solid var(--md-default-fg-color--lightest); font-size: 0.85rem; font-weight: 500;">
    <span>⚡ Interactive Visual Explainer: Transformers &amp; Attention</span>
    <a href="../../papers/transformers-explained.html" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.8rem; text-decoration: none; color: var(--md-primary-fg-color);">
      Open full page ↗
    </a>
  </div>
  <iframe src="../../papers/transformers-explained.html" title="Transformers Explained" style="width: 100%; height: 780px; border: 0; display: block;" loading="lazy"></iframe>
</div>

## The pipeline, end to end

```mermaid
flowchart TB
  A["token ids (B, T)"] --> B["embedding lookup (B, T, d)"]
  B --> C["N blocks: attention + MLP"]
  C --> D["final norm"]
  D --> E["LM head: logits (B, T, V)"]
  E --> F["softmax, then sample"]
  F --> G["next token id"]
  G -. "append and run again" .-> A
```

B is the batch size, T the number of tokens, d = d<sub>model</sub> the width of every hidden
state, and V the vocabulary size. The shape (B, T, d) goes into the first block and comes out of
the last one unchanged. Only the head at the end turns it into V scores per position, and only the
last position's scores are used to pick the next token.

## Tokens and embeddings

The model never sees text. A tokenizer cuts the text into pieces from a fixed vocabulary of 32K to
256K entries and replaces each piece with its integer id. The id selects one row of the
**embedding table** E, which has V rows of d numbers. "Selects" is literal: it is a row lookup,
not a matrix multiply.

The table is large. Llama 3 has V = 128,256 and d = 4,096, so its embedding table holds
128,256 × 4,096 = **525,336,576** numbers, about 6.5 % of the 8B model.

Tokenisation explains some odd model failures. A model asked to count the letters in a word sees a
few sub-word ids, not letters. A number such as 1234 can be split differently in different
contexts. Text in many non-English languages takes two to four times as many tokens, so it fills
the context, and the KV cache, faster.

## Position: telling the model about order

Attention by itself ignores order. Its output for token i is a weighted sum over the other tokens,
and a sum does not care about the order of its terms. Without extra information, "dog bites man"
and "man bites dog" would look the same to it.

| Method | What it does | Used by |
|---|---|---|
| Sinusoidal | Adds fixed sine and cosine waves to the embeddings, once, at the bottom | The original 2017 transformer |
| Learned absolute | Adds a trained vector per position; fails past the longest position trained | GPT-2, BERT |
| RoPE | Rotates every query and key by an angle proportional to its position, in every layer | Llama, Qwen, Mistral, DeepSeek |
| ALiBi | Subtracts a penalty proportional to distance from each score | BLOOM, MPT |

RoPE is the one to know. It rotates the query and the key and leaves the value alone, so the score
between two tokens depends only on how far apart they are. It also matters for caching: the cached
keys are stored *already rotated*, so a decode step must rotate its new key at its true position,
not at 0. [RoPE by hand](../rope_by_hand.md) works it through with dials.

## Attention: queries, keys and values

In every layer, each token's hidden state x is multiplied by three learned matrices:

- **Query** q = x W<sub>Q</sub>: *what this token is looking for*.
- **Key** k = x W<sub>K</sub>: *the label this token offers to others*.
- **Value** v = x W<sub>V</sub>: *the content this token hands over when it is chosen*.

Think of a Python dictionary. `d[query]` finds the one key that matches exactly and returns its
value. Attention is a soft version: it scores the query against *every* key, turns the scores into
weights that sum to 1, and returns the weighted average of *all* the values. Soft means
differentiable, so W<sub>Q</sub>, W<sub>K</sub> and W<sub>V</sub> can be learned.

For all tokens at once, with a mask M:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

d<sub>k</sub> is the length of one query or key vector (the head size, d<sub>h</sub>, once there
are several heads).

### Why three projections and not one

Why not just compare the hidden states with each other, softmax(x x<sup>⊤</sup>) x?

- **It would be symmetric.** Token i would score token j exactly as highly as j scores i.
  Language is not symmetric: an adjective needs its noun more than the noun needs the adjective.
  Separate W<sub>Q</sub> and W<sub>K</sub> break the symmetry.
- **Every token would mostly attend to itself,** because x · x is the largest entry in its row.
- **Being found is not the same as what you hand over.** The features that make a token easy to
  find are often not the features worth copying. A separate W<sub>V</sub> decouples the two.

The keys and values are the part worth keeping. Every later token will compare its query against
them, so they are what the KV cache stores.

## Work it by hand: "Time flies fast"

Three tokens, d<sub>k</sub> = 4. The numbers are chosen so you can check them with a pencil. In a
real model Q, K and V come from the learned matrices; here they are simply given.

| Token | Query q | Key k | Value v |
|---|---|---|---|
| 0 · Time | [2, 0, 0, 0] | [2, 0, 0, 0] | [1, 0, 0, 0] |
| 1 · flies | [0, 2, 0, 2] | [2, 2, 0, 0] | [0, 1, 0, 0] |
| 2 · fast | [2, 2, 0, 0] | [0, 2, 2, 0] | [0, 0, 1, 0] |

Each value is one-hot so you can read the output directly: its first number is how much of
"Time" a token carries, the second how much of "flies", and so on.

**Step 1: scores, QK<sup>⊤</sup>.** Each entry is one dot product, query row against key column.
For "fast" against "flies": 2·2 + 2·2 + 0·0 + 0·0 = 8.

| Query ↓ / key → | Time | flies | fast |
|---|---|---|---|
| Time | 4 | 4 | 0 |
| flies | 0 | 4 | 4 |
| fast | 4 | 8 | 4 |

**Step 2: scale by 1/√d<sub>k</sub> = 1/2.** Row "fast" becomes [2, 4, 2].

**Step 3: causal mask.** A token may only read itself and earlier tokens, so every entry to the
right of the diagonal becomes −∞:

| Query ↓ / key → | Time | flies | fast |
|---|---|---|---|
| Time | 2 | −∞ | −∞ |
| flies | 0 | 2 | −∞ |
| fast | 2 | 4 | 2 |

**Step 4: softmax each row.** e<sup>−∞</sup> = 0, and e<sup>2</sup> ≈ 7.389.

- Time: only one visible key, so its weights are [1, 0, 0].
- flies: [e<sup>0</sup>, e<sup>2</sup>] / (1 + e<sup>2</sup>) = [1, 7.389] / 8.389 = **[0.119, 0.881, 0]**.
- fast: [e<sup>2</sup>, e<sup>4</sup>, e<sup>2</sup>]. Divide everything by e<sup>2</sup> first:
  [1, 7.389, 1] / 9.389 = **[0.107, 0.787, 0.107]**.

Every row sums to 1. Subtracting the largest score before exponentiating, as in the "fast" row,
does not change the answer, and it keeps e<sup>x</sup> from overflowing on real scores. Every
softmax implementation does it.

**Step 5: mix the values, A V.** Because the values are one-hot, each output row is its weight
row: "fast" leaves the layer carrying 0.107 of Time, 0.787 of flies and 0.107 of itself,
[0.107, 0.787, 0.107, 0]. That vector is added to "fast"'s hidden state, so the next layer sees a
"fast" that now knows mostly about "flies".

**What the mask is protecting.** Remove it and "Time", at position 0, scores [2, 2, 0] and reads
[0.468, 0.468, 0.063]: almost half its content comes from "flies", a word that has not been written
yet. During training that would let the model copy the answer from the future. The mask makes it
legal to train on all positions of a sentence in one pass.

`tests/test_transformer_basics.py` recomputes every number above with
`inference_lab.transformer_basics.attend` and checks the result against PyTorch's
`scaled_dot_product_attention`.

## Attention lab

<div data-widget="attnlab"></div>

Things to try:

- **Turn the query.** The weight goes to whichever key points the same way as the query.
- **Stretch the query to 4,** or lower the temperature. The scores spread out and the weights
  become nearly one-hot. Shrink it to 0 and attention becomes a plain average.
- **Ask from "The".** With the mask on, the first token can only read itself, whatever its query.
  Turn the mask off and it reads the future.

## Why divide by √d<sub>k</sub>

Suppose the numbers in q and k are random with mean 0 and variance 1. Then q · k is a sum of
d<sub>k</sub> products, each with variance 1, so its variance is d<sub>k</sub> and its spread
(standard deviation) is √d<sub>k</sub>. With d<sub>k</sub> = 128 the raw scores spread over about
±11, and with d<sub>k</sub> = 4 over about ±2. Dividing by √d<sub>k</sub> brings the spread back to
about 1 whatever the head size.

Why care? A softmax over widely spread scores is nearly one-hot, and a one-hot softmax barely
passes a gradient back. Scores [2, 10, 3] give weights [0.000, 0.999, 0.001]. Divided by √64 = 8,
they give [0.206, 0.560, 0.234]: still a clear winner, but the losers still get a signal.

Two details: the divisor is √d<sub>k</sub>, the size of *one head*, not √d<sub>model</sub>,
because the dot product happens inside a head. And the temperature you set when sampling is the
same trick applied to the final logits.

## The causal mask

The mask is added to the scores *before* the softmax, as −∞ (or a very large negative number). Two
common bugs:

- **Multiplying the weights by 0 after the softmax.** The row then sums to less than 1, which
  quietly shrinks every output. Training still runs; the model is just worse.
- **A row with every entry masked.** Softmax then divides 0 by 0 and gives NaN. Use a large
  negative number instead of −∞, or make sure each token can always see itself.

Other masks in Part 1 are variations: padding masks hide filler tokens in a batch
([K02](02-build-a-kv-cache.md)), and sliding windows hide everything more than w tokens back
([K07](07-layers-and-windows.md)).

## Multi-head attention

One softmax row is one answer to "who matters to me?". A token often needs several at once: its
subject, the previous word, a name mentioned earlier. **Multi-head attention** runs h smaller
attentions side by side. It splits the d numbers of each query, key and value into h slices of
d<sub>h</sub> = d / h, attends within each slice, then concatenates the h outputs.

This costs nothing extra: the same d × d matrices, cut into pieces. With d = 4,096 and h = 32, each
head works on d<sub>h</sub> = 128 numbers and scales its scores by 1/√128. A final matrix
W<sub>O</sub> mixes the heads' outputs, so what head 3 finds can be written into the numbers that
head 17 reads in the next layer.

Every head has its own keys and values, and all of them are cached, so the cache grows with the
number of heads. [K05](05-mqa-gqa.md) shows how MQA and GQA let several query heads share one
key/value head, and [K06](06-mla.md) how MLA compresses them.

## The block around attention

Attention is half of a layer. A whole **transformer block**, as every current open model writes
it, is two lines:

```python
x = x + attention(norm1(x))   # talk: mix information across tokens
x = x + mlp(norm2(x))         # think: transform each token on its own
```

<figure class="ie-fig">
<svg viewBox="0 0 760 270" role="img" aria-label="A transformer block drawn as a horizontal line, the residual stream, running from x on the left to the next block on the right. The first branch leaves the stream, passes through RMSNorm and multi-head attention, and is added back at a plus sign. The second branch passes through RMSNorm and the MLP and is added back at a second plus sign.">
<text x="20" y="196" class="t-b">x</text>
<text x="20" y="214" class="t-sm">(T × d)</text>
<line x1="60" y1="200" x2="738" y2="200" class="ln" style="stroke-width:3"/>
<polygon points="738,194 750,200 738,206" class="f-ink2"/>
<text x="400" y="232" text-anchor="middle" class="t-sm">residual stream: width d, never overwritten, only added to</text>
<line x1="110" y1="200" x2="110" y2="80" class="ln"/>
<line x1="110" y1="80" x2="125" y2="80" class="ln"/>
<rect x="125" y="60" width="90" height="40" rx="4" class="box"/>
<text x="170" y="85" text-anchor="middle">RMSNorm</text>
<line x1="215" y1="80" x2="235" y2="80" class="ln"/>
<rect x="235" y="45" width="170" height="70" rx="4" class="compute"/>
<text x="320" y="72" text-anchor="middle" class="t-b">Multi-head attention</text>
<text x="320" y="92" text-anchor="middle" class="t-sm">mixes across tokens</text>
<text x="320" y="107" text-anchor="middle" class="t-sm">K and V go to the cache</text>
<line x1="405" y1="80" x2="425" y2="80" class="ln"/>
<line x1="425" y1="80" x2="425" y2="188" class="ln"/>
<circle cx="425" cy="200" r="11" class="box"/>
<text x="425" y="205" text-anchor="middle" class="t-b">+</text>
<line x1="465" y1="200" x2="465" y2="80" class="ln"/>
<line x1="465" y1="80" x2="480" y2="80" class="ln"/>
<rect x="480" y="60" width="90" height="40" rx="4" class="box"/>
<text x="525" y="85" text-anchor="middle">RMSNorm</text>
<line x1="570" y1="80" x2="585" y2="80" class="ln"/>
<rect x="585" y="45" width="110" height="70" rx="4" class="memory"/>
<text x="640" y="72" text-anchor="middle" class="t-b">MLP</text>
<text x="640" y="92" text-anchor="middle" class="t-sm">per token,</text>
<text x="640" y="107" text-anchor="middle" class="t-sm">d → d_ff → d</text>
<line x1="695" y1="80" x2="710" y2="80" class="ln"/>
<line x1="710" y1="80" x2="710" y2="188" class="ln"/>
<circle cx="710" cy="200" r="11" class="box"/>
<text x="710" y="205" text-anchor="middle" class="t-b">+</text>
<text x="267" y="258" text-anchor="middle" class="t-mono">x + attn(norm(x))</text>
<text x="590" y="258" text-anchor="middle" class="t-mono">x + mlp(norm(x))</text>
</svg>
<figcaption><b>One pre-norm block.</b> Each branch reads a normalised copy of the stream and adds its result back. Only the attention branch looks at other tokens, and only it produces keys and values to cache.</figcaption>
</figure>

### The residual stream

The `x = x + ...` lines matter more than they look. The hidden state flows through the model like
a shared whiteboard: every block reads it and *adds* its contribution, and nothing overwrites it.
That gives the gradient a direct path from the loss to the first layer, which is why models with
100 layers train at all. It also means the final hidden state is literally a sum of every block's
contributions, which is what interpretability tools take apart.

### Normalisation

Each block adds to the stream, so its numbers grow with depth. A norm rescales the copy each branch
reads, so a block sees a vector of sensible size however deep it sits.

- **LayerNorm** subtracts the mean, divides by the standard deviation, then applies a learned scale
  and shift.
- **RMSNorm** only divides by the root-mean-square and applies a learned scale. It is cheaper and
  works as well, so Llama, Qwen, Mistral and Gemma use it.
- **Pre-norm** (`x + f(norm(x))`, every current model) keeps the stream itself un-normalised, so
  deep stacks train stably. The original 2017 **post-norm** (`norm(x + f(x))`) is harder to train
  past a dozen or so layers. Pre-norm models add one final norm before the head.

### The MLP

The MLP widens each token's vector, applies a non-linearity, and narrows it again:
d → d<sub>ff</sub> → d, with d<sub>ff</sub> = 4d in the classic design. It never looks at other
tokens. A useful picture: the first matrix holds pattern detectors, the second what to write back
when a pattern fires. Much of a model's factual knowledge seems to live here.

It is also where most of the parameters are. Per layer, with no biases:

| Part | Parameters | d = 4,096 |
|---|---|---|
| Attention: W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub>, W<sub>O</sub> | 4d² | 67,108,864 |
| MLP, 4d wide: two matrices | 8d² | 134,217,728 |
| One layer | 12d² | 201,326,592 |

The MLP holds two thirds of each layer. Current models use **SwiGLU**, a gated MLP with three
matrices, and shrink d<sub>ff</sub> to about 8d/3 so it costs the same as the classic one. For
d = 4,096, 8d/3 ≈ 10,923, rounded up to a multiple of 256 that is 11,008: Llama 2 7B's hidden
size. Llama 3 8B widens it to 14,336 and uses GQA-8 attention, so one of its layers holds
41,943,040 attention and 176,160,768 MLP parameters. Add 32 layers, the norms, and separate input
and output embedding tables, and you get 8,030,261,248 parameters: the "8B".

## From hidden state to the next token

After the last block, a final norm and the **LM head** (a d × V matrix, often the embedding table
reused) turn each position's hidden state into V **logits**, one score per vocabulary entry.
Softmax turns the last position's logits into probabilities, and a sampler picks the next token:
greedy takes the top one, temperature sharpens or flattens the distribution, and top-k and top-p
cut off the unlikely tail ([Glossary](glossary.md#tokens-and-attention)).

During training every position predicts its own next token, so one pass over a T-token sequence
gives T training signals, all in parallel thanks to the causal mask. During generation only the
last position matters, and the model runs once per new token. That loop is where the KV cache
comes in.

## Where the cost goes

For T tokens through one layer of width d, counting multiply-adds:

| Work | Multiply-adds | Grows with |
|---|---|---|
| Q, K, V, O projections | 4 T d² | T |
| MLP, 4d wide | 8 T d² | T |
| Scores QK<sup>⊤</sup> and the mix AV | 2 T² d | T² |

Attention's T² term only catches up with the rest when 2T²d = 12Td², that is T = 6d. For
d = 4,096 that is 24,576 tokens, or 49,152 if you count only the pairs the causal mask allows. So
for short prompts the matrices, not the T² term, dominate the arithmetic. The T² term's real
damage is memory: a naive implementation stores the whole T × T score matrix.
[FlashAttention](../../sessions/09_pytorch_sdpa.md) computes exactly the same result without ever
storing it.

During generation the picture flips. Each step processes *one* new token, so the arithmetic is
small, but the step must read every weight and every cached key and value from GPU memory.
[K04](04-why-decode-is-memory-bound.md) shows why that makes decoding limited by memory bandwidth,
not by arithmetic.

## Where the KV cache comes from

Generate one token at a time and look at what each step needs. To produce token T + 1, the newest
token's query must be compared with the keys of all T + 1 tokens and must mix their values.

- **Old keys and values never change.** Token j's key in layer ℓ depends only on tokens 0 to j,
  because the causal mask stops anything later from flowing into it. Appending new tokens cannot
  change it, so recomputing it every step is pure waste. Keep it.
- **Old queries are never needed again.** A query is only used to compute its own token's output,
  and the past outputs are done. So there is a K cache and a V cache, and no Q cache.

| | Prefill (the prompt) | Decode (each new token) |
|---|---|---|
| Tokens fed in | All T at once | 1 |
| Queries | T | 1 |
| Keys and values | T, computed and written to the cache | 1 new, plus T read from the cache |
| Score matrix per head | T × T, causal mask needed | 1 × (T + 1), no mask needed: the new token is last |
| Limited by | Arithmetic | Memory bandwidth |

Caching is exact. It changes how much work is done, never the result: generation with and
without the cache produces the same tokens. If they differ, the usual culprit is a position bug,
such as rotating the new key with RoPE at position 0 instead of position T.

The cost is memory, one key and one value per token, per layer, per key/value head:

$$
\text{KV bytes per token} = 2 \times L \times H_{kv} \times d_h \times \text{bytes per number}
$$

That formula and its consequences are the rest of Part 1, starting with
[K01](01-decoding-without-a-cache.md) (what happens with no cache) and
[K02](02-build-a-kv-cache.md) (building one).

## The code, in this repository

The model that K01 and K02 use, `inference_lab.kvcache.TinyGPT`, is a complete pre-norm
transformer. Its block is the two-line recipe above, with the cache wired in (comments added here):

```python
class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)       # W_Q, W_K, W_V in one matrix
        self.proj = nn.Linear(d, d, bias=False)          # W_O
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, layer, cache):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)  # norm, then project
        q, k, v = (z.view(b, t, self.h, self.dh).transpose(1, 2) for z in (q, k, v))  # split heads
        if cache is not None:
            k, v = cache.update(layer, k, v)              # append new K, V; get all of them back
        s = k.shape[2]
        mask = torch.ones(t, s, dtype=torch.bool, device=x.device).tril(diagonal=s - t)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))  # merge heads, W_O, residual add
        return x + self.mlp(self.ln2(x))                       # second branch
```

Two lines to read twice. `view(b, t, h, dh).transpose(1, 2)` splits each token's d numbers into h
heads. Viewing straight to `(b, h, t, dh)` would run without error and silently mix tokens across
heads. And `cache.update` is the whole KV cache: the new keys and values go in, all keys and values
so far come out.

The hand-sized functions behind the worked example are in
`src/inference_lab/transformer_basics.py`.

## Check yourself

??? question "In the worked example, remove the mask. What weights does \"flies\" get?"
    Its scaled scores are [0, 2, 2], so the weights are [1, e², e²] / (1 + 2e²) =
    **[0.063, 0.468, 0.468]**. Without the mask it would take almost half its content from "fast",
    which comes after it.

??? question "Why is there a K cache and a V cache but no Q cache?"
    Past keys and values are read again by every later query, and they never change because the
    causal mask keeps later tokens out of them. A query is used once, to compute its own token's
    output, and is never needed again.

??? question "A colleague applies the mask as softmax(S) * mask. The model trains. What is wrong?"
    The masked weights are removed *after* normalisation, so each row sums to less than 1 and every
    output is scaled down by a different amount. Add −∞ (or a large negative number) to the scores
    *before* the softmax so each row is still a proper distribution.

??? question "A model has d = 4,096 and 32 heads. What does attention divide its scores by?"
    √d<sub>h</sub> = √128 ≈ 11.3, not √4,096 = 64. The dot product happens inside one head of 128
    numbers.

??? question "One layer, d = 4,096, MHA and a 4d MLP. How many parameters, and which part holds most?"
    12d² = **201,326,592**. The MLP's 8d² is two thirds of it; attention's 4d² is one third.

??? question "For d = 4,096 and no mask, how long must the input be before the T² attention arithmetic matches the rest of the layer?"
    T = 6d = **24,576 tokens** (2T²d = 12Td²). Below that, the projections and the MLP do more
    arithmetic than the attention scores.

## Takeaways

- A transformer is a stack of blocks: **attention** moves information between tokens, the **MLP**
  transforms each token alone, and both add their results to the **residual stream**.
- Attention compares each query with every visible key, scales by 1/√d<sub>k</sub>, masks the
  future with −∞, applies softmax, and mixes the values with the resulting weights.
- **Multi-head** attention cuts the same matrices into h slices so a token can attend to several
  things at once, at no extra cost.
- During generation, past **keys and values never change** and past queries are never reused.
  Storing the keys and values is the KV cache, and it is exact.
- The cache costs 2 × L × H<sub>kv</sub> × d<sub>h</sub> × bytes per token. Every module in Part 1
  is about paying, shrinking or moving that bill.

<div data-widget="checkpoint" data-module="K00"></div>

## Go deeper

- [Deep-dive explanation, Part A](../explanation.md#part-a-from-tokens-to-the-kv-cache): the same
  ground with more on special tokens, padding and generation.
- [RoPE by hand](../rope_by_hand.md) and [MLA by hand](../mla_by_hand.md): positions, and
  compressing the cache, worked with numbers.
- [Interview questions](../interview_questions.md): practise explaining all of this aloud.
