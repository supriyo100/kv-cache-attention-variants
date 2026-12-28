---
title: "K01 · Decoding without a cache"
description: >-
  Generate text one token at a time with no KV cache, count the key and value rows you recompute,
  and see why a causal mask makes almost all of that work redundant.
---

# K01 · Decoding without a cache

<p class="lede">A model writes one token, then reads everything again to write the next one. With no cache, every step recomputes keys and values it already computed on the step before. You will count exactly how much of the work is a repeat.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/decode_cache.webm" poster="../../assets/video/decode_cache.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: six decode steps after a four-token prompt. Without a cache each step recomputes every row so far, 39 rows in total, 30 of them repeats; with a cache each step adds one row, 9 in total."></video>
<figcaption><b>The same rows, again and again.</b> Without a cache every step recomputes the key and value of every position so far (<span class="k-compute">teal</span>), so the rows pile up as a triangle and <span class="k-waste">30 of the 39</span> are repeats. With a cache each step <span class="k-memory">reads</span> the stored rows and computes one new one: 9 in total. You will count these rows by hand below. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K01"></div>

<span id="before-you-start"></span>

!!! info "Before you start: tokens, embeddings, and what Q, K and V do"
    Skip this box if the words are familiar. Every term is also in the [Glossary](glossary.md).

    **Token, id, embedding.** The tokenizer cuts text into tokens and replaces each one with its
    integer id in the vocabulary. The id picks one row of the embedding table E, which has one
    row per vocabulary entry and d<sub>model</sub> columns. Stack the rows for a prompt and you
    get x, of shape (tokens × d<sub>model</sub>); with a batch, (batch × tokens × d<sub>model</sub>).
    The figure below does it for 3 tokens with d<sub>model</sub> = 4.

    **Query, key, value.** In every layer each token's hidden state is projected three ways. The
    *query* is what this token is looking for. The *key* is the label it offers to others. The
    *value* is the content it hands over when another token's query matches its key.

    **Scaled dot-product attention.** Each query is compared with every key it may see, the
    scores are scaled and masked, softmax turns them into weights, and the weights mix the values:

    $$
    \text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right) V .
    $$

    The mask M is added *before* the softmax (−∞ hides a key). V multiplies *after* it: writing
    the V inside the softmax is a common slip. The keys and values are what a KV cache stores.

    **Special tokens.** A few ids are not text:

    | Token | What it does |
    |---|---|
    | BOS (begin of sequence) | Starts the sequence. Every query can attend to it, which gives attention a stable first anchor (the "sink" of [K07](07-layers-and-windows.md)). |
    | EOS (end of sequence) | Generating it stops the loop, as does a token limit. |
    | PAD (padding) | Fills short rows of a batch. It is masked out, so no query attends to it ([K02](02-build-a-kv-cache.md#the-mechanism) shows left padding). |

    The long version, with a hand-worked attention example and the block around it, is
    [How attention and the transformer work](00-attention-and-transformers.md); the
    [Deep dive A1 to A3](../explanation.md#a1-tokens-and-embeddings) covers the same ground in prose.

<figure class="ie-fig">
<svg viewBox="0 0 720 220" role="img" aria-label="Three tokens, Time, flies and fast, become ids 412, 1097 and 3051. Each id selects one row of the embedding table E. The three rows, each of 4 numbers, stack into x, a 3 by 4 matrix.">
<text x="60" y="22" text-anchor="middle" class="t-b">text</text>
<text x="190" y="22" text-anchor="middle" class="t-b">token ids</text>
<text x="382" y="22" text-anchor="middle" class="t-b">embedding table E (V × 4)</text>
<text x="610" y="22" text-anchor="middle" class="t-b">x (3 × 4)</text>
<rect x="15" y="52" width="90" height="30" rx="4" class="box"/><text x="60" y="72" text-anchor="middle">"Time"</text>
<rect x="15" y="96" width="90" height="30" rx="4" class="box"/><text x="60" y="116" text-anchor="middle">" flies"</text>
<rect x="15" y="140" width="90" height="30" rx="4" class="box"/><text x="60" y="160" text-anchor="middle">" fast"</text>
<line x1="108" y1="67" x2="150" y2="67" class="ln"/><polygon points="150,62 159,67 150,72" class="f-ink2"/>
<line x1="108" y1="111" x2="150" y2="111" class="ln"/><polygon points="150,106 159,111 150,116" class="f-ink2"/>
<line x1="108" y1="155" x2="150" y2="155" class="ln"/><polygon points="150,150 159,155 150,160" class="f-ink2"/>
<rect x="162" y="52" width="56" height="30" rx="4" class="compute"/><text x="190" y="72" text-anchor="middle" class="t-mono">412</text>
<rect x="162" y="96" width="56" height="30" rx="4" class="compute"/><text x="190" y="116" text-anchor="middle" class="t-mono">1097</text>
<rect x="162" y="140" width="56" height="30" rx="4" class="compute"/><text x="190" y="160" text-anchor="middle" class="t-mono">3051</text>
<line x1="221" y1="67" x2="262" y2="76" class="ln"/><polygon points="261,71 272,78 259,81" class="f-ink2"/>
<line x1="221" y1="111" x2="262" y2="111" class="ln"/><polygon points="262,106 271,111 262,116" class="f-ink2"/>
<line x1="221" y1="155" x2="262" y2="147" class="ln"/><polygon points="259,142 272,145 261,152" class="f-ink2"/>
<text x="296" y="49" text-anchor="end" class="t-sm">0</text><rect x="302" y="38" width="160" height="14" class="free"/>
<text x="296" y="65" text-anchor="end" class="t-sm">⋮</text><rect x="302" y="54" width="160" height="14" class="free"/>
<rect x="302" y="70" width="160" height="16" class="memory"/><text x="382" y="82" text-anchor="middle" class="t-mono">0.2  −0.1  0.5  0.3</text>
<text x="296" y="99" text-anchor="end" class="t-sm">⋮</text><rect x="302" y="88" width="160" height="14" class="free"/>
<rect x="302" y="104" width="160" height="16" class="memory"/><text x="382" y="116" text-anchor="middle" class="t-mono">0.7  0.0  −0.4  0.1</text>
<text x="296" y="133" text-anchor="end" class="t-sm">⋮</text><rect x="302" y="122" width="160" height="14" class="free"/>
<rect x="302" y="138" width="160" height="16" class="memory"/><text x="382" y="150" text-anchor="middle" class="t-mono">−0.3  0.6  0.2  0.8</text>
<text x="296" y="167" text-anchor="end" class="t-sm">⋮</text><rect x="302" y="156" width="160" height="14" class="free"/>
<text x="296" y="183" text-anchor="end" class="t-sm">V−1</text><rect x="302" y="172" width="160" height="14" class="free"/>
<text x="468" y="82" class="t-sm">row 412</text><text x="468" y="116" class="t-sm">row 1097</text><text x="468" y="150" class="t-sm">row 3051</text>
<line x1="520" y1="111" x2="530" y2="111" class="ln"/><polygon points="530,106 539,111 530,116" class="f-ink2"/>
<rect x="542" y="62" width="136" height="98" rx="4" class="box"/>
<text x="610" y="86" text-anchor="middle" class="t-mono">0.2  −0.1  0.5  0.3</text>
<text x="610" y="116" text-anchor="middle" class="t-mono">0.7  0.0  −0.4  0.1</text>
<text x="610" y="146" text-anchor="middle" class="t-mono">−0.3  0.6  0.2  0.8</text>
<text x="360" y="210" text-anchor="middle" class="t-sm">A lookup, not a multiplication: the id is a row number. Each layer then projects every row of x to a query, a key and a value.</text>
</svg>
<figcaption><b>From text to x.</b> Toy ids and numbers; a real model has a vocabulary V of tens
of thousands of tokens and d<sub>model</sub> in the thousands. The <span class="k-memory">selected
rows</span> are all the model ever sees of the text.</figcaption>
</figure>

## The question

You send a 1,000-token prompt and ask for a 1,000-token answer. Without a KV cache, how much of
the key and value work is repeated? It matters because that repeated work is latency on the
first token and on every later one, and GPU hours on your bill.

## Intuition first

Picture writing an essay with a strange rule. Before each new word, you must re-read the whole
essay from the start. The essay never changes behind you, but you re-read it anyway.

That is decoding without a cache. The model is *autoregressive*: it produces one token, appends
it to the input, and runs again. Raschka's ch04 example makes it concrete. The prompt "Time
flies" produces "fast". The next step runs on "Time flies fast". The keys and values of "Time"
and "flies" come out exactly as they did one step earlier.

Why exactly the same? Because of the causal mask. Token *j* may only attend to tokens at
positions up to *j*. So the hidden state at position *j*, and the key and value made from it,
depend only on tokens 1..*j*. Appending a token at the end cannot reach back and change them.
[Step 4 of the path](../../path/04-kv-cache.md#why-caching-is-valid) proves this by induction over
layers. The survey by Xu, Khaira and Singh draws the same picture in its Fig. 1: the new token
attends to all prior tokens, whose keys and values would otherwise be rebuilt every step.

[D02 · Naive vs cached decode, step by step](../../assets/diagrams/D02_naive_vs_cached_decode.html){ .diagram }

The same story as a sketch. On top, each step recomputes every earlier token; below, prefill fills
the cache once and decode reads it:

![Recomputing everything each step, against prefill, a KV cache and one-token decode steps](../../assets/excalidraw/panels/explain/02.svg){ .xpanel }

## Work it by hand

Take a prompt of P = 4 tokens and generate N = 6 new ones. Count *rows*: one row is the key and
value of one position in one layer.

Without a cache, step *i* feeds the whole sequence so far:

| Step | Tokens fed | K/V rows computed |
|---|---|---|
| 1 | 4 prompt tokens | 4 |
| 2 | 4 + 1 generated | 5 |
| 3 | 4 + 2 | 6 |
| 4 | 4 + 3 | 7 |
| 5 | 4 + 4 | 8 |
| 6 | 4 + 5 | 9 |
| **Total** | | **39** |

With a cache, step 1 is *prefill*: 4 rows. Each later step feeds only the one new token: 5 steps
of 1 row. That is 4 + 5 = **9** rows. The sixth generated token is never fed back in, because
you stop once you have it.

Now scale up. P = 1,000 and N = 1,000. The table's sum becomes
1,000 · 1,000 + 1,000 · 999 / 2 = **1,499,500** rows. The cached count is 1,000 + 999 =
**1,999** rows. The ratio is about **750×**. Almost all of the work without a cache is a repeat.

## The mechanism

Step *i* (counting from 0) feeds P + *i* tokens. Summing over N steps:

$$
\text{rows}_{\text{no cache}} = \sum_{i=0}^{N-1} (P + i) = N P + \frac{N(N-1)}{2},
\qquad
\text{rows}_{\text{cache}} = P + (N - 1).
$$

Rows are only part of the story. With no cache, step *i* also runs the *queries* of all P + *i*
positions against each other, so the attention scores alone cost O(*n*²) in the current length
*n*. Summed over the generation, that is O(*n*³). With a cache, step *i* computes one query
against *n* cached keys: O(*n*) per step, O(*n*²) in total. The projections and the MLP shrink
the same way, from every position per step to one.

Note what the cache does *not* remove. Every decode step still *reads* all the past keys and
values from memory. The work moves from computing to loading. [K04](04-why-decode-is-memory-bound.md)
shows that this load, not the arithmetic, then sets your speed.

Count both kinds of work yourself. With a one-token prompt (P = 1), the rows without a cache are
1 + 2 + … + N = N(N + 1)/2: for N = 8, 32, 128 and 256 that is 36, 528, 8,256 and 32,896. With a
cache they are just N. But the third bar does not shrink: the newest query still reads every
past key, so attention reads stay at N(N + 1)/2 either way.

<div data-widget="naive-vs-cached"></div>

The widget counts work, not time. The wall-clock times of a real naive decoder, which grow with
the same N(N + 1)/2 shape, are measured in
[Session 1 · Naive decoding](../../sessions/01_naive_decoding.md).

## Build it

The tested code is [`src/inference_lab/kvcache.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kvcache.py).
Without a cache, `generate` is three lines of real work:

```python
for _ in range(new_tokens):
    nxt = model(idx)[:, -1].argmax(-1, keepdim=True)   # run the WHOLE sequence again
    idx = torch.cat([idx, nxt], dim=1)                  # append one token
```

`TinyGPT` counts the rows it computes in `model.kv_rows`, so the saving is measured rather than
claimed. Run the module:

```text
$ uv run python -m inference_lab.kvcache
identical: True | rows without cache: 39 | with cache: 9
```

Those are the 39 and 9 from the table. `tests/test_kvcache.py` pins both, along with the
1,499,500 and 1,999 of the long answer. For a timing view of the same blow-up, see
[Session 1 · Naive decoding](../../sessions/01_naive_decoding.md).

## In production

No serving engine decodes without a KV cache. Kiely (*Inference Engineering*, §5.3) notes that
caching within each request is on by default in every engine, because recomputing the whole
sequence for every new token would make generation far too slow. The cache is built during prefill, then read and extended at each decode step
([Prefill and decode](../../path/02-prefill-and-decode.md) covers the two phases).

So the production question is never "cache or not". It is what the cache costs instead. You
traded recomputation for memory. The next three modules measure that memory: how to build it
([K02](02-build-a-kv-cache.md)), how big it gets ([K03](03-kv-memory-math.md)), and why reading it
limits decode speed ([K04](04-why-decode-is-memory-bound.md)).

## Where research is going

Nothing to file yet: the cache itself is settled practice. What is open is whether you need a
*growing* cache at all. Linear attention and state-space layers replace it with a fixed-size
state, at a price in recall. [K08 · Replace the cache with a state](08-state-instead-of-cache.md) is where that thread picks up, and the research cards start at
[linear attention](../../sota/new-attention.md#linear-attention).

## Check yourself

??? question "P = 10, N = 5. How many K/V rows per layer with and without a cache?"
    Without: N·P + N(N−1)/2 = 5 · 10 + 5 · 4 / 2 = 50 + 10 = **60**.
    With: P + N − 1 = 10 + 4 = **14**.

??? question "Why can't a bidirectional encoder (BERT-style) reuse keys and values this way?"
    In a bidirectional model every position attends to every other position, including later
    ones. Appending a token changes the hidden state, and so the key and value, of every earlier
    position. The property the cache relies on, that position *j* depends only on tokens 1..*j*,
    is gone. Editing an earlier token breaks a decoder cache for the same reason, from that
    position onward.

??? question "Judgement: when could recomputing beat caching?"
    When the model and the sequence are tiny. Raschka reports that his cache speeds up a 124M
    model on a CPU but the gain disappears on CUDA: device transfers and launch overhead dwarf the
    saved work. At serving scale the cache always wins for decode. The trade-off comes back later
    in a different form: is it cheaper to recompute a cached prefix or to load it from a slower
    tier? That is the recompute-versus-load question of [K15](15-offloading-and-tiers.md); the research cards are in
    [Hybrid memory](../../sota/hybrid-memory.md).

??? question "Your colleague says the cache makes decode O(1) per step. What is wrong?"
    The cache makes the *new* computation per step constant in the projections and MLP. But
    attention still compares one query with all *n* cached keys and reads all *n* values. That
    is O(*n*) per step in compute and, more importantly, in bytes read from memory.

Practice: [Q1 · Why do we need a KV cache at all?](../interview_questions.md#q1-easy-why-do-we-need-a-kv-cache-at-all)

## Takeaways

- Under a causal mask, the key and value of position *j* depend only on tokens 1..*j*, so they never change once computed.
- Without a cache you compute N·P + N(N−1)/2 K/V rows per layer; with one, P + N − 1. For 1,000 in and 1,000 out that is about 750× fewer.
- Total attention work drops from O(*n*³) to O(*n*²) over a generation.
- The cache does not remove the cost of past tokens. It turns recomputation into memory reads.

<div data-widget="checkpoint" data-module="K01"></div>
