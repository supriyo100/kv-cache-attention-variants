---
title: "K02 · Build a KV cache from scratch"
description: >-
  Add a KV cache to a tiny GPT: prefill once, feed one token per step, preallocate with a
  position pointer, and prove with four tests that the cache changes the cost but never the output.
---

# K02 · Build a KV cache from scratch

<p class="lede">A KV cache is about thirty lines of code. Getting it subtly wrong is easy, and it rarely crashes: it just writes slightly different text. You will build one, then learn how to prove it is right.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/decode_cache.webm" poster="../../assets/video/decode_cache.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: six decode steps after a four-token prompt. Without a cache each step recomputes every row so far, 39 rows in total, 30 of them repeats; with a cache each step adds one row, 9 in total."></video>
<figcaption><b>What you are going to build.</b> On the left, K01's decoder without a cache. On the right, step 1 (prefill) writes 4 rows, and every later step writes one row at the end and <span class="k-memory">reads the rest from the cache</span>. The positions and the mask explained below are what keep those reused rows correct. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K02"></div>

## The question

How do you add a cache to a decoder so that the output stays *exactly* the same, and how do you
know you got it right? A cache bug in production does not throw. It shows up as quality drift
nobody can explain.

## Intuition first

[K01](01-decoding-without-a-cache.md) showed that past keys and values never change. So keep
them. The cache is a notebook per layer. Each forward pass writes the new tokens' keys and
values at the end, then attention reads the whole notebook.

Two things must stay in step with the notebook. First, the *position* of each new token: the
model must know token 5 is token 5, not token 0. Second, the *mask*: a query must see all the
keys before it, including the ones that came from the notebook. Forget either, and the model
still runs. It just sees a different sequence from the one you meant.

## Work it by hand

Use the prompt `[1, 2, 3, 4]` and track three things: the pointer `cache.pos`, the positions fed
to the position embedding, and the attention mask.

**Prefill.** You feed t = 4 tokens. The cache holds s = 4 keys after the update. Positions are
`arange(pos, pos + t)` = `arange(0, 4)` = 0, 1, 2, 3. The mask is
`ones(t, s).tril(diagonal = s − t)` = `tril(diagonal = 0)`, the ordinary causal triangle:

```text
          key 0  1  2  3
query 0       1  0  0  0
query 1       1  1  0  0
query 2       1  1  1  0
query 3       1  1  1  1
```

Afterwards `cache.pos` = 4.

<figure class="ie-fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Two 5 by 5 boolean masks. Left: torch.triu with diagonal 1 is True above the diagonal, the future keys; it is used with masked_fill, where True means hide. Right: torch.tril is True on and below the diagonal, the keys a query may see; it is passed to scaled_dot_product_attention as attn_mask, where True means allow.">
<text x="145" y="22" text-anchor="middle" class="t-b">triu(ones(5, 5), diagonal=1)</text>
<text x="145" y="42" text-anchor="middle" class="t-sm">True = a future key: HIDE it</text>
<text x="505" y="22" text-anchor="middle" class="t-b">tril(ones(5, 5))   (diagonal=0)</text>
<text x="505" y="42" text-anchor="middle" class="t-sm">True = a key this query may see: ALLOW it</text>
<text x="85" y="62" text-anchor="middle" class="t-sm">k0</text>
<text x="115" y="62" text-anchor="middle" class="t-sm">k1</text>
<text x="145" y="62" text-anchor="middle" class="t-sm">k2</text>
<text x="175" y="62" text-anchor="middle" class="t-sm">k3</text>
<text x="205" y="62" text-anchor="middle" class="t-sm">k4</text>
<text x="62" y="90" text-anchor="end" class="t-sm">q0</text>
<rect x="70" y="70" width="30" height="30" class="free"/><text x="85" y="90" text-anchor="middle" class="t-mono">F</text>
<rect x="100" y="70" width="30" height="30" class="waste"/><text x="115" y="90" text-anchor="middle" class="t-mono">T</text>
<rect x="130" y="70" width="30" height="30" class="waste"/><text x="145" y="90" text-anchor="middle" class="t-mono">T</text>
<rect x="160" y="70" width="30" height="30" class="waste"/><text x="175" y="90" text-anchor="middle" class="t-mono">T</text>
<rect x="190" y="70" width="30" height="30" class="waste"/><text x="205" y="90" text-anchor="middle" class="t-mono">T</text>
<text x="62" y="120" text-anchor="end" class="t-sm">q1</text>
<rect x="70" y="100" width="30" height="30" class="free"/><text x="85" y="120" text-anchor="middle" class="t-mono">F</text>
<rect x="100" y="100" width="30" height="30" class="free"/><text x="115" y="120" text-anchor="middle" class="t-mono">F</text>
<rect x="130" y="100" width="30" height="30" class="waste"/><text x="145" y="120" text-anchor="middle" class="t-mono">T</text>
<rect x="160" y="100" width="30" height="30" class="waste"/><text x="175" y="120" text-anchor="middle" class="t-mono">T</text>
<rect x="190" y="100" width="30" height="30" class="waste"/><text x="205" y="120" text-anchor="middle" class="t-mono">T</text>
<text x="62" y="150" text-anchor="end" class="t-sm">q2</text>
<rect x="70" y="130" width="30" height="30" class="free"/><text x="85" y="150" text-anchor="middle" class="t-mono">F</text>
<rect x="100" y="130" width="30" height="30" class="free"/><text x="115" y="150" text-anchor="middle" class="t-mono">F</text>
<rect x="130" y="130" width="30" height="30" class="free"/><text x="145" y="150" text-anchor="middle" class="t-mono">F</text>
<rect x="160" y="130" width="30" height="30" class="waste"/><text x="175" y="150" text-anchor="middle" class="t-mono">T</text>
<rect x="190" y="130" width="30" height="30" class="waste"/><text x="205" y="150" text-anchor="middle" class="t-mono">T</text>
<text x="62" y="180" text-anchor="end" class="t-sm">q3</text>
<rect x="70" y="160" width="30" height="30" class="free"/><text x="85" y="180" text-anchor="middle" class="t-mono">F</text>
<rect x="100" y="160" width="30" height="30" class="free"/><text x="115" y="180" text-anchor="middle" class="t-mono">F</text>
<rect x="130" y="160" width="30" height="30" class="free"/><text x="145" y="180" text-anchor="middle" class="t-mono">F</text>
<rect x="160" y="160" width="30" height="30" class="free"/><text x="175" y="180" text-anchor="middle" class="t-mono">F</text>
<rect x="190" y="160" width="30" height="30" class="waste"/><text x="205" y="180" text-anchor="middle" class="t-mono">T</text>
<text x="62" y="210" text-anchor="end" class="t-sm">q4</text>
<rect x="70" y="190" width="30" height="30" class="free"/><text x="85" y="210" text-anchor="middle" class="t-mono">F</text>
<rect x="100" y="190" width="30" height="30" class="free"/><text x="115" y="210" text-anchor="middle" class="t-mono">F</text>
<rect x="130" y="190" width="30" height="30" class="free"/><text x="145" y="210" text-anchor="middle" class="t-mono">F</text>
<rect x="160" y="190" width="30" height="30" class="free"/><text x="175" y="210" text-anchor="middle" class="t-mono">F</text>
<rect x="190" y="190" width="30" height="30" class="free"/><text x="205" y="210" text-anchor="middle" class="t-mono">F</text>
<text x="445" y="62" text-anchor="middle" class="t-sm">k0</text>
<text x="475" y="62" text-anchor="middle" class="t-sm">k1</text>
<text x="505" y="62" text-anchor="middle" class="t-sm">k2</text>
<text x="535" y="62" text-anchor="middle" class="t-sm">k3</text>
<text x="565" y="62" text-anchor="middle" class="t-sm">k4</text>
<text x="422" y="90" text-anchor="end" class="t-sm">q0</text>
<rect x="430" y="70" width="30" height="30" class="compute"/><text x="445" y="90" text-anchor="middle" class="t-mono">T</text>
<rect x="460" y="70" width="30" height="30" class="free"/><text x="475" y="90" text-anchor="middle" class="t-mono">F</text>
<rect x="490" y="70" width="30" height="30" class="free"/><text x="505" y="90" text-anchor="middle" class="t-mono">F</text>
<rect x="520" y="70" width="30" height="30" class="free"/><text x="535" y="90" text-anchor="middle" class="t-mono">F</text>
<rect x="550" y="70" width="30" height="30" class="free"/><text x="565" y="90" text-anchor="middle" class="t-mono">F</text>
<text x="422" y="120" text-anchor="end" class="t-sm">q1</text>
<rect x="430" y="100" width="30" height="30" class="compute"/><text x="445" y="120" text-anchor="middle" class="t-mono">T</text>
<rect x="460" y="100" width="30" height="30" class="compute"/><text x="475" y="120" text-anchor="middle" class="t-mono">T</text>
<rect x="490" y="100" width="30" height="30" class="free"/><text x="505" y="120" text-anchor="middle" class="t-mono">F</text>
<rect x="520" y="100" width="30" height="30" class="free"/><text x="535" y="120" text-anchor="middle" class="t-mono">F</text>
<rect x="550" y="100" width="30" height="30" class="free"/><text x="565" y="120" text-anchor="middle" class="t-mono">F</text>
<text x="422" y="150" text-anchor="end" class="t-sm">q2</text>
<rect x="430" y="130" width="30" height="30" class="compute"/><text x="445" y="150" text-anchor="middle" class="t-mono">T</text>
<rect x="460" y="130" width="30" height="30" class="compute"/><text x="475" y="150" text-anchor="middle" class="t-mono">T</text>
<rect x="490" y="130" width="30" height="30" class="compute"/><text x="505" y="150" text-anchor="middle" class="t-mono">T</text>
<rect x="520" y="130" width="30" height="30" class="free"/><text x="535" y="150" text-anchor="middle" class="t-mono">F</text>
<rect x="550" y="130" width="30" height="30" class="free"/><text x="565" y="150" text-anchor="middle" class="t-mono">F</text>
<text x="422" y="180" text-anchor="end" class="t-sm">q3</text>
<rect x="430" y="160" width="30" height="30" class="compute"/><text x="445" y="180" text-anchor="middle" class="t-mono">T</text>
<rect x="460" y="160" width="30" height="30" class="compute"/><text x="475" y="180" text-anchor="middle" class="t-mono">T</text>
<rect x="490" y="160" width="30" height="30" class="compute"/><text x="505" y="180" text-anchor="middle" class="t-mono">T</text>
<rect x="520" y="160" width="30" height="30" class="compute"/><text x="535" y="180" text-anchor="middle" class="t-mono">T</text>
<rect x="550" y="160" width="30" height="30" class="free"/><text x="565" y="180" text-anchor="middle" class="t-mono">F</text>
<text x="422" y="210" text-anchor="end" class="t-sm">q4</text>
<rect x="430" y="190" width="30" height="30" class="compute"/><text x="445" y="210" text-anchor="middle" class="t-mono">T</text>
<rect x="460" y="190" width="30" height="30" class="compute"/><text x="475" y="210" text-anchor="middle" class="t-mono">T</text>
<rect x="490" y="190" width="30" height="30" class="compute"/><text x="505" y="210" text-anchor="middle" class="t-mono">T</text>
<rect x="520" y="190" width="30" height="30" class="compute"/><text x="535" y="210" text-anchor="middle" class="t-mono">T</text>
<rect x="550" y="190" width="30" height="30" class="compute"/><text x="565" y="210" text-anchor="middle" class="t-mono">T</text>
<text x="145" y="246" text-anchor="middle" class="t-mono">scores.masked_fill(mask, -inf)</text>
<text x="145" y="264" text-anchor="middle" class="t-sm">True cells become −inf, softmax gives them 0</text>
<text x="505" y="246" text-anchor="middle" class="t-mono">sdpa(q, k, v, attn_mask=mask)</text>
<text x="505" y="264" text-anchor="middle" class="t-sm">True cells take part in attention</text>
<text x="360" y="292" text-anchor="middle" class="t-sm">Same causal rule, opposite polarity: one mask is the logical NOT of the other.</text>
</svg>
<figcaption><b>Two masks, one rule.</b> <code>triu(diagonal=1)</code> marks the <span
class="k-waste">hidden</span> future; <code>tril()</code> marks the <span
class="k-compute">allowed</span> past and present. Each cell T or F is one query-key pair.</figcaption>
</figure>

!!! warning "Mask polarity: True means opposite things in the two APIs"
    With `scores.masked_fill(mask, float("-inf"))`, a **True** cell is **hidden**, so you pass
    `triu(diagonal=1)`. With `F.scaled_dot_product_attention(q, k, v, attn_mask=mask)` and a
    boolean mask, a **True** cell is **allowed**, so you pass `tril()`, as this module's code does.
    Hand one API the other's mask and the model attends only to the future, with no error.
    `is_causal=True` avoids the question on a square prefill, but on a decode step (one query,
    many keys) PyTorch aligns it to the top-left corner and hides almost every key; that is why
    this cache builds the shifted `tril` explicitly.

**First decode step.** You feed t = 1 token. The cache now holds s = 5 keys. The position is
`arange(4, 5)` = 4. The mask is `ones(1, 5).tril(diagonal = 4)`, which is all ones: the newest
token may see every cached key.

```text
          key 0  1  2  3  4
query 4       1  1  1  1  1
```

Afterwards `cache.pos` = 5. Generating 6 tokens feeds the prompt once and 5 tokens after it, so
the pointer ends at 4 + 5 = 9.

Why diagonal s − t? Query *i* of the t new tokens sits at absolute position s − t + *i*. It may
see keys 0 to s − t + *i*. Shifting the diagonal by s − t says exactly that.

## The mechanism

A cached decoder makes two kinds of call.

1. **Prefill**: feed the whole prompt once. Every layer writes P keys and values and attends
   causally among them. The logits of the last position give the first new token. This code
   picks it greedily (`argmax`); temperature, top-k and top-p sample from the same logits instead
   ([the sampling table](../explanation.md#a5-autoregressive-generation)). None of them changes
   what is cached.
2. **Decode**: feed one token. Every layer writes one key and value at `pos`, then the single
   query attends over all `pos + 1` keys.

`generate` never feeds the final token. You stop as soon as you have it, so feeding it would
compute one row nobody reads. That is why the count in K01 is P + N − 1, not P + N.

Three bugs break caching silently. Each gives *different output*, not a crash:

| Bug | What the model sees | The test that catches it |
|---|---|---|
| Positions restart at 0 on each call | Every new token believes it is at position 0 | `test_cached_and_uncached_outputs_are_identical` |
| Mask not offset (`tril()` with diagonal 0) | The new token sees only key 0 | `test_one_decode_step_matches_a_full_forward` |
| No `reset()` between requests | Request 2 attends to request 1's keys, and its positions continue | `test_reset_makes_runs_repeatable_and_forgetting_it_does_not` |

A wrong mask may not even change the greedy tokens on a small model, because argmax hides small
logit errors. That is why one test compares *logits* with a tolerance, not just tokens.

For the missing reset, the tokens of the stale run may or may not differ from the clean run. The
positions prove the bug. A 4-token prompt with 4 new tokens leaves `cache.pos` at 4 + 3 = 7.
Run it again without `reset()` and the pointer ends at 7 + 7 = 14: the second request was
written after the first one.

!!! note "Sidebar: batching prompts of different lengths (left padding)"
    A batch is a rectangle, so shorter prompts are padded. For generation you pad on the
    **left**: then the last column holds a real token in every row, and `logits[:, -1]` is the
    next-token prediction for every row. Pad on the right and a short row's last column is a PAD.
    Two more things must follow the padding: an `attention_mask` that is 0 on the PADs, so no
    query attends to them, and position ids that start at 0 on the first *real* token,
    `position_ids = attention_mask.cumsum(-1) - 1`. The PADs get a dummy position; they are masked
    anyway. This repository's tests use one sequence at a time, so they need neither.

<figure class="ie-fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Two prompts in one batch. Row A, three tokens, is left-padded with two PADs; its attention mask is 0 0 1 1 1 and its position ids from the cumulative sum minus one are dummy, dummy, 0, 1, 2. Row B has five real tokens, mask all ones, positions 0 to 4. The last column, which the next-token logits are read from, is a real token in both rows.">
<text x="12" y="59" class="t-b">row A</text>
<text x="12" y="88" class="t-sm">attention_mask</text>
<text x="12" y="106" class="t-sm">cumsum − 1</text>
<text x="12" y="149" class="t-b">row B</text>
<text x="12" y="178" class="t-sm">attention_mask</text>
<text x="12" y="196" class="t-sm">cumsum − 1</text>
<rect x="150" y="40" width="86" height="28" rx="3" class="waste"/><text x="193" y="59" text-anchor="middle">PAD</text>
<rect x="240" y="40" width="86" height="28" rx="3" class="waste"/><text x="283" y="59" text-anchor="middle">PAD</text>
<rect x="330" y="40" width="86" height="28" rx="3" class="box"/><text x="373" y="59" text-anchor="middle">The</text>
<rect x="420" y="40" width="86" height="28" rx="3" class="box"/><text x="463" y="59" text-anchor="middle">cat</text>
<rect x="510" y="40" width="86" height="28" rx="3" class="box"/><text x="553" y="59" text-anchor="middle">sat</text>
<text x="193" y="88" text-anchor="middle" class="t-mono">0</text><text x="283" y="88" text-anchor="middle" class="t-mono">0</text><text x="373" y="88" text-anchor="middle" class="t-mono">1</text><text x="463" y="88" text-anchor="middle" class="t-mono">1</text><text x="553" y="88" text-anchor="middle" class="t-mono">1</text>
<text x="193" y="106" text-anchor="middle" class="t-mono">−1*</text><text x="283" y="106" text-anchor="middle" class="t-mono">−1*</text><text x="373" y="106" text-anchor="middle" class="t-mono">0</text><text x="463" y="106" text-anchor="middle" class="t-mono">1</text><text x="553" y="106" text-anchor="middle" class="t-mono">2</text>
<rect x="150" y="130" width="86" height="28" rx="3" class="box"/><text x="193" y="149" text-anchor="middle">A</text>
<rect x="240" y="130" width="86" height="28" rx="3" class="box"/><text x="283" y="149" text-anchor="middle">dog</text>
<rect x="330" y="130" width="86" height="28" rx="3" class="box"/><text x="373" y="149" text-anchor="middle">ran</text>
<rect x="420" y="130" width="86" height="28" rx="3" class="box"/><text x="463" y="149" text-anchor="middle">very</text>
<rect x="510" y="130" width="86" height="28" rx="3" class="box"/><text x="553" y="149" text-anchor="middle">fast</text>
<text x="193" y="178" text-anchor="middle" class="t-mono">1</text><text x="283" y="178" text-anchor="middle" class="t-mono">1</text><text x="373" y="178" text-anchor="middle" class="t-mono">1</text><text x="463" y="178" text-anchor="middle" class="t-mono">1</text><text x="553" y="178" text-anchor="middle" class="t-mono">1</text>
<text x="193" y="196" text-anchor="middle" class="t-mono">0</text><text x="283" y="196" text-anchor="middle" class="t-mono">1</text><text x="373" y="196" text-anchor="middle" class="t-mono">2</text><text x="463" y="196" text-anchor="middle" class="t-mono">3</text><text x="553" y="196" text-anchor="middle" class="t-mono">4</text>
<rect x="504" y="32" width="98" height="174" rx="5" class="ln-d"/>
<text x="610" y="59" class="t-sm">logits[:, -1]</text><text x="610" y="75" class="t-sm">read here: a</text><text x="610" y="91" class="t-sm">real token in</text><text x="610" y="107" class="t-sm">both rows</text>
<text x="360" y="236" text-anchor="middle" class="t-sm">* dummy positions on PADs; they are masked, so any value works (Hugging Face fills them with 1).</text>
</svg>
<figcaption><b>Left padding keeps the last column real.</b> Row A's first real token gets
position 0, exactly as if it had been sent alone, because positions come from the running count
of real tokens, not from the column index.</figcaption>
</figure>

## Build it

The code is [`src/inference_lab/kvcache.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kvcache.py).
Two caches share one interface: `update(layer, k, v)`, `advance(n)`, `reset()` and `pos`.

The simple one grows with `torch.cat`:

```python
def update(self, layer, k, v):            # ConcatCache; k, v: (batch, heads, new, d_h)
    if self.k[layer] is None:
        self.k[layer], self.v[layer] = k, v
    else:
        self.k[layer] = torch.cat([self.k[layer], k], dim=2)
        self.v[layer] = torch.cat([self.v[layer], v], dim=2)
    return self.k[layer], self.v[layer]
```

Every `torch.cat` allocates a new tensor and copies the old one. The static cache allocates
`max_len` slots once and writes at the pointer:

```python
def update(self, layer, k, v):            # StaticCache
    end = self.pos + k.shape[2]
    if end > self.max_len:
        raise ValueError(f"cache full: need {end} slots, max_len={self.max_len}")
    self.k[layer, :, :, self.pos:end] = k
    self.v[layer, :, :, self.pos:end] = v
    return self.k[layer, :, :, :end], self.v[layer, :, :, :end]
```

The attention block calls the cache between the projections and attention, then builds the
shifted mask:

```python
q, k, v = (z.view(b, t, self.h, self.dh).transpose(1, 2) for z in (q, k, v))
if cache is not None:
    k, v = cache.update(layer, k, v)
s = k.shape[2]
mask = torch.ones(t, s, dtype=torch.bool, device=x.device).tril(diagonal=s - t)
a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
```

The model advances the pointer once per forward pass, after all layers have written, and offsets
the position embedding by it: `self.pos(torch.arange(start, start + t))` with `start = cache.pos`.

TinyGPT adds a learned position embedding to x. Most current models use RoPE instead, which
rotates each query and key by its position inside attention. The cache then stores keys *after*
the rotation: a key rotated once for position n stays valid for every later query, so nothing in
the cache is re-rotated as decoding moves on. The pointer matters just as much, because it sets
the angle of each new key. [RoPE by hand](../rope_by_hand.md#what-this-means-for-the-kv-cache)
works through why.

**How to prove a cache is correct.** `tests/test_kvcache.py` is the proof, in four parts:

1. *Identical output.* Greedy decoding with no cache, with `ConcatCache` and with `StaticCache`
   gives the same tokens, compared with `torch.equal`. Not "close": equal. Identical output is
   the whole point of a cache.
2. *One step equals a full pass.* The logits of a decode step after a 4-token prefill match the
   last-position logits of a full 5-token forward pass, within 1e-5.
3. *Work is measured.* `kv_rows` equals the K01 formulas: 39 without a cache, 9 with one.
4. *Failure is loud and repeatable.* A static cache too small for the run raises
   `cache full: need 9 slots, max_len=8`. After `reset()` a rerun gives the same output and the
   pointer is back at 7; without it, the pointer reaches 14.

Run them:

```text
$ uv run pytest tests/test_kvcache.py -q
```

## In production

Hugging Face transformers uses the same split. Its default `DynamicCache` grows as generation
proceeds. `StaticCache` preallocates up to `max_cache_len` and is the one that works with
`torch.compile`, selected with `cache_implementation="static"`. The docs warn that a large fixed
size wastes slots on short sequences. (As read on 2026-10-11 from the transformers main-branch
docs, *Cache strategies*; the latest release on PyPI was 5.19.0.)

That warning is the production problem. A preallocated cache must reserve `max_len` for every
request, but most requests stop far short of it. Engines before 2023 lost most of their KV memory
this way. [K09](09-fragmentation-and-paging.md) measures the waste, and paging fixes it by allocating small blocks
on demand. [Fragmentation](../../path/06-fragmentation.md) has the full experiment.

The missing-reset bug has a production cousin too. An engine that reuses cache slots across
requests must free or reassign them exactly. Prefix caching ([K10](10-prefix-caching.md); see
[Prefix sharing](../../path/08-prefix-sharing.md)) shares slots on purpose, which is why it hashes the exact token prefix.

## Where research is going

The simplest way to bound a growing cache is to keep only the last *W* tokens and drop the rest,
a sliding window. Raschka suggests it as a tip. It works only if the model was trained for it, or
if you keep a few "sink" tokens at the start: [StreamingLLM](../../sota/eviction.md#streamingllm)
found that dropping the very first tokens is what breaks a naive window. Windows built into the
architecture come in K07; choosing which tokens to evict, beyond recency, comes in K12. Both are
open questions of *which* keys you can afford to forget.

## Check yourself

??? question "A StaticCache has max_len = 12. Prompt length 5. How many new tokens can you generate before it raises?"
    The cache stores the prompt (5) plus every *fed* token. Generating N tokens feeds N − 1 of
    them, so it needs 5 + N − 1 slots. 5 + N − 1 ≤ 12 gives N ≤ 8. Eight tokens fit; the ninth
    would need 13 slots.

??? question "Your cached and uncached outputs differ from the third generated token on. Prefill logits match. Where do you look first?"
    Prefill is correct, so the projections and the causal mask for t = s are fine. The bug lives
    in the decode path: the position offset (`arange(pos, pos + t)`) or the shifted mask
    (`diagonal = s − t`). Run the one-step test: a decode step must match the last row of a full
    forward pass.

??? question "Why does the model advance the pointer after all layers run, not inside each layer's update?"
    Every layer must write the new tokens at the same slots. If layer 0 advanced the pointer,
    layer 1 would write one slot further and attend over a gap. One advance per forward pass
    keeps all layers aligned.

??? question "Judgement: ConcatCache or StaticCache for a research notebook? For a server?"
    In a notebook, `ConcatCache` is simpler and the reallocation cost is invisible. In a server,
    you want a fixed memory footprint you can plan for and compile against, so preallocation
    wins. But a fixed `max_len` per request wastes memory, which is why real servers page the
    cache instead.

## Takeaways

- A correct cache needs three things in step: the stored keys and values, the position offset, and a mask shifted by s − t.
- Prove a cache with identical greedy output and a one-step-equals-full-pass logit check. Equality, not closeness, of tokens.
- Cache bugs change the output instead of crashing. Test the pointer as well as the tokens.
- Preallocation removes reallocation but reserves memory a short request never uses; that waste is what paging fixes.

<div data-widget="checkpoint" data-module="K02"></div>
