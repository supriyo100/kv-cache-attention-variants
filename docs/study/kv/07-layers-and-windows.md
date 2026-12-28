---
title: "K07 · Share across layers, limit the window"
description: >-
  Two more factors of the KV formula: how many layers store a cache, and how many tokens each
  layer keeps. Cross-layer sharing, sliding windows, local/global hybrids, attention sinks, and
  what RoPE does past the trained length.
---

# K07 · Share across layers, limit the window

<p class="lede">K05 and K06 shrank what one layer stores per token. Two factors of the formula are left: how many layers store anything, and how many tokens each layer keeps. A model can let neighbouring layers share one cache, and it can let most layers look only at the last few thousand tokens. Both are in models you serve today.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/window_layers.webm" poster="../../assets/video/window_layers.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: a grid of layers by tokens. With every layer keeping all 32K tokens the cache is 4 GiB. If layers share in pairs it is 2 GiB, with one full layer in four and a 4K window elsewhere 1.375 GiB, and with every layer windowed 512 MiB."></video>
<figcaption><b>Fewer layers, then fewer tokens.</b> First, neighbouring layers <span class="k-shared">share</span> one cache. Then most layers keep only the recent tokens, and one in four still keeps everything. <span class="tag theory">theoretical</span> Llama-3-8B shape at 32K tokens with a 4K window; the grid is a small drawing of its 32 layers. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K07"></div>

## The question

How small does the cache get if adjacent layers share it, or if most layers keep only a window
of recent tokens, and what breaks when you do? This decides whether a 32K or 128K context fits,
and it changes how your engine has to page and reuse the cache, because different layers now
keep different tokens.

## Intuition first

**Sharing across layers.** Adjacent layers of a trained model often look at similar keys and
values. Cross-layer attention (CLA) makes that explicit: one layer computes K and V, and the
next layer attends to the same cache instead of making its own. Half the layers write, all of
them read.

Side by side, here is what each layer of eight keeps under the designs in this part of the course.
C and D are this page's cross-layer sharing; E to G are the hybrids of
[K08](08-state-instead-of-cache.md):

![What each of eight layers caches: GQA, MLA, CLA, YOCO, pure state, Jamba and Qwen3-Next](../../assets/excalidraw/panels/architecture_evolution/02.svg){ .xpanel }

**Windows.** Most of what a layer needs is nearby. A sliding window keeps only the last *w*
tokens in a layer's cache and forgets the rest. Information from further back still flows
upward, layer by layer, the way a rumour passes along a queue. But no single windowed layer can
look up an exact word from 50,000 tokens ago. So models mix layer types: many local layers with a
window, and a few global layers that keep everything.

**A trap: attention sinks.** If you window a model that was trained with full attention, it
fails as soon as the first tokens drop out of the window. StreamingLLM (Xiao et al.,
[arXiv 2309.17453](https://arxiv.org/abs/2309.17453)) explains why: the softmax has to put its
attention mass somewhere, and trained models park much of it on the first few tokens, whatever
they say. Drop those "sinks" and the distribution falls apart. Keep a handful of them plus the
recent window, and it holds.

## Work it by hand

Use Llama-3-8B's shape throughout: 131,072 bytes per token over 32 layers, so **4,096 bytes per
token per layer** (2 × 8 × 128 × 2).

**CLA-2.** With pairs of layers sharing one cache, 16 layers write: 131,072 / 2 = **65,536
bytes** (64 KiB) per token. Sharing factor 3 is not possible here: 32 layers don't split into
groups of 3.

**Stack it with GQA.** MHA on this shape is 524,288 bytes per token (K05). GQA-8 plus CLA-2 is
65,536: **8×** smaller, from two independent factors (4 × 2).

**A 4K window at 32K context, one sequence.**

- Full attention, every layer keeps 32,768 tokens: 131,072 × 32,768 = **4 GiB**.
- Every layer windowed at 4,096 tokens: 4,096 × 32 × 4,096 = 536,870,912 bytes = **512 MiB**,
  8× less. At 128K context the windowed cache is still 512 MiB; full attention would be 16 GiB.
- Hybrid, one global layer in every four (8 global, 24 local):
  4,096 × (8 × 32,768 + 24 × 4,096) = **1,476,395,008 bytes = 1.375 GiB**.
- Context shorter than the window (1,000 tokens): every layer keeps all 1,000 tokens, and the
  window changes nothing.

Read the windowed number another way: a full stack of 32 local layers holds 4,096 tokens ×
128 KiB per token = **512 MiB**, and it stays at 512 MiB at 32K, 100K or 1M tokens. Only the
slots get overwritten.

<figure class="ie-fig">
<svg viewBox="0 0 720 240" role="img" aria-label="KV cache for one sequence against context length, Llama-3-8B shape in BF16. Full attention grows in a straight line to 16 GiB at 128K tokens. With every layer windowed at 4,096 tokens the cache reaches 512 MiB when the window fills and stays flat. A hybrid with one global layer in four grows at a quarter of the slope and reaches 4.375 GiB at 128K.">
<path d="M70.0,200 L70.0,30" class="rule"/><text x="70.0" y="216" text-anchor="middle" class="t-sm">0</text><path d="M225.0,200 L225.0,30" class="rule"/><text x="225.0" y="216" text-anchor="middle" class="t-sm">32K</text><path d="M380.0,200 L380.0,30" class="rule"/><text x="380.0" y="216" text-anchor="middle" class="t-sm">64K</text><path d="M535.0,200 L535.0,30" class="rule"/><text x="535.0" y="216" text-anchor="middle" class="t-sm">96K</text><path d="M690.0,200 L690.0,30" class="rule"/><text x="690.0" y="216" text-anchor="middle" class="t-sm">128K</text><text x="62" y="204.0" text-anchor="end" class="t-sm">0 GiB</text><text x="62" y="161.5" text-anchor="end" class="t-sm">4 GiB</text><text x="62" y="119.0" text-anchor="end" class="t-sm">8 GiB</text><text x="62" y="76.5" text-anchor="end" class="t-sm">12 GiB</text><text x="62" y="34.0" text-anchor="end" class="t-sm">16 GiB</text>
<polyline points="70.0,200.0 690.0,30.0" class="ln s-waste" style="stroke-width:2.2"/>
<polyline points="70.0,200.0 89.4,194.69 690.0,153.52" class="ln s-shared" style="stroke-width:2.2"/>
<polyline points="70.0,200.0 89.4,194.69 690.0,194.69" class="ln s-memory" style="stroke-width:2.6"/>
<text x="535.0" y="64.5" text-anchor="end" class="t-b">full attention: 128 KiB × T</text>
<text x="684" y="145.5" text-anchor="end" class="t-b">1 global layer in 4: 4.375 GiB at 128K</text>
<text x="684" y="186.7" text-anchor="end" class="t-b">all layers windowed: flat at 512 MiB once T &gt; 4,096</text>
<text x="380" y="234" text-anchor="middle" class="t-sm">context T, tokens (one sequence, Llama-3-8B shape, BF16, window 4,096)</text>
</svg>
<figcaption><b>A windowed cache stops growing.</b> The <span class="k-memory">windowed</span> stack
holds 4,096 × 128 KiB = 512 MiB from the moment the window fills. A
<span class="k-shared">hybrid</span> still grows, a quarter as fast, because its global layers keep
every token. <span class="k-waste">Full attention</span> grows the whole way.</figcaption>
</figure>

**Mistral 7B** has this exact cache shape (32 layers, 8 KV heads, d<sub>h</sub> = 128) and a
window of W = 4,096 in every layer, reported by Jiang et al. ([arXiv 2310.06825](https://arxiv.org/abs/2310.06825)).
Its paper reports that at 32K tokens the rolling buffer cuts cache memory 8×, which is the
32,768 / 4,096 above. It also notes that stacking 32 windowed layers gives a theoretical
attention span of about 32 × 4,096 = 131,072 tokens: information can hop one window per layer, so
the **receptive field is about *W* × layers**. The window caps what one layer sees, not what the
model can know. But that reach is a relay, not a lookup: an exact fact from outside the window
survives only if the layers in between carried it forward.

### Calculate it: a 1-in-4 hybrid at 128K

Llama-3-8B shape (from `kv_math.MODELS`), BF16, one 128K-token sequence (T = 131,072), window
*w* = 4,096, every fourth layer global.

1. **Per layer per token.** 2 · H<sub>kv</sub> · d<sub>h</sub> · s = 2 × 8 × 128 × 2 = 4,096 bytes.
2. **Layer counts.** 32 / 4 = 8 global layers, 32 − 8 = 24 local layers.
3. **Tokens kept.** Global layers keep 131,072 each; local layers keep min(131,072, 4,096) = 4,096.
4. **Substitute.** 4,096 × (8 × 131,072 + 24 × 4,096) = 4,096 × 1,146,880 = **4,697,620,480 bytes
   = 4.375 GiB**.
5. **Compare.** Full attention: 131,072 × 131,072 = **16 GiB**, so the hybrid is 16 / 4.375 ≈
   **3.66×** smaller. The 8 global layers hold 4 GiB of the 4.375: the global layers set the size.

**Now you try.** Same shape and window, but one global layer in eight. What is the cache at 128K?

??? success "Answer"
    32 / 8 = 4 global layers and 28 local. 4,096 × (4 × 131,072 + 28 × 4,096) = 4,096 × 638,976
    = **2,617,245,696 bytes = 2.4375 GiB**, about 6.56× smaller than full attention.

## The mechanism

For a model with L layers, KV bytes per token per layer *b*, context T, window *w* and
L<sub>g</sub> global layers:

$$
\text{CLA-}k:\ \frac{2 L H_{kv} d_h s}{k},
\qquad
\text{windowed: } b \cdot \big(L_g \cdot T + (L - L_g)\cdot \min(T, w)\big).
$$

A windowed layer's cache is a ring buffer of *w* slots: token *i* goes to slot *i* mod *w*,
overwriting the token that just left the window. Its attention costs O(*w*) per decode step
instead of O(T). Global layers still cost O(T) and dominate the cache once T ≫ *w*.

**Three ways to decode, side by side.** For the token at position *t*, and in total over
*n* generated tokens:

| | Naive (no cache) | KV cache | Sliding window *W* |
|---|---|---|---|
| K/V rows computed per token | all *t* again: O(*t*) | one: O(1) | one: O(1) |
| Keys the newest query reads | every query reruns: O(*t*<sup>2</sup>) scores | *t*: O(*t*) | min(*t*, *W*): O(*W*) |
| KV memory kept | none between steps (rebuilt every time) | O(*t*), grows | O(*W*), flat once *t* > *W* |
| Total over *n* tokens | O(*n*<sup>2</sup>) rows, O(*n*<sup>3</sup>) scores ([K01](01-decoding-without-a-cache.md)) | O(*n*) rows, O(*n*<sup>2</sup>) reads | O(*n*) rows, O(*nW*) reads |

At *n* = 100,000 and *W* = 4,096 the newest token reads 4,096 keys instead of 100,000:
100,000 / 4,096 ≈ **24.4× fewer**. Over the whole run the saving is smaller, because early
tokens are inside the window anyway: 100,000 × 100,001 / 2 = 5,000,050,000 reads with a full
cache against 4,096 × 4,097 / 2 + 95,904 × 4,096 = 401,213,440 with the window, about **12.5×**.

**Sinks.** StreamingLLM keeps the KV of the first few tokens (its experiments use four) plus a
rolling window, and assigns RoPE positions by *slot in the cache*, not by position in the
original text, so the gaps the model sees stay within what it was trained on. That only works
because RoPE positions enter the score through the gap: see
[RoPE by hand · what this means for the KV cache](../rope_by_hand.md#what-this-means-for-the-kv-cache).
Reported by Xiao et al.: stable language modelling on Llama-2, MPT, Falcon and Pythia up to 4
million tokens, and up to 22.2× speedup over a sliding window that recomputes the cache.

**Position past the trained length.** Windows are one answer to long inputs. The other is to make
full attention work past the length the model was trained on. Past the trained length, slow
frequency pairs reach angles never seen in training. PI, NTK and YaRN rescale them back
(`rope.py` implements all three; bank Q22–Q25). Why only the slow pairs:
[RoPE by hand · fast and slow pairs](../rope_by_hand.md#fast-and-slow-pairs).

![Going past the trained length: position interpolation, NTK and YaRN, pair by pair](../../assets/excalidraw/panels/rope/09.svg){ .xpanel }

[D09 · Context extension: Linear, NTK, YaRN](../../assets/diagrams/D09_rope_context_extension.html){ .diagram }

Hybrids also mix position schemes: RoPE in the local layers, no position encoding at all in the
global ones. A NoPE layer's cached keys carry no position, so they behave differently when tokens
move: [RoPE by hand · NoPE + RoPE](../rope_by_hand.md#nope-rope).

## Build it

Two functions in [`kv_math`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kv_math.py):

```python
def kv_bytes_shared_layers(m, share, dtype="bf16"):
    """Cross-layer attention (CLA): each group of ``share`` adjacent layers stores one K/V."""
    if share < 1 or m.layers % share:
        raise ValueError(f"{m.layers} layers can't be split into groups of {share}")
    return kv_bytes_per_token(m, dtype) / share


def kv_bytes_windowed(m, context, window, global_every=0, dtype="bf16"):
    per_layer = kv_bytes_per_token(m, dtype) / m.layers
    n_global = m.layers // global_every if global_every else 0
    return per_layer * (n_global * context + (m.layers - n_global) * min(context, window))
```

```text
$ uv run python -c "from inference_lab import kv_math as K; m = K.LLAMA3_8B; print(int(K.kv_bytes_shared_layers(m, 2)), int(K.kv_bytes_windowed(m, 32768, 4096)), int(K.kv_bytes_windowed(m, 32768, 4096, global_every=4)))"
65536 536870912 1476395008
```

All of these are pinned in `tests/test_kv_track_numbers.py` (`test_k07_*`). The RoPE scaling
code is [`src/kv_cache_variants/rope.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/kv_cache_variants/rope.py)
(`linear_scaled_rope_cache`, `dynamic_ntk_rope_cache`, `yarn_rope_cache`), walked through in
[Session 7](../../sessions/07_rope.md#context-extension-strategies).

## In production

**Different layers, different caches.** Once some layers keep 4K tokens and others keep 128K,
one block table per sequence no longer fits every layer. vLLM's hybrid KV cache manager splits
layers into *KV cache groups*, one attention type per group, all drawing blocks of the same page
size from one shared pool. Sliding-window groups free the blocks that fall out of the window.
For prefix caching, a sliding-window layer only needs its last *w* − 1 tokens cached to count as
a hit, so vLLM matches the full-attention layers first and then looks for a window hit inside
that length. (Checked 2026-10-11 against the vLLM latest docs, *Hybrid KV cache manager* design
page, built from commit 458e74 and marked a developer preview; the latest PyPI release that day
was vllm 0.31.0.)

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| HF transformers | `rope_parameters` in the model config ([LlamaConfig](https://huggingface.co/docs/transformers/main/en/model_doc/llama)) | from the checkpoint | `rope_theta` plus optional scaling parameters for contexts longer than `max_position_embeddings` |
| vLLM | [`--disable-sliding-window`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `False` | treat windowed layers as full attention: more cache, no window |
| vLLM | `--disable-hybrid-kv-cache-manager` | decided at startup | allocate the same KV size for every layer instead of per-group pools |
| vLLM | `--prefix-cache-retention-interval` | 0 | how often sliding-window and Mamba groups keep prefix-cache checkpoints |
| vLLM | `--hf-overrides` | `{}` | override config fields, e.g. the RoPE scaling parameters |
| SGLang | [`--swa-full-tokens-ratio`](https://docs.sglang.io/advanced_features/server_arguments.html) | 0.8 | tokens in the sliding-window pool per token in the full-attention pool |
| SGLang | `--disable-hybrid-swa-memory` | `False` | turn off the separate windowed-layer pool |
| SGLang | `--json-model-override-args` | `{}` | override model config, e.g. RoPE scaling |
| TensorRT-LLM | [`KvCacheConfig.max_attention_window`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | `None` | per-layer window list; only the last tokens are stored, and the list repeats over layers |
| TensorRT-LLM | `KvCacheConfig.sink_token_length` | `None` | deprecated and ignored on the PyTorch backend: StreamingLLM sinks are not supported there |
| any engine | CLA sharing | not exposed | a property of the trained model |

Versions: vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
TensorRT-LLM defaults read from `tensorrt_llm/llmapi/llm_args.py` on `main` (reference built
from commit c76f4a8).

**Failure modes.**

- A model trained with full attention, served with a window and no sinks: quality collapses once
  the first tokens leave the window.
- Re-positioning without care: if you shift cached tokens to new positions (sinks plus window,
  reuse of a chunk at a new offset), RoPE keys carry their old position and must be stored pre-RoPE
  or rotated again.
- Memory planning with one number: a hybrid's cache per token depends on context length. Plan
  with the formula above, not with "bytes per token × tokens".

**What to watch:** per-group block usage (windowed groups should plateau, global groups grow),
and quality on long-range retrieval, which only the global layers can do.

## Where research is going

- **Share across layers.** CLA, reported by Brandon et al.: a further 2× cache reduction over
  MQA at nearly the same accuracy, in 1B and 3B models trained from scratch
  ([CLA card](../../sota/new-attention.md#cla)). YOCO goes further: the upper half of the model
  cross-attends to one global cache ([YOCO card](../../sota/new-attention.md#yoco)).
- **Training-free merging.** MiniCache merges the caches of adjacent layers in an already-trained
  model ([MiniCache card](../../sota/compression.md#minicache), K14).
- **Sinks and windows at serving time.** StreamingLLM keeps sinks plus a window without retraining
  ([StreamingLLM card](../../sota/eviction.md#streamingllm), K12).
- **Position-free global layers.** RoPE in local layers, NoPE in global ones
  ([NoPE + RoPE card](../../sota/new-attention.md#nope-rope)).

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2023 | Mistral 7B ([arXiv 2310.06825](https://arxiv.org/abs/2310.06825)) | a 4,096-token window in every layer and a rolling buffer; reported by Jiang et al.: 8× less cache memory at 32K |
| 2023 | StreamingLLM ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)) | keep four sink tokens plus a window, positions by cache slot ([StreamingLLM card](../../sota/eviction.md#streamingllm)) |
| 2024 | CLA, YOCO | share one cache across layers ([CLA card](../../sota/new-attention.md#cla), [YOCO card](../../sota/new-attention.md#yoco)) |
| 2025 | Gemma 3 ([arXiv 2503.19786](https://arxiv.org/abs/2503.19786)) | reported by the Gemma Team: five local layers (1,024-token window) per global layer, so long-context cache is set by the global sixth ([Step 11](../../path/11-long-context.md#sliding-windows-and-hybrids)) |
| 2025 | NoPE + RoPE hybrids, Llama 4 iRoPE | global layers without position encoding beside local RoPE layers ([NoPE + RoPE card](../../sota/new-attention.md#nope-rope)) |

Settled: local/global hybrids and windowed layers are standard in shipped models. Open: how few
global layers you can keep, and how serving stacks should page and reuse caches whose layers
disagree about which tokens they hold.

## Check yourself

??? question "Llama-3-8B shape, all layers windowed at 4K, context 128K. Cache for one sequence, and the saving?"
    Each layer keeps 4,096 tokens, so the cache is 4,096 × 32 × 4,096 = **512 MiB**, the same as
    at 32K. Full attention at 128K would be 131,072 × 131,072 bytes = **16 GiB**: 32× more.

??? question "GQA-8 and CLA-2 together on the Llama-3-8B shape: bytes per token, and how much smaller than MHA?"
    131,072 / 2 = **65,536 bytes**. MHA is 524,288, so the two together are **8×** smaller:
    4× from sharing heads, 2× from sharing layers.

??? question "You window a full-attention model at 4K to save memory. Perplexity explodes right after token 4,096. Why, and what is the fix?"
    The first tokens just left the window, and they were the attention sinks: trained models
    park much of their attention mass there. Keep the first few tokens permanently plus the
    window (StreamingLLM), and assign positions by slot in the cache. Practice:
    [Q46](../interview_questions.md#q46).

??? question "Judgement: a 32K-trained model must answer questions over 60K-token documents. Window, or RoPE scaling?"
    A window keeps memory flat but can't retrieve an exact fact from outside it, so it suits
    streaming chat, not document QA. For QA, extend the context: YaRN or NTK scaling of the
    slow RoPE pairs with a short fine-tune, then check retrieval at 60K. KV memory still grows
    linearly, so size it. Practice: [Q23](../interview_questions.md#q23),
    [Q24](../interview_questions.md#q24).

More practice: [Q22 · RoPE frequency spectrum](../interview_questions.md#q22),
[Q25 · Why Llama-3 raised the RoPE base](../interview_questions.md#q25).

## Takeaways

- Two more factors of the formula: CLA divides by the sharing factor (Llama-3-8B: 64 KiB per token at CLA-2), a window caps tokens per layer.
- A windowed layer's cache stops growing at *w* tokens; a hybrid's cache is set by its global layers.
- Never window a full-attention model without keeping the attention sinks.
- Engines page hybrid models per layer type, and prefix-cache hits mean something different for windowed layers.
- Past the trained length it is the slow RoPE pairs that break, and PI, NTK and YaRN rescale them.

<div data-widget="checkpoint" data-module="K07"></div>
