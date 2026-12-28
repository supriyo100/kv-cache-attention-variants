---
title: "K08 · Replace the cache with a state"
description: >-
  Linear attention folds the whole past into one fixed-size matrix, so decode memory stops
  growing. Derive the recurrence, compare a 16,512-number state with a 256-per-token cache, work
  the delta rule by hand, and see why a state breaks token-granular prefix caching.
---

# K08 · Replace the cache with a state

<p class="lede">Every trick so far makes each token cheaper, but the cache still grows with every token you keep. Linear attention stops the growth: it folds the whole past into one fixed-size matrix and updates it in place. The catch shows up twice, once in what the model can remember and once in your serving stack.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/state_vs_cache.webm" poster="../../assets/video/state_vs_cache.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: as tokens arrive the cache bar grows by 256 numbers per token while the state bar stays at 16,512 numbers. They are equal at about 65 tokens. At 100,000 tokens the cache holds 25,600,000 numbers."></video>
<figcaption><b>Growing against fixed.</b> The <span class="k-memory">cache</span> adds a key and a value for every token. The <span class="k-shared">state</span> is one matrix that each token updates, so it is larger at first and smaller after about 65 tokens. Bars are to scale, for one head with 128 channels. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K08"></div>

## The question

Can attention keep a fixed-size summary of the past instead of a growing cache, and what does
that cost in recall and in serving? You need this to reason about hybrid models such as Kimi
Linear, whose layers mostly carry a state, and about why your engine's prefix cache behaves
differently for them.

## Intuition first

Softmax attention keeps a shelf of index cards: one key and one value per token. To answer a
query it reads every card. The shelf grows forever.

Linear attention keeps one whiteboard of fixed size. Each new token writes its key–value
association onto the board, on top of everything already there. A query reads the board once.
The board never grows, so decode is constant time and constant memory per token. But writing on
top of old writing blurs it: the board is a lossy summary, and recalling one exact token among
thousands is hard.

The delta rule makes the writing smarter. Before writing a new value under a key, it first
erases what the board currently says for that key. A forget gate fades old content channel by
channel. That is the core of Kimi Delta Attention (KDA).

The two ways to remember, and the mix that production models use:

![Full attention reads every token; a recurrent state folds them into one summary](../../assets/excalidraw/panels/architecture_evolution/03.svg){ .xpanel }

Production models hedge: Kimi Linear interleaves three KDA layers with one full-attention (MLA)
layer, so a minority of layers still keeps an exact cache for recall.
Call that minority the model's **attention budget**, the fraction of layers that keep exact
retrieval: Qwen3-Next spends it the same way, three Gated DeltaNet layers to one gated attention
layer (3:1, reported in the [Qwen3-Next model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)),
and Jamba ([arXiv 2403.19887](https://arxiv.org/abs/2403.19887)) interleaves Mamba layers with a
smaller share of attention layers.

## Work it by hand

**State against cache, one head, d<sub>k</sub> = d<sub>v</sub> = 128.**

- The state is S (128 × 128) plus a normalizer z (128): 128 × 128 + 128 = **16,512 numbers**,
  at any length.
- A softmax cache stores one key and one value per token: 128 + 128 = **256 numbers per token**.
  After t tokens that is 256 · t: 256 at t = 1, and 25,600,000 at t = 100,000.
- Break-even: 64 × 256 = 16,384 is below 16,512, and 65 × 256 = 16,640 is above. So past about
  **65 tokens** the state is smaller, and it stays the same size while the cache keeps growing.

**The delta rule with one key.** Take d<sub>k</sub> = 4, d<sub>v</sub> = 3, an empty state, no
forgetting (α = 1 on every channel) and full write strength β = 1. Use the one-hot key
k = [1, 0, 0, 0].

1. Write v<sub>1</sub> = [1, 2, 3]. The update is S ← (I − k k<sup>T</sup>) S + k v<sub>1</sub><sup>T</sup>.
   S was zero, so S now has v<sub>1</sub> in its first row. Reading with the same key,
   S<sup>T</sup>k = [1, 2, 3]: you get v<sub>1</sub> back.
2. Write v<sub>2</sub> = [−1, 0.5, 4] under the same key. (I − k k<sup>T</sup>) zeroes the first row
   (the old value is erased), then k v<sub>2</sub><sup>T</sup> writes the new one.
   S<sup>T</sup>k = [−1, 0.5, 4]: the value was **replaced, not added**. Plain linear attention would
   have returned the sum [0, 2.5, 7].
3. Two edge cases: β = 0 leaves S unchanged (no write), and α = 0 on every channel with β = 0
   wipes S to zero (full forgetting).

### Calculate it: a 3:1 hybrid on the Llama-3-8B shape at 128K

Take the Llama-3-8B shape from `kv_math.MODELS` (32 layers, 8 KV heads, d<sub>h</sub> = 128, BF16)
and imagine it as a Kimi-Linear-style hybrid: 24 layers carry a linear-attention state, one per KV
head, and 8 layers keep full attention. One sequence of 128K tokens (T = 131,072). This is a
hypothetical model for arithmetic, not a real checkpoint.

1. **State layers.** Each head stores 16,512 numbers (above). Per layer: 8 × 16,512 × 2 bytes =
   264,192 bytes. For 24 layers: **6,340,608 bytes** (about 6 MiB), at any length.
2. **Full layers.** 2 × 8 × 128 × 2 = 4,096 bytes per token per layer. For 8 layers at 131,072
   tokens: 8 × 4,096 × 131,072 = **4,294,967,296 bytes = 4 GiB**.
3. **Total.** 4,294,967,296 + 6,340,608 = **4,301,307,904 bytes**, about 4.006 GiB.
4. **Compare.** All 32 layers with full attention: 131,072 × 131,072 = **16 GiB**. The hybrid is
   about **3.99×** smaller, and almost all of what remains is the full layers' cache.

So a 3:1 hybrid cuts the cache by close to 4× at long context, not by more: the full-attention
quarter still grows with T. That is consistent with the Kimi Team's "up to 75% less KV cache"
for Kimi Linear (reported by the Kimi Team, see below), though their model's layers differ from
this toy.

**Now you try.** Same hypothetical hybrid at 1M tokens (T = 1,048,576). Total bytes, and the saving?

??? success "Answer"
    Full layers: 8 × 4,096 × 1,048,576 = 34,359,738,368 bytes = 32 GiB. Plus the same 6,340,608
    bytes of state: **34,366,078,976 bytes**, about 32.006 GiB. Full attention everywhere would be
    131,072 × 1,048,576 = 128 GiB, so the saving is just under **4×** (75% less), and it gets
    closer to exactly 4× the longer the context.

## The mechanism

**From softmax to a recurrence** (Katharopoulos et al., [arXiv 2006.16236](https://arxiv.org/abs/2006.16236);
survey §3.4). Replace the similarity exp(q<sup>T</sup>k) with a feature-map product
φ(q)<sup>T</sup>φ(k), here φ(x) = elu(x) + 1. Because matrix products are associative,

$$
o_t = \frac{\phi(q_t)^\top \sum_{j \le t} \phi(k_j) v_j^\top}{\phi(q_t)^\top \sum_{j \le t} \phi(k_j)}
    = \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t},
\qquad S_t = S_{t-1} + \phi(k_t) v_t^\top,\quad z_t = z_{t-1} + \phi(k_t).
$$

S<sub>t</sub> is d<sub>k</sub> × d<sub>v</sub> and z<sub>t</sub> is d<sub>k</sub>, whatever t is.
Training can use the parallel form (a masked matrix product over the whole sequence); decode uses
the recurrent form (one update, one read). They compute the same outputs, which the test below
checks.

**The gated delta rule** (KDA, Kimi Team, [arXiv 2510.26692](https://arxiv.org/abs/2510.26692); survey §3.4):

$$
S_t = \big(I - \beta_t k_t k_t^\top\big)\,\mathrm{Diag}(\alpha_t)\,S_{t-1} + \beta_t k_t v_t^\top,
\qquad o_t = S_t^\top q_t .
$$

α<sub>t</sub> is a per-channel forget gate and β<sub>t</sub> a write strength, both computed from
the token. The (I − β k k<sup>T</sup>) factor erases what the state stores along k before
writing.

**Costs** (survey Table 5):

| Method | Training time | Decode time per step | Decode memory |
|---|---|---|---|
| Softmax attention | O(T<sup>2</sup>) | O(T) | O(T) |
| Linear attention | O(T) | O(1) | O(1) |
| Log-linear attention | O(T log T) | O(log T) | O(log T) |

**Why recall suffers.** A d<sub>k</sub> × d<sub>v</sub> state can hold at most d<sub>k</sub>
independent key directions exactly; with more tokens than that, associations overlap and reads
mix. That is why the survey advises against pure linear attention for accuracy-critical reasoning
and why Kimi Linear keeps one full-attention layer in four. The survey reports that the authors
found the 3:1 KDA-to-full ratio the best trade-off.

## Build it

[`src/inference_lab/linear_attn.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/linear_attn.py)
has both forms and the delta step:

```python
def linear_attention_recurrent(q, k, v):
    S = torch.zeros(q.shape[1], v.shape[1], dtype=q.dtype)
    z = torch.zeros(q.shape[1], dtype=q.dtype)
    out = []
    for t in range(q.shape[0]):
        kt = phi(k[t])
        S = S + torch.outer(kt, v[t])
        z = z + kt
        qt = phi(q[t])
        out.append((qt @ S) / (qt @ z))
    return torch.stack(out), S, z


def gated_delta_step(S, k, v, alpha, beta):
    eye = torch.eye(k.shape[0], dtype=S.dtype)
    return (eye - beta * torch.outer(k, k)) @ (alpha[:, None] * S) + beta * torch.outer(k, v)
```

```text
$ uv run pytest tests/test_linear_attn.py -q
....                                                                     [100%]
4 passed
```

The four tests check that the parallel and recurrent forms agree to 1e-10, the state and cache
sizes above, the write-then-overwrite example, and the two gate edge cases.

## In production

**The prefix cache stops being token-granular.** A KV cache can be cut at any token: the first
8,000 tokens of a 10,000-token cache are exactly the cache of an 8,000-token prefix. That is why
prefix caching can share any common prefix ([K10](10-prefix-caching.md)). A recurrent state can't be cut. The state after
10,000 tokens already contains tokens 8,000 to 10,000, so it is useless to a request that shares
only the first 8,000. Engines must **snapshot** states at chosen positions and reuse the nearest
snapshot at or before the shared prefix, then recompute from there.

Mooncake's post ["When prefix cache meets KDA"](https://kvcache.ai/blog/kimi-k3-day0-support/)
(3 August 2026) describes what serving Kimi K3 required:

- A prefix hit needs the full-attention KV *and* the KDA state at the same boundary; otherwise
  the engine falls back to the nearest valid checkpoint and recomputes the rest.
- SGLang places sparse checkpoints at prefill chunk boundaries, at intervals during decode, and at
  radix-tree branch points. vLLM stores KDA state blocks only at selected prefix boundaries.
- States are mutable, so shared checkpoints are copied on write before a request updates them.
- Checkpoint density is a new knob: reported by the post, one KDA checkpoint for K3 is about
  0.4 GiB, so dense checkpoints cost memory and sparse ones cost recomputation.

The trade-off is plain arithmetic. With checkpoints every C tokens and a shared prefix of P tokens,
a new request restarts from C · ⌊P / C⌋. With C = 10,000 and P = 15,000, it restarts from 10,000
and recomputes 5,000 shared tokens that a KV cache would have reused.

**Other consequences.** Eviction (K12) has nothing to evict in a state layer, and paging ([K09](09-fragmentation-and-paging.md))
has to hold fixed-size states beside growing KV blocks. vLLM's hybrid KV cache manager pads state
pages to the attention page size for this reason; its design page (latest docs, checked
2026-10-11) still calls prefix caching for Mamba-style layers work in progress.

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs). The engines
call these "Mamba" settings; they cover recurrent-state layers in hybrid models:

| Engine | Knob | Default | What it changes |
|---|---|---|---|
| vLLM | [`--mamba-cache-mode`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `none` (`align` when prefix caching is on) | `align` saves the state at block-size multiples so prefixes can be reused |
| vLLM | `--mamba-block-size` | not set | tokens per state checkpoint block; prefix caching only, a multiple of 8 |
| vLLM | `--prefix-cache-retention-interval` | 0 | extra periodic checkpoints for Mamba and sliding-window groups (0 keeps only semantic ones) |
| vLLM | `--mamba-ssm-cache-dtype` | `auto` | precision of the stored state |
| SGLang | [`--mamba-full-memory-ratio`](https://docs.sglang.io/advanced_features/server_arguments.html) | 0.9 | state memory relative to the full-attention KV pool |
| SGLang | `--max-mamba-cache-size` | `None` | cap on the state cache |
| SGLang | `--mamba-radix-cache-strategy` | `auto` (resolves to `no_buffer`) | how states join the radix prefix cache: `no_buffer`, `extra_buffer`, `extra_buffer_lazy` |
| SGLang | `--mamba-track-interval` | 256 | tokens between state snapshots during decode (with `extra_buffer`) |
| SGLang | `--mamba-ssm-dtype` | from the model config | precision of the stored state |
| TensorRT-LLM | [`KvCacheConfig.mamba_ssm_cache_dtype`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | `auto` | precision of the stored state |
| TensorRT-LLM | `KvCacheConfig.mamba_state_config.periodic_snapshot_interval` | 0 (off) | tokens between reusable state snapshots in the prefix cache (prototype) |

Versions: vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
TensorRT-LLM defaults read from `tensorrt_llm/llmapi/llm_args.py` on `main`. Snapshot interval is
the C of the restart arithmetic above: smaller C, less recomputation, more memory.

**What to watch:** prefix-cache hit rate per layer type, recomputed tokens per hit, and memory
held by checkpoints.

## Where research is going

- **Linear attention and its limits.** The base idea and where exact recall fails
  ([linear attention card](../../sota/new-attention.md#linear-attention)).
- **Log-linear: the middle ground.** Keep O(log T) states in Fenwick-tree buckets instead of one
  ([log-linear card](../../sota/new-attention.md#log-linear)); Table 5 above places it between
  softmax and linear.
- **Gated delta rule in hybrids.** Kimi Linear, reported by the Kimi Team: up to 75% less KV cache
  and up to 6× decoding throughput at 1M context against full MLA with the same training recipe
  ([Kimi Linear card](../../sota/new-attention.md#kimi-linear)).
- **Rethinking regression.** Local linear attention redraws the family without saving memory
  ([local linear card](../../sota/new-attention.md#local-linear)).

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2020 | Transformers are RNNs ([arXiv 2006.16236](https://arxiv.org/abs/2006.16236)) | a fixed d<sub>k</sub> × d<sub>v</sub> state replaces the growing cache ([linear attention card](../../sota/new-attention.md#linear-attention)) |
| 2025 | Log-linear attention ([arXiv 2506.04761](https://arxiv.org/abs/2506.04761)) | O(log T) states instead of one ([log-linear card](../../sota/new-attention.md#log-linear)) |
| 2025 | Kimi Linear ([arXiv 2510.26692](https://arxiv.org/abs/2510.26692)) | gated delta rule in a 3:1 hybrid with MLA ([Kimi Linear card](../../sota/new-attention.md#kimi-linear)) |
| 2026 | Serving Kimi K3 (Mooncake, SGLang, vLLM) | prefix caching rebuilt around state checkpoints; reported by the Mooncake post: 69 KDA and 24 MLA layers, about 0.4 GiB per KDA checkpoint |

These are the "non-transformer / hybrid" branch of the awesome-kv-cache-management taxonomy.
Settled: hybrids with a minority of full-attention layers ship in production. Open: the best
ratio per task, and how serving stacks should checkpoint, page and share states.

## Check yourself

??? question "d<sub>k</sub> = d<sub>v</sub> = 64. State size, cache per token, and the break-even length?"
    State: 64 × 64 + 64 = **4,160** numbers. Cache: 128 numbers per token. 32 × 128 = 4,096 is
    below 4,160 and 33 × 128 = 4,224 is above, so the state is smaller from about **33 tokens**.

??? question "Plain linear attention: write v<sub>1</sub> = [1, 2, 3], then v<sub>2</sub> = [−1, 0.5, 4], both under k = [1, 0, 0, 0]. What does the key read back? And with the delta rule?"
    Plain linear attention adds: S<sup>T</sup>k = **[0, 2.5, 7]**, a blend of both. The delta rule
    erases first: S<sup>T</sup>k = **[−1, 0.5, 4]**.

??? question "Why can't you share a 6,000-token prefix with a state checkpointed at 4,096 and 8,192?"
    The 8,192 state already contains tokens 6,000 to 8,192, which the new request doesn't share.
    The usable checkpoint is 4,096, so the engine recomputes tokens 4,096 to 6,000. A KV cache
    would have reused all 6,000.

??? question "Judgement: a legal-QA product needs exact quotes from 200K-token contracts. Pure linear-attention model or a hybrid?"
    A hybrid with full-attention layers, or plain attention. Exact recall of one passage among
    many is what a fixed-size state is worst at, and the survey advises against linear and
    log-linear attention for accuracy-critical work. Measure retrieval at full length before
    deciding.

## Takeaways

- Linear attention is a recurrence: a d<sub>k</sub> × d<sub>v</sub> state replaces a cache that grows with every token.
- At d = 128 the state is 16,512 numbers; the cache passes it after about 65 tokens and keeps growing.
- The delta rule overwrites instead of adding, and a forget gate fades old content; KDA uses both.
- A fixed state is lossy, so production models keep some full-attention layers (Kimi Linear: 3:1).
- A state can't be truncated at any token, so prefix caching needs checkpoints and recomputation.

<div data-widget="checkpoint" data-module="K08"></div>
