---
title: "K10 · Reuse across requests: prefix caching"
description: >-
  Fifty users send the same 2,000-token system prompt. Store its KV once and skip its prefill
  49 times. Hash-chained blocks (vLLM) and radix trees (SGLang), why a prefix ends at the first
  novel token, how to order a prompt for hits, and the knobs and metrics that show it working.
---

# K10 · Reuse across requests: prefix caching

<p class="lede">K09 made blocks interchangeable. That opens a second saving: two requests can point at the same physical block. Every chat request to your assistant starts with the same system prompt, so without sharing you compute and store the same KV fifty times. Prefix caching stores it once and skips its prefill for everyone after the first. Whether you get the hit depends on where in the prompt the first new token appears.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/prefix_ttft.webm" poster="../../assets/video/prefix_ttft.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: the first user's 2,200-token prompt is computed in full, for a TTFT of 36.9 ms. The second user reuses the 2,000 shared tokens and computes only 200, for a TTFT of 4.9 ms. Both then wait 4.9 ms per token."></video>
<figcaption><b>The second user waits less.</b> They skip the <span class="k-shared">shared tokens</span> and compute only their own, so the first token (TTFT) comes sooner. Decode still reads the whole cache at every step, so the tokens after it arrive no faster. <span class="tag theory">theoretical</span> Llama-3-8B on an H100, with no queue. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K10"></div>

## The question

When can a new request reuse KV that an earlier request already computed, and how much memory
and time-to-first-token (TTFT) does that save? You see the answer in two places: in TTFT for
requests with long shared prompts, and on the bill, where API providers charge less for "cache
hit" input tokens than for misses (Kiely, *Inference Engineering*, §5.3.1).

## Intuition first

The key or value of token *j* depends on every token before it. So a cached block is only
correct for a request whose *whole prefix* up to that block is identical. Matching a block on its
own tokens is not enough: "the cat" after "I fed" and "the cat" after "I sued" have different
KV.

Kiely's example (§5.3.1) is two four-token prompts, "Weather in Paris?" and "Weather in London?".
They share the prefix "Weather in", so the second request reads those two tokens from cache and
computes only the rest. Both end in "?", but that token comes after the first difference, so it
is not reused. Move the city to the front and the prompts share nothing, even though three of the
four tokens are the same. The rule that follows: **a prefix ends at the first novel token, so put
novel tokens as late as you can.**

An engine finds the shared part by hashing each full block together with everything before it:

![1,000 users share one 2,000-token system prompt through chained block hashes](../../assets/excalidraw/panels/paged_attention/07.svg){ .xpanel }

Duplication is not fragmentation (K09). Every slot of a duplicated system prompt holds a real
token; it is just stored fifty times. Paging makes sharing *possible*; prefix caching does it.

<figure class="ie-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="Three 64-token prompts in four blocks of 16. Each block's hash covers its parent's hash. Prompt B differs only in its last token and shares three blocks with prompt A. Prompt C differs only in its first token and shares none.">
<text x="10" y="22" class="t-b">h<tspan baseline-shift="sub" font-size="9">i</tspan> = H(h<tspan baseline-shift="sub" font-size="9">i−1</tspan>, tokens of block i), so a block's hash covers its whole prefix</text>
<text x="10" y="64" class="t-b">Prompt A</text><text x="10" y="80" class="t-sm">64 tokens</text>
<rect x="200" y="44" width="120" height="40" rx="5" class="memory"/><text x="260" y="69" text-anchor="middle" class="t-mono">h0</text>
<rect x="336" y="44" width="120" height="40" rx="5" class="memory"/><text x="396" y="69" text-anchor="middle" class="t-mono">h1</text>
<rect x="472" y="44" width="120" height="40" rx="5" class="memory"/><text x="532" y="69" text-anchor="middle" class="t-mono">h2</text>
<rect x="608" y="44" width="120" height="40" rx="5" class="memory"/><text x="668" y="69" text-anchor="middle" class="t-mono">h3</text>
<path d="M320,64 L336,64" class="ln"/><path d="M456,64 L472,64" class="ln"/><path d="M592,64 L608,64" class="ln"/>
<text x="10" y="129" class="t-b">Prompt B</text><text x="10" y="145" class="t-sm">token 63 differs</text>
<rect x="200" y="109" width="120" height="40" rx="5" class="shared"/><text x="260" y="134" text-anchor="middle" class="t-mono">h0 · hit</text>
<rect x="336" y="109" width="120" height="40" rx="5" class="shared"/><text x="396" y="134" text-anchor="middle" class="t-mono">h1 · hit</text>
<rect x="472" y="109" width="120" height="40" rx="5" class="shared"/><text x="532" y="134" text-anchor="middle" class="t-mono">h2 · hit</text>
<rect x="608" y="109" width="120" height="40" rx="5" class="waste"/><text x="668" y="134" text-anchor="middle" class="t-mono">h3′ · miss</text>
<path d="M320,129 L336,129" class="ln"/><path d="M456,129 L472,129" class="ln"/><path d="M592,129 L608,129" class="ln"/>
<text x="10" y="194" class="t-b">Prompt C</text><text x="10" y="210" class="t-sm">token 0 differs</text>
<rect x="200" y="174" width="120" height="40" rx="5" class="waste"/><text x="260" y="199" text-anchor="middle" class="t-mono">h0′ · miss</text>
<rect x="336" y="174" width="120" height="40" rx="5" class="waste"/><text x="396" y="199" text-anchor="middle" class="t-mono">h1′ · miss</text>
<rect x="472" y="174" width="120" height="40" rx="5" class="waste"/><text x="532" y="199" text-anchor="middle" class="t-mono">h2′ · miss</text>
<rect x="608" y="174" width="120" height="40" rx="5" class="waste"/><text x="668" y="199" text-anchor="middle" class="t-mono">h3′ · miss</text>
<path d="M320,194 L336,194" class="ln"/><path d="M456,194 L472,194" class="ln"/><path d="M592,194 L608,194" class="ln"/>
<text x="10" y="240" class="t-sm">One changed token changes its own block's hash and, through the chain, every hash after it.</text>
</svg>
<figcaption><b>A change late costs one block; a change early costs everything.</b> Prompt B
shares three <span class="k-shared">blocks</span> with A. Prompt C differs in one token, the first,
and every hash after it changes, so it shares none.</figcaption>
</figure>

## Work it by hand

Use blocks of *B* = 16 and 64-token prompts: four blocks each.

- **Differ only at token 0.** Block 0's hash changes, and every later hash includes it. Shared
  blocks: **0**.
- **Differ only at token 63.** Blocks 0–2 hash the same; block 3 differs. Shared blocks: **3**, all
  but one.
- **Identical prompts.** All four hashes match, but the engine must still compute at least one
  token to produce the next token's logits. Our model (like nano-vllm) never serves the prompt's
  last block from cache, so the second request reuses 3 × 16 = **48** tokens, the same as the
  "differ at token 63" case.
- **A partial tail is never hashed.** A 40-token prompt has two full blocks and an 8-token tail.
  Only the two full blocks get hashes and can be shared; the tail is private, because the next
  token written into it differs per request.
- **A timestamp in a 2,000-token system prompt** (125 blocks). At token 10 it sits in block 0, so
  **0** blocks are shared. At token 1,990 it sits in block 124, so **124** of 125 are shared.

The "Weather in" prompts are shorter than one block of 16, so a hash-chained cache shares
nothing between them. A token-granular radix tree shares the **2** tokens of "Weather in", and
**0** when the city comes first.

### Start small: three users, one prefix

Three users send the same 100-token system prompt plus 50 tokens of their own. Count token slots.

- **Without sharing.** Each user stores 100 + 50 = 150 slots: 3 × 150 = **450** slots.
- **With sharing.** The prefix is stored once and each user keeps only their own part:
  100 + 3 × 50 = **250** slots. **200** saved, which is the two duplicate copies of the prefix.
- **Reference counts.** Each shared block starts with refcount **3**, one per user. When the
  first user finishes, its 50 private slots are freed and the count drops to **2**; then **1**;
  when the last user finishes it reaches **0**. Only at 0 may the engine free the prefix blocks,
  or keep them cached for the next user who sends the same prompt.

The count works in blocks too, if the prefix fills whole blocks. With *B* = 10, the prefix is 10
shared blocks and each user has 5 private ones: 45 blocks without sharing, 25 with, the same 450
and 250 slots. With *B* = 16 the last 4 prefix tokens fall in a partial block, which stays private
(the hash rule above), so slightly less is shared. The widget under Build it starts on this example.

<figure class="ie-fig ie-anim">
<video src="../../assets/video/paged_blocks.webm" poster="../../assets/video/paged_blocks.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: three requests get blocks from a pool of 12 four-token blocks through their block tables. A finishes and its blocks return to the free list. D has B's prompt and points at B's blocks with reference count 2. When D writes into the shared half-full block it is copied first."></video>
<figcaption><b>Shared blocks are counted, not copied.</b> From K09: request D has B's prompt, so its block table points at B's blocks and their <span class="k-shared">reference count</span> becomes 2. This is the fork case, which shares the partial last block too and copies it on the first write. Prefix caching shares full blocks only, by hash, so the partial block would stay private from the start. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

### Calculate it: 50 users, one system prompt

Llama-3-8B shape (from `kv_math.MODELS`), BF16, *B* = 16. Fifty users each send the same
2,000-token system prompt plus 200 tokens of their own. All fifty are running at once.

1. **Blocks per request.** ⌈2,200 / 16⌉ = **138** blocks. The shared prompt fills
   2,000 / 16 = **125** of them exactly; the private part needs the other **13**.
2. **Without sharing.** 50 × 138 = **6,900** blocks.
3. **With sharing.** 125 + 50 × 13 = **775** blocks.
4. **Bytes.** One block is 16 × 131,072 = 2 MiB. Without sharing 6,900 × 2 MiB = **13,800 MiB**
   (13.48 GiB); with sharing 775 × 2 MiB = **1,550 MiB**. That is 12,250 MiB freed for other
   requests.
5. **Prefill skipped.** Users 2 to 50 each skip 2,000 tokens: 49 × 2,000 = **98,000** of the
   50 × 2,200 = 110,000 prompt tokens, a hit rate of **89.1%**.
6. **Time saved per hit.** The weights alone cost 2 · P · T = 2 × 8 × 10<sup>9</sup> × 2,000 =
   **3.2 × 10<sup>13</sup> FLOPs** to prefill the shared prompt. At the H100's 989 TFLOP/s
   BF16 peak that is **32.4 ms** of TTFT per request at best, before attention and before any
   queueing.

**Now you try.** Llama-3-70B (5 MiB per block of 16), 100 users, a 4,096-token system prompt and
300 private tokens each. Blocks with and without sharing, the memory in each case, and the hit
rate?

??? success "Answer"
    ⌈4,396 / 16⌉ = **275** blocks per request; the prompt fills 4,096 / 16 = **256**, leaving 19
    private. Without sharing: 100 × 275 = **27,500** blocks = 137,500 MiB (**134.3 GiB**), more
    than one 80 GB GPU. With sharing: 256 + 100 × 19 = **2,156** blocks = 10,780 MiB
    (**10.5 GiB**). Hit rate: 99 × 4,096 = 405,504 of 439,600 prompt tokens, **92.2%**.

## The mechanism

**Hash-chained blocks** (vLLM's automatic prefix caching). Identify each full block by a hash of
its parent's hash and its own tokens:

$$
h_0 = H(\varnothing,\ x_{1..B}),\qquad h_i = H\big(h_{i-1},\ x_{iB+1..(i+1)B}\big).
$$

A global table maps *h* to a physical block. On admission, walk the prompt's blocks in order and
stop at the first miss. Every block before it is a hit: its reference count goes up and its
prefill is skipped. Freed blocks keep their hash and go to the tail of the free list, so they can
still be hit until they are reallocated; the free list is the LRU order. A hit compares the
stored tokens too, so a hash collision can't serve the wrong KV.

**Radix tree** (SGLang's RadixAttention, Zheng et al.,
[arXiv 2312.07104](https://arxiv.org/abs/2312.07104)). Store cached sequences in a tree whose
edges are runs of tokens. A request matches the longest path from the root, splitting an edge if
it diverges mid-run. Each node has a lock count (running requests using it). Unlocked leaves stay
cached and are evicted leaf-first in LRU order. Matching is at token granularity, and the tree
makes the structure explicit: the system prompt at the root, conversations as branches.

| | Hash-chained blocks | Radix tree |
|---|---|---|
| Granularity | full blocks of *B* tokens | single tokens (SGLang's default page size is 1) |
| Lookup | one hash per block, walk until the first miss | walk the tree from the root |
| Eviction | LRU via the free list, tail blocks first | LRU over unlocked leaves |
| Partial tail | private, never shared | shared up to the divergence |

Both answer one question: how many prompt tokens can skip prefill? Prefix caching cuts TTFT and
memory. It does not change time per output token, because decode still reads the whole cache.

**Order the prompt for hits.** Put what changes least first: **system prompt → tool definitions →
documents → conversation history → the user's new message.** Anything that varies per request (a
timestamp, a request id, a user name) goes at the end, or out of the prompt.

[Step 8 · Prefix sharing](../../path/08-prefix-sharing.md) derives the reference-count lifecycle
and compares the two designs on a multi-turn workload.

## Build it

[`prefix.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/prefix.py)
has both designs. The hash chain covers full blocks only:

```python
def block_hashes(tokens, block_size):
    """Chained hashes of the *full* blocks of ``tokens``."""
    out, parent = [], ""
    for i in range(len(tokens) // block_size):
        chunk = tokens[i * block_size:(i + 1) * block_size]
        h = hashlib.sha256((parent + ":" + ",".join(map(str, chunk))).encode()).hexdigest()[:16]
        out.append(h)
        parent = h
    return out
```

`HashBlockCache.acquire(tokens)` returns the block table and the number of tokens served from
cache; `RadixCache.insert` and `match` do the same at token granularity. The 50-user calculation,
run on the real cache:

```text
$ uv run python -c "from inference_lab import prefix as P; c = P.HashBlockCache(1000, 16); hit = sum(c.acquire(list(range(2000)) + [10**7 + u*10_000 + i for i in range(200)])[1] for u in range(50)); print(1000 - len(c.free), hit)"
775 98000
```

Every number on this page is pinned in `tests/test_kv_track_numbers.py` (`test_k10_*`). The
notebook `sota_01_radix_prefix_cache` ([S01](../../sota/techniques.md), [notebooks](../../lab/notebooks.md))
runs both caches on shared-prompt and multi-turn traces. Try it: change the number of users and
the block size, and switch sharing off to see the duplication come back. Press "Finish one user"
to step the refcount 3 → 2 → 1 → 0, then pick the 50-user preset for the case above.

<div data-widget="prefix"></div>

## In production

vLLM caches prefixes by default with hash-chained blocks, SGLang with its radix tree, and
TensorRT-LLM calls it block reuse. API providers expose the same mechanism with a lower price
for cached input tokens.

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | [`--enable-prefix-caching`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `True` | share full blocks across requests by chained hash |
| vLLM | `--prefix-caching-hash-algo` | `sha256` | the block hash; `sha256_cbor`, `xxhash` and `xxhash_cbor` are the alternatives |
| SGLang | [`--disable-radix-cache`](https://docs.sglang.io/advanced_features/server_arguments.html) | `False` | turn off RadixAttention prefix reuse |
| SGLang | `--radix-eviction-policy` | `lru` | which unlocked leaves go first: `lru` or `lfu` |
| SGLang | `--schedule-policy` | `fcfs` | `lpm` (longest prefix match) orders the queue to raise hits |
| SGLang | `--enable-cache-report` | `False` | return the cached token count in `usage.prompt_tokens_details` |
| TensorRT-LLM | [`KvCacheConfig.enable_block_reuse`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | `True` | reuse KV blocks across requests |
| TensorRT-LLM | `KvCacheConfig.enable_partial_reuse` | `True` | reuse blocks that only partly match |
| HF transformers | [`ContinuousBatchingConfig.allow_block_sharing`](https://huggingface.co/docs/transformers/main/en/continuous_batching) | `True` | prefix caching in `generate_batch`; switched off automatically for sliding-window models |

Versions: the vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
vLLM defaults read from its `CacheConfig` API page; TensorRT-LLM defaults read from
`tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI: tensorrt-llm 1.2.1).

**What to watch.** vLLM exports two counters, both in tokens: `vllm:prefix_cache_queries` and
`vllm:prefix_cache_hits` (checked 2026-10-11 on the vLLM *Production metrics* page). The hit
rate is hits / queries; in the 50-user example it is 98,000 / 110,000 = 89.1%. A hit rate that
drops after a template change is the classic symptom of a new novel token near the start.

**Failure modes.**

- **Template drift.** A timestamp, request id or reordered tool list near the top of the prompt
  breaks every later block's hash. The hit rate collapses with no error anywhere.
- **Eviction thrash.** If the hot prefixes don't fit in the pool, LRU evicts what is about to be
  reused.
- **Routing.** With several replicas, a prefix cache only helps if the request lands on the
  replica that holds the prefix (cache-aware routing, [K16](16-kv-across-machines.md)).
- **Isolation.** A hit makes TTFT faster, and that timing leaks. Multi-tenant deployments isolate
  caches per tenant, for example by mixing a per-tenant salt into the block hash.

## Where research is going

- **Reuse that isn't a prefix.** Retrieved documents rarely sit at the same position twice.
  CacheBlend (Yao et al., [arXiv 2405.16444](https://arxiv.org/abs/2405.16444)) reuses each
  chunk's precomputed KV wherever it appears and recomputes a small subset of tokens to restore
  cross-attention. Reported by Yao et al.: TTFT 2.2–3.3× lower and throughput 2.8–5× higher than
  full recompute, without losing quality. Kiely notes that CacheBlend and LMCache both support
  non-prefix reuse.
- **A cache outside the engine.** [LMCache](../../sota/hybrid-memory.md#lmcache) stores KV in CPU,
  storage or remote tiers and shares it across engines and queries.
- **A cache across the cluster.** [Mooncake](../../sota/hybrid-memory.md#mooncake) pools the spare
  DRAM and SSD of a GPU cluster and schedules requests to where their prefix lives ([K16](16-kv-across-machines.md)).
- **Agent-aware eviction.** [KVFlow](../../sota/index.md#advanced) replaces LRU with "steps until
  this agent runs again" and prefetches the next agent's prefix.

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2023 | PagedAttention / vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | reference-counted blocks: parallel samples share a prompt's KV, with copy-on-write ([card](../../sota/hybrid-memory.md#pagedattention)) |
| 2023 | SGLang RadixAttention ([arXiv 2312.07104](https://arxiv.org/abs/2312.07104)) | automatic reuse across requests in a radix tree; reported by Zheng et al.: up to 6.4× higher throughput |
| 2024 | CacheBlend ([arXiv 2405.16444](https://arxiv.org/abs/2405.16444)) | reuse KV for chunks that are not a prefix, recomputing a few tokens |
| 2024 | Mooncake ([arXiv 2407.00079](https://arxiv.org/abs/2407.00079)) | a cluster-wide KV pool in DRAM and SSD ([card](../../sota/hybrid-memory.md#mooncake)) |
| 2025 | LMCache ([arXiv 2510.09665](https://arxiv.org/abs/2510.09665)) | a KV layer shared across engines; reported by Liu et al.: up to 15× throughput with vLLM ([card](../../sota/hybrid-memory.md#lmcache)) |

Settled: exact prefix caching is on by default in the major engines. Open: reusing KV that isn't a
prefix without losing quality, and prefix reuse for state layers (K08), whose state can't be cut
at an arbitrary token.

## Check yourself

??? question "A 2,000-token system prompt, B = 16. A timestamp is inserted at token 10, or at token 1,990. How many blocks are shared in each case?"
    At token 10 the timestamp is in block 0, and every later hash depends on block 0: **0** of 125
    blocks shared. At token 1,990 it is in block 124: **124** of 125 shared. Move variable content
    to the end.

??? question "Two requests send exactly the same 64-token prompt. Why does the second one reuse only 48 tokens in our model?"
    The forward pass must produce logits for the next token, so at least one prompt token is
    always computed. Our cache, like nano-vllm, never serves the prompt's last block, so it reuses
    3 × 16 = **48** tokens and recomputes the last 16.

??? question "Your vLLM counters read 98,000 prefix-cache hits out of 110,000 queries. What is the hit rate, and what does a sudden drop usually mean?"
    98,000 / 110,000 = **89.1%**. A sudden drop with unchanged traffic usually means a template
    change put a novel token early in the prompt, or the hot prefixes no longer fit and LRU is
    evicting them.

??? question "Judgement: a RAG prompt has a system prompt, the user's question, five retrieved chunks and the current date. In what order do you put them?"
    System prompt first, then anything stable across requests (tool definitions), then the
    retrieved chunks, then the user's question, with the date at the very end or dropped. The
    chunks change per query, so they still break the prefix there; if the same chunks recur at
    different positions, that is a job for non-prefix reuse (CacheBlend, LMCache). Practice:
    [Q31](../interview_questions.md#q31).

More practice: [Q56 · Reference counts and copy-on-write](../interview_questions.md#q56).

## Takeaways

- A cached block is valid only for an identical whole prefix, so a prefix ends at the first novel token.
- Put stable content first and per-request content last: system → tools → documents → history → user.
- Fifty users sharing a 2,000-token prompt on Llama-3-8B need 775 blocks instead of 6,900, and skip 89.1% of prompt prefill.
- Prefix caching cuts TTFT and memory; it does not change time per output token.
- Watch hits / queries in tokens: a drop after a deploy usually means template drift.

<div data-widget="checkpoint" data-module="K10"></div>
