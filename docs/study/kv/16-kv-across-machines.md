---
title: "K16 · KV across machines"
description: >-
  Once you run many replicas, KV has to be in the right place. Route a chat to the replica that
  holds its history, hand a prompt's KV from a prefill pool to a decode pool, or split one huge
  context over a ring of GPUs. Worked numbers from a routing simulation, the transfer arithmetic,
  and the engine knobs.
---

# K16 · KV across machines

<p class="lede">K15 moved KV down the ladder inside one server. A production service is many servers. Each replica has its own prefix cache, so a chat whose third turn lands on a different replica from its second recomputes its whole history. A prompt prefilled on one GPU may be decoded on another. And a million-token context does not fit on any single GPU. All three are the same problem: the KV is on one machine and the work is on another.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/kv_transfer.webm" poster="../../assets/video/kv_transfer.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: GPU 1 reads a 100,000-token prompt in 2.74 seconds, sends 6.55 GB of cache over the network in 131 ms, and GPU 2 writes the answer while GPU 1 starts the next prompt."></video>
<figcaption><b>Split the two jobs.</b> One GPU <span class="k-compute">reads prompts</span>, another <span class="k-memory">writes answers</span>, and the <span class="k-shared">cache crosses the network once</span>. The time bar is to scale up to the first token. <span class="tag theory">theoretical</span> The toy 7B from K03 over InfiniBand at 50 GB/s. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K16"></div>

## The question

With many GPUs and many replicas, where should a request's KV be computed, where should it live,
and when is it worth moving it over the network? Three concrete cases:

1. **Routing.** Which replica should serve the next turn of a chat so that it hits the cache?
2. **Hand-off.** Prefill and decode on separate GPU pools: what does moving the prompt's KV cost?
3. **Splitting.** One context too large for one GPU: what crosses the links, and when does the
   network, not HBM, become the limit?

You meet the first as a fleet whose prefix hit rate is far below what one big cache would get; the
second as a TTFT problem that chunked prefill alone cannot fix; the third as a long-context
request that OOMs on every single GPU.

## Intuition first

**Routing.** Every chat turn resends the whole conversation. The replica that served the last turn
already holds all of it but the newest message. Send the turn anywhere else and that replica has
only the system prompt in cache. Kiely (*Inference Engineering*, §5.3.3) puts it simply: route a
user in a long conversation to the same replica whenever possible. The cost is balance: a sticky
router can pile busy sessions on one replica. The survey by Xu, Khaira and Singh
([arXiv 2603.20397](https://arxiv.org/abs/2603.20397), §5.5) adds the other half for multi-turn
chat: methods that permanently drop tokens (H2O-style eviction, K12) are a poor fit, because a
later turn may need them, and so are high-latency designs such as FlexGen, because a person is
waiting. Keeping the whole history and reusing it on the right replica avoids both.

**Hand-off.** Prefill is compute-bound and decode is bandwidth-bound (K04). On one GPU they fight:
a long prefill delays every decoding user's next token. Run them on separate pools and the fight
stops, but the prompt's KV must cross the network once, from the prefill pool to the decode pool.

**Splitting.** Context parallelism gives each GPU a slice of the sequence. Each GPU holds its
slice's KV, but attention needs every query to see every earlier key, so blocks of K/V (or partial
results) travel between GPUs. Capacity stops being the limit; the links between GPUs start to be.

![A million tokens over four GPUs: each holds a quarter of the KV and passes it round a ring](../../assets/excalidraw/panels/serving_stack/05.svg){ .xpanel }

The derivations of parallelism and disaggregation are in
[Step 12 · Scaling out](../../path/12-scaling-out.md). This page works the KV side of each.

## Work it by hand

### Routing: a chat trace by hand

The trace in `routing.chat_trace`: **24** sessions share a **512**-token system prompt, and each
has **6** turns. Every turn adds **64** new tokens and resends the history, so turn *i* of a session
is 512 + 64*i* tokens long. The turns of different sessions are interleaved at random.

1. **Prompt tokens sent.** One session sends 6 × 512 + 64 × (1 + 2 + … + 6) = 3,072 + 1,344 =
   4,416 tokens. All 24: **105,984**.
2. **Tokens that must be computed at least once.** The system prompt once, plus each session's
   new tokens: 512 + 24 × 6 × 64 = **9,728**.
3. **The ceiling.** With one infinite cache, everything else is a hit:
   1 − 9,728 / 105,984 = **90.8%**.
4. **Four replicas, session affinity.** Each session always meets the same replica, so it still
   never recomputes its own history. The only extra cost: each of the four replicas computes the
   system prompt once, 3 × 512 more tokens. Ceiling: 1 − 11,264 / 105,984 = **89.4%**.
5. **Four replicas, round-robin.** A session's next turn lands wherever the counter points, so it
   usually finds only the system prompt and its own turns that happened to land there. No
   short formula; run it.

```text
$ uv run python -c "from inference_lab import routing as R; t = R.chat_trace(24, 6, 512, 64); [print(p, round(R.simulate(t, 4, 8000, p), 3)) for p in R.POLICIES]; print('ceiling', round(R.best_possible(t), 3))"
round_robin 0.764
session_affinity 0.894
ceiling 0.908
```

With 8,000 tokens of cache per replica, affinity reaches its 89.4% ceiling; round-robin gets
**76.4%**. In tokens: round-robin serves 81,024 from cache and prefills 105,984 − 81,024 =
**24,960**; affinity serves 94,720 and prefills **11,264**, 2.2× fewer. The Mooncake team writes the ideal prefill speedup from a hit rate *r* as
1 / (1 − *r*): **4.25×** for round-robin against **9.41×** for affinity. Near the ceiling, every
point of hit rate is worth a lot.

**How much cache?** The same trace, sweeping the cache per replica:

| Cache per replica (tokens) | 1 replica | 4 replicas, round-robin | 4 replicas, affinity |
|---|---|---|---|
| 2,000 | 74.6% | 72.2% | 85.1% |
| 4,000 | 80.7% | 75.2% | 89.4% |
| 8,000 | 89.9% | 76.4% | 89.4% |
| 16,000 | 90.8% | 76.4% | 89.4% |
| 32,000 | 90.8% | 76.4% | 89.4% |
| 64,000 | 90.8% | 76.4% | 89.4% |

Two lessons. First, hit rate saturates: past the working set (about 9,700 distinct tokens here,
spread over four replicas), more cache buys nothing. The Mooncake team found the same shape on a
real agent trace (reported in [kvcache.ai, June 2026](https://kvcache.ai/blog/calculate-kvcache-cache-budge/):
hit rate 84.2% at 512 GB and 88.5% at 2 TB), and concluded that a small DRAM tier plus a larger
SSD tier is the cost-effective design. Second, routing is worth more than capacity: round-robin
with 64,000 tokens per replica (76.4%) loses to affinity with 4,000 (89.4%).

### Calculate it: the P/D hand-off for the toy 7B

The toy 7B from K03 (65,536 B per token), a 100,000-token prompt, prefilled on one H100 pool and
decoded on another, linked by InfiniBand NDR at 50 GB/s.

1. **KV to move:** 65,536 × 100,000 = **6.55 GB**.
2. **Transfer:** 6.5536 × 10<sup>9</sup> ÷ 5.0 × 10<sup>10</sup> B/s = **131 ms**.
3. **Prefill, for scale** (`disagg.prefill_time`, K04's roofline at peak): linear layers
   1.4 × 10<sup>15</sup> FLOPs plus causal attention 1.3 × 10<sup>15</sup> FLOPs, about
   **2.74 s**.
4. **Ratio:** 0.131 / 2.74 = **4.8%**. Sent layer by layer while later layers are still being
   prefilled, most of it hides.

<figure class="ie-fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Prefill/decode disaggregation: a prefill pool computes the prompt KV of the toy 7B, 100,000 tokens, 6.55 GB, in about 2.74 s at peak on an H100, then hands the KV to a decode pool over the network once: 131 ms over InfiniBand NDR at 50 GB/s, 4.8 percent of the prefill. The decode pool streams tokens. TTFT is set by the prefill pool, TPOT by the decode pool.">
<text x="10" y="18" class="t-b">P/D disaggregation: the KV crosses the network once per request</text>
<rect x="20" y="40" width="230" height="120" rx="6" class="compute"/>
<text x="135" y="64" text-anchor="middle" class="t-b">Prefill pool</text>
<text x="135" y="86" text-anchor="middle" class="t-sm">compute-bound: sets TTFT</text>
<text x="135" y="106" text-anchor="middle" class="t-sm">100K-token prompt, toy 7B</text>
<text x="135" y="126" text-anchor="middle" class="t-sm">≈ 2.74 s at H100 peak</text>
<rect x="470" y="40" width="230" height="120" rx="6" class="memory"/>
<text x="585" y="64" text-anchor="middle" class="t-b">Decode pool</text>
<text x="585" y="86" text-anchor="middle" class="t-sm">bandwidth-bound: sets TPOT</text>
<text x="585" y="106" text-anchor="middle" class="t-sm">reads the KV every step,</text>
<text x="585" y="126" text-anchor="middle" class="t-sm">never waits on a prefill</text>
<path d="M252,100 L459.0,100.0" class="ln" style="stroke-width:3"/><polygon points="468.0,100.0 459.0,95.0 459.0,105.0" class="f-ink2"/>
<rect x="280" y="62" width="160" height="22" rx="4" class="shared"/><text x="360" y="78" text-anchor="middle" class="t-b">KV: 6.55 GB</text>
<text x="360" y="124" text-anchor="middle" class="t-sm">IB NDR, 50 GB/s</text>
<text x="360" y="140" text-anchor="middle" class="t-sm">131 ms = 4.8 % of prefill</text>
<text x="10" y="190" class="t-sm">t_transfer = tokens × bytes per token ÷ link bandwidth = 100,000 × 65,536 B ÷ 50 GB/s = 131 ms.</text>
<text x="10" y="210" class="t-sm">Sent layer by layer, it overlaps the prefill of the next layers, so little of it adds to TTFT.</text>
<text x="10" y="230" class="t-sm">Over 100GbE (12.5 GB/s) the same hand-off takes 524 ms: 19 % of the prefill.</text>
</svg>
<figcaption><b>The hand-off.</b> The <span class="k-compute">prefill pool</span> computes the
prompt's KV and sends it once; the <span class="k-memory">decode pool</span> streams tokens without
ever pausing for a prefill. The <span class="k-shared">KV transfer</span> is the price: here 131 ms
against a 2.74 s prefill.</figcaption>
</figure>

For a real model, Llama-3-70B with an 8K prompt (1.26 s of prefill at peak), `disagg.transfer_ratio`
gives transfer / prefill per link:

| Link (nominal, per GPU) | GB/s | Transfer | Transfer / prefill |
|---|---|---|---|
| NVLink 4 (H100) | 450 | 6.0 ms | 0.005 |
| PCIe Gen5 x16 | 64 | 41.9 ms | 0.033 |
| InfiniBand NDR 400G | 50 | 53.7 ms | 0.043 |
| RoCE 200G | 25 | 107 ms | 0.085 |
| 100GbE TCP | 12.5 | 215 ms | 0.171 |

**Now you try.** The same toy hand-off over 100GbE TCP at 12.5 GB/s. How long, and what share of
the prefill?

??? success "Answer"
    6.5536 × 10<sup>9</sup> ÷ 1.25 × 10<sup>10</sup> = **524 ms**, and 0.524 / 2.74 = **19%** of
    the prefill. Worth it only if the transfer overlaps well; over InfiniBand NDR (50 GB/s) it is
    a quarter of that.

### Calculate it: one hop of context parallelism

The toy 7B with a **1,000,000**-token context split over **4** H100s: 250,000 tokens each.

1. **KV in all:** 65,536 × 10<sup>6</sup> = **65.5 GB**. With 14 GB of weights and K03's 10%
   reserve, one 80 GB H100 has 0.9 × 80 − 14 = 58 GB for KV: it does not fit. Per GPU:
   250,000 × 65,536 = **16.4 GB**.
2. **One block, one layer:** per layer the toy stores 2 × 8 × 64 × 2 = 2,048 B per token, so a
   250,000-token block is 250,000 × 2,048 = **512 MB**.
3. **One hop of that block:** over NVLink 4 at 450 GB/s, **1.14 ms**; over InfiniBand NDR at
   50 GB/s, **10.2 ms**. Reading the same 512 MB from local HBM takes **0.153 ms**. The link is
   3,350 / 450 = **7.4×** (NVLink) to **67×** (InfiniBand) slower than HBM: wherever KV must cross
   it, the link, not HBM, sets the pace.
4. **Prefill hides it.** Attention of a 250K query block against a 250K key block, one layer:
   4 × 32 heads × 64 × 250,000² = 5.12 × 10<sup>14</sup> FLOPs, **0.52 s** at peak. A 1.14 ms hop
   (even a 10.2 ms one) disappears behind it.
5. **Decode would not.** One new token has almost no compute. If decode moved K/V round the ring,
   each step would ship 3 hops × 32 layers × 512 MB = 49 GB per GPU, about **109 ms** over NVLink,
   against **4.9 ms** to read the GPU's own 16.4 GB from HBM. So decode keeps K/V where it is,
   sends the query, and gathers partial outputs: 32 heads × 64 × 2 B = **4,096 B** per layer per
   GPU, plus the softmax statistics.

<figure class="ie-fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Context parallelism, ring attention: one 1,000,000-token sequence of the toy 7B split over four GPUs, 250,000 tokens and 16.4 GB of KV each. Each GPU passes its K/V block to the next GPU round the ring while it computes attention on the block it holds. One hop moves 512 MB per layer: 1.14 ms over NVLink, 10.2 ms over InfiniBand NDR, against 0.15 ms to read the same bytes from HBM. In prefill the 0.52 s of attention per block pair hides the transfer; in decode, moving K/V would cost about 109 ms per token against 4.9 ms reading it locally, so decode exchanges queries and partial outputs instead.">
<text x="10" y="18" class="t-b">Ring attention: 1M tokens of the toy 7B over 4 GPUs</text>
<rect x="40" y="34" width="240" height="70" rx="6" class="memory"/>
<text x="160" y="56" text-anchor="middle" class="t-b">GPU 0 · tokens 0–250K</text>
<text x="160" y="76" text-anchor="middle" class="t-sm">its own queries and 16.4 GB of K/V</text>
<rect x="100" y="84" width="120" height="12" class="compute"/><text x="160" y="94" text-anchor="middle" class="t-sm">attention on held block</text>
<rect x="440" y="34" width="240" height="70" rx="6" class="memory"/>
<text x="560" y="56" text-anchor="middle" class="t-b">GPU 1 · tokens 250K–500K</text>
<text x="560" y="76" text-anchor="middle" class="t-sm">its own queries and 16.4 GB of K/V</text>
<rect x="500" y="84" width="120" height="12" class="compute"/><text x="560" y="94" text-anchor="middle" class="t-sm">attention on held block</text>
<rect x="440" y="196" width="240" height="70" rx="6" class="memory"/>
<text x="560" y="218" text-anchor="middle" class="t-b">GPU 2 · tokens 500K–750K</text>
<text x="560" y="238" text-anchor="middle" class="t-sm">its own queries and 16.4 GB of K/V</text>
<rect x="500" y="246" width="120" height="12" class="compute"/><text x="560" y="256" text-anchor="middle" class="t-sm">attention on held block</text>
<rect x="40" y="196" width="240" height="70" rx="6" class="memory"/>
<text x="160" y="218" text-anchor="middle" class="t-b">GPU 3 · tokens 750K–1M</text>
<text x="160" y="238" text-anchor="middle" class="t-sm">its own queries and 16.4 GB of K/V</text>
<rect x="100" y="246" width="120" height="12" class="compute"/><text x="160" y="256" text-anchor="middle" class="t-sm">attention on held block</text>
<path d="M282,69 L429.0,69.0" class="ln" style="stroke-width:2"/><polygon points="438.0,69.0 429.0,64.0 429.0,74.0" class="f-ink2"/>
<text x="360" y="62" text-anchor="middle" class="t-sm">K/V block</text>
<path d="M560,106 L560.0,185.0" class="ln" style="stroke-width:2"/><polygon points="560.0,194.0 565.0,185.0 555.0,185.0" class="f-ink2"/>
<path d="M438,231 L291.0,231.0" class="ln" style="stroke-width:2"/><polygon points="282.0,231.0 291.0,236.0 291.0,226.0" class="f-ink2"/>
<path d="M160,194 L160.0,115.0" class="ln" style="stroke-width:2"/><polygon points="160.0,106.0 155.0,115.0 165.0,115.0" class="f-ink2"/>
<rect x="200" y="122" width="320" height="58" rx="6" class="shared"/>
<text x="360" y="140" text-anchor="middle" class="t-b">One hop, one layer: 250K × 2,048 B = 512 MB</text>
<text x="360" y="157" text-anchor="middle" class="t-sm">NVLink 4: 1.14 ms · InfiniBand NDR: 10.2 ms</text>
<text x="360" y="172" text-anchor="middle" class="t-sm">the same bytes from local HBM: 0.15 ms</text>
<text x="10" y="292" class="t-b">Prefill</text><text x="70" y="292" class="t-sm">attention on one 250K × 250K block pair: 0.52 s per layer, so a 1.14 ms hop hides behind it.</text>
<text x="10" y="314" class="t-b">Decode</text><text x="70" y="314" class="t-sm">one new query: moving K/V round the ring is ~109 ms per token, reading it locally 4.9 ms.</text>
<text x="70" y="334" class="t-sm">So decode keeps K/V in place and exchanges the query and 4 KB of partial output per layer.</text>
</svg>
<figcaption><b>Ring attention over four GPUs.</b> Each GPU owns a quarter of the
<span class="k-memory">KV</span> and runs <span class="k-compute">attention</span> on the block it
holds while passing that block to its neighbour. After three hops every query has met every key.
In <span class="k-shared">the centre</span>, one hop's cost: what decides whether communication
hides behind compute. Derivation: <a href="../../path/12-scaling-out.html">Step 12.3</a>.</figcaption>
</figure>

## The mechanism

**Cache-aware routing.** A router keeps, per replica, an estimate of what that replica has cached:
a radix tree of the prompts it sent there (approximate), or KV events the engines publish (exact).
For each request it scores replicas by matched prefix length and by load:

- `round_robin` ignores the cache: turn *i* goes to replica *i* mod *N*.
- `session_affinity` hashes the session id to a replica: every turn of a chat meets its history.
- Prefix-aware (SGLang's `cache_aware`, vLLM production stack's `prefixaware`, llm-d's prefix
  scorer) picks the replica with the longest cached prefix, unless the load is too uneven, in which
  case it balances load instead.

Our simulator gives each replica a `RadixCache` (K10) with LRU eviction and counts hits:

$$
\text{hit rate} = \frac{\sum_{\text{turns}} \text{tokens served from the replica's cache}}{\sum_{\text{turns}} \text{prompt tokens}} \;\le\; 1 - \frac{\text{distinct tokens}}{\text{prompt tokens}} .
$$

**Prefill/decode disaggregation** (DistServe, Zhong et al., OSDI 2024,
[arXiv 2401.09670](https://arxiv.org/abs/2401.09670); Splitwise, Patel et al., ISCA 2024,
[arXiv 2311.18677](https://arxiv.org/abs/2311.18677); Mooncake, Qin et al.,
[arXiv 2407.00079](https://arxiv.org/abs/2407.00079)). Prefill sets TTFT, decode sets TPOT, and each
pool is sized for its own target. The price is one transfer per request:

$$
t_{\text{xfer}} = \frac{T_p\, m_{\text{tok}}}{\beta_{\text{link}}}, \qquad
\frac{t_{\text{xfer}}}{t_{\text{prefill}}} \approx \frac{m_{\text{tok}}\,F}{\beta_{\text{link}}\,(2P_{\text{active}} + \text{attention})} .
$$

The ratio is K15's crossover in another form: the same bytes per token against the same FLOPs per
token. Models with small KV per parameter (GQA, MLA, big models) disaggregate cheaply.

**Disaggregation and chunked prefill are both answers to TTFT.** The
[TTFT/TPOT table in K04](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot) sends a high TTFT
with a fine TPOT to the queue and the prefill. Chunked prefill
([K11](11-cache-pressure.md#the-mechanism)) is the single-pool fix: it caps each iteration at a
token budget, so a long prompt never stalls decodes, but every iteration still carries prompt
chunks. Disaggregation is the multi-pool fix: no prompt chunk ever enters a decode iteration, at
the cost of the hand-off and two pools to size. Start with chunked prefill; disaggregate when
prompts are long, traffic is large, and the fabric is RDMA.

**Context parallelism.** Split the sequence over *N* GPUs. Two ways to compute attention:

- **Ring (prefill).** Each GPU keeps its queries and passes its K/V block round the ring; after
  *N* − 1 hops every query has seen every key. Partial softmax results are merged with the
  online-softmax rule from FlashAttention (running max and sum). The transfer hides when one
  block's attention takes longer than one block's hop.
- **Partial outputs (decode).** K/V stays put; each GPU attends the new query over its own slice
  and returns its partial output and softmax statistics, merged with the same rule. Tiny
  messages, but one round trip per layer per token, so latency, not bandwidth, sets the cost.

**Speculative decoding** also attacks per-token latency, by checking several drafted tokens per
weight read. It is not about where KV lives, so Part 2 covers it
([preview: Step 12.2](../../path/12-scaling-out.md)).

## Build it

[`routing.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/routing.py)
builds the chat trace and runs both policies over per-replica radix caches:

```python
def simulate(trace, replicas, capacity_tokens, policy):
    """Fraction of prompt tokens served from a replica's prefix cache."""
    ...
    caches = [RadixCache(capacity_tokens) for _ in range(replicas)]
    for i, turn in enumerate(trace):
        r = i % replicas if policy == "round_robin" else turn.session % replicas
        h, path = caches[r].insert(list(turn.tokens))   # hit = longest cached prefix
        caches[r].release(path)
        hit += h
        total += len(turn.tokens)
    return hit / total
```

A cache smaller than the longest prompt raises a clear `ValueError` ("smaller than the longest
prompt") instead of failing deep inside the radix tree. The hand-off arithmetic is
[`disagg.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/disagg.py)
(`transfer_time`, `prefill_time`, `transfer_ratio`).

<span class="tag theory">theoretical</span> The routing numbers come from a simulated trace with a
fixed seed; the transfer numbers from nominal link speeds and peak FLOP/s. Every number on this page
is pinned in `tests/test_routing.py` and `tests/test_kv_track_numbers.py` (`test_k16_*`).

## In production

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs and source):

| Engine | Knob | Default | What it changes for KV across machines |
|---|---|---|---|
| vLLM | [`--kv-transfer-config`](https://docs.vllm.ai/en/latest/features/disagg_prefill.html) | not set | a KV connector for P/D hand-off, such as `NixlConnector`, `MooncakeConnector` or `LMCacheConnectorV1`; the docs mark disaggregated prefill experimental |
| vLLM | [`--decode-context-parallel-size`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) (`-dcp`) | `1` | ranks that shard the decode KV cache |
| vLLM | `--prefill-context-parallel-size` (`-pcp`) | `1` | ranks that split the prefill |
| vLLM | `--kv-events-config` | not set | publish cache events, which exact prefix-aware routers consume |
| vLLM production stack | [`--routing-logic`](https://github.com/vllm-project/production-stack) · `--session-key` | no default · `None` | `roundrobin`, `session`, `prefixaware`, `kvaware`, `disaggregated_prefill` and more; the header that identifies a session |
| SGLang | [`--disaggregation-mode`](https://docs.sglang.io/advanced_features/server_arguments.html) | `null` (not disaggregated) | run this server as the `prefill` or the `decode` side |
| SGLang | `--disaggregation-transfer-backend` | `mooncake` | the library that moves KV between the pools |
| SGLang | `--attn-cp-size` · `--dcp-size` | `1` · `1` | attention and decode context parallelism |
| SGLang Model Gateway | [`--policy`](https://docs.sglang.io/advanced_features/sgl_model_gateway.html) | `cache_aware` | also `round_robin`, `random`, `power_of_two`, `bucket` |
| SGLang Model Gateway | `--cache-threshold` · `--balance-abs-threshold` · `--balance-rel-threshold` | `0.3` · `64` · `1.5` | minimum prefix match to follow the cache; load gaps that switch to balancing |
| TensorRT-LLM | [`cache_transceiver_config`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | `None` (prototype) | KV hand-off for disaggregated serving; `backend` is `DEFAULT`, `UCX`, `NIXL`, `MOONCAKE` or `MPI` |
| TensorRT-LLM | `context_parallel_size` | `1` | context parallelism |

Versions: the vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21);
the production-stack choices read from `src/vllm_router/parsers/parser.py` on `main`; TensorRT-LLM
defaults read from `tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI: tensorrt-llm 1.2.1).
Outside the engines, [llm-d](https://llm-d.ai/docs/guide/Installation/precise-prefix-cache-aware)
documents a "precise prefix-cache aware" scheduler fed by vLLM's KV events, and NVIDIA Dynamo
ships KV-aware routing with NIXL for transfers.

**Stickiness against balance.** Pure affinity routes a hot session to one replica no matter how
busy it is. Prefix-aware routers therefore follow the cache only while load is roughly even. In
SGLang's gateway, the `--balance-abs-threshold` and `--balance-rel-threshold` settings set when it
stops following the cache and rebalances; the current gateway page describes them only as the
absolute and relative load differences "before rebalancing". The older SGLang router docs state
the rule: the system counts as imbalanced only when both are exceeded. Tune the thresholds on your own trace: the table above shows how much hit
rate a wrong choice gives away.

**Scale-down.** When an autoscaler removes a replica, its G1 and G2 caches vanish, and its sessions
recompute their history on whichever replica they land on next. Kiely (§5.3.3) suggests a global
cache in networked storage (G4) shared by all replicas: routing still matters, because a replica
with the KV in HBM beats one reading it from G4, but nothing precomputed is lost when nodes cycle.
K15's crossover says when reading from G4 beats recomputing.

**What to watch.** The fleet-wide prefix hit rate against the single-cache ceiling (the gap is what
routing loses), per-replica load spread (what stickiness costs), KV transfer time per request in
disaggregated setups, and TTFT split into queue, transfer and prefill.

**Failure modes.**

- **Hot-spotting.** One popular session or prefix pins a replica at 100% while the others idle.
- **Router drift.** An approximate router's tree diverges from what the engines actually evicted,
  so it routes to replicas that no longer hold the prefix.
- **Transfer on the critical path.** A hand-off over a slow or congested link adds straight to
  TTFT; the ratio table says when that is likely.
- **Context parallelism for decode on a slow fabric.** Per-layer round trips add latency to every
  token; keep CP groups inside an NVLink domain where you can.

## Where research is going

- **A KV pool across the cluster.** [Mooncake](../../sota/hybrid-memory.md#mooncake) pools the spare
  DRAM and SSD of the GPU servers and schedules requests to where their prefix lives. Reported by
  Qin et al.: up to 525% higher throughput in some simulated scenarios; Kimi handles 75% more
  requests under real workloads.
- **A KV layer outside the engine.** [LMCache](../../sota/hybrid-memory.md#lmcache) moves KV between
  engines, tiers and the prefill and decode pools. Reported by Liu et al.: up to 15× throughput with
  vLLM on multi-round QA and document analysis.
- **Splitting phases.** DistServe and Splitwise showed that separating prefill from decode raises
  goodput under latency targets; engines now ship it, still marked experimental or prototype.
- **Long context across GPUs.** Ring attention and decode context parallelism move partial results
  instead of whole caches; which to use depends on the fabric.

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2023 | Ring Attention (Liu et al., [arXiv 2310.01889](https://arxiv.org/abs/2310.01889)) | one sequence's KV sharded over devices, blocks passed round a ring while attention runs |
| 2023 | Splitwise ([arXiv 2311.18677](https://arxiv.org/abs/2311.18677)) | prefill and decode on different machines; the KV crosses once per request |
| 2024 | DistServe ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670)) | each pool sized for its own SLO, measured as goodput |
| 2024 | Mooncake ([arXiv 2407.00079](https://arxiv.org/abs/2407.00079)) | a KV-centric scheduler over a cluster-wide DRAM and SSD pool ([card](../../sota/hybrid-memory.md#mooncake)) |
| 2025 | LMCache ([arXiv 2510.09665](https://arxiv.org/abs/2510.09665)) | KV shared across engines and handed from prefill to decode ([card](../../sota/hybrid-memory.md#lmcache)) |

Settled: cache-aware routing beats load-only routing for multi-turn and agent traffic, and P/D
disaggregation pays for large models on RDMA fabrics. Open: how to balance stickiness against load
without hand-tuned thresholds, and how big the shared G4 cache should be.

## Check yourself

??? question "Calculate: 24 chats share a 512-token system prompt; 6 turns each, 64 new tokens per turn. What is the best possible hit rate, and the ceiling for 4 replicas with session affinity?"
    Prompt tokens: 24 × (6 × 512 + 64 × 21) = **105,984**. Distinct tokens: 512 + 24 × 6 × 64 =
    **9,728**, so the ceiling is 1 − 9,728 / 105,984 = **90.8%**. With 4 replicas each computes the
    system prompt once: 1 − 11,264 / 105,984 = **89.4%**.

??? question "Round-robin gets 76.4% and affinity 89.4%. How many times fewer tokens does affinity prefill?"
    Prefilled tokens: 105,984 − 81,024 = 24,960 against 105,984 − 94,720 = 11,264, so
    **2.2×** fewer. As ideal prefill speedups, 1/(1 − *r*) = 4.25× against 9.41×.

??? question "Calculate: the toy 7B's 100K-token KV handed from prefill to decode over InfiniBand NDR (50 GB/s). How long, and is disaggregation worth it?"
    6.55 GB ÷ 50 GB/s = **131 ms**, 4.8% of a 2.74 s prefill, and it overlaps layer by layer.
    Worth it if prefill interference is hurting TPOT. Practice: [Q43](../interview_questions.md#q43).

??? question "Why does decode with context parallelism exchange partial outputs instead of passing K/V round the ring?"
    Decode does almost no compute per token, so nothing hides the transfer. Passing K/V would ship
    49 GB per GPU per token (about 109 ms over NVLink) against 4.9 ms to read the local slice from
    HBM. Partial outputs are 4 KB per layer. Practice: [Q62](../interview_questions.md#q62).

??? question "Judgement: TTFT is 4 s at peak, TPOT is fine, and chunked prefill is already on. Disaggregate, or something else first?"
    First check the queue part of TTFT (K04): if requests wait for blocks, fix capacity (K11, K13)
    or routing (a low fleet hit rate means prompts are recomputed). If prefill itself is long and
    still interferes with decodes, disaggregate, provided the link makes the hand-off small next to
    the prefill. Practice: [Q48](../interview_questions.md#q48).

## Takeaways

- Every chat turn resends its history, so routing a session to the replica that holds it is worth more hit rate than adding cache.
- Hit rate saturates once the working set fits; size the cache to the knee, then add a cheaper tier.
- P/D disaggregation moves the prompt's KV once: transfer = tokens × bytes per token ÷ link bandwidth, small next to prefill on RDMA for big GQA or MLA models.
- Chunked prefill and disaggregation both answer TTFT; start with chunking, disaggregate when the fabric and the traffic justify two pools.
- Context parallelism trades HBM capacity for link bandwidth: prefill hides the K/V hops, decode exchanges partial outputs instead.

<div data-widget="checkpoint" data-module="K16"></div>
