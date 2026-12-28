---
title: "K15 · Offloading and memory tiers"
description: >-
  Keep the hot KV in GPU memory and park the rest in CPU DRAM, local SSD or networked storage.
  When is loading it back faster than recomputing it? One crossover bandwidth per model decides,
  and the attention variant sets it. Worked numbers on an H100, KVPR's split, and the engine knobs.
---

# K15 · Offloading and memory tiers

<p class="lede">K10 kept finished prefixes so the next request could skip their prefill. K11 showed what happens when the pool runs out: something gets thrown away. But HBM is not the only memory in the server. CPU DRAM is ten times bigger, local SSDs a hundred times. Park the cold KV there and you keep it. The catch is the trip back: every byte has to cross a link far slower than HBM, and sometimes recomputing the KV from the tokens is faster than fetching it.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/tier_ladder.webm" poster="../../assets/video/tier_ladder.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: a race to bring back a 100,000-token prefix. From CPU memory it takes 102 ms, from a local SSD 936 ms, computing it again takes 1.42 seconds, and network storage takes 3.28 seconds."></video>
<figcaption><b>A race at half speed.</b> <span class="k-memory">Fetching</span> the parked cache wins from CPU memory and from a local SSD. From network storage it loses to <span class="k-compute">computing it again</span>. <span class="tag theory">theoretical</span> The toy 7B from K03, 100,000 tokens on an H100 at peak. Other models move the line, as the table below shows. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K15"></div>

## The question

Keep the hot KV in VRAM and the rest in RAM or on SSD: you give up some latency to get VRAM
back. When is that trade worth it? Put precisely: the KV of a cached prefix sits in a slower tier.
Is it faster to load it back over that tier's link, or to throw it away and recompute it from the
tokens? And which tiers are worth having at all for your model?

You meet it as a sizing decision ("how much CPU memory per GPU node, and do we need SSDs?") and as
a symptom: a prefix cache hit rate that collapses once the working set outgrows HBM, so time to
first token (TTFT) climbs even though the same prompts keep coming back. If you are not sure the
problem is TTFT, read the [diagnosis table in K04](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot) first.

## Intuition first

K04 drew the memory ladder. Kiely (*Inference Engineering*, §5.3.2) names the four rungs where KV
can be stored, in falling order of bandwidth to the GPU: **G1** the GPU's own HBM, **G2** the host's
CPU DRAM, **G3** a local SSD, and **G4** networked storage on other machines.

<figure class="ie-fig">
<div data-widget="memhier" data-tiers="g"></div>
<figcaption><b>The K04 ladder with the KV storage levels marked.</b> Each step down holds about ten
times more and moves it about ten times slower. <span class="k-memory">G1</span> is where attention
reads the cache. G2–G4 are parking spaces: KV stored there has to cross the
<span class="k-shared">dashed link</span> back to HBM before attention can use it. Kiely notes that
some systems, such as the GB200, pair the GPU with a CPU over a much faster interconnect, which
makes G2 far more attractive. Values are orders of magnitude, not a datasheet.</figcaption>
</figure>

![Managing memory better: paging, batching, chunked prefill, offloading and disaggregation](../../assets/excalidraw/panels/kv_cache_sota_map/04.svg){ .xpanel }

Offloading is the "Offload / tiering" card in the sketch above. Unlike Levels 1 and 3 it changes no byte of the cache, only
where the bytes live. The card's two numbers are Llama-3-8B with 4K tokens: 4,096 × 131,072 B =
512 MiB loads over PCIe Gen5 in 4,096 × 2.048 µs = **8.4 ms**, and recomputing it costs
4,096 × 16.178 µs = **66 ms** at peak for the linear layers alone, so the card's "~100 ms" is a
realistic figure once attention and below-peak efficiency are added.

Moving KV down the ladder is cheap: it happens in the background, off the critical path. Bringing
it back is what costs, because a request is waiting. So the question is always about the trip up,
and there are only two ways to get a token's KV into HBM:

- **Load it.** Read its bytes over the link. The cost grows with *bytes per token*, which the
  attention variant decides (K05, K06).
- **Recompute it.** Run the token through the model again. The cost grows with *FLOPs per token*,
  which the parameter count decides.

Both costs are proportional to the number of tokens, so the length cancels out. What is left is a
property of the model and the GPU: a **crossover bandwidth**. A link faster than it makes loading
win; a slower link makes recomputing win.

Why keep cold KV at all? Because reuse is lumpy. The Mooncake team measured block reuse in agent
traces (reported by the Mooncake community, [kvcache.ai, July 2026](https://kvcache.ai/blog/scaling-kv-cache-beyond-memory/)):
in coding traces 69.2% of reused blocks came back within ten minutes, but 10.3% came back after
more than thirty. A hot cluster plus a cold tail is exactly what a ladder of tiers is for: HBM and
DRAM serve the hot cluster, an SSD tier keeps the long tail that LRU in DRAM would have thrown away.

## Work it by hand

### Calculate it: the crossover bandwidth on an H100

Recomputing one token costs about 2 FLOPs per active parameter (the linear layers; K02). At the
H100's BF16 peak of 989 TFLOP/s:

$$
t_{\text{rec}} = \frac{2P_{\text{active}}}{F_{\text{peak}}}, \qquad
t_{\text{load}} = \frac{m_{\text{tok}}}{\beta}, \qquad
\beta^{*} = \frac{m_{\text{tok}}}{t_{\text{rec}}} = \frac{m_{\text{tok}}\,F_{\text{peak}}}{2P_{\text{active}}} .
$$

Llama-3-8B, step by step:

1. **Bytes per token** (K03): 2 × 32 layers × 8 KV heads × 128 × 2 bytes = **131,072 B**.
2. **Recompute per token:** 2 × 8 × 10<sup>9</sup> = 1.6 × 10<sup>10</sup> FLOPs, ÷ 9.89 × 10<sup>14</sup>
   FLOP/s = **16.2 µs**.
3. **Crossover:** 131,072 B ÷ 16.2 µs = **8.1 GB/s**.
4. **Read it against the tiers.** G2 over PCIe Gen5 x16 (64 GB/s) is faster than 8.1 GB/s: load.
   A local NVMe drive (G3, about 7 GB/s) is slower: recomputing wins, just. Networked storage
   (G4, about 2 GB/s) loses clearly.

The same four steps for the models in `kv_math`:

| Model | Attention | Bytes per token | Recompute per token | Crossover β* | G2 (64) | G3 (7) | G4 (2) |
|---|---|---|---|---|---|---|---|
| Llama-2-7B | MHA | 524,288 | 13.5 µs | **38.7 GB/s** | load | recompute | recompute |
| Llama-3-8B | GQA, 8 KV heads | 131,072 | 16.2 µs | **8.1 GB/s** | load | recompute | recompute |
| Llama-3-70B | GQA, 8 KV heads | 327,680 | 142.8 µs | **2.3 GB/s** | load | load | recompute |
| DeepSeek-V3 | MLA | 70,272 | 74.8 µs (37B active) | **0.94 GB/s** | load | load | load |

<figure class="ie-fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Crossover bandwidth on an H100 for four models, on a log scale from 0.5 to 100 GB/s. Llama-2-7B 38.7 GB/s, Llama-3-8B 8.1, Llama-3-70B 2.3, DeepSeek-V3 0.94. Tier links: G4 networked storage 2 GB/s, G3 local NVMe 7 GB/s, G2 CPU DRAM over PCIe 64 GB/s. Left of a model's crossover, recomputing is faster; right of it, loading is faster.">
<text x="10" y="20" class="t-b">Recompute or load? Link bandwidth (GB/s, log scale) where the two cost the same</text>
<text x="40" y="67" class="t-sm">Llama-2-7B (MHA): crossover 38.7 GB/s</text>
<rect x="40" y="72" width="533.5" height="14" class="compute"/>
<rect x="573.5" y="72" width="116.5" height="14" class="memory"/>
<circle cx="573.5" cy="79" r="4" class="f-ink2"/>
<text x="40" y="109" class="t-sm">Llama-3-8B (GQA): crossover 8.1 GB/s</text>
<rect x="40" y="114" width="341.7" height="14" class="compute"/>
<rect x="381.7" y="114" width="308.3" height="14" class="memory"/>
<circle cx="381.7" cy="121" r="4" class="f-ink2"/>
<text x="40" y="151" class="t-sm">Llama-3-70B (GQA): crossover 2.3 GB/s</text>
<rect x="40" y="156" width="187.2" height="14" class="compute"/>
<rect x="227.2" y="156" width="462.8" height="14" class="memory"/>
<circle cx="227.2" cy="163" r="4" class="f-ink2"/>
<text x="40" y="193" class="t-sm">DeepSeek-V3 (MLA): crossover 0.94 GB/s</text>
<rect x="40" y="198" width="77.4" height="14" class="compute"/>
<rect x="117.4" y="198" width="572.6" height="14" class="memory"/>
<circle cx="117.4" cy="205" r="4" class="f-ink2"/>
<path d="M210.1,50 L210.1,232" class="ln-d"/><text x="210.1" y="44" text-anchor="middle" class="t-b">G4 · 2 GB/s</text>
<path d="M363.8,50 L363.8,232" class="ln-d"/><text x="363.8" y="44" text-anchor="middle" class="t-b">G3 · 7 GB/s</text>
<path d="M635.2,50 L635.2,232" class="ln-d"/><text x="635.2" y="44" text-anchor="middle" class="t-b">G2 · 64 GB/s</text>
<path d="M40,240 L690,240" class="ln"/>
<path d="M40.0,240 L40.0,245" class="ln"/><text x="40.0" y="258" text-anchor="middle" class="t-sm">0.5</text>
<path d="M125.0,240 L125.0,245" class="ln"/><text x="125.0" y="258" text-anchor="middle" class="t-sm">1</text>
<path d="M210.1,240 L210.1,245" class="ln"/><text x="210.1" y="258" text-anchor="middle" class="t-sm">2</text>
<path d="M322.5,240 L322.5,245" class="ln"/><text x="322.5" y="258" text-anchor="middle" class="t-sm">5</text>
<path d="M407.5,240 L407.5,245" class="ln"/><text x="407.5" y="258" text-anchor="middle" class="t-sm">10</text>
<path d="M492.6,240 L492.6,245" class="ln"/><text x="492.6" y="258" text-anchor="middle" class="t-sm">20</text>
<path d="M605.0,240 L605.0,245" class="ln"/><text x="605.0" y="258" text-anchor="middle" class="t-sm">50</text>
<path d="M690.0,240 L690.0,245" class="ln"/><text x="690.0" y="258" text-anchor="middle" class="t-sm">100</text>
<text x="365" y="278" text-anchor="middle" class="t-sm">link bandwidth to the GPU, GB/s (G1, HBM at 3,350 GB/s, is far off the right edge)</text>
<text x="40" y="295" class="t-sm">bar left of the dot: recompute wins · right of the dot: load wins</text>
</svg>
<figcaption><b>The attention variant decides which tiers pay.</b> Each bar is one model. Left of its
dot, the link is too slow and <span class="k-compute">recomputing wins</span>; right of it,
<span class="k-memory">loading wins</span>. MHA's large KV per token puts Llama-2-7B's crossover
above an SSD; MLA's tiny latent puts DeepSeek-V3's below even networked storage.</figcaption>
</figure>

**The lesson.** The attention variant from Level 1 decides whether the SSD and network tiers pay at
all. An MHA model's KV is so large per token that recomputing it beats any single NVMe drive. GQA brings the
crossover down to SSD speed. MLA (K06) makes even networked storage cheaper than recomputing,
which is why a cluster-wide KV store pays off for DeepSeek-style models. A bigger model helps too:
Llama-3-70B has 2.5× the bytes per token of Llama-3-8B but 8.8× the FLOPs, so its crossover is lower.

**The owner's toy at 100K tokens.** The toy 7B from K03 (65,536 B per token) has a 100K-token
prefix parked in G2. Its KV is 65,536 × 100,000 = **6.55 GB**. Over PCIe Gen5 at 64 GB/s that is
6.5536 × 10<sup>9</sup> ÷ 6.4 × 10<sup>10</sup> = **102 ms**. Recomputing it at peak takes
100,000 × 2 × 7 × 10<sup>9</sup> ÷ 9.89 × 10<sup>14</sup> = **1.42 s**, so loading is 14× faster.
The toy's crossover is 4.63 GB/s, so a local NVMe drive (G3) still loads in time, and G4 does not.

**Now you try.** Llama-3-70B on an H100, a 32,768-token prefix. How long does it take to load it
from a local NVMe drive at 7 GB/s, and to recompute it at peak? Which wins, and what changes at
G4's 2 GB/s?

??? success "Answer"
    KV: 32,768 × 327,680 B = **10.74 GB**. Load at 7 GB/s: **1.53 s**. Recompute:
    32,768 × 142.8 µs = **4.68 s**. Loading wins by about 3×, as the table's 2.3 GB/s crossover
    says. At 2 GB/s the load takes **5.37 s** and recomputing wins, narrowly.

Try other models, lengths and tiers:

<div data-widget="tierchoice"></div>

## The mechanism

**Cost model.** For a prefix of *T* tokens on a link of bandwidth β, with KV of
*m*<sub>tok</sub> bytes per token:

$$
t_{\text{load}}(T) = \frac{T\,m_{\text{tok}}}{\beta}, \qquad
t_{\text{rec}}(T) \approx \frac{2P_{\text{active}}\,T}{F} + \frac{4\,L\,H_q\,d_h\,T^2/2}{F} .
$$

The second recompute term is attention over the causal prefix; this page drops it, and drops the
gap between peak and achieved FLOP/s. Both make real recompute slower, so the real crossover is
*lower* than β\* and loading wins more often than the table says. The crossover is a conservative
line.

**KVPR: do both at once** (Jiang et al., [arXiv 2411.17089](https://arxiv.org/abs/2411.17089)).
The link and the tensor cores are separate resources. So recompute the first *r* tokens on the GPU
while the other *T* − *r* stream in, and pick *r* so both finish together. With *a* = recompute
seconds per token and *b* = load seconds per token:

$$
r\,a = (T - r)\,b \;\Rightarrow\; r = \frac{T\,b}{a + b}, \qquad
t = \frac{T\,a\,b}{a + b} < \min(Ta,\, Tb).
$$

Llama-3-8B, *T* = 32,768 over PCIe at 64 GB/s: *a* = 1.6 × 10<sup>10</sup> ÷ 9.89 × 10<sup>14</sup> =
16.178 µs, *b* = 131,072 ÷ 6.4 × 10<sup>10</sup> = 2.048 µs. So *r* = 32,768 × 2.048 ÷ 18.226 =
**3,682 tokens (11.2%)** are recomputed, and the reload takes
**59.6 ms** instead of 67.1 ms (load everything) or 530 ms (recompute everything). KVPR's profiler
measures *a* and *b* on the real system instead of assuming peaks; the survey by Xu et al. (§3.3)
describes this profile → split → overlap pipeline. This page's model is simplified: it recomputes
the *r* tokens through the whole model. KVPR itself sends each layer's input activations for those
tokens and recomputes only their K and V projections, which costs far less per token, so its real
split recomputes a larger share.

**LayerKV: overlap by layer** (Xiong et al., [arXiv 2410.00428](https://arxiv.org/abs/2410.00428)).
Keep only some layers' KV on the GPU and offload the rest, choosing the fewest GPU-resident layers
such that moving the others takes no longer than the prefill (offload time ≤ prefill time). In the
survey's 8-layer example, layers 1, 3, 5 and 7 stay on the GPU and layers 0, 2, 4 and 6 go to CPU
memory. While the GPU computes layer 1, layer 0's KV comes back, and so on, so the transfer hides
behind compute.

**InfiniGen: fetch only what the next layer needs** (Lee et al., [arXiv 2406.19707](https://arxiv.org/abs/2406.19707)).
Keep the cache in CPU memory and fetch only the tokens that will matter. Adjacent layers' queries
are similar, so while layer *l* runs, InfiniGen approximates layer *l* + 1's query as
Q̃ = X<sub>l</sub> · M · W<sub>Q,l+1</sub> (the survey's Eq. 6), with M a low-rank transform found
offline by SVD. Q̃ scores the cached keys, and only the top tokens are prefetched. This mixes
offloading with selection (K12): it moves fewer bytes, at some risk of missing a token.

**FlexGen: solve for placement** (Sheng et al., [arXiv 2303.06865](https://arxiv.org/abs/2303.06865)).
For throughput jobs on one GPU, FlexGen spreads weights, activations and KV over GPU, CPU and disk.
A cost model of each device's latency, bandwidth and capacity feeds a linear program that
minimizes time per generated token, and 4-bit group-wise quantization (K13) shrinks what moves.
It trades latency for throughput: right for batch jobs, wrong for chat.

## Build it

[`tiers.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/tiers.py)
holds the tier table and the cost model. The whole decision is three lines:

```python
def recompute_s_per_token(m, gpu):
    return K.linear_flops(m, 1) / (gpu.bf16_tflops * 1e12)       # 2 * active params at peak

def crossover_gbs(m, gpu, dtype="bf16"):
    """Link bandwidth (GB/s) above which loading a cached token is faster than recomputing it."""
    return K.kv_bytes_per_token(m, dtype) / recompute_s_per_token(m, gpu) / 1e9

def kvpr_split(m, gpu, tokens, gbs):
    a, b = recompute_s_per_token(m, gpu), load_s_per_token(m, gbs)
    return round(tokens * b / (a + b))                          # recompute r, load the rest
```

```text
$ uv run python -c "from inference_lab import kv_math as K, tiers as T; [print(f'{m.name:12s} {T.crossover_gbs(m, K.H100_SXM):6.2f} GB/s', ' '.join(t.name + ('=load' if T.load_beats_recompute(m, K.H100_SXM, t.gbs) else '=recompute') for t in T.TIERS)) for m in K.MODELS.values()]"
Llama-2-7B    38.70 GB/s G1=load G2=load G3=recompute G4=recompute
Llama-3-8B     8.10 GB/s G1=load G2=load G3=recompute G4=recompute
Llama-3-70B    2.30 GB/s G1=load G2=load G3=load G4=recompute
DeepSeek-V3    0.94 GB/s G1=load G2=load G3=load G4=load
```

<span class="tag theory">theoretical</span> Peak FLOP/s and nominal bandwidths: upper bounds on
both sides. Every number on this page is pinned in `tests/test_tiers.py` and
`tests/test_kv_track_numbers.py` (`test_k15_*`). The widget above runs `tierChoice` and
`kvprSplit` from `kv-core.js`; `tests/test_tiers.py` runs those functions under Node and checks
them against `tiers.py` for every model and tier.

## In production

Every major engine can now keep KV below HBM. The building blocks are the same: a CPU pool in
pinned memory, optionally a disk or remote store behind it, a policy for what goes down, and
asynchronous copies that overlap with compute. Some ship as separate projects: **LMCache** (a KV
layer that plugs into vLLM and SGLang, [card](../../sota/hybrid-memory.md#lmcache)), **Mooncake Store**
(the distributed KV pool behind Kimi, [card](../../sota/hybrid-memory.md#mooncake)) and NVIDIA
Dynamo's **KVBM** (KV Block Manager), which Kiely (§5.3.2) describes as APIs for moving KV blocks
between memory levels, keeping the most used blocks in the higher-bandwidth ones.

**Use it.** As of 2026-10 (checked 2026-10-11 against each project's latest docs):

| Engine | Knob | Default | What it changes in the KV cache |
|---|---|---|---|
| vLLM | [`--kv-offloading-size`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) | `None` (off) | GiB of CPU buffer for offloaded KV, summed over TP ranks |
| vLLM | `--kv-offloading-backend` | `native` | `native` CPU offloading or `lmcache`; only active when the size is set |
| vLLM | `--kv-transfer-config` | not set | a KV connector as JSON, for example `OffloadingConnector` or `LMCacheConnectorV1` |
| vLLM | `--cpu-offload-gb` | `0` | offloads **weights**, not KV: frees HBM that the KV pool then gets |
| SGLang | [`--enable-hierarchical-cache`](https://docs.sglang.io/advanced_features/server_arguments.html) | `False` | HiCache: back the radix cache with host memory |
| SGLang | `--hicache-ratio` · `--hicache-size` | `2.0` · `0` | host pool as a multiple of the GPU pool, or in GB (overrides the ratio) |
| SGLang | `--hicache-write-policy` | `write_through` | when KV is copied down to the host |
| SGLang | `--hicache-storage-backend` | `None` | a third tier: `file`, `mooncake`, `hf3fs`, `nixl` or `aibrix` |
| TensorRT-LLM | [`KvCacheConfig.host_cache_size`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) | `None` | bytes of host memory for offloaded blocks |
| TensorRT-LLM | `KvCacheConfig.disk_cache_size` · `disk_cache_path` | `None` · `None` | a disk tier (KV cache manager v2, PyTorch backend only) |
| TensorRT-LLM | `KvCacheConfig.secondary_offload_min_priority` | `None` | only blocks above this priority are offloaded |
| HF transformers | [`ContinuousBatchingConfig.cpu_offload_space`](https://huggingface.co/docs/transformers/main/en/continuous_batching) | `0.0` (off) | GiB of pinned CPU memory to swap evicted blocks to |

Versions: the vLLM and SGLang pages print none (latest PyPI that day: vllm 0.31.0, sglang 0.5.21,
lmcache 0.5.5); vLLM's offloading fields read from `vllm/config/cache.py` on `main`; TensorRT-LLM
defaults read from `tensorrt_llm/llmapi/llm_args.py` on `main` (latest PyPI: tensorrt-llm 1.2.1).

**What to watch.** Two numbers tell you whether a tier is earning its keep. The **offload hit
rate**: of the prefix tokens that missed in HBM, how many were found in a lower tier instead of
being recomputed. And the **load stall time**: how long requests wait for KV to come back before
their prefill or decode can start. A tier with a high hit rate and stalls longer than the
recompute it saves is slower than no tier; the crossover above tells you when to expect that. On
the hardware side, watch PCIe or NIC throughput next to HBM use: the link is now a shared resource.

**Failure modes.**

- **A slow tier for a heavy-KV model.** Offloading an MHA model's KV to SSD makes every hit slower
  than a miss. Check the crossover before buying disks.
- **Link contention.** Offload traffic shares PCIe with weight loading, swaps (K11) and network
  cards. Bursts of reloads can stall decode for everyone.
- **Pinned-memory limits.** Fast host-to-GPU copies need pinned (page-locked) memory, which the
  OS can run short of. Size the host pool explicitly.
- **Thrash between tiers.** If the hot set does not fit in G2, blocks bounce up and down and every
  hit pays a load. Kiely's rule: keep the most frequently used blocks in the highest-bandwidth tier.

## Where research is going

- **Overlap transfer with compute.** [LayerKV](../../sota/hybrid-memory.md#layerkv) by layer,
  [KVPR](../../sota/hybrid-memory.md#kvpr) by token. Reported by Jiang et al.: up to 35.8% lower
  decode latency and 46.2% higher throughput than prior offloading systems.
- **Fetch less.** [InfiniGen](../../sota/hybrid-memory.md#infinigen) prefetches only the tokens
  the next layer will need; [CLO](../../sota/hybrid-memory.md#clo) reuses the previous step's
  fetch when the query hardly moved. Both trade a little exactness for bandwidth.
- **Move the other thing.** [Oneiros](../../sota/hybrid-memory.md#oneiros) moves *weights* off the
  GPU instead of KV, on superchips with very fast CPU–GPU links;
  [INF2](../../sota/hybrid-memory.md#inf2) runs attention next to the SSD so the KV never moves.
- **Plan it all.** [FlexGen](../../sota/combination.md#flexgen) solves for placement of weights,
  activations and KV, then quantizes what moves.

**How it evolved.**

| Year | Paper or system | What changed for the KV cache |
|---|---|---|
| 2023 | FlexGen ([arXiv 2303.06865](https://arxiv.org/abs/2303.06865)) | KV placed across GPU, CPU and disk by a linear program, for throughput jobs ([card](../../sota/combination.md#flexgen)) |
| 2024 | InfiniGen ([arXiv 2406.19707](https://arxiv.org/abs/2406.19707)) | cache lives in CPU memory; a rehearsed query prefetches only the tokens that matter ([card](../../sota/hybrid-memory.md#infinigen)) |
| 2024 | LayerKV, KVPR | transfers overlap compute: by layer, or by splitting recompute and load ([LayerKV](../../sota/hybrid-memory.md#layerkv), [KVPR](../../sota/hybrid-memory.md#kvpr)) |
| 2025 | LMCache ([arXiv 2510.09665](https://arxiv.org/abs/2510.09665)) | a KV layer outside the engine, with CPU, disk and remote tiers ([card](../../sota/hybrid-memory.md#lmcache)) |
| 2026 | Mooncake SSD tier ([kvcache.ai](https://kvcache.ai/blog/scaling-kv-cache-beyond-memory/)) | an SSD tier for the cold tail of agent sessions; reported by the Mooncake community: hit rate held above 84% where DRAM alone fell to 36% |

Settled: a CPU tier behind HBM is standard in all three engines, and transfers overlap with
compute. Open: what to keep when reuse is bimodal (LRU and fixed TTLs throw away the cold tail),
and how far approximate fetching (InfiniGen, CLO) can go before accuracy suffers.

## Check yourself

??? question "Llama-3-8B on an H100. Is it worth putting its prefix cache on a local NVMe drive at 7 GB/s?"
    No, on paper. Its crossover is 131,072 B ÷ 16.2 µs = **8.1 GB/s**, above the drive's 7 GB/s,
    so recomputing at peak is slightly faster than loading. Real prefill runs below peak, which
    pulls the real crossover lower, so measure before you decide; but a CPU tier (64 GB/s) is the
    clear win. Practice: [Q32](../interview_questions.md#q32).

??? question "Calculate: the toy 7B's 100K-token prefix in G2. Load or recompute, and how long?"
    6.55 GB over PCIe Gen5 at 64 GB/s: **102 ms**. Recompute at peak: 100,000 × 1.4 × 10<sup>10</sup>
    FLOPs ÷ 989 TFLOP/s = **1.42 s**. Load, 14× faster.

??? question "Why does MLA make a networked KV store worth building, when MHA does not?"
    The crossover is bytes per token ÷ recompute time per token. MLA caches a 576-number latent per
    layer (70,272 B per token for DeepSeek-V3) while its 37B active parameters keep recompute
    expensive, so β\* = **0.94 GB/s**, below networked storage. Llama-2-7B's MHA caches 524,288 B
    per token for a 6.7B model: β\* = 38.7 GB/s, above any SSD.

??? question "KVPR for Llama-3-8B, 32K tokens over PCIe: how many tokens are recomputed, and what does the overlap save?"
    *r* = *T* · *b* ÷ (*a* + *b*) = 32,768 × 2.048 ÷ (16.178 + 2.048) = **3,682** (11.2%). The reload
    takes 59.6 ms instead of 67.1 ms for loading everything, about 11% less. The gain is largest
    when *a* and *b* are close, which is near the crossover.

??? question "Judgement: your CPU tier has a 70% offload hit rate, but TTFT got worse after you enabled it. What do you check?"
    Load stall time against the recompute it replaces: if reloads queue behind each other on a
    shared PCIe link, each hit can cost more than a miss. Then check what is in the tier: if it is
    a slow G3 or G4 for a model above its crossover, turn that tier off. Finally check that
    transfers overlap compute (layer-wise loading) rather than blocking the step.

## Takeaways

- Offloading trades VRAM for latency; the trip back up the ladder is what costs.
- One crossover bandwidth, bytes per token × peak FLOP/s ÷ (2 × active parameters), says whether loading beats recomputing for a model.
- The attention variant sets the crossover: MHA rules out SSD tiers, GQA puts SSD on the edge, MLA makes even networked storage pay.
- KVPR runs recompute and load at once and splits the tokens so both finish together; the saving is largest near the crossover.
- Watch offload hit rate and load stall time together; a tier that stalls longer than recompute is worse than no tier.

<div data-widget="checkpoint" data-module="K15"></div>
