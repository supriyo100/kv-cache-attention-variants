---
title: "K18 · Production runbook and capstone"
description: >-
  Run a KV cache in production: the knobs in vLLM, SGLang and TensorRT-LLM, the metrics that warn
  you before an incident, three incident drills, a capacity check on an A100 40 GB, and a capstone
  design for an agentic coding assistant on two 8-GPU nodes.
---

# K18 · Production runbook and capstone

<p class="lede">K17 chose a strategy. Now it has to run at three in the morning. Every KV incident is a byte budget broken somewhere: too many tokens for the pool, a prefix cache that went cold, a scale that went missing in a quantized cache. This page gives you the knobs that set the budget, the metrics that show it breaking, and a fixed drill for the three incidents you are most likely to meet.</p>

<figure class="ie-fig ie-anim">
<video src="../../assets/video/runbook_alarm.webm" poster="../../assets/video/runbook_alarm.png" width="1280" height="720" muted loop playsinline preload="none" controls aria-label="Animation: on a 40 GB card, weights take 14 GB, workspace 4 GB and each request 6.55 GB. Three requests fit and the fourth would need 44.2 GB. Either it waits, or an 8-bit cache lets all four fit in 31.1 GB."></video>
<figcaption><b>One alarm, two ways out.</b> The fourth 100,000-token request <span class="k-waste">does not fit</span> on a 40 GB card. Either it waits its turn, or an 8-bit cache makes room for all four. The same numbers are worked out by hand below for the toy 7B. Plays when on screen unless your system asks for reduced motion; the controls include full screen.</figcaption>
</figure>

<div data-widget="progress" data-module="K18"></div>

## The question

Your service is live. Which engine knobs decide how much KV fits and how it is used, which metrics
tell you the budget is about to break, and what do you check first when an alert fires?

You meet it as a pager alert: OOM on long prompts, a TTFT p99 spike right after a deploy, or users
reporting worse answers after a "free" capacity win. Each has a short list of first checks, and each
maps back to one module of Part 1.

## Intuition first

**One budget, three gauges.** K03 drew the budget: weights + KV + activations and workspace must fit
in HBM. K03 also drew three gauges that people confuse: memory in use, memory bandwidth in use, and
compute in use. They answer different questions:

- **VRAM in use** says whether things stay resident. An engine reserves its KV pool at startup, so
  90–95% is normal from the first second, busy or idle ([K03](03-kv-memory-math.md#in-production)).
- **Memory bandwidth** says how hard decode is pulling bytes. Decode is memory-bound, so high is
  healthy ([K04](04-why-decode-is-memory-bound.md)).
- **Tensor-core activity** says how much of the arithmetic peak is used. In decode it is low by
  design.

**The "GPU util 35%, HBM bandwidth 90%" pattern.** A dashboard shows `nvidia-smi` GPU utilization
at 35% and DRAM bandwidth at 90%. Someone proposes faster GPUs. Read it properly first:

1. `nvidia-smi`'s GPU utilization is the share of time *any* kernel was running, not how much of
   the compute it used. It is a busy-time number, not an efficiency number.
2. 90% of HBM bandwidth means decode is near its roof. K04's Llama-3-8B decode at batch 64 does
   **23.1** FLOPs per byte against an H100 ridge of **295**, so even at full bandwidth it can use at
   most 23.1 / 295 = **7.8%** of the tensor cores.
3. So this is a **healthy decode that is memory-bound**. More FLOPs buy nothing. If TPOT is within
   SLO, nothing is wrong. If TPOT is too high, the only levers are fewer bytes per step: FP8 KV (K13),
   a smaller KV per token (K05, K06), or less batch per GPU.

The opposite pattern, high tensor activity and low bandwidth, is prefill: compute-bound, the TTFT side.

## Work it by hand

### Calculate it: a capacity check on an A100 40 GB

The toy 7B from K03 (L 32, H<sub>kv</sub> 8, d<sub>h</sub> 64, FP16, 65,536 B per token) serves
100K-token requests on one A100 40 GB.

1. **Weights.** 7 × 10<sup>9</sup> × 2 B = **14 GB**.
2. **KV per request.** 65,536 × 100,000 = **6.55 GB**.
3. **Workspace.** Activations, CUDA workspace and runtime: about **4 GB** in K03's drawing
   (1.5 + 1.0 + 1.5).
4. **Batch 1.** 14 + 6.55 + 4 = **24.55 GB** of 40: fits, with 15.45 GB to spare.

![What to try first on a real A100: fit the weights, fit the cache, then speed, then throughput](../../assets/excalidraw/panels/vram_budget_a100/07.svg){ .xpanel }

**The follow-up: batch 4.** Four caches are 4 × 6.55 = **26.2 GB**. Weights plus KV alone are
14 + 26.2 = **40.2 GB**, more than the card before any workspace; with it, **44.2 GB**. The fourth
request OOMs, or (on a paged engine) it is never admitted and waits in the queue.

**The fixes, with their numbers**, for four 100K requests:

| Fix | What changes | KV for 4 requests | Total with weights and 4 GB | Fits 40 GB? | Cost |
|---|---|---|---|---|---|
| none | | 26.2 GB | 44.2 GB | no | |
| Limit concurrency (paging + admission) | admit only what fits: (40 − 14 − 4) ÷ 6.55 → **3** | 19.7 GB (3 requests) | 37.7 GB | yes, 3 at a time | the 4th waits: TTFT, not OOM |
| FP8 KV | 32,768 B per token, 3.28 GB per request | 13.1 GB | 31.1 GB | yes | eval gate (K13) |
| Fewer KV heads (H<sub>kv</sub> 8 → 2) | 16,384 B per token, 1.64 GB per request | 6.55 GB | 24.6 GB | yes | a model change with uptraining (K05) |
| Offload idle requests to CPU | park a waiting request's 6.55 GB in G2 | depends on how many are idle | | only for idle ones | reload over PCIe Gen4 x16 (about 32 GB/s on an A100 host): **205 ms** each |

Paging alone never makes the fourth cache smaller: it turns a crash into a queue. Offloading only
helps requests that are *not* decoding: an active request reads its whole cache every step, so it
must be in HBM.

Check the numbers with the calculator (pick the "Toy 7B … A100 40GB" preset, then set the batch to 4):

<div data-widget="kvcalc"></div>

**Now you try.** The same card, but requests are 32K tokens. How many fit at FP16 after weights and
4 GB of workspace?

??? success "Answer"
    32,768 × 65,536 B = **2.15 GB** per request. Room for KV: 40 − 14 − 4 = 22 GB, so
    22 ÷ 2.15 → **10** requests. At FP8, 1.07 GB each → **20**.

## The mechanism

**The budget equation.** Every KV incident in this page is one side of this inequality breaking:

$$
W + \sum_{r \in \text{running}} T_r \cdot m_{\text{tok}} + A_{\text{peak}} + R \;\le\; \text{HBM} ,
$$

with *W* the weights, *T*<sub>r</sub> the tokens of request *r*, *m*<sub>tok</sub> bytes per token,
*A*<sub>peak</sub> the activation peak (largest during a long prefill) and *R* the runtime (CUDA
graphs, communication buffers, allocator). Engines turn it into a pool size at startup, from a
memory fraction (vLLM, SGLang) or a fraction of what is free after the weights (TensorRT-LLM). Then the
scheduler keeps ∑ *T*<sub>r</sub> · *m*<sub>tok</sub> inside the pool by admission and preemption (K11).

**The causal chain.** When demand outgrows the pool, the metrics move in a fixed order, and the
order tells you where you are:

1. **KV usage** climbs towards 100% of the pool.
2. **Preemptions** start: running requests are paused and their KV dropped or swapped (K11).
3. **Queue time** grows: new requests wait for blocks.
4. **TTFT p99** rises (the queue is inside TTFT), then **TPOT p99** (preempted requests recompute,
   and long prefills interleave with decodes).

A TTFT spike *without* rising KV usage and preemptions is a different problem: prefill work, not
memory. Usually that means the prefix cache stopped hitting (drill 2).

**OOM versus queueing.** A paged engine with correct accounting never OOMs on KV; it queues. Real
OOMs come from memory the engine does not count: activations of a prefill longer than profiled,
CUDA graphs, other processes on the GPU, or a memory fraction set so high that none is left for
them (drill 1).

## Build it

No new code: the capacity check is four calls into
[`kv_math.py`](https://github.com/supriyo100/kv-cache-attention-variants/blob/main/src/inference_lab/kv_math.py).

```text
$ uv run python -c "from inference_lab import kv_math as K; m = K.TOY_7B; w = K.weight_bytes(m, 'fp16') / 1e9; work = 4.0; [print(f'batch {b} {d:4s}: {w + b * K.kv_cache_bytes(m, 100_000, d) / 1e9 + work:5.1f} GB of 40 ->', 'fits' if w + b * K.kv_cache_bytes(m, 100_000, d) / 1e9 + work <= 40 else 'OOM') for b, d in ((1, 'fp16'), (4, 'fp16'), (3, 'fp16'), (4, 'fp8'))]"
batch 1 fp16:  24.6 GB of 40 -> fits
batch 4 fp16:  44.2 GB of 40 -> OOM
batch 3 fp16:  37.7 GB of 40 -> fits
batch 4 fp8 :  31.1 GB of 40 -> fits
```

The capstone below also uses `max_concurrent_tokens` and `step_cost` (K03, K04), `prefill_time`
(`disagg.py`, K16) and `crossover_gbs` (`tiers.py`, K15).

<span class="tag theory">theoretical</span> Peak FLOP/s, nominal bandwidths, ideal tensor-parallel
scaling and a fixed 4 GB workspace: bounds and round figures, not measurements. Every number on this
page is pinned in `tests/test_kv_track_numbers.py` (`test_k18_*`).

## In production

### Knobs

The same seven decisions have a name in each engine. As of 2026-10, checked 2026-10-11 against each
project's latest docs and source:

| Decision | vLLM | SGLang | TensorRT-LLM (LLM API) |
|---|---|---|---|
| KV memory fraction | [`--gpu-memory-utilization`](https://docs.vllm.ai/en/latest/configuration/engine_args.html) `0.92` (of the whole GPU); or `--kv-cache-memory-bytes` (sets the pool directly) | [`--mem-fraction-static`](https://docs.sglang.io/advanced_features/server_arguments.html) `None` → computed at startup (weights + KV pool) | [`KvCacheConfig.free_gpu_memory_fraction`](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html) `0.9` (of memory free after weights) |
| Block or page size | `--block-size` unset → 16 | `--page-size` `1` | `KvCacheConfig.tokens_per_block` `32` |
| KV dtype | `--kv-cache-dtype` `auto`; `fp8` (= `fp8_e4m3`), `fp8_e5m2`, `nvfp4`, … | `--kv-cache-dtype` `auto`; `fp8_e4m3`, `fp8_e5m2`, `nvfp4`, … | `KvCacheConfig.dtype` `auto`; `fp8`, `nvfp4` |
| Prefix caching | `--enable-prefix-caching` `True` (`--no-enable-prefix-caching` to turn off) | `--disable-radix-cache` `False` | `KvCacheConfig.enable_block_reuse` `True` |
| Chunked prefill, token budget | `--enable-chunked-prefill` `True`; `--max-num-batched-tokens` 8192 for `vllm serve` on H100, 2048 on A100 | `--chunked-prefill-size` `None` (set at startup; −1 disables); `--max-prefill-tokens` `16384` | `enable_chunked_prefill` `False`; `max_num_tokens` `8192` |
| Max concurrent sequences, max length | `--max-num-seqs` 1024 for `vllm serve` on H100, 256 on A100; `--max-model-len` from the model config | `--max-running-requests` `None`; `--context-length` `None` (from the model config) | `max_batch_size` `2048`; `max_seq_len` `None` |
| CPU offload, connector | `--kv-offloading-size` `None` (GiB) with `--kv-offloading-backend` `native` or `lmcache`; `--kv-transfer-config` for a connector | `--enable-hierarchical-cache` `False`; `--hicache-ratio` `2.0` | `KvCacheConfig.host_cache_size` `None` (bytes) |

Versions: the vLLM and SGLang docs pages print no version (latest PyPI that day: vllm 0.31.0,
sglang 0.5.21). vLLM defaults read from `vllm/config/cache.py`, `vllm/config/scheduler.py` and
`vllm/engine/arg_utils.py` at tag `v0.31.0` (the per-GPU `max-num-seqs` and token-budget defaults
live there). TensorRT-LLM defaults read from `tensorrt_llm/llmapi/llm_args.py` on `main` (latest
PyPI: tensorrt-llm 1.2.1). Each knob is explained where it is taught: memory fraction in
[K03](03-kv-memory-math.md#in-production), block size in [K09](09-fragmentation-and-paging.md#in-production),
prefix caching in [K10](10-prefix-caching.md#in-production), batching and chunking in
[K11](11-cache-pressure.md#in-production), KV dtype in [K13](13-quantization.md#in-production) and
offload in [K15](15-offloading-and-tiers.md#in-production).

Two traps. vLLM's and SGLang's fractions count the whole GPU, TensorRT-LLM's counts what is free after
the weights, so "0.9" means different pools. And vLLM's `--max-num-seqs` and token-budget defaults
change with the GPU, so the same command line behaves differently on an A100 and an H100.

### Metrics

Watch these together. The thresholds are starting points for an alert, not laws: set them against
your own baseline and SLO.

| Metric | vLLM · SGLang · TensorRT-LLM name | Trouble when | What it usually means | Module |
|---|---|---|---|---|
| KV usage % | `vllm:kv_cache_usage_perc` · `sglang:token_usage` · `trtllm_kv_cache_utilization` | near 100% *and* the queue grows | the pool is too small for the traffic | [K09](09-fragmentation-and-paging.md), [K11](11-cache-pressure.md) |
| Preemptions | `vllm:num_preemptions` · not on SGLang's metrics page (it logs retractions) · not in TensorRT-LLM's metric list | a sustained rate above zero | thrashing: work is thrown away and redone | [K11](11-cache-pressure.md) |
| Prefix hit rate | `vllm:prefix_cache_hits` ÷ `vllm:prefix_cache_queries` · `sglang:cache_hit_rate` · `trtllm_kv_cache_hit_rate` | falls below its baseline, or far below the single-cache ceiling | cold cache, lost affinity, or a prompt template that changed | [K10](10-prefix-caching.md), [K16](16-kv-across-machines.md) |
| Queue time | `vllm:request_queue_time_seconds` · `sglang:num_queue_reqs` (a count) · `trtllm_request_queue_time_seconds` | a growing share of TTFT | admission is waiting for blocks | [K11](11-cache-pressure.md) |
| TTFT p50 / p99 | `vllm:time_to_first_token_seconds` · `sglang:time_to_first_token_seconds` · `trtllm_time_to_first_token_seconds` | p99 above SLO, or p99 ÷ p50 widening | queue or prefill; read with TPOT | [K04](04-why-decode-is-memory-bound.md#diagnose-ttft-tpot), [K10](10-prefix-caching.md) |
| TPOT p50 / p99 | `vllm:inter_token_latency_seconds` · `sglang:inter_token_latency_seconds` · not in TensorRT-LLM's example list | p99 above SLO with unchanged traffic | bytes per step, preemptions, or prefill chunks in decode steps | [K04](04-why-decode-is-memory-bound.md), [K11](11-cache-pressure.md), [K13](13-quantization.md) |
| VRAM % | DCGM framebuffer used, `nvidia-smi` | grows *after* startup | memory the engine does not count (leak, other process): OOM ahead | [K03](03-kv-memory-math.md) |
| Memory bandwidth % | DCGM `PROF_DRAM_ACTIVE` | near 100% *and* TPOT over SLO | decode at its roof: only fewer bytes help | [K04](04-why-decode-is-memory-bound.md), [K13](13-quantization.md) |
| Tensor-core % | DCGM `PROF_PIPE_TENSOR_ACTIVE` | high with TTFT over SLO | prefill-bound: reuse prefixes, chunk, disaggregate | [K04](04-why-decode-is-memory-bound.md), [K16](16-kv-across-machines.md) |

Names: vLLM's from its [metrics page](https://docs.vllm.ai/en/latest/usage/metrics.html), SGLang's
from its [production metrics page](https://docs.sglang.io/references/production_metrics.html),
TensorRT-LLM's from its [Prometheus example](https://nvidia.github.io/TensorRT-LLM/latest/examples/prometheus_metrics.html)
(served at `/prometheus/metrics`), DCGM's from its
[feature overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html);
all read 2026-10-11. `nvidia-smi`'s GPU utilization is the share of time a kernel was running, so
it does not belong in this table.

### Three incident drills

Each drill has the same five parts. Practise them until the first three checks come without thinking.

**Drill 1 · OOM, but only at long context.**

- **Symptom.** The server runs for hours, then dies with CUDA out-of-memory when a very long prompt
  arrives. Short traffic never triggers it.
- **First three checks.** (1) The budget for one request at the maximum length: weights + KV +
  workspace, as in the A100 check above. (2) The memory fraction: is `--gpu-memory-utilization`
  or `--mem-fraction-static` so high that a long prefill's activations have no room? (3) Is chunked
  prefill on, and what is the token budget? An unchunked 100K prefill has a far larger activation
  peak than the startup profile saw.
- **Root cause.** Memory outside the KV pool's accounting: the activation peak of a long prefill,
  CUDA graphs or another process, squeezed by a fraction tuned on short prompts. (On a contiguous
  allocator: a reservation of `max_model_len` per request, K09.)
- **Fix.** Lower the fraction a few points; turn on chunked prefill with a bounded budget; cap
  `--max-model-len` to what the budget allows; then buy back capacity with FP8 KV (behind the eval
  gate).
- **Module.** [K03](03-kv-memory-math.md) for the budget, [K11](11-cache-pressure.md) for chunking.
  Practice: [Q34](../interview_questions.md#q34) and [Q27](../interview_questions.md#q27).

**Drill 2 · TTFT p99 spikes after a deploy.**

- **Symptom.** Right after a rollout, TTFT p99 jumps several-fold. TPOT is fine. KV usage and
  preemptions look normal.
- **First three checks.** (1) Prefix hit rate per replica, before and after: did it fall to near zero
  and is it climbing back? (2) The router: does it still route by session or prefix, or did the deploy
  reset it to round-robin or drop the session header? (3) The prompt template: did a change put
  volatile text (a timestamp, a user name) before the shared prefix?
- **Root cause.** The prefix cache was cold (new pods start empty), the router lost affinity, or the
  template broke the hash chain at the first block. K16's trace shows the size of the second one:
  **89.4%** hit rate with affinity against **76.4%** with round-robin, 2.2× more prefill.
- **Fix.** Roll replicas gradually so most of the fleet stays warm, or warm new pods with the top
  prefixes; restore session or prefix-aware routing; move volatile text to the end of the prompt.
- **Module.** [K10](10-prefix-caching.md) and [K16](16-kv-across-machines.md).

**Drill 3 · Accuracy drops after switching the KV cache to FP8 or INT4.**

- **Symptom.** Capacity doubled, latency improved, and then quality complaints or an eval regression,
  worst on long inputs.
- **First three checks.** (1) Scales: were calibrated K/V scales loaded, or is the engine using its
  default of 1.0? (2) Format and granularity: FP8 E4M3 or E5M2, per-tensor or per-head; for INT4,
  are keys quantized per channel? (3) The eval at the context lengths you serve, against the BF16
  baseline: does the gap grow with length?
- **Root cause.** Missing or mismatched scales, and outlier channels in the keys: a few channels with
  large values stretch a per-tensor or per-token range so the rest lose their precision (K13).
- **Fix.** Load calibrated scales (K13 lists where each engine reads them); quantize keys per channel; keep
  sensitive layers in the model dtype (vLLM `--kv-cache-dtype-skip-layers`); step back from INT4 to
  FP8, or from FP8 to `auto`. Then rerun the eval gate from [K17](17-choosing-a-strategy.md#in-production).
- **Module.** [K13](13-quantization.md). Practice: [Q33](../interview_questions.md#q33).

## Where research is going

- **Self-tuning engines.** Today you set fractions, budgets and batch caps by hand.
  [Mooncake](../../sota/hybrid-memory.md#mooncake) schedules by where the KV lives;
  [LMCache](../../sota/hybrid-memory.md#lmcache) moves it between tiers and engines. Open: closing
  the loop from metrics to knobs automatically.
- **Goodput as the target.** DistServe ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670)) and its successors size pools
  for requests that meet both TTFT and TPOT SLOs, not for raw tokens per second. Settled as the right
  metric; open how to optimise it online.
- **Cheaper cold KV.** Quantized cold tiers (TensorRT-LLM's NVFP4 host pages, K13) and SSD tiers
  ([K15](15-offloading-and-tiers.md)) make keeping idle sessions cheaper. Open: what to keep when reuse
  is bimodal.
- **Which method for which workload.** The eight [scenarios](../../sota/scenarios.md) are the survey's
  current answer; expect them to shift as hybrids and MLA models become the default.

## Check yourself

??? question "Calculate: toy 7B, A100 40 GB, 100K-token requests, 4 GB workspace. How many fit at FP16, and at FP8?"
    Room for KV: 40 − 14 − 4 = 22 GB. At 6.55 GB per request, **3**. At FP8, 3.28 GB each: four
    take 13.1 GB, for a total of **31.1 GB**, so all four fit.

??? question "Judgement: GPU utilization 35%, HBM bandwidth 90%, TPOT within SLO. Your manager wants faster GPUs. What do you say?"
    Nothing is wrong. `nvidia-smi` utilization is busy time, not compute used. Decode at batch 64 on an
    H100 does 23.1 FLOPs per byte against a ridge of 295, so at most 7.8% of the tensor cores can be
    used. 90% bandwidth means decode is at its roof, which is healthy. More compute buys nothing; if
    you need more throughput, cut bytes (FP8 KV) or add bandwidth. Practice:
    [Q61](../interview_questions.md#q61) and [Q57](../interview_questions.md#q57).

??? question "TTFT p99 spiked after a deploy, but KV usage and preemptions are flat. Where do you look first?"
    Not at memory. Look at the prefix hit rate per replica (cold caches after the rollout), at the
    router (lost affinity), and at the prompt template (volatile text moved first). Drill 2.

??? question "p99 TPOT is 5× p50 with no traffic change. Which metric separates preemption from prefill interference?"
    The preemption counter. If it climbs with the spikes, the pool is too small and requests recompute.
    If it stays flat and the slow steps are the ones carrying prefill chunks, lower the token budget or
    disaggregate. Practice: [Q51](../interview_questions.md#q51).

??? question "Judgement: finance wants 40% fewer GPUs with no quality change. Which knobs first?"
    Serving-only and lossless first: paged KV and continuous batching, prefix caching, and the memory
    fraction. Then FP8 KV behind the eval gate. Measure concurrency per GPU at fixed p99 SLOs, not raw
    tokens per second. Practice: [Q49](../interview_questions.md#q49).

## Capstone

**The brief.** An agentic coding assistant. Each session loads a **30K-token** repository context and
reuses it across **20 turns**; **200** sessions are open at once. The model is **Llama-3-70B** (BF16)
on **two nodes of 8 H100s**. The target is **p99 TTFT under 2 s**.

Write a one-page design. It is graded by the rubric below, not by code. Cover:

1. **Bytes per token** and the KV of one session.
2. **The budget:** how many sessions fit in HBM per node.
3. **Sharing:** what is reused, within a session and across sessions.
4. **Routing:** which replica serves a turn.
5. **Tiers:** where idle sessions live and what a reload costs.
6. **Lossy or not:** which, if any, lossy method you allow, and behind what gate.
7. **Metrics:** what you alert on.
8. **Rollback:** how you undo each change.

**Rubric.**

| Criterion | Full marks | Partial |
|---|---|---|
| Arithmetic | bytes per token, KV per session, sessions per node, all from the formula | numbers right but not derived |
| Bottleneck | names TTFT on a cache miss as the risk, not HBM capacity alone | lists levers without a priority |
| Sharing and routing | session affinity so turns hit their own cache; says what is not shared | prefix caching named, routing missing |
| Tiers | uses the crossover to justify a CPU tier and computes a reload time | "offload" without a number |
| Lossy | reasons from the workload (exact code identifiers) and gates FP8 at most | adopts or rejects lossy methods without a reason |
| Operations | metrics with triggers, and a rollback for each knob | metrics listed without triggers |

??? success "One reasonable design"
    **Assumption.** A session holds about **32,768** tokens on average: the 30K repository plus the
    conversation so far.

    **1 · Bytes.** Llama-3-70B: 327,680 B per token in BF16, 163,840 in FP8. One session:
    32,768 × 327,680 B = **10.74 GB**. All 200 sessions: **2.15 TB** in BF16, **1.07 TB** in FP8.

    **2 · Budget.** Per node (TP-8, 10% reserve): 1,326,904 tokens of KV in BF16, so **40** sessions;
    **80** with FP8 KV. Two nodes as two replicas: **80** in BF16, **160** in FP8. Neither holds all
    200, so HBM alone cannot keep every session warm.

    **3 · Sharing.** Within a session, every turn resends the repository plus the history, so prefix
    caching turns each turn's prefill into only the new tokens. Across sessions, share what really is
    common (the system prompt and tool definitions) and put it first; repositories differ, so expect no
    sharing there. A hit prefills about 1,024 new tokens on a 32K context: **29.4 ms** at peak on one
    node. A full miss recomputes 32,768 tokens: **0.76 s** at peak with ideal TP-8 scaling, and real
    prefill runs well below peak, so a miss with any queueing in front of it can approach the 2 s
    budget. That is the risk the design must remove.

    **4 · Routing.** Session affinity: every turn of a session goes to the node that holds it (K16).
    Fall back to the other node only under a load imbalance, and accept one miss when you do.

    **5 · Tiers.** Agents idle between turns (tools run, users read), so park idle sessions in CPU
    memory (G2). With 80 sessions in HBM at BF16, the other 120 take 120 × 10.74 GB, about **0.64 TB**
    per node, inside a typical 1 TB host. Llama-3-70B's crossover is **2.3 GB/s**, far below PCIe, so
    loading always beats recomputing. With TP-8 each GPU reloads its eighth over its own PCIe Gen5
    link: 10.74 GB ÷ (8 × 64 GB/s) = **21.0 ms**, against 0.76 s to recompute. Knobs: vLLM
    `--kv-offloading-size` or LMCache, SGLang `--enable-hierarchical-cache`, TensorRT-LLM
    `host_cache_size`.

    **6 · Lossy.** Code is accuracy-critical: one wrong identifier breaks the build. No eviction, no
    2-bit KV. FP8 KV is allowed only if the eval gate (perplexity, a code benchmark, and the product's
    own agent evals at 32K+ context) shows no difference from BF16; it doubles the HBM-resident
    sessions to 80 per node. Decode cost is the same either way: 40 BF16 sessions of 32K on one node
    give a TPOT floor of **21.3 ms**.

    **7 · Metrics.** Prefix hit rate per node (alert on a drop from baseline), G2 hit rate and reload
    stall time, TTFT p99 split into queue, reload and prefill, KV usage with queue time, preemptions
    (alert above zero), and the eval score on a sampled replay if FP8 is on.

    **8 · Rollback.** One change at a time, each behind a config flag: FP8 back to `auto`, offload size
    to off, routing back to the previous policy. Roll nodes one at a time so one replica stays warm,
    and keep the previous image to redeploy.

## Takeaways

- Every KV incident is the budget W + ∑T·m + activations + runtime breaking; know which term moved.
- Read metrics in their causal order: KV usage, then preemptions, then queue time, then TTFT and TPOT.
- High HBM bandwidth with low GPU compute is a healthy decode; more FLOPs will not help.
- OOM at long context is memory outside the KV pool; TTFT spikes after a deploy are usually a cold or misrouted prefix cache; accuracy drops after KV quantization are usually missing scales or outliers.
- Change one knob at a time, behind a flag, with the eval gate in front of anything lossy.

<div data-widget="checkpoint" data-module="K18"></div>
