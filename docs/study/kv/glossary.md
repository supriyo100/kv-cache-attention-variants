---
title: "Part 1 · Glossary"
description: >-
  Short definitions of the terms Part 1 uses, with the other names you will meet in notes and
  chats, and a link to the module that teaches each one.
---

# Glossary

<p class="lede">One or two lines per term, then a link to the module that teaches it properly. Where notes, chats or papers use a different name for the same thing, the other name is listed too.</p>

## Tokens and attention

Token, token id
:   A piece of text from the tokenizer's vocabulary, and its integer index in that vocabulary.
    The model never sees text, only ids. [K01](01-decoding-without-a-cache.md#before-you-start)

Embedding, d_model
:   The row of the embedding table that a token id selects. Its width is d_model, the size of
    the hidden state every layer passes on. [K01](01-decoding-without-a-cache.md#before-you-start)

Special tokens: BOS, EOS, PAD
:   BOS marks the start of a sequence and gives every query something to attend to. EOS tells
    generation to stop. PAD fills short rows of a batch and is masked out.
    [K01](01-decoding-without-a-cache.md#before-you-start)

Query, key, value (Q, K, V)
:   Three projections of each token. The query is what a token is looking for, the key is the
    label it offers, the value is the content it hands over when matched.
    [K01](01-decoding-without-a-cache.md#before-you-start)

Softmax
:   Turns a list of scores into weights that are positive and sum to 1: exp(x_i) / sum exp(x_j),
    computed after subtracting the largest score so nothing overflows.
    [Foundations](00-attention-and-transformers.md#work-it-by-hand-time-flies-fast)

Positional encoding, RoPE
:   How a transformer learns token order, which attention alone ignores. RoPE rotates each query
    and key by an angle proportional to its position, so scores depend on distance. Cached keys
    are stored already rotated. [Foundations](00-attention-and-transformers.md#position-telling-the-model-about-order),
    [RoPE by hand](../rope_by_hand.md)

Multi-head attention, W_O
:   h attentions side by side, each on a d/h slice of the query, key and value; W_O mixes their
    concatenated outputs. Same parameters as one big head. [Foundations](00-attention-and-transformers.md#multi-head-attention)

Transformer block (layer)
:   x = x + attention(norm(x)); x = x + mlp(norm(x)). A model is an embedding, N blocks, a final
    norm and the LM head. [Foundations](00-attention-and-transformers.md#the-block-around-attention)

Residual stream
:   The hidden state that runs through every block. Blocks add to it and never overwrite it,
    which keeps deep models trainable. [Foundations](00-attention-and-transformers.md#the-residual-stream)

LayerNorm, RMSNorm, pre-norm
:   Norms rescale the copy of the stream a branch reads. RMSNorm divides by the root-mean-square
    only; pre-norm applies the norm inside the branch, as all current models do.
    [Foundations](00-attention-and-transformers.md#normalisation)

MLP, FFN, SwiGLU
:   The per-token half of a block: d → d_ff → d. It holds about two thirds of the parameters.
    SwiGLU is the gated version current models use, with d_ff ≈ 8d/3.
    [Foundations](00-attention-and-transformers.md#the-mlp)

Head, head_dim (d_h)
:   Attention runs in several heads side by side; each has its own Q, K and V of width d_h.
    H_q counts query heads and H_kv counts key-value heads. [K03](03-kv-memory-math.md)

Scaled dot-product attention (SDPA)
:   softmax(Q K^T / sqrt(d_h) + mask) V. The mask is applied before the softmax; V is multiplied
    after it. [K01](01-decoding-without-a-cache.md#before-you-start)

Causal mask
:   Stops a query from seeing later positions. `triu(diagonal=1)` marks the hidden cells;
    `tril()` marks the allowed ones. The two APIs that use them have opposite polarity.
    [K02](02-build-a-kv-cache.md#work-it-by-hand)

Left padding
:   Padding short prompts on the left so the last column of a batch is a real token for every
    row; position ids then come from a cumulative sum of the attention mask.
    [K02](02-build-a-kv-cache.md#the-mechanism)

Logits, LM head
:   The LM head maps the last hidden state to one score per vocabulary entry: the logits.
    Sampling turns them into the next token. [K02](02-build-a-kv-cache.md#the-mechanism)

Sampling: greedy, temperature, top-k, top-p
:   Ways to pick the next token from the logits. They run after the forward pass and do not
    change the cache. See [the sampling table](../explanation.md#a5-autoregressive-generation).

## Decoding and the cache

Autoregressive generation
:   Produce one token, append it, run the model again. Token t+1 cannot start before token t
    exists. [K01](01-decoding-without-a-cache.md)

Prefill, decode
:   Prefill runs the whole prompt in one parallel pass and fills the cache. Decode then feeds one
    token per step and reads the whole cache each time. [K02](02-build-a-kv-cache.md#the-mechanism),
    [K04](04-why-decode-is-memory-bound.md#the-mechanism)

KV cache
:   The keys and values of every past token, kept per layer so decode never recomputes them.
    [K01](01-decoding-without-a-cache.md), [K02](02-build-a-kv-cache.md)

KV bytes per token
:   2 · L · H_kv · d_h · s. Multiply by tokens kept to get the cache size.
    [K03](03-kv-memory-math.md#the-mechanism)

KB and KiB, GB and GiB
:   KB, MB and GB are powers of 1,000; KiB, MiB and GiB are powers of 1,024. Mixing them is how
    6.55 GB turns into a wrong "6.4 GB". [K03](03-kv-memory-math.md#work-it-by-hand)

FP16, BF16, FP8
:   Number formats. FP16 and BF16 both take 2 bytes (BF16 keeps FP32's range, FP16 keeps more
    precision); FP8 takes 1. The format sets s in the formula. [K13](13-quantization.md)

## Speed and hardware

TTFT
:   Time to first token, from the request's arrival: queue wait plus prefill. The first token
    comes from the prefill's last logits, not from a decode step.
    [K04](04-why-decode-is-memory-bound.md#the-question) Animated in [Speed metrics in motion](metrics.md).

TPOT, ITL
:   Time per output token, the gap between tokens after the first. ITL, inter-token latency, is
    the same gap measured per token, usually reported as a percentile.
    [K04](04-why-decode-is-memory-bound.md#the-question)

TPS
:   Tokens per second for one stream, 1000 ÷ TPOT in milliseconds. 25 ms gives 40 tokens/s.
    [K04](04-why-decode-is-memory-bound.md#the-question)

E2E latency
:   TTFT + (N − 1) · TPOT for N output tokens (the queue wait is already inside TTFT). [K04](04-why-decode-is-memory-bound.md#in-production)

FLOPs, FLOPS (FLOP/s), GFLOPS, TFLOPS
:   FLOPs counts work; FLOPS or FLOP/s is a rate. 1 TFLOPS = 1,000 GFLOPS. 1 TFLOP of work at
    100 TFLOPS takes 10 ms. [K04](04-why-decode-is-memory-bound.md#the-question)

Arithmetic intensity (also: "attention intensity", "AI")
:   FLOPs done per byte moved. Some notes call it "AI", or "attention intensity" when the
    operation is attention. This site writes it out in full, because "AI" also means artificial
    intelligence. [K04](04-why-decode-is-memory-bound.md#the-question)

Ridge point (also: "balanced AI")
:   Peak FLOPS ÷ memory bandwidth: the intensity at which a step is equally limited by both.
    Below it a step is memory-bound. H100 BF16: about 295 FLOP per byte.
    [K04](04-why-decode-is-memory-bound.md#intuition-first)

Memory-bound, compute-bound
:   Memory-bound: the step waits on bytes, so cut bytes. Compute-bound: it waits on arithmetic,
    so cut FLOPs or buy FLOPS. [K04](04-why-decode-is-memory-bound.md)

Roofline
:   The plot of attainable FLOPS against intensity: a slope (bandwidth) up to the ridge, then a
    flat roof (peak). [K04](04-why-decode-is-memory-bound.md#the-mechanism)

Memory wall
:   Compute has grown much faster than memory bandwidth, so more and more workloads, decode first
    among them, are limited by moving bytes. [K04](04-why-decode-is-memory-bound.md#the-question)

VRAM, HBM, SRAM
:   VRAM is the GPU's own memory; on datacenter GPUs it is HBM, stacked next to the chip. SRAM is
    the small, much faster on-chip memory kernels tile into. [K04](04-why-decode-is-memory-bound.md#the-question)

GDDR
:   The VRAM of consumer and workstation GPUs: soldered chips beside the GPU rather than stacked
    on its package. Cheaper than HBM, with less bandwidth per GPU, which matters for memory-bound
    decode. [K04](04-why-decode-is-memory-bound.md#the-question)

PCIe, NVLink
:   Links between the GPU and the host (PCIe) or between GPUs (NVLink). Far slower than HBM.
    [K04](04-why-decode-is-memory-bound.md#intuition-first)

CUDA workspace
:   Scratch memory that kernels and libraries need (attention buffers, GEMM workspace), on top of
    weights and KV. [K03](03-kv-memory-math.md#in-production)

## Shrinking the cache

Group size g, sharing ratio r (also: "golden rule 4")
:   g = r = H_q / H_kv, how many query heads share one KV head. 4 and 8 are common choices, not a
    law. MHA is g = 1; MQA is g = H_q. [K05](05-mqa-gqa.md)

Uptraining
:   Short continued training after converting a checkpoint, for example MHA to GQA, so it
    recovers quality. [K05](05-mqa-gqa.md)

Latent, down-projection, up-projection
:   MLA caches a small latent c = W^DKV h per token (down-projection) and rebuilds keys and values
    with W^UK and W^UV (up-projection). [K06](06-mla.md)

Absorption
:   Folding the up-projections into the query and output weights, so decode scores the latents
    directly and never rebuilds keys. [K06](06-mla.md)

Decoupled RoPE
:   MLA's separate small rotary key, shared by all heads, cached next to the latent because RoPE
    blocks absorption. [K06](06-mla.md), [RoPE by hand](../rope_by_hand.md)

## Managing the cache

Reservation waste, internal and external fragmentation
:   Reserving a request's maximum length wastes the unused tail. Internal fragmentation is the
    empty part of a last block; external is free memory scattered in pieces too small to use.
    [K09](09-fragmentation-and-paging.md)

Duplication
:   The same prefix stored once per request. Not fragmentation: every slot is used, just
    redundantly. Prefix caching removes it. [K10](10-prefix-caching.md)

Preemption, admission
:   What a scheduler does when blocks run out: refuse new work, or pause a running request and
    later recompute or swap it back. [K11](11-cache-pressure.md)

## Beyond one GPU's memory

Offloading, memory tiers G1–G4
:   Keeping KV below HBM: G1 GPU HBM, G2 host CPU DRAM, G3 local SSD, G4 networked storage
    (Kiely's levels). Each step down holds more and moves it slower.
    [K15](15-offloading-and-tiers.md#intuition-first)

Crossover bandwidth (recompute versus load)
:   The link speed at which loading a cached token's KV takes as long as recomputing it: bytes
    per token ÷ recompute time per token. Faster links load, slower links recompute.
    [K15](15-offloading-and-tiers.md#work-it-by-hand)

KVPR split
:   Recompute part of a prefix's KV while the rest streams in, choosing the split so both finish
    together. [K15](15-offloading-and-tiers.md#the-mechanism)

Cache-aware routing (also: prefix-aware routing)
:   Sending a request to the replica that already holds its prefix, instead of spreading
    requests by load alone. Session affinity (sticky sessions) is the simplest form: every turn
    of a chat goes to the same replica. [K16](16-kv-across-machines.md#the-mechanism)

Chunked prefill
:   Splitting a long prompt into pieces that run alongside decodes under a per-iteration token
    budget, so a long prefill never stalls everyone's next token. [K11](11-cache-pressure.md#the-mechanism)

P/D disaggregation (also: disaggregated serving, prefill/decode split)
:   Prefill and decode on separate GPU pools, each sized for its own target (TTFT, TPOT). The
    prompt's KV crosses the network once. [K16](16-kv-across-machines.md#the-mechanism)

Context parallelism (also: CP; sometimes called sequence parallelism, as in DeepSpeed Ulysses)
:   Splitting one sequence's tokens, and their KV, over several GPUs. Ring attention is one way
    to do it: prefill passes K/V blocks round a ring. Decode exchanges partial outputs instead.
    Not Megatron's sequence parallelism, which splits activations, not the KV. [K16](16-kv-across-machines.md#work-it-by-hand)

## Running it in production

Order of reach
:   The order to try KV levers in: the architecture you have, then lossless memory management
    (paging, prefix reuse, scheduling), then tiers, and only then lossy methods behind an eval
    gate. [K17](17-choosing-a-strategy.md#the-order-of-reach)

Tiers of cost (serving-only, uptraining, new architecture)
:   What a lever costs to adopt: (a) an engine setting, (b) converting a checkpoint and briefly
    retraining it (GQA, MLA), (c) a new model family (hybrids). Not the G1–G4 memory tiers.
    [K17](17-choosing-a-strategy.md#three-tiers-of-cost)

Lossless, lossy
:   A lossless method changes where or when KV bytes live, never their values, so outputs are
    unchanged (paging, prefix reuse, offload). A lossy one changes or drops bytes (quantization,
    eviction, low rank) and can change an answer. [K17](17-choosing-a-strategy.md#intuition-first)

Eval gate
:   The check a lossy method must pass before users see it: perplexity, public benchmarks and your
    own product evals, each against the unmodified baseline, at the context lengths you serve.
    [K17](17-choosing-a-strategy.md#in-production)

KV cache usage, prefix hit rate
:   The fill level of the engine's KV pool, and the share of prompt tokens served from the prefix
    cache. Usage near 100% is a problem only when the queue grows with it.
    [K18](18-production-runbook.md#metrics)

GPU utilization (nvidia-smi)
:   The share of time any kernel was running, not the share of compute used. A memory-bound decode
    can show low utilization at full HBM bandwidth and be perfectly healthy.
    [K18](18-production-runbook.md#intuition-first)

Goodput
:   Requests (or tokens) per second that meet both the TTFT and the TPOT targets. The throughput
    that counts. [K18](18-production-runbook.md#where-research-is-going)
