# One formula shows you how to shrink the KV cache

Load Llama 3.1 70B onto a server with eight H100s. The weights take 141 GB of the 640 GB available, so there seems to be plenty of room.

Now send it a 128K-token document. That one request needs 40 GiB of extra memory. After about ten of them, the server is full.

The extra memory is the KV cache. This article covers what it is, the ways to shrink it, when each one is worth using, and three risks that most guides leave out.

## What the cache is, and what it costs

An LLM writes one token at a time, and each new token looks back at all the earlier ones. To avoid recomputing the same work at every step, the model stores two vectors for each earlier token in each layer: a key and a value. That store is the KV cache.

Its size is easy to work out:

**KV cache bytes = 2 × B × S × L × H × D × P**

- **2**: one key and one value
- **B**: requests running at once
- **S**: tokens kept per request
- **L**: layers that keep a cache
- **H**: key/value heads per layer
- **D**: size of each head
- **P**: bytes per number (2 for 16-bit, 1 for 8-bit)

For Llama 3.1 70B, L = 80, H = 8, D = 128 and P = 2. That is 320 KiB per token, or 40 GiB for 128K tokens.

The cache costs speed as well as space. In standard attention, every new token has to read the whole cache. With 40 GB of cache and 2 TB/s of memory bandwidth, that read alone limits each request to about 50 tokens per second, however fast the chip can calculate.

The formula is also a map of the fixes. As the Modular handbook points out, each compression method shrinks one or more of its letters.

## Fixes that come with the model

These give the largest savings, but they are built in during training. You get them by choosing the right model.

**Fewer heads (H).** In grouped-query attention (GQA), several query heads share one key/value head. Llama 3.1 70B has 64 query heads but only 8 key/value heads. Without that sharing, our document would need 320 GiB, not 40.

**A smaller record per token (H and D).** DeepSeek's multi-head latent attention (MLA) stores one compressed vector per token, plus a small one for position. DeepSeek-V3 keeps 576 numbers per token per layer, against 2,048 for Llama 3.1 70B, although it is nearly ten times larger.

**Fewer tokens in most layers (S).** Gemma 3 uses five layers that see only the last 1,024 tokens for every one that sees everything. Only one layer in six has a cache that keeps growing.

**Fewer layers with their own cache (L).** Cross-Layer Attention and YOCO let layers reuse each other's keys and values.

**Use these when** you are still choosing a model. Compare cache per token as well as parameter count.

## Fixes that waste less

These don't shrink any single request's cache. They stop you from paying for empty space, for duplicates, or for GPU memory that sits idle. The cached values stay exact, so try them first.

**Paged memory.** Older engines reserved space for the longest possible answer, and most of it stayed empty. PagedAttention, introduced with vLLM, hands out small blocks as tokens arrive. Use it for any server with more than one user.

**Prefix caching.** If 1,000 chats on Llama-3-8B start with the same 2,000-token system prompt, separate copies take 244 GiB. One shared copy takes 250 MiB. Use it for chatbots, agents and RAG. Put the fixed text first, because a match ends at the first token that differs.

**Offloading.** Move idle caches to CPU memory or SSD and load them back when the user returns. This pays off only if loading is faster than recomputing. For Llama-3-8B on an H100, I calculate the break-even link speed at about 8 GB/s: CPU memory over PCIe Gen5 clears it easily, and a 7 GB/s SSD just misses.

## Fixes that give something up

**Fewer bits (quantization, P).** Going from 16-bit to 8-bit halves the cache, so our server holds about 20 documents where it held 10. This is usually one setting in vLLM, SGLang or MAX.

Going lower is harder. vLLM tested TurboQuant, a 3 to 4-bit method, and still recommends FP8 as the default. The 4-bit version saved more memory, with moderate losses in accuracy and speed. The 3-bit versions lost meaningful accuracy on reasoning and very long contexts.

**Fewer tokens (eviction, S).** These methods keep only the tokens that look important:

- **StreamingLLM** keeps the first few tokens and a recent window.
- **H2O** keeps recent tokens and those that have drawn the most attention.
- **SnapKV** uses the end of the prompt to decide which earlier tokens matter.
- **PyramidKV** gives lower layers a bigger share than higher ones.
- **KVzip** keeps what is needed to rebuild the context, whatever the next question is.

A dropped token is gone for good. Eviction can do well on summaries and still fail when someone asks for one clause on page 90. StreamingLLM lets a chat run indefinitely, but the model forgets whatever has left the window.

**Merging and low rank.** Instead of dropping tokens, you can blend similar ones (D2O, KVMerger) or store them in fewer dimensions (Palu). Like eviction, this is still mostly research.

**Use these when** the exact methods are in place and you still run out of memory. Start with 8-bit.

## Three risks most guides leave out

A 2026 survey preprint, "Breaking the Memory Wall", covers three problems that deserve more attention.

**1. A shared cache can leak.** A prompt that is already cached gets a faster first token. An attacker who times responses can work out what other customers have sent, and researchers have rebuilt prompts this way. If you serve several customers, share prefixes within a customer and not across them, unless the text is public.

**2. Agents break eviction.** "Never delete production data" is said once, at the start. Thousands of tool calls later it draws little attention, so a method that ranks tokens by attention may drop it. Protect the instructions explicitly, and test with long tool-use runs.

**3. Published numbers rarely compare.** One paper reports "5× smaller", another "2× faster", each on its own model and task. The survey proposes comparing methods at the same memory budget: 50%, 25% and 12.5% of the original bytes. By that measure, storing everything in 4 bits and keeping a quarter of the tokens in 16 bits are the same 25% budget, so you can ask which one answers better. The authors present this as a proposal and not a proven benchmark, but you can use the idea on your own workload today.

## Where the state of the art is heading

The newest models build the savings in:

- **DeepSeek-V4-Pro** combines two kinds of compressed attention. Its authors report 10% of the KV cache of DeepSeek-V3.2 at one million tokens.
- **Kimi Linear** mixes linear attention with MLA and reports up to 75% less KV cache.
- **MiniMax-M4** uses sparse attention with shared keys and values, and reports 4× less cache per token per layer than M3.

These are the authors' own figures, on different baselines, so risk number 3 applies to them too.

## The order I would work in

1. **Do the arithmetic.** Work out cache per token, multiply by your real context length and number of users, and compare it with the memory left after the weights.
2. **Record a 16-bit baseline.** Measure answer quality, time to first token, time between tokens, and the most requests you can run at once.
3. **Turn on paging and prefix caching.**
4. **Offload idle caches** if users come back and your link is fast enough.
5. **Try 8-bit** and compare it with the baseline on your own long prompts.
6. **Consider eviction or 4-bit** only if you are still short, and test them together if you use both. Dropping tokens can make the remaining values harder to quantize.
7. **When you next change models,** make cache per token part of the decision.

Stop as soon as the numbers fit. Each step after that adds risk you don't need.

Before your next deployment, ask one more question than "how many parameters does it have?" Ask how much memory it needs for each token it remembers.

---

*The 70B capacity, prefix and break-even figures are calculated from model shapes and datasheets, with 10% of GPU memory kept free. They are not benchmarks.*

*I work through all of this, with code and calculators, in a free course: https://supriyo100.github.io/kv-cache-attention-variants/*

**Sources**

- Modular, KV cache compression: https://handbook.modular.com/inference-optimization/kv-cache-compression/
- Breaking the Memory Wall: A Survey of KV Cache Compression for Efficient LLM Inference (SSRN preprint 7273098, under review)
- vLLM, A First Comprehensive Study of TurboQuant: https://vllm.ai/blog/2026-05-11-turboquant
- KV Cache Compression, But What Must We Give in Return?: https://arxiv.org/abs/2407.01527
- KVzip: https://arxiv.org/abs/2505.23416
- DeepSeek-V4: https://arxiv.org/abs/2606.19348
- Kimi Linear: https://arxiv.org/abs/2510.26692
- MiniMax Sparse Attention 2: https://arxiv.org/abs/2612.07395

#LLM #KVCache #InferenceEngineering #vLLM #GenAI
