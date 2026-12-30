Most KV cache advice is a list of techniques. The harder question is which one your problem needs.

The KV cache is what an LLM remembers about the tokens it has already read. It grows with every token, for every user. Start from the symptom:

1. "GPU memory looks full, but few requests are running"
→ Paged memory (PagedAttention). Stop reserving room for the longest possible answer. Outputs don't change. Use it always.

2. "Many requests start with the same text"
→ Prefix caching. 1,000 chats sharing a 2,000-token system prompt on Llama-3-8B: 244 GiB of copies, or 250 MiB stored once. Best for chatbots, agents and RAG. Put fixed text first.

3. "Streaming stutters when a long prompt arrives"
→ Chunked prefill. At larger scale, run prefill and decode on separate GPUs.

4. "Users come back after a pause"
→ Offload to CPU memory or SSD. Worth it only if loading the cache beats recomputing it, so check your link speed first.

5. "I've done all that and still need more room"
→ 8-bit KV cache. A 128K-token document on Llama-3-70B takes 43 GB of cache. Eight H100s hold about 10 of those, or 20 in 8-bit. Test quality on your own long prompts.

6. "One huge context, fixed hardware"
→ Evict tokens (SnapKV, KVzip) or go to 4 bits and below. Risky for document Q&A: the dropped token may be the answer.

7. "I can still choose the model"
→ The biggest lever of all. The architecture sets the bytes per token: GQA shares keys and values between heads, MLA compresses them, hybrids replace most full-attention layers.

Steps 1 to 4 keep the cached values exact. Steps 5 and 6 don't, so they come later.

State of the art, December 2026 (numbers reported by the authors):

• DeepSeek-V4-Pro: compressed + sparse attention. 10% of V3.2's KV cache at 1M tokens.
• Kimi Linear: linear attention mixed with MLA. Up to 75% less KV cache.
• MiniMax-M4 (MSA2): sparse attention with shared KV. 4× less cache per token, per layer than M3.
• TurboQuant: 3 to 4-bit KV, now in vLLM. But vLLM's own study still recommends FP8 as the default: 2× capacity with negligible accuracy loss. The 3-bit variants lost accuracy on reasoning and very long contexts.
• Serving: vLLM and SGLang for paging and prefix reuse, LMCache and Mooncake for sharing cache across tiers and machines.

The pattern I see: the biggest savings are moving from the serving engine into the model itself.

My sizing numbers are calculated from model shapes and datasheets, not benchmarked.

I work through each of these, with code and calculators, in a free course:
https://supriyo100.github.io/kv-cache-attention-variants/

Which symptom are you fighting right now?

#LLM #KVCache #InferenceEngineering #vLLM #GenAI
