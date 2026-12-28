An 8B model fits easily on an 80 GB GPU. Its memory of one long chat may not.

That memory is the KV cache, and it often decides how many people your GPU can serve.

Here is what it is, and the order I'd tackle it in.

Why it exists
An LLM writes one token at a time, and each new token looks back at all the earlier ones. Without a cache, it recomputes a key and a value for every earlier token at every step. Store them once, and a 1,000-in, 1,000-out request computes about 750× fewer.

The price is memory:
bytes per token = 2 × layers × KV heads × head size × bytes per number

Take a model shaped like Llama-3-8B, where every attention head keeps its own keys and values. That is 512 KiB per token. A 128K-token chat needs 64 GiB, before you load the weights.

1. Store less per token
Grouped-query attention lets four query heads share one key/value head. 64 GiB becomes 16. The real Llama-3-8B does this. DeepSeek's MLA goes further: a 671B model that caches less per token than this 8B one.

2. Stop wasting space
Reserve room for the longest possible answer, and most of it sits empty. Hand out small blocks as tokens arrive (PagedAttention), and 3.6× more requests fit in my worked example.

3. Store shared prompts once
50 users with the same 2,000-token system prompt need 775 blocks, not 6,900. Put the stable text first and the user's text last, or you lose this.

4. Only then go lossy
8-bit keys and values halve the cache again. Dropping tokens saves even more, but it can lose the one detail the next question needs. Test at the context lengths you actually serve.

5. Move idle chats off the GPU
Is loading a cache back faster than recomputing it? For Llama-3-8B on an H100, the break-even link speed is about 8 GB/s. CPU memory over PCIe Gen5 clears it. A typical 7 GB/s NVMe drive just misses.

One thing that is easy to misread: low GPU compute use while generating is often normal. The chip is waiting for memory, so a GPU with more FLOPs but the same bandwidth won't make tokens come faster.

These numbers are calculated from model shapes and datasheets, not benchmarked.

I turned all of this into a free course: 18 modules, from a small hand-built cache to running a fleet, with tested code and calculators in the browser. It started as a fork of sourangshupal's attention-variants course, credited on the site.

Course: https://supriyo100.github.io/kv-cache-attention-variants/
Code: https://github.com/supriyo100/kv-cache-attention-variants

What ran out first in your deployment: memory, bandwidth, or patience?

#LLM #InferenceEngineering #KVCache #MachineLearning #GPU
