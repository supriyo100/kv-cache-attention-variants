Your model loaded fine. Then the eleventh user arrived and the server was full.

Llama 3.1 70B takes 141 GB on a server with 640 GB of GPU memory. Plenty of room, until people start sending 128K-token documents. Each one needs another 43 GB.

That memory is the KV cache: the notes a model keeps on every token of every active request.

I wrote a 12-page guide to how it works and how to size it:

→ Why a cache makes generation faster without changing the output
→ The memory formula, worked through for Llama 3.1 70B and 8B
→ The heads mistake that makes your estimate 8× too high
→ How to tell a capacity problem from a bandwidth problem
→ Which part of the formula each optimization reduces
→ A sizing exercise: how many 8K chats fit on one 80 GB GPU?

Try that last one before you open page 10. The tempting answer is 64, and it's wrong.

GPU figures are calculated, not benchmarks. The CPU timings come from a notebook you can run yourself.

Links to the PDF, article and notebooks are in the first comment.

Publication 01 of AI Inference Engineering. Next: MHA vs MQA vs GQA vs MLA.

#LLM #KVCache #InferenceEngineering #GPU #MachineLearning

---

**First comment**

PDF, article and references: https://supriyo100.github.io/kv-cache-attention-variants/publications/
Notebook, cached vs uncached decoding: https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/04_cached_vs_uncached_decoding.ipynb
Calculators: https://supriyo100.github.io/kv-cache-attention-variants/lab/tools.html
