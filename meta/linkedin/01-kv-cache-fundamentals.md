# Why LLM Inference Runs Out of GPU Memory: KV Cache Fundamentals

*AI Inference Engineering, Publication 01*

You load Llama 3.1 70B onto a server with eight H100 GPUs. It fits: the weights take 141 GB of the 640 GB available. The first user sends a 128K-token document, and it works. So do the next few.

Around the eleventh, the server has no room left. The model hasn't changed. What grew?

The answer is the KV cache. By the end of this article you'll know why it exists, how to calculate its size, and why it can slow a server down before it fills it up.

## What attention needs

A transformer handles text as tokens, which are words or pieces of words. In each layer, attention lets a token gather information from the tokens before it. To do that, the layer turns every token into three vectors:

- **Query (Q):** what this token is looking for
- **Key (K):** what this token can be matched on
- **Value (V):** the information it hands over when it matches

The newest token's query is compared with the key of every token so far, including its own. Better matches get larger weights, and the result is a weighted mix of the values:

**Attention(Q, K, V) = softmax(Q Kᵀ ÷ √d) V**

Here d is the length of each key vector. Dividing by √d keeps the scores in a range that softmax handles well.

One detail makes caching possible. When a model generates text, a token can only look backwards. Nothing written later can change an earlier token's key or value, so once computed, they stay correct.

## What happens without a cache

An LLM writes one token at a time. Without a cache, it would process the whole text again for each new token and recompute every earlier key and value.

Take a 1,000-token prompt and a 1,000-token answer. In each layer:

- **Without a cache:** 1,499,500 key/value pairs computed
- **With a cache:** 1,999

That is 750 times less of this work, and the answer is the same.

You can check the second claim in a few lines of Python. This is one attention head, run both ways:

```python
import numpy as np

rng = np.random.default_rng(0)
d = 16
X = rng.normal(size=(6, d))                 # 6 tokens
Wq, Wk, Wv = rng.normal(size=(3, d, d))     # projection matrices

def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

# Without a cache: process all tokens together, with a causal mask
scores = (X @ Wq) @ (X @ Wk).T / np.sqrt(d)
scores[np.triu_indices(6, 1)] = -np.inf
full = softmax(scores) @ (X @ Wv)

# With a cache: one token at a time, appending one K and one V
K = V = np.empty((0, d))
out = []
for x in X:
    K = np.vstack([K, x @ Wk])
    V = np.vstack([V, x @ Wv])
    out.append(softmax(K @ (x @ Wq) / np.sqrt(d)) @ V)

print(np.allclose(full, out))   # True
```

## The two phases of a request

**Prefill** reads the prompt. All its tokens are processed together, which fills the cache with their keys and values and produces the first new token. This phase mostly tests how fast the GPU can calculate.

**Decode** writes the rest of the answer, one token per step. Each step computes Q, K and V for one token only, adds the new K and V to the cache, and reads everything already there. The query is used once and thrown away, which is why this is a KV cache and not a QKV cache.

The cache removes repeated calculation. It does not remove attention over the past: each new token still reads every key and value stored before it. That will matter shortly.

## How big does it get?

**KV cache bytes = 2 × B × S × L × H × D × P**

- **2**: one key and one value
- **B**: requests running at once
- **S**: tokens held per request, prompt plus answer so far
- **L**: layers
- **H**: key/value heads per layer
- **D**: size of each head
- **P**: bytes per number (2 for 16-bit formats, 1 for 8-bit)

Llama 3.1 70B has L = 80, H = 8 and D = 128, and we'll store 16-bit numbers. For one token:

2 × 80 × 8 × 128 × 2 = 327,680 bytes, or **320 KiB per token**

A token is only about four characters of English text, yet the model keeps 320 KiB to remember it. For one request:

- 1K tokens: 0.3 GiB
- 8K tokens: 2.5 GiB
- 32K tokens: 10 GiB
- 128K tokens: **40 GiB**

Sixteen times more context needs sixteen times more memory. The number of requests multiplies it again.

**Be careful with H.** It counts key/value heads, not query heads. Llama 3.1 70B has 64 query heads that share 8 key/value heads, a design called grouped-query attention. If you used 64 in the formula, you would get 320 GiB for that 128K request, eight times too much. Check `num_key_value_heads` in the model's config file.

## Back to the server that filled up

Keep 10% of the 640 GB free for everything else, and subtract 141 GB of weights. That leaves about 435 GB for the cache, enough for:

- 161 requests of 8K tokens
- 40 requests of 32K tokens
- **10 requests of 128K tokens**

This is why "does the model fit?" is only half the question. The weights are a fixed cost, but the cache grows with your users and with how much each one sends.

The real limit is usually lower. The engine needs working memory too, and some allocation methods waste space. Treat this as an upper bound, then measure.

## The second limit: bandwidth

The cache also has to be read. In a simple model of decode, every step reads the weights once and the whole cache of every active request.

Our eight GPUs can read about 26.8 TB per second between them, going by the datasheet. For each step, that gives a best case of:

- Weights only: about 5 ms
- Weights plus ten 128K caches: about 21 ms

Each user's tokens arrive four times more slowly, although the arithmetic per token is small. A GPU with more compute but the same memory bandwidth would not fix it.

So there are two different problems:

- **Capacity:** the cache doesn't fit, so requests wait or get pushed out.
- **Bandwidth:** the cache fits, but reading it slows every token.

Find out which one you have before choosing a fix. Some fixes help only one of them.

## Try it yourself

You have Llama 3.1 8B on one 80 GB GPU. It has L = 32, H = 8 and D = 128, uses 16-bit numbers, and its weights take 16 GB. Keep 10% of the memory free. How many chats of 8K tokens fit?

*Answer:* each token needs 2 × 32 × 8 × 128 × 2 = 128 KiB, so each chat needs 1 GiB. The space left is 72 − 16 = 56 GB, which holds **52 chats**.

Now do the same for the model you run, at the context length your users really send.

## Takeaway

The KV cache trades memory for calculation. It saves the model from redoing work, and in return memory use grows with every token of every active request.

Before you deploy, work out the bytes per token. Multiply by your context length and your number of users, and compare that with what the weights leave free.

**Next in the series:** can the model itself store less per token? We'll compare multi-head, multi-query, grouped-query and latent attention, and see where the 8 in this article's formula came from.

---

*The memory and speed figures are calculated from model shapes and GPU datasheets. They are not benchmarks.*

**Go deeper**

- Decoding without a cache, worked by hand: https://supriyo100.github.io/kv-cache-attention-variants/study/kv/01-decoding-without-a-cache.html
- Build a KV cache: https://supriyo100.github.io/kv-cache-attention-variants/study/kv/02-build-a-kv-cache.html
- Calculators for your own model: https://supriyo100.github.io/kv-cache-attention-variants/lab/tools.html
- KV memory notebook: https://github.com/supriyo100/kv-cache-attention-variants/blob/main/notebooks/05_kv_cache_memory_calculator.ipynb

**References**

- Vaswani et al., Attention Is All You Need: https://arxiv.org/abs/1706.03762
- Pope et al., Efficiently Scaling Transformer Inference: https://arxiv.org/abs/2211.05102
- Ainslie et al., GQA: https://arxiv.org/abs/2305.13245
- Kwon et al., PagedAttention and vLLM: https://arxiv.org/abs/2309.06180

#LLM #KVCache #InferenceEngineering #GPU #MachineLearning
