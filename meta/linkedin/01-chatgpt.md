
For this first article, I would go deeper than a conventional KV-cache introduction. The objective should be to make readers understand **what happens inside a Transformer during inference, why memory grows, where the GPU memory goes, and why KV caching creates a new systems-level bottleneck.**

The article should be understandable to an ML engineer while still being technically substantial for an inference engineer.

# **Article 01 — KV Cache Fundamentals**

LinkedIn technical article · Part 01

# **Why LLM Inference Runs Out of GPU Memory: Understanding the KV Cache**

From Transformer attention to autoregressive decoding, GPU memory consumption and inference bottlenecks.

## **1. Visual opening: what readers should understand**

[LLM Inference Bottleneck: KV Cache vs Model Weights | Vinjam Venkateswarlu posted on the topic | LinkedIn](https://images.openai.com/static-rsc-4/mlZl1tYKfZHCJm6NCe8GPHcDufYopQTpwPxehbXJkBAcXYhU5-Cm1bAplX5rwLBSiYns5sWWFz0iRzIXNQOLNrhBDhfc9CgMQm6u5tXSpKUB_eXkf7WB6PTKHYppTDwd1Ik6g1RJ_0jQInos4m_XObFUNIS2CyT4vP3QZMh_tWQ?purpose=inline)

[linkedin.com](https://www.linkedin.com/feed/update/urn%3Ali%3Aactivity%3A7457426091801210880/?utm_source=chatgpt.com)

Imagine deploying a 70-billion-parameter language model.

You load its weights onto GPUs. The model fits. Everything looks fine.

Then users start sending long documents, asking questions, and maintaining multi-turn conversations.

GPU memory starts filling up.

Why?

Because **loading the model is only one part of inference memory consumption.**

During generation, the model continuously creates and stores additional information: the Key-Value cache.

Let's understand why.

## **2. First principles: How does a Transformer generate text?**

An LLM does not generate an entire response simultaneously.

It generates tokens autoregressively.

Consider this prompt:

**Input prompt**

"Explain how large language models work"

Explain

how

large

language

models

work

**Autoregressive generation**

1. Input prompt is processed.
2. Model predicts: "Transformers".
3. Next prediction: "use".
4. Next prediction: "attention".
5. Generation continues until a stopping condition.

At every generation step, the model needs information about previous tokens.

This is where the attention mechanism comes in.

## **3. Understanding Query, Key and Value**

Before discussing caching, we need to understand the three fundamental attention components.

For an input representation \\(X\\), the Transformer calculates:

\\[ Q=XW_Q,\quad K=XW_K,\quad V=XW_V \\]

Where:

| Component | Purpose                                       | Intuition                          |
| --------- | --------------------------------------------- | ---------------------------------- |
| Query (Q) | Searches for relevant information             | What am I looking for?             |
| Key (K)   | Represents information available for matching | What information do I contain?     |
| Value (V) | Contains the information to retrieve          | What information should I provide? |

The attention operation is:

\\[ Attention(Q,K,V)= Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V \\]

Let's interpret this.

1. Query compares itself with previously available Keys.
2. Similarity scores determine attention weights.
3. Softmax normalizes those weights.
4. The weights determine how much information to retrieve from Values.

[Transformer models in biomedicine | BMC Medical Informatics and Decision Making | Springer Nature Link](https://images.openai.com/static-rsc-4/UAs46_dfX2O_Mmis4azaefhUCufDsx13vxJES0u9R1zYZEbKhGnqXOxvg4S_IByxDFi99Rxkou_rPpGxBaapx7F-RSuqPrjZWXkLhfqkdG44roFxLzc8kQPwXI91k6Iw7LvOEX-ifygkUzClXsgQVqFVgyr5BJoiDP6f9zf6CKk?purpose=inline)

[link.springer.com](https://link.springer.com/article/10.1186/s12911-024-02600-5?utm_source=chatgpt.com)

**Important:** During autoregressive decoding, previous tokens have already had their Key and Value projections calculated.

Why calculate them again?

We don't need to.

We can store and reuse them.

That is the fundamental idea behind KV caching.

## **4. What exactly is the KV cache?**

A KV cache is a memory structure that stores previously calculated Key and Value tensors for each attention layer.

Instead of recalculating historical Key and Value projections at every generation step, the model retrieves them from memory.

Let's compare two approaches.

**Without KV caching**

Repeated computation

Step 1: Calculate K,V for token 1

Step 2: Recalculate K,V for tokens 1–2

Step 3: Recalculate K,V for tokens 1–3

Step 4: Recalculate K,V for tokens 1–4

Historical projections are redundantly recomputed.

**With KV caching**

Reuse previous computation

Step 1: Calculate and store K,V for token 1

Step 2: Reuse token 1; calculate token 2

Step 3: Reuse tokens 1–2; calculate token 3

Step 4: Reuse tokens 1–3; calculate token 4

Only the newly generated token needs new K,V projections.

The attention operation still considers the relevant historical context. Caching avoids recomputing historical projections; it does not eliminate attention over the history.

This distinction is important.

## **5. Prefill vs Decode: Two different inference phases**

An LLM inference request typically has two major phases.

[Techniques to Boost LLM latency in Production | by Himank Jain | Apr, 2026 | Medium](https://images.openai.com/static-rsc-4/vkoFjtRB4h7bkTPJ9alGtXNaRGYV-N6v_kxlK_jilQBap5SYU_oWPPKU03Nyay0CYBkZYcpLwOsh1mNl2rKjF1TeZxdJAaxynMTiBdKrBCRQBl20Jke8cBVkLOKHYUxafacK5QdzjCv_ZXlBy-faacSoONut47H24KoX-tvzvHo?purpose=inline)

[medium.com](https://medium.com/%40himankvjain/techniques-to-boost-llm-latency-in-production-173c4e88297f?utm_source=chatgpt.com)

### **Phase A: Prefill**

The model receives the entire input prompt.

For example:

- System prompt: 1,000 tokens.
- User document: 10,000 tokens.
- User question: 100 tokens.

The model processes these input tokens and calculates their Key and Value representations across attention layers.

These are stored in the KV cache.

Characteristics:

- Processes many input tokens in parallel.
- Generally compute-intensive.
- Produces the initial KV cache.
- Determines much of the Time to First Token (TTFT).

### **Phase B: Decode**

The model starts generating the response.

Suppose the first generated token is "Transformers".

The model:

1. Calculates Q, K and V for the new token.
2. Appends its K and V to the existing cache.
3. Uses the new Query to attend to historical Keys and Values.
4. Predicts the next token.

This repeats until generation ends.

Characteristics:

- Usually processes one new token per sequence per decoding iteration.
- Reuses the historical KV cache.
- Frequently constrained by memory bandwidth.
- Influences Inter-Token Latency (ITL).

**The key difference:** Prefill creates the initial cache. Decode continuously grows and reads it.

## **6. Why does KV-cache memory grow?**

Now we get to the central engineering problem.

Every new token adds Key and Value representations across the model's attention layers.

For a conventional Transformer using full attention, the cache grows linearly with sequence length.

The memory formula is:

\\[ \boxed{ M\_{KV}=2\times B\times S\times L\times H\_{kv} \times D\times P } \\]

Where:

| Variable | Meaning                    |
| -------- | -------------------------- |
| 2        | Key and Value              |
| B        | Concurrent sequences       |
| S        | Cached tokens per sequence |
| L        | Number of attention layers |
| Hₖᵥ    | Number of KV heads         |
| D        | Dimension per KV head      |
| P        | Bytes per element          |

For BF16 or FP16, \\(P=2\\) bytes.

For FP8, \\(P=1\\) byte.

The formula assumes a uniform full-attention architecture. Hybrid attention architectures require layer-by-layer calculations.

### **Worked example: Llama 3.1 70B**

[Dell NVIDIA 80GB H100 SXM5 700W GPU - Express Computer Systems](https://images.openai.com/static-rsc-4/G6Yt1QfMrsJqLlcLMHBSEFEzMIw-d_oT1QxA7nT-hZM2Ox_F6kVgJZ2pChsGScTp2KCzHRQXZIaIWuXCNsF-2GVnVFChJIwIozQFI4FRLRn1pgUN7uUMPDkjfUzP4Bd3CuGXYyAkIFVQc9HNM-2pxR27lqGcrrWC1A5NZNMHr9I?purpose=inline)

**Llama 3.1 70B**

Illustrative inference deployment on 8 × NVIDIA H100 GPUs

- 80 Transformer layers
- 64 Query heads
- 8 KV heads
- 128 head dimension
- BF16 precision

Memory required for each token:

\\[ 2\times80\times8\times128\times2 \\]

\\[ =327,680\text{ bytes} \\]

320 KiB per token

At 128K tokens:

\\[ 327,680\times131,072 \\]

\\[ =40\text{ GiB} \\]

That is approximately 40 GiB of KV cache for just one request.

### **See how context length changes memory**

**Interactive KV-cache calculator**

**Context length**

## **128K**

1K

256K

**Concurrent requests**

## **1**

**Cache precision**

BF16FP84-bit

Estimated KV-cache memory

# **40.00 GiB**

Llama 3.1 70B · 80 layers · 8 KV heads · 128 head dimension

Idealized storage estimate. Actual quantized cache usage includes scale and metadata overhead.

The important observation:

- Double the context length → double the cache.
- Double the concurrent requests → double the cache.
- Halve the storage precision → approximately halve the cache.

This is why context length and concurrency must be considered together.

## **7. Why does the cache sometimes become larger than model weights?**

Model weights are relatively static during inference.

KV-cache memory is dynamic.

Every active request has its own growing cache, unless portions can safely be shared.

Llama 3.1 70B: KV cache by context length

Single sequence, BF16, 320 KiB per token. Illustrative calculated values.

0 GiB25 GiB50 GiB75 GiB100 GiB4K8K16K32K64K128K256K

Consider an eight-GPU H100 node:

- Aggregate GPU memory: 640 GB (80 GB per GPU).
- Approximate BF16 model weights: 140 GB.
- Remaining aggregate memory: approximately 500 GB before runtime overhead.

A 128K context request needs approximately 40 GiB of KV cache.

Ten such requests would need approximately 400 GiB.

But this is not the entire memory budget: CUDA runtime, activations, communication buffers, temporary workspaces and allocation overhead also consume memory.

This is why a model that loads successfully can still fail under production concurrency.

## **8. Memory is not the only problem: GPU bandwidth**

This is where KV cache becomes an inference-performance problem, not just a memory-capacity problem.

During decode, the attention operation needs to read historical KV entries.

For a long context, this can involve reading a substantial amount of memory for each generated token.

Consider an illustrative 40 GiB cache and a GPU memory bandwidth of 2 TB/s:

\\[ T\_{read}=\frac{40\text{ GiB}}{2\text{ TB/s}} \\]

This gives a theoretical lower bound of approximately 21.5 ms for transferring 40 GiB at that bandwidth.

That is not a complete decode-latency prediction. Actual traffic depends on tensor parallelism, cache layout, attention kernels, reuse, batch size and hardware.

But it illustrates the problem.

Even when the GPU has enough memory to store the cache, reading that cache repeatedly can become expensive.

[Scaling LLM Inference | LeetLLM](https://images.openai.com/static-rsc-4/mPzaSU38NFNqe0MxAgnLOHYFtiU83WUmI_0ypHEkO81bIKEdRjSeMvTUxS9gUaa8POecSPREy8d3GPloJHILuq8bdxs0zC8wbojihJSXD0CSUwfjb1HotDQqGoX0xyaV68p8LT7eALAF4WB4TrCkqhkfHFKibQLk4AH9L9-eDLQ?purpose=inline)

[leetllm.com](https://leetllm.com/learn/scaling-llm-inference-batching-kv-cache?utm_source=chatgpt.com)

This leads to two separate optimization objectives:

1. Reduce the amount of memory required.
2. Reduce the amount of memory traffic required.

Not every KV-cache optimization solves both.

## **9. What are the engineering consequences?**

| Bottleneck             | What happens                     | What to measure            |
| ---------------------- | -------------------------------- | -------------------------- |
| Capacity               | Fewer concurrent requests fit    | Peak KV memory             |
| Bandwidth              | Decode slows as cache grows      | Inter-token latency        |
| Fragmentation          | GPU memory is wasted             | Allocated vs usable memory |
| Redundant prefixes     | Identical data stored repeatedly | Prefix cache hit rate      |
| Long-context attention | More historical data to process  | Decode throughput          |

This is why inference engineers need to understand the entire memory lifecycle, not simply the model's parameter count.

## **10. Where does optimization come in?**

Now that we understand the problem, the optimization landscape becomes much easier to follow.

Each technique attacks a different part of the memory equation.

| Optimization                 | What it changes                    |
| ---------------------------- | ---------------------------------- |
| GQA / MQA                    | Number of KV heads                 |
| MLA                          | Representation stored per token    |
| Sliding Window               | Number of retained tokens          |
| Cross-Layer Attention / YOCO | Number of independent layer caches |
| FP8 / INT8                   | Bytes per stored element           |
| Token eviction               | Number of retained tokens          |
| PagedAttention               | Memory allocation overhead         |
| Prefix caching               | Duplicate cache storage            |
| CPU offloading               | Memory placement                   |

[Gemma3 Inference on GKE w/ vLLM | Google Cloud - Community](https://images.openai.com/static-rsc-4/gx4YVqb0rN7w3KGAkJ3cXVv9e-nTl2S5f1n_8qIGOJ-ombhBLvVWjGx_95X0j2aUwojiC3gU-NsK2o0jcKUCaI7Uy9w2YQu_S2IlOmee-rYcjiCrCQ_axS-vv-hOOUt-Nr2IN12QPsxqT7q3z5fzJ5TdJbRetwzhdxbNGlUlyf4?purpose=inline)

[medium.com](https://medium.com/google-cloud/optimize-gemma-3-inference-vllm-on-gke-%EF%B8%8F-c071a08f7c78?utm_source=chatgpt.com)

We will explore each of these in the next articles, including the underlying mathematics, research papers and implementation examples.

## **11. Practical engineering checklist**

Before deploying an LLM, I would ask:

- What is the KV-cache memory per token?
- Does the architecture use MHA, GQA, MQA or MLA?
- What is the maximum expected context length?
- How many concurrent requests must be supported?
- What precision is used for the cache?
- Does the inference engine support prefix caching?
- How much GPU memory remains after loading weights?
- Is the bottleneck memory capacity or memory bandwidth?

A model's parameter count alone cannot answer these questions.

**The central takeaway**

KV caching makes autoregressive generation efficient by avoiding repeated computation of historical Key and Value projections.

But this optimization introduces a new resource requirement: persistent, dynamically growing GPU memory.

As context length and concurrency increase, the KV cache can become a major determinant of inference capacity, throughput and latency.

Understanding this is the first step towards understanding modern LLM inference engineering.

**Next article:** Architectural KV-cache optimization — GQA vs MQA vs MLA vs Sliding Window Attention.

\#LLM #InferenceEngineering #KVCache #Transformers #GPUOptimization #GenerativeAI #AIEngineering #DeepLearning

## **Visual assets to embed in the LinkedIn article**

I recommend using four carefully designed diagrams rather than filling the article with stock images. These are the exact image placements I would use:

[FigLab — AI-Powered Scientific Visualization](https://images.openai.com/static-rsc-4/cQ64bnEgW_m9-p_kC6UvbB7nC9Zww-E0AI9GrsGrsEdIh407uw4xV3WOHxjy2XaYuBgNs5947a3AE6JBKoUy45lbp2mqNa-NHxTG9ptM8GGo3XL2HNmhKTL6JvYUp0Yn0nZVFoQPrPMStPh0GoMlX08ZkxnvTKi4sNb8WLL7W5I?purpose=inline)

**Figure 1 — Q, K, V attention mechanism**

Placement: Section 3.

Show Q comparing with K, producing attention weights, then retrieving information from V.

[KV Cache Boosts LLM Inference Speed with Transformer Efficiency | Sreedath Panat posted on the topic | LinkedIn](https://images.openai.com/static-rsc-4/ObjFoBTKMxuu_lbpHiIui7VUuwrS90h5Ib4PNjnXSjkW0TUQRI9hhx5Gh5jJ2OifRz_0WUA5yUW3jH8XdTPvPBZ-5w2OhbaWlezTffXs6NrJ8OYp9rJin3r8HeQpvOoSCVo3obR9hNWeUH26cT9qC_q2BGicpxyVA1hqKIirrPM?purpose=inline)

**Figure 2 — Without cache vs with cache**

Placement: Section 4.

Show repeated historical projection computation versus incremental KV storage.

[A Survey of LLM Inference Systems | alphaXiv](https://images.openai.com/static-rsc-4/ALFNX66TjYMUQUjWlO_YrfybIhoAh-G3hDRVq5X-PovSuE7Fq3lP60z6fq-1tuuyQPVhQ37O0FHB5_0M6GhO1rpV2It8WeA-DrtCHKFSeB6psD-3P2-TDwUaY1PE08W0JqdVwiGiHoPwGhiaSq4RkwUq7voCBK1f30iOlpEIK3U?purpose=inline)

**Figure 3 — Prefill and decode lifecycle**

Placement: Section 5.

Show prompt processing, KV-cache creation, autoregressive generation and cache growth.

[El Reg&#39;s Essential Guide To Deploying LLMs In Production - Global Financial Market Review](https://images.openai.com/static-rsc-4/JbNrfo1y-WUgpXmGcpBx7f_rddtsD51f0WSTSEAtEYNf0i2U1UGD1zHBD6tptZTr_tILDDs2r9T6eXDfya_UUVTS6ByAWFkyFLxoxvDdcT9IYakTYplDxGcLk84dr1JSTvjIMc4JMC2Ve1XL-D0wB04DvXG2j8NbGaMjpIOuzCw?purpose=inline)

**Figure 4 — KV memory scaling**

Placement: Section 6.

Show how layers, KV heads, context length, batch size and precision determine memory.

## **Research and technical references**

These should be linked at the end of the LinkedIn article.

1. [NVIDIA — Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/?p=73739\&utm_source=chatgpt.com) — Prefill, decode and memory requirements.
2. [PagedAttention — SOSP 2023](https://arxiv.org/abs/2309.06180?utm_source=chatgpt.com) — KV-cache memory management.
3. [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245?utm_source=chatgpt.com) — Understanding KV heads.
4. [Modular — KV Cache Compression](https://handbook.modular.com/inference-optimization/kv-cache-compression/?utm_source=chatgpt.com) — Formula, architecture and optimization taxonomy.
5. [I/O for LLM Inference: A Survey of Storage and Memory Bottlenecks](https://link.springer.com/article/10.1007/s10462-026-11651-1?utm_source=chatgpt.com) — Memory and bandwidth implications.

## **How this article should connect to your GitHub learning series**

I would keep the article theoretical and use the repository for reproducible engineering demonstrations.

**Suggested repository structure**

**kv-cache-attention-variants/**

&#x20;01_kv_cache_fundamentals/

01_transformer_attention.ipynb

02_qkv_projection.ipynb

03_autoregressive_decoding.ipynb

04_kv_cache_implementation.ipynb

05_memory_calculator.ipynb

&#x20;02_attention_variants/

&#x20;03_kv_cache_optimization/

&#x20;04_benchmarking/

**My recommendation:** Make the first notebook implement a tiny autoregressive Transformer with and without KV caching. Compare the number of historical K/V projections computed, generation latency and memory growth. That gives readers something concrete to reproduce instead of merely reading about the concept.

The article establishes the theory; the GitHub repository demonstrates that you understand how it works.&#x20;
