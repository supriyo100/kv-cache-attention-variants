---
title: References
description: Every paper cited on this site, with titles, authors and dates fetched from arXiv and checked automatically.
---

# References

<p class="lede">Every paper cited on this site. Titles, authors and dates for arXiv papers are fetched from the arXiv API by <code>tools/references.py</code>, which fails the build step if a cited ID does not match its paper. The page is generated; do not edit it by hand.</p>

## Foundations

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [A Proof for the Queuing Formula: L = λW](https://doi.org/10.1287/opre.9.3.383) (Operations Research 9(3), 1961) | Little | — | 1 |
| [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785) (Communications of the ACM 52(4), 2009) | Williams, Waterman, Patterson | — | 2 |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Ashish Vaswani et al. | 2017 | 3 |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | Jared Kaplan et al. | 2020 | 2 |
| [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) | Reiner Pope et al. | 2022 | 4 |

## KV cache surveys

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [A Survey on Large Language Model Acceleration based on KV Cache Management](https://arxiv.org/abs/2412.19442) | Haoyang Li et al. | 2024 | SOTA |
| [KV Cache Optimization Strategies for Scalable and Efficient LLM Inference](https://arxiv.org/abs/2603.20397) | Yichun Xu et al. | 2026 | SOTA |

## Architecture

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) | Noam Shazeer | 2019 | 3, 5, SOTA |
| [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) | Angelos Katharopoulos et al. | 2020 | K08, SOTA |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | Jianlin Su et al. | 2021 | 5 |
| [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | Joshua Ainslie et al. | 2023 | 3, 5, SOTA |
| [Mistral 7B](https://arxiv.org/abs/2310.06825) | Albert Q. Jiang et al. | 2023 | 11 |
| [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) | DeepSeek-AI et al. | 2024 | 3, 5, SOTA |
| [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | DeepSeek-AI et al. | 2024 | 5, SOTA |
| [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887) | Opher Lieber et al. | 2024 | 11 |
| [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) | Aaron Grattafiori et al. | 2024 | P01 |
| [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981) | William Brandon et al. | 2024 | K07, SOTA |
| [You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254) | Yutao Sun et al. | 2024 | K07, SOTA |
| [QCQA: Quality and Capacity-aware grouped Query Attention](https://arxiv.org/abs/2406.10247) | Vinay Joshi et al. | 2024 | K05 |
| [Weighted Grouped Query Attention in Transformers](https://arxiv.org/abs/2407.10855) | Sai Sena Chinnakonduru and Astarag Mohapatra | 2024 | K05 |
| [Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs](https://arxiv.org/abs/2502.14837) | Tao Ji et al. | 2025 | 5, SOTA |
| [TransMLA: Multi-Head Latent Attention Is All You Need](https://arxiv.org/abs/2502.07864) | Fanxu Meng et al. | 2025 | 5, SOTA |
| [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) | Gemma Team et al. | 2025 | 11 |
| [Log-Linear Attention](https://arxiv.org/abs/2506.04761) | Han Guo et al. | 2025 | K08, SOTA |
| [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) | Kimi Team et al. | 2025 | K08, SOTA |
| [Local Linear Attention: An Optimal Interpolation of Linear and Softmax Attention For Test-Time Regression](https://arxiv.org/abs/2510.01450) | Yifei Zuo et al. | 2025 | SOTA |
| [Rope to Nope and Back Again: A New Hybrid Attention Strategy](https://arxiv.org/abs/2501.18795) | Bowen Yang et al. | 2025 | SOTA |
| [Tensor Product Attention Is All You Need](https://arxiv.org/abs/2501.06425) | Yifan Zhang et al. | 2025 | SOTA |
| [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089) | Jingyang Yuan et al. | 2025 | SOTA |

## Memory and sharing

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | Woosuk Kwon et al. | 2023 | 6, 7, 8, 9, SOTA |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) | Lianmin Zheng et al. | 2023 | 8, SOTA |
| [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](https://arxiv.org/abs/2303.06865) | Ying Sheng et al. | 2023 | K15, SOTA |
| [vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://arxiv.org/abs/2405.04437) | Ramya Prabhu et al. | 2024 | 7 |
| [InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management](https://arxiv.org/abs/2406.19707) | Wonbeom Lee et al. | 2024 | K15, SOTA |
| [LayerKV: Optimizing Large Language Model Serving with Layer-wise KV Cache Management](https://arxiv.org/abs/2410.00428) | Yi Xiong et al. | 2024 | K15, SOTA |
| [KVPR: Efficient LLM Inference with I/O-Aware KV Cache Partial Recomputation](https://arxiv.org/abs/2411.17089) | Chaoyi Jiang et al. | 2024 | K15, SOTA |
| [LiteCache: A Query Similarity-Driven, GPU-Centric KVCache Subsystem for Efficient LLM Inference](https://arxiv.org/abs/2511.14510) | Jiawei Yi et al. | 2025 | SOTA |
| [Oneiros: KV Cache Optimization through Parameter Remapping for Multi-tenant LLM Serving](https://arxiv.org/abs/2507.11507) | Ruihao Li et al. | 2025 | SOTA |
| [A Cost-Effective Near-Storage Processing Solution for Offline Inference of Long-Context LLMs](https://arxiv.org/abs/2502.09921) | Hongsun Jang et al. | 2025 | SOTA |
| [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665) | Yuhan Liu et al. | 2025 | SOTA |
| [KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows](https://arxiv.org/abs/2507.07400) | Zaifeng Pan et al. | 2025 | SOTA |
| [RetroInfer: A Vector Storage Engine for Scalable Long-Context LLM Inference](https://arxiv.org/abs/2505.02922) | Yaoqi Chen et al. | 2025 | SOTA |
| [SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs](https://arxiv.org/abs/2503.16163) | Shibo Jie et al. | 2025 | SOTA |

## Scheduling and serving

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022) | Yu et al. | — | 9 |
| [Splitwise: Efficient generative LLM inference using phase splitting](https://arxiv.org/abs/2311.18677) | Pratyush Patel et al. | 2023 | 12 |
| [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310) | Amey Agrawal et al. | 2024 | 9 |
| [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670) | Yinmin Zhong et al. | 2024 | 1, 12 |
| [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079) | Ruoyu Qin et al. | 2024 | 12, SOTA |

## Kernels

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) | Maxim Milakov and Natalia Gimelshein | 2018 | 10 |
| [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) | Tri Dao et al. | 2022 | 10 |
| [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) | Tri Dao | 2023 | 10 |
| [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608) | Jay Shah et al. | 2024 | 10 |
| [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005) | Zihao Ye et al. | 2025 | 7, 10 |

## Long context

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Q-Hitter: A Better Token Oracle for Efficient LLM Inference via Sparse-Quantized KV Cache](https://proceedings.mlsys.org/paper_files/paper/2024/hash/bbb7506579431a85861a05fff048d3e1-Abstract-Conference.html) (MLSys 2024) | Zhang et al. | — | SOTA |
| [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) | Guangxuan Xiao et al. | 2023 | 11, SOTA |
| [H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://arxiv.org/abs/2306.14048) | Zhenyu Zhang et al. | 2023 | 11, SOTA |
| [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) | Zirui Liu et al. | 2024 | 11, SOTA |
| [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) | Yuhong Li et al. | 2024 | 11, SOTA |
| [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079) | Coleman Hooper et al. | 2024 | K13, SOTA |
| [Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference](https://arxiv.org/abs/2407.11550) | Yuan Feng et al. | 2024 | K12, SOTA |
| [PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling](https://arxiv.org/abs/2406.02069) | Zefan Cai et al. | 2024 | K12, SOTA |
| [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2406.10774) | Jiaming Tang et al. | 2024 | K12, SOTA |
| [Palu: Compressing KV-Cache with Low-Rank Projection](https://arxiv.org/abs/2407.21118) | Chi-Chih Chang et al. | 2024 | K14, SOTA |
| [ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference](https://arxiv.org/abs/2410.21465) | Hanshi Sun et al. | 2024 | K14, SOTA |
| [MiniCache: KV Cache Compression in Depth Dimension for Large Language Models](https://arxiv.org/abs/2405.14366) | Akide Liu et al. | 2024 | K14, SOTA |
| [NACL: A General and Effective KV Cache Eviction Framework for LLMs at Inference Time](https://arxiv.org/abs/2408.03675) | Yilong Chen et al. | 2024 | SOTA |
| [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874) | Amir Zandieh et al. | 2025 | 11, SOTA |
| [KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction](https://arxiv.org/abs/2505.23416) | Jang-Hyun Kim et al. | 2025 | SOTA |
| [RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression](https://arxiv.org/abs/2502.14051) | Payman Behnam et al. | 2025 | SOTA |
| [TailorKV: A Hybrid Framework for Long-Context Inference via Tailored KV Cache Optimization](https://arxiv.org/abs/2505.19586) | Dingyu Yao et al. | 2025 | SOTA |
| [R-KV: Redundancy-aware KV Cache Compression for Reasoning Models](https://arxiv.org/abs/2505.24133) | Zefan Cai et al. | 2025 | SOTA |
| [CAKE: Cascading and Adaptive KV Cache Eviction with Layer Preferences](https://arxiv.org/abs/2503.12491) | Ziran Qin et al. | 2025 | SOTA |
| [Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution](https://arxiv.org/abs/2510.00636) | Alessio Devoto et al. | 2025 | SOTA |
| [CommVQ: Commutative Vector Quantization for KV Cache Compression](https://arxiv.org/abs/2506.18879) | Junyan Li et al. | 2025 | SOTA |
| [KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference](https://arxiv.org/abs/2502.04420) | Xing Li et al. | 2025 | SOTA |
| [xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction](https://arxiv.org/abs/2503.18893) | Chi-Chih Chang et al. | 2025 | SOTA |

## Quantization

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) | Elias Frantar et al. | 2022 | 12 |
| [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438) | Guangxuan Xiao et al. | 2022 | 12 |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) | Paulius Micikevicius et al. | 2022 | 12 |
| [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) | Ji Lin et al. | 2023 | 12 |

## Speculative decoding

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | Yaniv Leviathan et al. | 2022 | 12 |
| [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) | Charlie Chen et al. | 2023 | 12 |
| [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) | Tianle Cai et al. | 2024 | 12 |
| [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) | Yuhui Li et al. | 2024 | 12, SOTA |
| [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) | Yuhui Li et al. | 2024 | 12 |
| [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) | Yuhui Li et al. | 2025 | 12, SOTA |
| [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) | Jian Chen et al. | 2026 | 12, SOTA |
| [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147) | Xin Cheng et al. | 2026 | 12, SOTA |

## Distributed

| Paper | Authors | Year | Cited in step |
|---|---|---|---|
| [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) | Mohammad Shoeybi et al. | 2019 | 12 |
| [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) | Hao Liu et al. | 2023 | 12 |
