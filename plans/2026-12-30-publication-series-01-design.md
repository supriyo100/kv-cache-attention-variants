# Publication series, and publication 01: KV cache fundamentals

Status: **proposed, waiting for review.** Nothing below is built yet.

Series: **AI Inference Engineering: Understanding, Implementing & Optimizing LLM Systems**.
Each topic gives three outputs: a PDF guide (6-10 pages), runnable code, and a short LinkedIn post.

## Proposed decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Publish under `docs/publications/`; no top-level `publications/` | GitHub Pages only serves `docs/`, so a second folder would mean two copies |
| 2 | Captions stay in `meta/linkedin/` | Everything in `docs/` becomes public on the site |
| 3 | Keep the 00-09 numbering in `meta/linkedin/plan-series.md`; create a folder only when its publication starts | The brief's 01-05 list disagrees with it from 05 onwards |
| 4 | Use only `src/inference_lab` code and new diagrams | `teaching_notebooks/`, `src/kv_cache_variants` and diagrams D01-D12 belong to the upstream author, who states no license |
| 5 | Build the PDF from HTML with headless Chrome or Edge | Same method as `tools/linkedin_series_card.py`; real text and vector diagrams |
| 6 | Portrait pages, 1080 x 1350, body text at least 24 px | Readable in the LinkedIn viewer on a phone |
| 7 | New notebook is committed without outputs; measured results go in the article with the machine named | Existing rule in `docs/lab/notebooks.md` |
| 8 | GPU figures are labelled as calculated | There is no NVIDIA GPU on this machine |
| 9 | No commit, push or post without the user's approval | Pushing `main` deploys the site |

## Files

```text
docs/publications/index.md                                  landing page, added to the site menu
docs/publications/01-kv-cache-fundamentals/index.md         article, from meta/linkedin/01-kv-cache-fundamentals.md
docs/publications/01-kv-cache-fundamentals/guide.pdf
docs/publications/01-kv-cache-fundamentals/diagrams/*.svg
notebooks/04_cached_vs_uncached_decoding.ipynb              written by tools/build_notebooks.py
tools/publications/theme.py, p01_kv_cache.py, build.py      shared look, one file per guide, build command
meta/linkedin/01-kv-cache-fundamentals-caption.md
tests/test_publications.py                                  recomputes the numbers printed in the guide
```

## PDF pages

| Page | Content | Brief section | Diagram |
|---|---|---|---|
| 1 | Cover | - | - |
| 2 | The model loads, then fails under load | 1 | GPU memory: weights, reserve, cache |
| 3 | Attention: Q, K, V and the causal mask | 2 | Q/K/V flow |
| 4 | Why old K and V can be reused; without and with a cache; code | 2, 3 | Two decode timelines |
| 5 | Prefill and decode: shapes, TTFT, ITL | 4 | Lifecycle |
| 6 | The memory formula; Llama 3.1 70B and Llama 3 8B; KV heads, not query heads | 5 | Annotated formula |
| 7 | Growth with context length and batch size | 5 | Growth chart |
| 8 | Capacity limit and bandwidth limit | 6 | Two limits side by side |
| 9 | Scenario: 80 GB GPU, 16 GB weights, 8K context | 7 | Memory budget |
| 10 | Run it yourself, takeaways, main references, next publication | 8, 9 | - |

## Scenario numbers (from `inference_lab.kv_math`, Llama 3 8B, BF16)

- 128 KiB per token, so 1 GiB (1.074 GB) per 8K request.
- 80 GB - 16 GB = 64 GB: 59 requests at most. The quick answer, 64, mixes GB and GiB.
- With 10% of the GPU held back: 52 requests. At 16K: 29 at most, 26 with the reserve.

## Checklist

- [x] Repository reconnaissance and content mapping
- [x] Gap analysis, outline, page breakdown
- [ ] **User review of this file**
- [ ] Notebook 04: same output, work counted, tensor shapes, CPU timing, context and batch sweeps
- [ ] References: check each paper; add the Llama 3 report to `tools/references.py`; record problem, contribution, limits, code
- [ ] Shared theme and diagrams
- [ ] PDF; view every page; check for clipped text, small type and broken formulas
- [ ] Article page, landing page, site menu
- [ ] Caption
- [ ] Tests, ruff, `mkdocs build --strict`, link check
- [ ] User approval to commit and push
