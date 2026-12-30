# Publication series, and publication 01: KV cache fundamentals

Status: **approved and built on 2026-12-30; not committed, pushed or posted.** 00-09 numbering, name and GitHub on the cover.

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

Publication 01 has 12 pages, over the 6-10 target. Pages 3 and 11 were added on 2026-12-30 from the ideas in
`meta/linkedin/01-chatgpt.md`.

| Page | Content | Section | Diagram |
|---|---|---|---|
| 1 | Cover | - | - |
| 2 | The model loads, then fails under load | 1 | GPU memory: weights, reserve, cache |
| 3 | One token at a time; a real request | 2 | Generation loop |
| 4 | Attention: Q, K, V and the causal mask | 2 | Q/K/V flow, mask |
| 5 | Without and with a cache; code | 3 | Two decode timelines |
| 6 | Prefill and decode: shapes, TTFT, ITL | 4 | Lifecycle |
| 7 | The memory formula; KV heads, not query heads | 5 | Annotated formula |
| 8 | Growth with context length and batch size | 5 | Growth chart |
| 9 | Capacity limit and bandwidth limit | 6 | Step time |
| 10 | Scenario: 80 GB GPU, 16 GB weights, 8K context; deployment checklist | 7 | Memory budget |
| 11 | Where each optimization acts on the formula | 8 | MHA, GQA, MQA, MLA |
| 12 | Run it yourself, takeaways, main references, next publication | 9, 10 | - |

The figures in `meta/linkedin/im/` belong to other authors, so their ideas were redrawn and none was copied.
Left out of the draft because they are wrong or unsupported: a 256K context for Llama 3.1 (it stops at 128K),
"93.3% vs MHA" for MLA (the paper compares with DeepSeek 67B), and decode cost that ignores reading the cache.

## Scenario numbers (from `inference_lab.kv_math`, Llama 3.1 8B shape, BF16)

- 128 KiB per token, so 1 GiB (1.074 GB) per 8K request.
- 80 GB - 16 GB = 64 GB: 59 requests at most. The quick answer, 64, mixes GB and GiB.
- With 10% of the GPU held back: 52 requests. At 16K: 29 at most, 26 with the reserve.

## Checklist

- [x] Repository reconnaissance and content mapping
- [x] Gap analysis, outline, page breakdown
- [x] User review of this file
- [x] Notebook 04: same output, work counted, tensor shapes, CPU timing, context and batch sweeps
- [x] References: check each paper; add the Llama 3 report to `tools/references.py`; record problem, contribution, limits, code
- [x] Shared theme and diagrams
- [x] PDF; view every page; check for clipped text, small type and broken formulas
- [x] Article page, landing page, site menu
- [x] Caption
- [x] Tests, ruff, `mkdocs build --strict`, link check
- [ ] User approval to commit and push
- [ ] After deploy: open the PDF, landing page and notebook 04 links from the caption
- [ ] Redraw the infographic: old series name, and a 256K bar for a model that stops at 128K

## Rebuild

```bash
python tools/publications/build.py                # diagrams, layout check, PDF (needs Chrome or Edge)
python tools/build_notebooks.py 04_cached         # "04_" alone also matches sota_04
python -m pytest -q tests/test_publications.py
```

A new guide is one `pNN_*.py` module plus a line in `GUIDES`. The PDF is not checked against its source by
the tests (the diagrams are), so rebuild it after any text change. CPU timings in `MEASURED` are typed in
from a notebook 04 run; update the article table with them.

The scenario uses Llama 3.1 8B, not Llama 3 8B, because the older model stops at 8K context.
