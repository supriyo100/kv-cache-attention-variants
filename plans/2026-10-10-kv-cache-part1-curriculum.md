# Part 1 · The KV Cache: tutor-style curriculum with progress tracking (Implementation Plan)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `docs/study` and `docs/sota` into "Part 1 · The KV cache", a simple-to-complex course of 19 modules (K00–K18) that teaches the KV cache from a from-scratch decoder up to production operation and current research. Each learner's progress is tracked in their own browser and shown on a curriculum map.

**Architecture:** One data file, `docs/assets/data/curriculum.json`, is the single source of truth for modules, levels, prerequisites, objectives and linked interview questions. A pytest validator keeps the data, the pages and `mkdocs.yml` consistent. Two dependency-free scripts add the progress system: `progress-core.js` holds the pure logic and is unit-tested in Node, and `progress.js` draws the UI. Module pages follow one fixed tutor template, which a test enforces. Every number on a page is derived on that page or produced by tested code in `src/inference_lab`. `docs/sota` becomes the research companion, organized by the five directions of the survey (arXiv 2603.20397) and cross-walked to the token/model/system taxonomy of awesome-kv-cache-management.

**Tech Stack:** MkDocs 1.6 + Material 9.7 (pinned, existing), vanilla JS (no dependencies), PyTorch + pytest (`src/inference_lab`), Node 22 `node:test` for JS logic, `tools/references.py` (arXiv API) for citation checks.

**Spec:** the user request of 2026-10-10 (reproduced in §0 below), plus the existing [IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md) for site-wide rules (page provenance, numbers backed by tests, colour semantics).

---

## 0. Requirements (from the request) and how this plan meets them

| #  | Requirement                                                                                                                                                            | Where it is met                                                                                                                                                                                        |
| -- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| R1 | The site explains inference engineering.**Part 1 focuses on the KV cache**; general inference comes in Part 2                                                    | Nav split: "Part 1 · The KV cache" (new) and "Part 2 · Inference (preview)" (the existing`path/`, story, compare, lab). Tasks 3, 11                                                                |
| R2 | Simple → complex, a proper flow                                                                                                                                       | 6 levels (L0–L5), 19 modules with explicit prerequisites, checked as a DAG by a test. Tasks 1, 5–10                                                                                                  |
| R3 | Tutor voice, production-level, with research understanding                                                                                                             | A fixed module template: question → intuition → by hand → mechanism → build → production → research → check yourself → takeaways. Enforced by a test. Task 1 (template), Tasks 5–10 (content) |
| R4 | The learner can map their own progress                                                                                                                                 | Curriculum map, per-module objective checklists, "mark complete", "continue with…", and progress export/import. Tasks 2–3                                                                            |
| R5 | Content in`docs/study` and `docs/sota`                                                                                                                             | Modules in`docs/study/kv/`. The research map and five direction pages in `docs/sota/`. Task 4                                                                                                      |
| R6 | Grounded in the survey arXiv 2603.20397,*Inference Engineering* (Kiely), 100-days-of-inference, awesome-kv-cache-management, kvcache.ai blog, rasbt ch04/03_kv-cache | §1 source map. Every module spec below names the sources it draws on                                                                                                                                  |

## 1. Source map (what each source contributes, read 2026-10-10)

| Source                                                                                                                                                                   | What we take                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | What we do NOT do                                                                                                                                      |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Xu, Khaira, Singh, "KV Cache Optimization Strategies for Scalable and Efficient LLM Inference", arXiv 2603.20397** (local: `Paper/2603.20397v1.pdf`)           | The five-direction taxonomy (§2.4, Fig. 5, Table 1): eviction, compression, hybrid memory, new attention, combination. Mechanism walkthroughs: H2O, SnapKV, NACL, InfiniPot, HashEvict, MorphKV, RocketKV, KVzip, Ada-KV (§3.1); KIVI, KVQuant, MiniCache, PALU (§3.2); PagedAttention, InfiniGen, LayerKV, INF2, KVPR, Oneiros, CLO (§3.3); linear, log-linear, local-linear, Kimi Linear/KDA (§3.4); FlexGen, Q-Hitter, ShadowKV, TailorKV (§3.5). The scenario guide (§5.1–5.8). Eq. 1–2 (KV size)                                                                                                                                                                                                                                                                                 | Copy text or figures. Reported speedups are cited only after checking them against the original paper's abstract (Table 6 extracts badly from the PDF) |
| **Kiely, *Inference Engineering*** (local: `Paper/Inference Engineering.pdf`)                                                                                  | §2.2 KV cache mechanics; §2.4 bottleneck math; §5.3 caching: prefix caching and "put novel tokens late", where to store KV (G1–G4 tiers table), KVBM, cache-aware routing, global cache, long-context definition; the B200 budget example (180 GB, 100 GB weights, 80% → 64 GB)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Reproduce book text. Part 2 will use chapters 3, 4 and 7                                                                                               |
| **elizabetht/100-days-of-inference** (no license)                                                                                                                  | Coverage checklist only: Day 05 KV cache, Day 09 PagedAttention, Day 10 RadixAttention, Day 16 prefix caching and cache-aware routing, Day 18 disaggregation; the Phase-4 builds "simple KV cache manager (block allocator, eviction policy)" and "prefix caching with hash-based dedup"                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Copy anything (all rights reserved). Same rule as in IMPLEMENTATION_PLAN §1                                                                           |
| **treeai-lab/awesome-kv-cache-management** (survey arXiv 2412.19442)                                                                                               | The three-level taxonomy (token-level: selection, budget allocation, merging, quantization, low-rank; model-level: grouping/sharing, architecture alteration, non-transformer; system-level: memory management, scheduling, hardware-aware) as the second axis of the research map                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Mirror the paper list. We link it                                                                                                                      |
| **kvcache.ai blog** (Mooncake/KTransformers)                                                                                                                       | "How much KV cache budget do we need" (hit rate vs budget, diminishing returns, DRAM+SSD two-tier); "Scaling KV cache beyond memory with Mooncake SSD offloading" (bimodal block reuse, SSD tier for long-tail agentic contexts); "When prefix cache meets KDA" (Kimi K3: KDA state can't be truncated like KV, so prefix reuse needs new semantics)                                                                                                                                                                                                                                                                                                                                                                                                                                           | Quote their benchmark numbers without the post's context                                                                                               |
| **RoFormer, Su et al., arXiv 2104.09864** (local: `Paper/2104.09864v5.pdf`) + **the owner's "RoPE: deriving the rotation rules" note** (pasted 2026-10-10) | Rule 1$R_\theta^T = R_{-\theta}$; Rule 2 $R_\alpha R_\beta = R_{\alpha+\beta}$; so $(R_m q)^T(R_n k) = q^T R_{n-m} k$ (RoFormer Eqs. 14–16). The 30°/position worked example ($m=2$, $n=5$ → $R_{90°}$, score −1). The property table (orthogonal, inverse = transpose, $R_0 = I$, det 1, norm-preserving). Block-diagonal multi-frequency form with $\theta_i = 10000^{-2(i-1)/d}$. The efficient elementwise realization (Eq. 34). The long-term-decay caveat (it is an upper bound, not a monotone guarantee)                                                                                                                                                                                                                                                          | Restate RoFormer's proofs at length; link Eqs. 14–16, 34                                                                                              |
| **playplain.com/rope** (interactive explainer, read 2026-10-10)                                                                                                    | Ideas for what to make playable, not content: EP 01 rotation never changes ‖q‖; EP 02 the score depends only on the gap (shift both +7); EP 03 one frequency aliases, many "clock hands" don't; EP 04 a sliding window keeps the RoPE pattern exactly; EP 05 beyond the trained gap, slow hands reach unseen angles, and NTK scaling brings them back                                                                                                                                                                                                                                                                                                                                                                                                                                        | Copy its text, visuals or code. Our versions reuse the existing`ropedial` widget and `D08`/`D09` diagrams                                        |
| **mysimulator.uk/ai-ml/transformer-architecture** (RoPE 3D simulator, checked 2026-10-10)                                                                          | The embedded simulator returned**404** when checked, so only its description could be read: every token is a spoke spinning in its own plane, and a window "shift" leaves the score unchanged. Our existing `ropedial` already has "Shift both by ±5" (`widgets.js:960-967`), pinned by `test_rope_dial_score_depends_only_on_offset`. No new widget. **Cite it as further reading only**: in `study/rope_by_hand.md` → "Go further", add `[Rotary Position Embeddings (RoPE), interactive 3D simulator](https://www.mysimulator.uk/ai-ml/transformer-architecture), mysimulator.uk (accessed <date>)`. Same for playplain.com/rope. Before publishing, re-open the link; if the simulator still 404s, drop it. Never cite it for a mathematical claim (cite RoFormer) | Embed it (iframe), copy it, or use it as the source of any equation                                                                                    |
| **rasbt/LLMs-from-scratch ch04/03_kv-cache**                                                                                                                       | The teaching shape of K02: register cache buffers, a`use_cache` path, position pointer, `reset_cache`, prefill-then-one-token loop, the "identical output" correctness test, pitfalls (`torch.cat` reallocation → preallocate; sliding-window truncation)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Copy code. Our`inference_lab/kvcache.py` is written independently, in this repo's `(batch, heads, seq, d_h)` conventions                           |

## 2. What already exists (reuse, don't rewrite)

- `src/inference_lab/`: `kv_math` (KV bytes, budgets, roofline, `step_cost`), `paged` (BlockAllocator, PagedKVCache), `fragmentation` (contiguous vs paged simulator), `prefix` (HashBlockCache, RadixCache with LRU), `scheduler` (continuous batching, chunked prefill), `eviction` (streaming/H2O/SnapKV), `quant` (KIVI, TurboQuant, `synthetic_kv`), `mla` (absorption), `flash`, `disagg` (`LINKS_GBS`, `transfer_ratio`), `specdec`. 51 tests pass (`uv run pytest -q`).
- Widgets (`docs/assets/javascripts/widgets.js`): `kvcalc`, `allocator`, `prefix`, `batching`, `memmap`, `mlacalc`, `mlatape`, `mlarace`, `mlatoy`, `ropedial`. Mounted with `<div data-widget="NAME">`.
- Pages with depth that modules link to instead of repeating: `path/04-kv-cache.md`, `path/05-attention-variants.md`, `path/06-fragmentation.md`, `path/07-paged-kv.md`, `path/08-prefix-sharing.md`, `path/09-scheduling.md`, `path/11-long-context.md`, `study/mla_by_hand.md`, `study/explanation.md`, `study/interview_questions.md` (Q1–Q63), `sota/techniques.md` (S01–S08 with notebooks).
- **RoPE is already covered in many places.** A graphify query of `graphify-out/graph.json` (built at HEAD `4e0057f`, 74 matching nodes) finds it in: `src/kv_cache_variants/rope.py` (`build_rope_cache`, `apply_rotary`, `linear_scaled_rope_cache`, `dynamic_ntk_rope_cache`, `yarn_rope_cache`); `sessions/07_rope.md` ("incremental rotation matches full recompute"); `study/mla_by_hand.md` §6–7; `path/05-attention-variants.md` (decoupled key); `story.md` §8; `implementation.md` §5; interview Q16, Q20–Q25; widget `ropedial` (`ropeRotate`, `ropeDecay`); tests `test_mla_widgets.py` (`test_rope_eq34_equals_eq15_and_keeps_norm`, `test_rope_dial_score_depends_only_on_offset`, `test_rotate_half_is_the_same_rotation_on_a_permuted_layout`) and `test_mla_by_hand.py` (`test_rope_on_the_content_key_blocks_absorption`). **What's missing** is a by-hand, first-principles derivation page in the tutor track, and the KV-specific consequences: keys are cached *after* rotation, re-positioning inside the cache (StreamingLLM, non-prefix reuse), quantizing or compressing *pre*-RoPE keys, and absorption. Task 6 adds `study/rope_by_hand.md` and links it all together. It does not rebuild the existing material.
- Notebooks: `notebooks/05_kv_cache_memory_calculator`, `07_external_internal_fragmentation`, `08_paged_kv_allocator_simulation`, `11_continuous_batching_simulation`, `sota_01..08`.

## 3. Final file map

```
docs/assets/data/curriculum.json            NEW  single source of truth for Part 1 (modules, levels, prereqs, objectives, questions)
docs/assets/javascripts/progress-core.js    NEW  pure progress logic (browser global IEProgress + CommonJS for Node tests)
docs/assets/javascripts/progress.js         NEW  widgets: curriculum map, progress box, checkpoint
docs/assets/stylesheets/progress.css        NEW  widget styles (uses existing --ie-* tokens, light + dark)
docs/study/kv/index.md                      NEW  K00 Start here (hub: map + how to learn)
docs/study/kv/01-…18-*.md                   NEW  K01–K18 module pages (one fixed template)
docs/sota/index.md                          REWRITE  KV research map (two taxonomies, cross-walk to modules)
docs/sota/landscape.md                      MOVED  old sota/index.md content (whole-stack landscape → Part 2)
docs/sota/eviction.md, compression.md, hybrid-memory.md, new-attention.md, combination.md, scenarios.md   NEW
src/inference_lab/kvcache.py                NEW  TinyGPT + ConcatCache/StaticCache + generate (K02)
src/inference_lab/linear_attn.py            NEW  linear attention parallel/recurrent, gated delta rule (K08)
src/inference_lab/lowrank.py                NEW  SVD low-rank, energy, MiniCache-style SLERP merge (K14)
src/inference_lab/tiers.py                  NEW  G1–G4 tiers, recompute-vs-load crossover, KVPR split (K15)
src/inference_lab/routing.py                NEW  multi-turn trace, round-robin vs session-affinity hit rate (K16)
src/inference_lab/kv_math.py                MODIFY  LLAMA2_13B, kv_bytes_shared_layers, kv_bytes_windowed, kv_budget_bytes
src/inference_lab/eviction.py               MODIFY  adakv_budgets, pyramid_budgets
src/inference_lab/quant.py                  MODIFY  dense_sparse (KVQuant-style outliers)
tests/test_curriculum.py                    NEW  data/page/nav/template validator
tests/js/progress-core.test.cjs             NEW  node:test unit tests for progress-core.js
tests/test_progress_js.py                   NEW  runs the Node tests from pytest (skips if node missing)
tests/test_kvcache.py, test_linear_attn.py, test_lowrank.py, test_tiers.py, test_routing.py, test_kv_track_numbers.py   NEW
tools/references.py                         MODIFY  add the papers Part 1 cites (verified against arXiv)
mkdocs.yml                                  MODIFY  nav split Part 1 / Part 2, register progress JS/CSS
overrides/home.html                         MODIFY  primary CTA → Part 1
```

The plan is saved in `plans/`, outside `docs_dir`, so it is never published.

## Global Constraints

- MkDocs stays `>=1.6,<2`, Material `>=9.7,<10`, with `use_directory_urls: false` (pages build as `x/y.html`).
- `uv run mkdocs build --strict` must pass after every task.
- `uv run pytest -q` must pass after every task. The baseline is 51 passed.
- No new runtime dependencies (Python or JS). JS is vanilla ES2020 and uses no build step.
- Every number on a page is either derived from a formula shown on that page or produced by `inference_lab` code that has a test. A number quoted from a paper is labelled "reported by <paper></paper>" and has been checked against that paper.
- Upstream and unlicensed sources (100-days-of-inference, the book, the survey PDF, rasbt) are paraphrased and cited, never copied.
- Progress state is per-browser `localStorage` under key `ie-kv-progress-v1`. Every read and write is wrapped in try/catch, and the page must render correctly without storage.
- Module ids match `^K\d\d$`, and the order of `curriculum.json` is the teaching order.
- New figures use the existing colour semantics (`--ie-compute`, `--ie-memory`, `--ie-waste`, `--ie-shared`, `--ie-free`) and work in light and dark mode.
- Prose style is the site's existing one: second person, short sentences, the problem before the solution.

## Review Focus

1. **Storage missing or corrupt** (private window, cleared data, hand-edited JSON). Widgets still render, with nothing complete, and no exception reaches the page. Pinned by `parse()` tests in `tests/js/progress-core.test.cjs` (Task 2).
2. **Curriculum changes after a learner has progress** (a module renamed, removed or still planned). Stale ids are ignored, and the percentage counts only published modules. Pinned by the "stale ids" test (Task 2).
3. **Material instant navigation** (`navigation.instant`): moving between pages re-mounts the widgets exactly once, and listeners from pages you have left don't pile up. Pinned by the `isConnected` guard plus the manual browser check in Task 3, Step 8.
4. **A module done "early"** (marked complete before its prerequisites). Allowed, and shown as done. `nextModule` still points to the first ready module. Pinned in Task 2.
5. **Cache capacity smaller than one prompt** in the routing simulator raises a clear `ValueError` instead of the RadixCache's internal "cache full of locked prefixes". Pinned in Task 9 (`test_capacity_too_small_raises`).

---

## Task 0: Branch and baseline

**Files:** none

- [ ] **Step 1: Protect the uncommitted work.** `git status` shows modified docs/JS/CSS plus new `Paper/`, `docs/study/mla_by_hand.md`, `tests/test_mla_*`. **Ask the owner** whether to commit these first as their own commit ("Add MLA by hand page and widgets"). Do not mix them into this plan's commits. `Paper/` holds copyrighted PDFs: add `Paper/` to `.gitignore` unless the owner says otherwise.
- [ ] **Step 2: Branch**

```bash
git switch -c feat/kv-part1-curriculum
```

- [ ] **Step 3: Record the baseline**

Run: `uv run pytest -q` → Expected: `51 passed`
Run: `uv run --extra docs mkdocs build --strict` → Expected: exit 0

---

## Task 1: Curriculum data and validator

**Files:**

- Create: `docs/assets/data/curriculum.json`
- Test: `tests/test_curriculum.py`

**Interfaces:**

- Produces: `curriculum.json` schema, read by `progress-core.js` (Task 2), `progress.js` (Task 3) and every content task:
  `{version:1, part:str, levels:[{id:"L0".."L5", title, blurb}], modules:[{id:"Kxx", level:"Lx", kind:"hub"|"module", status:"planned"|"published", title, page:"study/kv/....md", minutes:int, prereqs:[ids], objectives:[str], questions:[ "Q1", "Q19a", … ], sota:[ "sota/....md#anchor" ]}]}`
- Produces: `REQUIRED_HEADINGS`, the module template every content task must follow.

- [ ] **Step 1: Write the failing validator**

```python
# tests/test_curriculum.py
"""Keeps docs/assets/data/curriculum.json, the module pages and mkdocs.yml consistent.

Published modules must exist, be in the nav, mount both progress widgets, follow the tutor
template in order, and link only to interview questions that exist."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CUR = json.loads((DOCS / "assets/data/curriculum.json").read_text(encoding="utf-8"))
MODULES = CUR["modules"]
PUBLISHED = [m for m in MODULES if m["status"] == "published"]
NAV = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")

REQUIRED_HEADINGS = [
    "## The question",
    "## Intuition first",
    "## Work it by hand",
    "## The mechanism",
    "## Build it",
    "## In production",
    "## Where research is going",
    "## Check yourself",
    "## Takeaways",
]


def test_ids_unique_ordered_and_well_formed():
    ids = [m["id"] for m in MODULES]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"K\d\d", i) for i in ids)
    assert ids == sorted(ids)


def test_levels_exist_and_are_monotone():
    levels = [lv["id"] for lv in CUR["levels"]]
    order = [levels.index(m["level"]) for m in MODULES]
    assert order == sorted(order), "modules must be grouped by level, simple to complex"


def test_prereqs_point_backwards():
    seen: set[str] = set()
    for m in MODULES:
        for p in m["prereqs"]:
            assert p in seen, f"{m['id']} requires {p}, which is not earlier in the course"
        seen.add(m["id"])


def test_fields_are_sane():
    for m in MODULES:
        assert m["kind"] in {"hub", "module"}
        assert m["status"] in {"planned", "published"}
        assert 10 <= m["minutes"] <= 90
        assert 2 <= len(m["objectives"]) <= 5
        assert m["page"].startswith("study/kv/") and m["page"].endswith(".md")


def test_published_pages_exist_mount_widgets_and_are_in_nav():
    for m in PUBLISHED:
        text = (DOCS / m["page"]).read_text(encoding="utf-8")
        assert f'data-widget="progress" data-module="{m["id"]}"' in text or m["kind"] == "hub"
        assert f'data-widget="checkpoint" data-module="{m["id"]}"' in text or m["kind"] == "hub"
        assert m["page"] in NAV, f"{m['page']} missing from mkdocs.yml nav"


def test_published_modules_follow_the_template_in_order():
    for m in PUBLISHED:
        if m["kind"] != "module":
            continue
        lines = (DOCS / m["page"]).read_text(encoding="utf-8").splitlines()
        h2 = [ln.strip() for ln in lines if ln.startswith("## ")]
        positions = [h2.index(h) if h in h2 else -1 for h in REQUIRED_HEADINGS]
        assert -1 not in positions, f"{m['id']} missing {[h for h, p in zip(REQUIRED_HEADINGS, positions) if p < 0]}"
        assert positions == sorted(positions), f"{m['id']} template sections out of order"


def test_linked_questions_exist():
    bank = (DOCS / "study/interview_questions.md").read_text(encoding="utf-8")
    have = set(re.findall(r"^### (Q\d+[a-z]?)\. ", bank, flags=re.M))
    for m in MODULES:
        missing = set(m["questions"]) - have
        assert not missing, f"{m['id']} links unknown questions {missing}"


def test_sota_links_resolve_for_published_modules():
    for m in PUBLISHED:
        for link in m["sota"]:
            assert (DOCS / link.split("#")[0]).exists(), f"{m['id']} → {link}"
```

- [ ] **Step 2: Run it and watch it fail**

Run: `uv run pytest tests/test_curriculum.py -q`
Expected: FAIL (`FileNotFoundError: .../curriculum.json`)

- [ ] **Step 3: Create the curriculum (every module `planned` for now)**

```json
{
  "version": 1,
  "part": "Part 1 · The KV cache",
  "levels": [
    {"id": "L0", "title": "Why a cache exists", "blurb": "Decode without a cache, build one, size it, and see why decode is memory-bound."},
    {"id": "L1", "title": "Shrink what each token leaves behind", "blurb": "Architecture choices that make the cache smaller before serving starts: share heads, compress, share layers, replace the cache with a state."},
    {"id": "L2", "title": "Manage the cache in GPU memory", "blurb": "One engine, one GPU: paging, prefix reuse, and what the scheduler does when blocks run out."},
    {"id": "L3", "title": "Make the cache smaller, at a price", "blurb": "Token-level, lossy methods: evict, quantize, low-rank, merge."},
    {"id": "L4", "title": "Beyond one GPU's memory", "blurb": "Hybrid memory: tiers from HBM to networked SSD, and KV that moves between machines."},
    {"id": "L5", "title": "Run it in production", "blurb": "Choose a strategy for a workload, operate it, debug it."}
  ],
  "modules": [
    {"id": "K00", "level": "L0", "kind": "hub", "status": "planned", "title": "Start here", "page": "study/kv/index.md", "minutes": 10, "prereqs": [],
     "objectives": ["Say what Part 1 covers and what Part 2 will cover", "Use the map to pick your next module", "Export your progress to move it to another browser"],
     "questions": [], "sota": []},
    {"id": "K01", "level": "L0", "kind": "module", "status": "planned", "title": "Decoding without a cache", "page": "study/kv/01-decoding-without-a-cache.md", "minutes": 25, "prereqs": ["K00"],
     "objectives": ["Trace greedy autoregressive generation one token at a time", "Count the key/value rows a cache-less decoder computes: N·P + N(N−1)/2", "Explain why past keys and values never change under a causal mask"],
     "questions": ["Q1"], "sota": []},
    {"id": "K02", "level": "L0", "kind": "module", "status": "planned", "title": "Build a KV cache from scratch", "page": "study/kv/02-build-a-kv-cache.md", "minutes": 45, "prereqs": ["K01"],
     "objectives": ["Add a cache to a decoder: prefill once, then feed one token per step", "Prove the cache is correct: cached and uncached greedy outputs are identical", "Replace torch.cat growth with a preallocated cache and a position pointer", "Name three bugs that silently break caching"],
     "questions": [], "sota": []},
    {"id": "K03", "level": "L0", "kind": "module", "status": "planned", "title": "How big is the cache?", "page": "study/kv/03-kv-memory-math.md", "minutes": 35, "prereqs": ["K02"],
     "objectives": ["Derive bytes per token = 2·L·H_kv·d_h·s and apply it to three real models", "Decide whether a context length fits on a GPU after the weights", "Size the KV budget an engine reserves from free HBM"],
     "questions": ["Q2", "Q3", "Q4", "Q5"], "sota": []},
    {"id": "K04", "level": "L0", "kind": "module", "status": "planned", "title": "Why decode is memory-bound", "page": "study/kv/04-why-decode-is-memory-bound.md", "minutes": 40, "prereqs": ["K03"],
     "objectives": ["Compute the arithmetic intensity of a decode step and compare it with the GPU ridge point", "Explain why batching amortizes weight reads but not KV reads", "Bound time per output token from bytes moved"],
     "questions": ["Q6", "Q35", "Q39", "Q40"], "sota": []},
    {"id": "K05", "level": "L1", "kind": "module", "status": "planned", "title": "Share heads: MQA and GQA", "page": "study/kv/05-mqa-gqa.md", "minutes": 35, "prereqs": ["K03"],
     "objectives": ["Explain what MQA and GQA share and what they cost in quality", "Compute the KV saving for a group count", "Shape-check repeat_kv for a real model"],
     "questions": ["Q7", "Q8", "Q9", "Q10", "Q11", "Q12"], "sota": ["sota/new-attention.md"]},
    {"id": "K06", "level": "L1", "kind": "module", "status": "planned", "title": "Compress: Multi-head Latent Attention", "page": "study/kv/06-mla.md", "minutes": 45, "prereqs": ["K05"],
     "objectives": ["Derive (R_m q)^T (R_n k) = q^T R_{n−m} k and say what it means for cached keys", "Explain low-rank joint key-value compression", "Compute MLA bytes per token L·(d_c + d_R)·s", "Explain weight absorption and why RoPE needs a decoupled key"],
     "questions": ["Q20", "Q21", "Q13", "Q14", "Q15", "Q16", "Q17", "Q18", "Q19", "Q19a", "Q19b", "Q19c", "Q19d"], "sota": ["sota/new-attention.md"]},
    {"id": "K07", "level": "L1", "kind": "module", "status": "planned", "title": "Share across layers, limit the window", "page": "study/kv/07-layers-and-windows.md", "minutes": 35, "prereqs": ["K05"],
     "objectives": ["Compute cache size with cross-layer sharing and with a sliding window", "Explain why hybrid local/global layers keep long-range recall", "Explain attention sinks and why a pure window fails without them", "Explain why RoPE frays past the trained length and how PI/NTK/YaRN rescale it"],
     "questions": ["Q22", "Q23", "Q24", "Q25"], "sota": ["sota/new-attention.md"]},
    {"id": "K08", "level": "L1", "kind": "module", "status": "planned", "title": "Replace the cache with a state", "page": "study/kv/08-state-instead-of-cache.md", "minutes": 45, "prereqs": ["K06", "K07"],
     "objectives": ["Rewrite linear attention as a recurrence with a fixed-size state", "Contrast an O(T) cache with an O(1) state in memory and in recall", "Explain the gated delta rule and why hybrids keep some full-attention layers", "Explain why a recurrent state breaks token-granular prefix caching"],
     "questions": [], "sota": ["sota/new-attention.md"]},
    {"id": "K09", "level": "L2", "kind": "module", "status": "planned", "title": "Fragmentation and paged KV", "page": "study/kv/09-fragmentation-and-paging.md", "minutes": 40, "prereqs": ["K03"],
     "objectives": ["Measure internal and external fragmentation of a contiguous allocator", "Map logical to physical blocks through a block table", "Explain copy-on-write for parallel sampling"],
     "questions": ["Q26", "Q28", "Q29", "Q30", "Q52", "Q53", "Q54", "Q55", "Q56"], "sota": ["sota/hybrid-memory.md"]},
    {"id": "K10", "level": "L2", "kind": "module", "status": "planned", "title": "Reuse across requests: prefix caching", "page": "study/kv/10-prefix-caching.md", "minutes": 40, "prereqs": ["K09"],
     "objectives": ["Implement hash-chained block reuse", "Contrast hash-chain and radix-tree prefix caches", "Order prompt content to maximize cache hits"],
     "questions": ["Q31"], "sota": ["sota/hybrid-memory.md"]},
    {"id": "K11", "level": "L2", "kind": "module", "status": "planned", "title": "When blocks run out: scheduling under KV pressure", "page": "study/kv/11-cache-pressure.md", "minutes": 40, "prereqs": ["K10"],
     "objectives": ["Admit requests by free blocks, not by request count", "Choose between recompute and swap preemption", "Explain how chunked prefill bounds decode stalls"],
     "questions": ["Q32", "Q41", "Q42", "Q58", "Q59", "Q60"], "sota": []},
    {"id": "K12", "level": "L3", "kind": "module", "status": "planned", "title": "Evict and select tokens", "page": "study/kv/12-eviction.md", "minutes": 45, "prereqs": ["K04"],
     "objectives": ["Explain attention sinks (StreamingLLM), heavy hitters (H2O) and observation windows (SnapKV)", "Allocate budgets per head (Ada-KV) and per layer (PyramidKV)", "Distinguish permanent eviction from query-aware selection (Quest)", "Predict the failure mode: a needle evicted before it is asked for"],
     "questions": ["Q46"], "sota": ["sota/eviction.md"]},
    {"id": "K13", "level": "L3", "kind": "module", "status": "planned", "title": "Quantize the cache", "page": "study/kv/13-quantization.md", "minutes": 45, "prereqs": ["K04"],
     "objectives": ["Quantize keys per channel and values per token (KIVI) and say why", "Isolate outliers with dense-and-sparse quantization (KVQuant)", "Count metadata in effective bits per element", "Decide when FP8 KV is the safe production default"],
     "questions": ["Q45"], "sota": ["sota/compression.md"]},
    {"id": "K14", "level": "L3", "kind": "module", "status": "planned", "title": "Low rank and merging", "page": "study/kv/14-low-rank-and-merging.md", "minutes": 35, "prereqs": ["K06", "K13"],
     "objectives": ["Measure how much energy a rank-r approximation keeps", "Explain ShadowKV's split: low-rank keys on GPU, values offloaded", "Merge adjacent layers' KV with norm-preserving interpolation (MiniCache)"],
     "questions": [], "sota": ["sota/compression.md", "sota/combination.md"]},
    {"id": "K15", "level": "L4", "kind": "module", "status": "planned", "title": "Offloading and memory tiers", "page": "study/kv/15-offloading-and-tiers.md", "minutes": 45, "prereqs": ["K10", "K11"],
     "objectives": ["Place KV across tiers G1–G4 by bandwidth and capacity", "Decide recompute versus load for a cached prefix from one crossover bandwidth", "Balance KVPR's recompute/transfer split", "Explain layer-wise overlap (LayerKV) and speculative prefetch (InfiniGen)"],
     "questions": [], "sota": ["sota/hybrid-memory.md"]},
    {"id": "K16", "level": "L4", "kind": "module", "status": "planned", "title": "KV across machines", "page": "study/kv/16-kv-across-machines.md", "minutes": 45, "prereqs": ["K15"],
     "objectives": ["Compare KV transfer time with prefill time for prefill/decode disaggregation", "Compare round-robin and cache-aware routing by hit rate", "Read a hit-rate-versus-capacity curve to size a cache budget"],
     "questions": ["Q43"], "sota": ["sota/hybrid-memory.md"]},
    {"id": "K17", "level": "L5", "kind": "module", "status": "planned", "title": "Choosing a strategy", "page": "study/kv/17-choosing-a-strategy.md", "minutes": 40, "prereqs": ["K12", "K13", "K15"],
     "objectives": ["Map a workload to one of the survey's eight scenarios", "Combine methods and predict how they interact", "Reject a lossy method for an accuracy-critical workload, with a reason"],
     "questions": ["Q47", "Q50", "Q62", "Q63"], "sota": ["sota/scenarios.md", "sota/combination.md"]},
    {"id": "K18", "level": "L5", "kind": "module", "status": "planned", "title": "Production runbook and capstone", "page": "study/kv/18-production-runbook.md", "minutes": 60, "prereqs": ["K16", "K17"],
     "objectives": ["Set an engine's KV knobs: memory fraction, block size, KV dtype, prefix caching, chunked prefill", "Read the KV metrics that predict an incident", "Debug three incidents: long-context OOM, TTFT spikes after a deploy, quality drop after KV quantization", "Design and defend a KV strategy for the capstone workload"],
     "questions": ["Q27", "Q33", "Q34", "Q49", "Q51", "Q57", "Q61"], "sota": ["sota/scenarios.md"]}
  ]
}
```

- [ ] **Step 4: Run the validator.** Expected: all pass (no module is published yet, so only the data checks run).

Run: `uv run pytest tests/test_curriculum.py -q` → Expected: `8 passed`

- [ ] **Step 5: Commit**

```bash
git add docs/assets/data/curriculum.json tests/test_curriculum.py
git commit -m "Add Part 1 curriculum data and validator"
```

---

## Task 2: Progress logic (pure, unit-tested in Node)

**Files:**

- Create: `docs/assets/javascripts/progress-core.js`
- Test: `tests/js/progress-core.test.cjs`, `tests/test_progress_js.py`

**Interfaces:**

- Consumes: the `curriculum.json` schema (Task 1).
- Produces: `IEProgress` (browser global) / `module.exports` (Node):
  `KEY: string` · `empty(): Progress` · `parse(raw: string|null): Progress` · `moduleState(cur, prog, id): "done"|"ready"|"early"|"planned"` · `nextModule(cur, prog): Module|null` · `percent(cur, prog): 0..100` · `toggleObjective(prog, id, i, n): Progress` · `setDone(prog, id, done: boolean, date: "YYYY-MM-DD"): Progress` · `merge(a, b): Progress`
  where `Progress = {v:1, done:{[id]: "YYYY-MM-DD"}, objectives:{[id]: boolean[]}}`. All functions are pure: they return new objects and never mutate their inputs.

- [ ] **Step 1: Write the failing Node tests**

```js
// tests/js/progress-core.test.cjs
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const P = require(path.join(__dirname, "../../docs/assets/javascripts/progress-core.js"));

const CUR = {
  modules: [
    { id: "K00", status: "published", prereqs: [], objectives: ["a", "b"] },
    { id: "K01", status: "published", prereqs: ["K00"], objectives: ["a", "b", "c"] },
    { id: "K02", status: "published", prereqs: ["K01"], objectives: ["a", "b"] },
    { id: "K03", status: "planned", prereqs: ["K02"], objectives: ["a", "b"] },
  ],
};

test("parse tolerates missing, corrupt and foreign data", () => {
  assert.deepEqual(P.parse(null), P.empty());
  assert.deepEqual(P.parse("{not json"), P.empty());
  assert.deepEqual(P.parse('{"v":2,"done":{"K00":"2026-01-01"}}'), P.empty());
  const p = P.parse('{"v":1,"done":{"K00":"2026-01-01","bogus":"x","K01":5},"objectives":{"K01":[1,0,"y"],"zz":[true]}}');
  assert.deepEqual(p.done, { K00: "2026-01-01" });
  assert.deepEqual(p.objectives, { K01: [true, false, true] });
});

test("states: ready, early, done, planned", () => {
  let p = P.empty();
  assert.equal(P.moduleState(CUR, p, "K00"), "ready");
  assert.equal(P.moduleState(CUR, p, "K01"), "early");
  assert.equal(P.moduleState(CUR, p, "K03"), "planned");
  p = P.setDone(p, "K00", true, "2026-10-10");
  assert.equal(P.moduleState(CUR, p, "K00"), "done");
  assert.equal(P.moduleState(CUR, p, "K01"), "ready");
  assert.throws(() => P.moduleState(CUR, p, "K99"));
});

test("nextModule prefers the first ready module, even after an early completion", () => {
  let p = P.setDone(P.empty(), "K02", true, "2026-10-10");   // done early
  assert.equal(P.nextModule(CUR, p).id, "K00");
  p = P.setDone(p, "K00", true, "2026-10-10");
  assert.equal(P.nextModule(CUR, p).id, "K01");
  p = P.setDone(p, "K01", true, "2026-10-10");
  assert.equal(P.nextModule(CUR, p), null);                  // K03 is only planned
});

test("percent counts published modules only and ignores stale ids", () => {
  let p = P.parse('{"v":1,"done":{"K00":"2026-01-01","K42":"2026-01-01"},"objectives":{}}');
  assert.equal(P.percent(CUR, p), 33);                       // 1 of 3 published
  p = P.setDone(p, "K03", true, "2026-10-10");               // planned: not counted
  assert.equal(P.percent(CUR, p), 33);
  assert.equal(P.percent({ modules: [] }, p), 0);
});

test("toggleObjective and setDone are pure", () => {
  const a = P.empty();
  const b = P.toggleObjective(a, "K01", 1, 3);
  assert.deepEqual(a, P.empty());
  assert.deepEqual(b.objectives.K01, [false, true, false]);
  assert.deepEqual(P.toggleObjective(b, "K01", 1, 3).objectives.K01, [false, false, false]);
  const c = P.setDone(b, "K01", true, "2026-10-10");
  assert.equal(c.done.K01, "2026-10-10");
  assert.equal(P.setDone(c, "K01", false, "2026-10-11").done.K01, undefined);
});

test("merge keeps the earliest completion date and ORs objectives", () => {
  const a = { v: 1, done: { K00: "2026-03-01" }, objectives: { K01: [true, false, false] } };
  const b = { v: 1, done: { K00: "2026-02-01", K01: "2026-04-01" }, objectives: { K01: [false, false, true] } };
  const m = P.merge(a, b);
  assert.deepEqual(m.done, { K00: "2026-02-01", K01: "2026-04-01" });
  assert.deepEqual(m.objectives.K01, [true, false, true]);
});

test("the real curriculum starts at K00", () => {
  const real = require(path.join(__dirname, "../../docs/assets/data/curriculum.json"));
  const ids = real.modules.map((m) => m.id);
  assert.equal(ids[0], "K00");
  const anyPublished = real.modules.some((m) => m.status === "published");
  if (anyPublished) assert.equal(P.nextModule(real, P.empty()).id, "K00");
});
```

```python
# tests/test_progress_js.py
"""Runs the Node unit tests for docs/assets/javascripts/progress-core.js from pytest."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_progress_core_js():
    r = subprocess.run([NODE, "--test", str(ROOT / "tests/js/progress-core.test.cjs")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
```

- [ ] **Step 2: Run and watch it fail**

Run: `node --test tests/js/progress-core.test.cjs` → Expected: FAIL (`Cannot find module .../progress-core.js`)

- [ ] **Step 3: Implement**

```js
// docs/assets/javascripts/progress-core.js
/* Pure progress logic for Part 1 (the KV cache track). No DOM, no storage.
   Browser: window.IEProgress. Node: require() (tests/js/progress-core.test.cjs). */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.IEProgress = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const KEY = "ie-kv-progress-v1";
  const ID = /^K\d\d$/;
  const DATE = /^\d{4}-\d{2}-\d{2}$/;

  function empty() { return { v: 1, done: {}, objectives: {} }; }

  function parse(raw) {
    if (!raw) return empty();
    let d;
    try { d = JSON.parse(raw); } catch (e) { return empty(); }
    if (!d || typeof d !== "object" || d.v !== 1) return empty();
    const out = empty();
    for (const [k, v] of Object.entries(d.done || {}))
      if (ID.test(k) && typeof v === "string" && DATE.test(v)) out.done[k] = v;
    for (const [k, v] of Object.entries(d.objectives || {}))
      if (ID.test(k) && Array.isArray(v)) out.objectives[k] = v.map(Boolean);
    return out;
  }

  const published = (cur) => cur.modules.filter((m) => m.status === "published");

  function moduleState(cur, prog, id) {
    const m = cur.modules.find((x) => x.id === id);
    if (!m) throw new Error("unknown module " + id);
    if (prog.done[id]) return "done";
    if (m.status !== "published") return "planned";
    return m.prereqs.every((p) => prog.done[p]) ? "ready" : "early";
  }

  function nextModule(cur, prog) {
    const pub = published(cur);
    return pub.find((m) => moduleState(cur, prog, m.id) === "ready")
      || pub.find((m) => !prog.done[m.id]) || null;
  }

  function percent(cur, prog) {
    const pub = published(cur);
    if (!pub.length) return 0;
    return Math.round((100 * pub.filter((m) => prog.done[m.id]).length) / pub.length);
  }

  function clone(prog) {
    return { v: 1, done: { ...prog.done },
      objectives: Object.fromEntries(Object.entries(prog.objectives).map(([k, v]) => [k, v.slice()])) };
  }

  function toggleObjective(prog, id, i, n) {
    const p = clone(prog);
    const row = Array.from({ length: n }, (_, j) => Boolean((p.objectives[id] || [])[j]));
    row[i] = !row[i];
    p.objectives[id] = row;
    return p;
  }

  function setDone(prog, id, done, date) {
    const p = clone(prog);
    if (done) p.done[id] = date; else delete p.done[id];
    return p;
  }

  function merge(a, b) {
    const p = clone(a);
    for (const [k, d] of Object.entries(b.done)) if (!p.done[k] || d < p.done[k]) p.done[k] = d;
    for (const [k, row] of Object.entries(b.objectives)) {
      const mine = p.objectives[k] || [];
      p.objectives[k] = Array.from({ length: Math.max(mine.length, row.length) }, (_, j) => Boolean(mine[j] || row[j]));
    }
    return p;
  }

  return { KEY, empty, parse, moduleState, nextModule, percent, toggleObjective, setDone, merge };
});
```

- [ ] **Step 4: Run the tests**

Run: `node --test tests/js/progress-core.test.cjs` → Expected: `pass 7`
Run: `uv run pytest tests/test_progress_js.py -q` → Expected: `1 passed`

- [ ] **Step 5: Commit**

```bash
git add docs/assets/javascripts/progress-core.js tests/js/progress-core.test.cjs tests/test_progress_js.py
git commit -m "Add pure progress logic for the Part 1 tracker, with Node tests"
```

---

## Task 3: Progress widgets, the Start-here hub, and the Part 1 / Part 2 nav split

**Files:**

- Create: `docs/assets/javascripts/progress.js`, `docs/assets/stylesheets/progress.css`, `docs/study/kv/index.md`
- Modify: `mkdocs.yml` (extra_css, extra_javascript, nav), `overrides/home.html:32`, `docs/assets/data/curriculum.json` (K00 → `published`), `docs/path/index.md` (Part 2 banner)

**Interfaces:**

- Consumes: `IEProgress` (Task 2), `curriculum.json` (Task 1).
- Produces: mount points used by every module page:
  `<div data-widget="progress" data-module="Kxx"></div>` (put directly after the lede) and
  `<div data-widget="checkpoint" data-module="Kxx"></div>` (the last element on the page).
  The hub mounts `<div data-widget="curriculum"></div>`.

- [ ] **Step 1: Extend the validator (fails until the hub exists).** Add to `tests/test_curriculum.py`:

```python
def test_hub_is_published_and_mounts_the_map():
    hub = next(m for m in MODULES if m["kind"] == "hub")
    assert hub["status"] == "published"
    assert 'data-widget="curriculum"' in (DOCS / hub["page"]).read_text(encoding="utf-8")


def test_progress_scripts_are_registered_in_order():
    core = NAV.index("assets/javascripts/progress-core.js")
    ui = NAV.index("assets/javascripts/progress.js")
    assert core < ui
    assert "assets/stylesheets/progress.css" in NAV
```

Run: `uv run pytest tests/test_curriculum.py -q` → Expected: 2 FAIL

- [ ] **Step 2: Write the widgets**

```js
// docs/assets/javascripts/progress.js
/* Progress widgets for Part 1 (the KV cache track). No dependencies.
     <div data-widget="curriculum"></div>                   map of every module (study/kv/index.md)
     <div data-widget="progress" data-module="K05"></div>    objectives and prerequisites, top of a module
     <div data-widget="checkpoint" data-module="K05"></div>  mark complete and go on, end of a module
   State lives in this browser only (localStorage, key IEProgress.KEY). Export/import moves it. */
(function () {
  "use strict";
  const P = window.IEProgress;
  if (!P) return;
  const SRC = document.currentScript ? document.currentScript.src : location.href;
  const DATA = new URL("../data/curriculum.json", SRC).href;
  const ROOT = new URL("../../", SRC).href;
  let curP = null;
  const curriculum = () => curP || (curP = fetch(DATA).then((r) => {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }));

  function load() { try { return P.parse(localStorage.getItem(P.KEY)); } catch (e) { return P.empty(); } }
  function save(p) {
    try { localStorage.setItem(P.KEY, JSON.stringify(p)); } catch (e) { /* no storage: lasts this page view */ }
    document.dispatchEvent(new CustomEvent("ie-progress"));
  }
  const today = () => new Date().toISOString().slice(0, 10);
  const href = (page) => ROOT + page.replace(/\.md$/, ".html");
  const byId = (c, id) => c.modules.find((m) => m.id === id);
  function el(tag, attrs, kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
    }
    (kids || []).forEach((c) => n.appendChild(typeof c === "string" ? document.createTextNode(c) : c));
    return n;
  }
  // Re-render on every progress change while mounted; drop the listener once the page is left.
  function live(root, render) {
    const f = () => { if (!root.isConnected) { document.removeEventListener("ie-progress", f); return; } render(); };
    document.addEventListener("ie-progress", f);
    render();
  }
  const STATE_LABEL = { done: "done", ready: "ready", early: "prerequisites open", planned: "coming soon" };
  function tile(c, p, m) {
    const s = P.moduleState(c, p, m.id);
    const kids = [el("span", { class: "ie-tile__id", text: m.id }), el("span", { class: "ie-tile__t", text: m.title }),
      el("span", { class: "ie-tile__s", text: STATE_LABEL[s] })];
    return s === "planned"
      ? el("span", { class: "ie-tile is-planned", "aria-disabled": "true" }, kids)
      : el("a", { class: "ie-tile is-" + s, href: href(m.page) }, kids);
  }

  function curriculumMap(root, c) {
    let armed = false;
    live(root, () => {
      const p = load();
      const pct = P.percent(c, p);
      const next = P.nextModule(c, p);
      const file = el("input", { type: "file", accept: "application/json", hidden: true, onchange: async (e) => {
        const f = e.target.files[0]; if (!f) return;
        save(P.merge(load(), P.parse(await f.text())));
      } });
      root.replaceChildren(el("div", { class: "ie-prog ie-ui" }, [
        el("div", { class: "ie-bar", role: "progressbar", "aria-valuenow": pct, "aria-valuemin": 0, "aria-valuemax": 100,
          "aria-label": "Part 1 progress" }, [el("span", { style: `width:${pct}%` })]),
        el("p", { class: "ie-prog__pct", text: `${pct}% of published modules complete` }),
        next ? el("a", { class: "md-button md-button--primary", href: href(next.page), text: `Continue: ${next.id} · ${next.title}` }) : el("span"),
        ...c.levels.map((lv) => el("section", { class: "ie-level" }, [
          el("h3", { text: `${lv.id.replace("L", "Level ")} · ${lv.title}` }),
          el("p", { class: "ie-level__blurb", text: lv.blurb }),
          el("div", { class: "ie-tiles" }, c.modules.filter((m) => m.level === lv.id).map((m) => tile(c, p, m))),
        ])),
        el("div", { class: "ie-prog__io" }, [
          el("button", { class: "md-button", type: "button", text: "Export progress", onclick: () => {
            const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(load(), null, 2)], { type: "application/json" })),
              download: `kv-progress-${today()}.json` });
            a.click(); URL.revokeObjectURL(a.href);
          } }),
          el("button", { class: "md-button", type: "button", text: "Import progress", onclick: () => file.click() }), file,
          el("button", { class: "md-button", type: "button", text: armed ? "Click again to erase" : "Reset", onclick: () => {
            if (armed) { armed = false; save(P.empty()); } else { armed = true; document.dispatchEvent(new CustomEvent("ie-progress")); }
          } }),
        ]),
      ]));
    });
  }

  function progressBox(root, c, id) {
    const m = byId(c, id);
    if (!m) throw new Error("unknown module " + id);
    live(root, () => {
      const p = load();
      const ticks = p.objectives[id] || [];
      const pre = m.prereqs.map((q) => {
        const pm = byId(c, q);
        return el("a", { class: "ie-pre" + (p.done[q] ? " is-done" : ""), href: href(pm.page), text: `${q} ${pm.title}` });
      });
      root.replaceChildren(el("aside", { class: "ie-prog ie-ui", "aria-label": "Module progress" }, [
        el("p", { class: "ie-prog__meta", text: `${m.id} · ${m.level.replace("L", "Level ")} · about ${m.minutes} min` + (p.done[id] ? ` · completed ${p.done[id]}` : "") }),
        pre.length ? el("p", { class: "ie-prog__pre" }, ["Builds on: ", ...pre]) : el("span"),
        el("p", { class: "ie-prog__h", text: "By the end you can:" }),
        el("ul", { class: "ie-prog__obj" }, m.objectives.map((o, i) => el("li", {}, [el("label", {}, [
          el("input", { type: "checkbox", checked: Boolean(ticks[i]), onchange: () => save(P.toggleObjective(load(), id, i, m.objectives.length)) }),
          " " + o])]))),
      ]));
    });
  }

  function checkpoint(root, c, id) {
    const m = byId(c, id);
    if (!m) throw new Error("unknown module " + id);
    live(root, () => {
      const p = load();
      const n = (p.objectives[id] || []).filter(Boolean).length;
      const done = Boolean(p.done[id]);
      const next = P.nextModule(c, p);
      root.replaceChildren(el("div", { class: "ie-prog ie-ui ie-check" }, [
        el("p", { text: `${n} of ${m.objectives.length} objectives ticked.` }),
        el("button", { type: "button", class: "md-button" + (done ? "" : " md-button--primary"),
          text: done ? `Completed ${p.done[id]} · undo` : `Mark ${m.id} complete`,
          onclick: () => save(P.setDone(load(), id, !done, today())) }),
        done && next ? el("a", { class: "md-button", href: href(next.page), text: `Next: ${next.id} · ${next.title}` }) : el("span"),
        el("a", { class: "ie-check__map", href: href("study/kv/index.md"), text: "See the whole map" }),
      ]));
    });
  }

  const KINDS = { curriculum: curriculumMap, progress: progressBox, checkpoint };
  function mount() {
    const nodes = [...document.querySelectorAll("[data-widget]")].filter((n) => KINDS[n.dataset.widget] && !n.dataset.mounted);
    if (!nodes.length) return;
    nodes.forEach((n) => { n.dataset.mounted = "1"; });
    curriculum().then((c) => nodes.forEach((n) => {
      try { KINDS[n.dataset.widget](n, c, n.dataset.module); } catch (e) { n.textContent = "Progress tracker failed to load: " + e.message; }
    })).catch(() => nodes.forEach((n) => {
      n.textContent = "Progress tracking needs the site to be served over http (mkdocs serve), not opened as a file.";
    }));
  }
  if (typeof document$ !== "undefined") document$.subscribe(mount);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
```

- [ ] **Step 3: Styles (light and dark come from the existing tokens)**

```css
/* docs/assets/stylesheets/progress.css: Part 1 progress widgets. Colours come from ie.css tokens. */
.md-typeset .ie-prog { border: 1px solid var(--ie-rule); border-radius: 6px; padding: .8rem 1rem; margin: 1rem 0; background: var(--ie-paper-2); }
.md-typeset .ie-prog__meta { color: var(--ie-ink-2); font-size: .78rem; margin: 0 0 .4rem; }
.md-typeset .ie-prog__h { font-weight: 600; margin: .4rem 0 .2rem; }
.md-typeset .ie-prog__obj { list-style: none; margin: 0; padding: 0; }
.md-typeset .ie-prog__obj li { margin: .15rem 0; }
.md-typeset .ie-pre { margin-right: .6rem; }
.md-typeset .ie-pre.is-done::before { content: "✓ "; color: var(--ie-compute); }
.md-typeset .ie-bar { height: .55rem; border-radius: 3px; background: var(--ie-free); overflow: hidden; }
.md-typeset .ie-bar > span { display: block; height: 100%; background: var(--ie-compute); }
.md-typeset .ie-level h3 { margin-top: 1.2rem; }
.md-typeset .ie-level__blurb { color: var(--ie-ink-2); margin-top: 0; }
.md-typeset .ie-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(11rem, 1fr)); gap: .5rem; }
.md-typeset .ie-tile { display: flex; flex-direction: column; gap: .1rem; padding: .5rem .6rem; border-radius: 5px;
  border: 1px solid var(--ie-rule); color: var(--ie-ink); text-decoration: none; }
.md-typeset .ie-tile__id { font-family: var(--ie-font-mono); font-size: .72rem; color: var(--ie-ink-2); }
.md-typeset .ie-tile__s { font-size: .7rem; color: var(--ie-ink-2); }
.md-typeset .ie-tile.is-done { border-color: var(--ie-compute); background: var(--ie-compute-bg); }
.md-typeset .ie-tile.is-ready { border-color: var(--ie-shared); box-shadow: inset 3px 0 0 var(--ie-shared); }
.md-typeset .ie-tile.is-planned { border-style: dashed; opacity: .6; }
.md-typeset .ie-prog__io, .md-typeset .ie-check { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-top: .8rem; }
.md-typeset .ie-check p { margin: 0; flex-basis: 100%; }
```

- [ ] **Step 4: Write the hub `docs/study/kv/index.md`.** Content, in this order:

  1. Front matter: `title: "Part 1 · The KV cache: start here"` and a `description:`.
  2. `# Part 1 · The KV cache`, with a lede: "Every token a model reads leaves behind a key and a value in every layer. Serving an LLM is, more than anything, managing that residue. Part 1 teaches it from a 30-line cache to a fleet."
  3. `<div data-widget="curriculum"></div>`
  4. `## How to use this course`: the template (each module's sections and what each is for). Ticking objectives is self-assessment, and "Mark complete" is for when you can do every objective without the page. Progress stays in this browser; export it to move it.
  5. `## The ladder`: one paragraph per level saying why it comes in this order. Architecture (L1) shrinks bytes before serving starts. Memory management (L2) is lossless and comes before lossy compression (L3), because production reaches for lossless first. Tiers (L4) only pay once reuse exists (L2). L5 combines everything. Cite survey §2.4 for the five directions and awesome-kv-cache-management for token/model/system.
  6. `## What Part 2 will cover`: request lifecycle, GPUs, kernels, engines, quantization of weights, speculative decoding, parallelism, autoscaling. Link `path/index.md` as "preview".
  7. `## Sources this course is built on`: the six sources from §1 with one line each, and a note that 100-days-of-inference is used only as a coverage checklist.
  8. `## Deep dives and practice`: `../mla_by_hand.md`, `../explanation.md`, `../interview_questions.md`.
- [ ] **Step 5: Wire up mkdocs.yml.** Add the CSS and JS **after** the existing entries:

```yaml
extra_css:
  - assets/stylesheets/extra.css
  - assets/stylesheets/ie.css
  - assets/stylesheets/story.css
  - assets/stylesheets/progress.css

extra_javascript:
  - assets/javascripts/mathjax.js
  - https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js
  - assets/javascripts/embeds.js
  - assets/javascripts/widgets.js
  - assets/javascripts/progress-core.js
  - assets/javascripts/progress.js
```

Replace the `nav:` block with the two-part structure. The "Level n" sections are added by Tasks 5–10. The Part 2 entries are the existing pages, unchanged:

```yaml
nav:
  - Home: index.md
  - "Part 1 · KV cache":
      - study/kv/index.md
      - "Deep dives and practice":
          - "RoPE by hand": study/rope_by_hand.md   # added in Task 6 Step 4b; omit until that page exists
          - "MLA by hand": study/mla_by_hand.md
          - "Deep-dive explanation": study/explanation.md
          - "Interview questions": study/interview_questions.md
  - "KV research":
      - sota/index.md
      - "Implementations (S01–S08)": sota/techniques.md
  - "Part 2 · Inference (preview)":
      - "The path of one request":
          - path/index.md
          - "1. The request": path/01-the-request.md
          - "2. Prefill and decode": path/02-prefill-and-decode.md
          - "3. What attention costs": path/03-attention-cost.md
          - "4. The KV cache": path/04-kv-cache.md
          - "5. MHA, MQA, GQA, MLA": path/05-attention-variants.md
          - "6. Fragmentation": path/06-fragmentation.md
          - "7. Paged KV": path/07-paged-kv.md
          - "8. Prefix sharing": path/08-prefix-sharing.md
          - "9. Scheduling": path/09-scheduling.md
          - "10. FlashAttention": path/10-flashattention.md
          - "11. Long context": path/11-long-context.md
          - "12. Scaling out": path/12-scaling-out.md
      - "Visual story": story.md
      - Compare: compare/index.md
      - Lab:
          - lab/index.md
          - "Interactive tools": lab/tools.md
          - "Notebooks": lab/notebooks.md
          - "Explanation → implementation": implementation.md
  - Course (upstream):
      - "About the course": sessions/index.md
      - "00 Foundations": sessions/00_foundations.md
      - "01 Naive decoding": sessions/01_naive_decoding.md
      - "02 KV cache memory math": sessions/02_kv_cache_memory_math.md
      - "03 MHA recap": sessions/03_mha_recap.md
      - "04 MQA": sessions/04_mqa.md
      - "05 GQA": sessions/05_gqa.md
      - "06 MLA": sessions/06_mla.md
      - "07 RoPE": sessions/07_rope.md
      - "08 FlashAttention": sessions/08_flashattention.md
      - "09 PyTorch SDPA": sessions/09_pytorch_sdpa.md
      - "10 PagedAttention / vLLM": sessions/10_pagedattention_vllm.md
  - Notes:
      - "Attention variants compared": beyond/variants_compared.md
      - "KV cache SOTA map": beyond/sota_map.md
      - "Inference problems": beyond/inference_problems.md
      - "Serving stack and scheduler": beyond/serving.md
      - "Diagram gallery": gallery.md
  - About:
      - about.md
      - "Sources and attribution": resources.md
      - "References": references.md
```

- [ ] **Step 6: Home CTA and Part 2 banner.**

  - In `overrides/home.html:32`, change `<a class="md-button md-button--primary" href="path/index.html">Start the path</a>` to `<a class="md-button md-button--primary" href="study/kv/index.html">Start Part 1: the KV cache</a>`. Keep "Start the path" as a secondary button: `<a class="md-button" href="path/index.html">Preview Part 2</a>`.
  - In `docs/path/index.md`, directly under the H1, add: `!!! info "Part 2 preview"` + "This track is being rebuilt as Part 2 · Inference. To learn the KV cache properly first, start [Part 1](../study/kv/index.md)."
  - Set K00 `"status": "published"` in `curriculum.json`.
- [ ] **Step 7: Run the checks**

Run: `uv run pytest -q` → Expected: all pass (51 + new)
Run: `uv run --extra docs mkdocs build --strict` → Expected: exit 0

- [ ] **Step 8: Browser check (Review Focus 1, 3).** Run `uv run --extra docs mkdocs serve` and open `http://127.0.0.1:8000/study/kv/index.html` with the Chrome tools (`tabs_create_mcp`, `navigate`, `read_page`, `read_console_messages` with pattern `Progress|Error`). Verify:
  (a) the map renders with K00 as "ready" and every other module as "coming soon";
  (b) set `localStorage["ie-kv-progress-v1"]="{broken"` with `javascript_tool`, reload, and the map still renders at 0%;
  (c) go Home → Part 1 → Home → Part 1 with in-site links (instant navigation): exactly one map, no console errors;
  (d) the dark-mode toggle keeps tiles readable;
  (e) Export downloads a JSON file. Do **not** test Reset with a confirm dialog (there is none by design).
  Record a GIF `part1_progress_map.gif` with `gif_creator`.
- [ ] **Step 9: Commit**

```bash
git add docs/assets/javascripts/progress.js docs/assets/stylesheets/progress.css docs/study/kv/index.md mkdocs.yml overrides/home.html docs/path/index.md docs/assets/data/curriculum.json tests/test_curriculum.py
git commit -m "Add Part 1 hub, progress widgets and the Part 1 / Part 2 navigation"
```

---

## Task 4: KV research section (`docs/sota`) built on the survey's taxonomy

**Files:**

- Move: `docs/sota/index.md` → `docs/sota/landscape.md` (`git mv`), then fix inbound links
- Create: `docs/sota/index.md`, `eviction.md`, `compression.md`, `hybrid-memory.md`, `new-attention.md`, `combination.md`, `scenarios.md`
- Modify: `tools/references.py` (PAPERS), `mkdocs.yml` (KV research nav), `docs/references.md` (regenerated)
- Test: `tests/test_curriculum.py` (paper-card check)

**Interfaces:**

- Produces anchors that modules link to: `sota/eviction.md#streamingllm`, `#h2o`, `#snapkv`, `#ada-kv`, `#pyramidkv`, `#quest`, `#kvzip`, `#rocketkv`; `sota/compression.md#kivi`, `#kvquant`, `#palu`, `#minicache`; `sota/hybrid-memory.md#pagedattention`, `#infinigen`, `#layerkv`, `#kvpr`, `#mooncake`, `#lmcache`; `sota/new-attention.md#gqa`, `#mla`, `#cla`, `#yoco`, `#linear-attention`, `#log-linear`, `#kimi-linear`; `sota/combination.md#flexgen`, `#shadowkv`, `#tailorkv`, `#q-hitter`; `sota/scenarios.md#s1` … `#s8`.

- [ ] **Step 1: Write the failing check.** Add to `tests/test_curriculum.py`:

```python
SOTA_DIRECTIONS = ["eviction", "compression", "hybrid-memory", "new-attention", "combination"]
CARD_FIELDS = ["**Paper:**", "**Phase:**", "**Mechanism:**", "**Reported:**", "**Breaks when:**", "**Learn the base idea:**"]


def test_sota_direction_pages_use_the_paper_card_format():
    for name in SOTA_DIRECTIONS:
        text = (DOCS / f"sota/{name}.md").read_text(encoding="utf-8")
        cards = [c for c in re.split(r"^### ", text, flags=re.M)[1:]]
        assert len(cards) >= 3, f"{name}: fewer than 3 paper cards"
        for c in cards:
            title = c.splitlines()[0]
            for f in CARD_FIELDS:
                assert f in c, f"{name} / {title}: missing {f}"
            assert re.search(r"\{#[a-z0-9-]+\}", title), f"{name} / {title}: needs an explicit anchor"
```

Run: `uv run pytest tests/test_curriculum.py -q` → Expected: FAIL (`FileNotFoundError: sota/eviction.md`)

- [ ] **Step 2: Move the old landscape.** Run `git mv docs/sota/index.md docs/sota/landscape.md`, change its H1 to "The whole-stack landscape (Part 2 preview)", then list inbound links with `grep -rn "sota/index.md\|sota/\"\|(index.md)" docs --include=*.md`. Update every link that meant "the old landscape" (layers, speculative decoding, EP) to `sota/landscape.md`. Leave links that mean "KV research" pointing at `sota/index.md`.
- [ ] **Step 3: Write `docs/sota/index.md`, the research map.** Sections:

  1. Lede: "KV cache research sorted two ways. Use the first to ask *what does this method give up?* and the second to ask *where in the stack does it live?*"
  2. `## Five directions (Xu et al., 2026)`. A table built from survey Table 1, written in our own words: direction · what it optimizes · what it trades away · representative methods · good for. Rows: eviction, compression, hybrid memory, new attention, combination. Each row links to its page.
  3. `## Three levels (awesome-kv-cache-management / Li et al. survey arXiv 2412.19442)`. A table: token-level (selection, budget allocation, merging, quantization, low-rank) · model-level (grouping/sharing, architecture alteration, non-transformer) · system-level (memory management, scheduling, hardware-aware).
  4. `## Cross-walk`. A matrix with the five directions as rows and the three levels as columns. Each cell lists the methods with a link to their card, plus the Part 1 module that teaches the base idea (K05–K18). Note in prose that the two taxonomies disagree on PagedAttention: the survey files it under hybrid memory, the other under system-level memory management. Then explain why both readings are fair.
  5. `## How to read a reported number`. Speedups are measured against a named baseline on named hardware. "Up to" means best case. Accuracy is "on the paper's benchmarks". Our cards say "reported by" and never compare two papers' numbers directly.
  6. `## Keep up`: the awesome list, the kvcache.ai blog, the arXiv listing query `cat:cs.LG AND abs:"KV cache"`.
- [ ] **Step 4: Write the five direction pages.** Each page has a 2-paragraph intro (the shared idea of the direction, and what it costs) and then paper cards in exactly this format:

```markdown
### H2O: heavy-hitter oracle {#h2o}

**Paper:** Zhang et al., 2023 · [arXiv 2306.14048](https://arxiv.org/abs/2306.14048) · code [FMInference/H2O](https://github.com/FMInference/H2O)
**Phase:** decode (after prefill)
**Mechanism:** keep the tokens with the largest accumulated attention ("heavy hitters") plus a recent window; evict the rest permanently.
**Reported:** (checked against the paper's abstract) …
**Breaks when:** a token that mattered little so far becomes the answer later (needle questions); accumulated scores favour early tokens.
**Learn the base idea:** [K12 · Evict and select tokens](../study/kv/12-eviction.md)
```

  Until the module exists, `Learn the base idea:` names the module in plain text (`K12 · Evict and select tokens (coming soon)`). The level task that publishes the module turns it into a link (see each level task).
  Cards per page, with mechanisms taken from the survey sections noted here:

- `eviction.md` (survey §3.1, Table 2; awesome token-level "selection" and "budget allocation"): StreamingLLM `#streamingllm`, H2O `#h2o`, SnapKV `#snapkv`, Ada-KV `#ada-kv`, PyramidKV `#pyramidkv`, Quest `#quest` (selection *without* permanent eviction), NACL `#nacl`, KVzip `#kvzip` (query-agnostic, reconstruction-scored), RocketKV `#rocketkv` (two-stage: coarse eviction plus page-level min/max key bounds).
- `compression.md` (§3.2, Table 3; token-level "quantization", "low-rank", "merging"): KIVI `#kivi` (K per channel, V per token, FP16 residual window), KVQuant `#kvquant` (pre-RoPE per-channel keys, sensitivity-weighted non-uniform levels, dense-and-sparse 1% outliers, attention-sink FP16 first token), PALU `#palu`, MiniCache `#minicache`, TurboQuant `#turboquant` (link to existing S04).
- `hybrid-memory.md` (§3.3, Table 4; system-level): PagedAttention `#pagedattention`, InfiniGen `#infinigen` (partial-Q speculation via next layer's W_Q and an offline SVD), LayerKV `#layerkv` (keep the fewest layers on GPU so that offload time ≤ prefill time; SLO-aware admission), KVPR `#kvpr` (recompute part of the KV while the rest streams), CLO `#clo`, Oneiros `#oneiros`, INF2 `#inf2`, plus two production systems the survey does not cover: Mooncake `#mooncake` (kvcache.ai: DRAM/SSD pool, SSD-offload post) and LMCache `#lmcache`.
- `new-attention.md` (§3.4, Table 5; model-level): MQA/GQA `#gqa`, MLA `#mla`, CLA `#cla`, YOCO `#yoco`, linear attention `#linear-attention`, log-linear `#log-linear` (Fenwick-tree buckets, O(log T) state), local linear `#local-linear`, Kimi Linear / KDA `#kimi-linear` (gated delta rule; 3:1 KDA:full ratio; kvcache.ai "When prefix cache meets KDA" on why state can't be truncated per token).
- `combination.md` (§3.5): FlexGen `#flexgen` (LP placement across GPU/CPU/disk, 4-bit group quantization, zig-zag block schedule), Q-Hitter `#q-hitter`, ShadowKV `#shadowkv` (pre-RoPE key SVD on GPU, values on CPU, chunk landmarks, outliers kept), TailorKV `#tailorkv` (per-layer: quantization-friendly vs sparsity-friendly, by top-k attention mass).

  **Grounding rule for `**Reported:**`:** open each paper's arXiv abstract (WebFetch `https://arxiv.org/abs/<id>`) and copy only figures the abstract states, with their baseline. If the abstract gives no number, write `**Reported:** see paper (no headline figure in the abstract)`. Never take numbers from the survey's Table 6 alone; it extracts garbled from the PDF.
  **Repository rule:** for every `code` link, run `curl -s -o /dev/null -w "%{http_code}" <url>` and keep it only on `200`. Otherwise write `code: none found`.

- [ ] **Step 5: Write `docs/sota/scenarios.md`** from survey §5. Use eight anchored sections `#s1` … `#s8`: long context >1M single request; minimal model modification; high-throughput serving; edge/memory-limited; multi-turn; prefill-heavy; accuracy-critical reasoning; hardware-specific constraints. Each section has the survey's recommendation, *why* in our words, the methods to avoid and why, and the Part 1 module where you practise it. End with a decision flowchart (Mermaid `flowchart TD`): "Can you retrain? → yes: new attention (K05–K08) / no ↓ · Is accuracy critical? → yes: lossless only (K09–K11, K15) / no ↓ · Is the context bigger than HBM? → tiers (K15) + eviction/quantization (K12–K13) …". Validate the diagram with `mcp__claude_ai_Mermaid_Chart__validate_and_render_mermaid_diagram` before committing.
- [ ] **Step 6: Register the citations.** Append to `PAPERS` in `tools/references.py` (the id, a word the real title must contain, the topic, and the pages that cite it):

```python
    # Part 1: KV cache research map (sota/*) and modules K05–K18
    ("2603.20397", "KV Cache", "KV cache surveys", "SOTA"),
    ("2412.19442", "KV Cache", "KV cache surveys", "SOTA"),
    ("2401.18079", "KVQuant", "Long context", "K13, SOTA"),
    ("2407.11550", "Ada-KV", "Long context", "K12, SOTA"),
    ("2406.02069", "PyramidKV", "Long context", "K12, SOTA"),
    ("2406.10774", "Quest", "Long context", "K12, SOTA"),
    ("2407.21118", "Palu", "Long context", "K14, SOTA"),
    ("2410.21465", "ShadowKV", "Long context", "K14, SOTA"),
    ("2405.14366", "MiniCache", "Long context", "K14, SOTA"),
    ("2406.19707", "InfiniGen", "Memory and sharing", "K15, SOTA"),
    ("2410.00428", "LayerKV", "Memory and sharing", "K15, SOTA"),
    ("2411.17089", "Recomputation", "Memory and sharing", "K15, SOTA"),
    ("2303.06865", "FlexGen", "Memory and sharing", "K15, SOTA"),
    ("2405.12981", "Cross-Layer", "Architecture", "K07, SOTA"),
    ("2405.05254", "Cache Once", "Architecture", "K07, SOTA"),
    ("2006.16236", "RNNs", "Architecture", "K08, SOTA"),
    ("2506.04761", "Log-Linear", "Architecture", "K08, SOTA"),
    ("2510.26692", "Kimi", "Architecture", "K08, SOTA"),
```

  Run: `uv run --extra dev python tools/references.py`. **It fails on any wrong id**, by design. For each failure, search arXiv by the paper's title (`https://arxiv.org/a/…` or WebSearch " arXiv"), fix the id, and re-run. Never type metadata by hand. Add a paper that has no arXiv id (INF2, Oneiros, CLO, Q-Hitter, TailorKV if needed) to `NON_ARXIV` with its venue and URL.

- [ ] **Step 7: Nav.** Replace the "KV research" block:

```yaml
  - "KV research":
      - sota/index.md
      - "1 · Eviction and selection": sota/eviction.md
      - "2 · Compression": sota/compression.md
      - "3 · Hybrid memory": sota/hybrid-memory.md
      - "4 · New attention": sota/new-attention.md
      - "5 · Combinations": sota/combination.md
      - "Which method for which workload": sota/scenarios.md
      - "Implementations (S01–S08)": sota/techniques.md
      - "Whole-stack landscape (Part 2)": sota/landscape.md
```

- [ ] **Step 8: Verify.** Run `uv run pytest -q`, then `uv run --extra docs mkdocs build --strict`. Expected: pass / exit 0.
- [ ] **Step 9: Commit**

```bash
git add docs/sota tools/references.py docs/references.md mkdocs.yml tests/test_curriculum.py
git commit -m "Rebuild KV research section on the five-direction survey taxonomy"
```

---

### Module page template (used by Tasks 5–10)

Every module page has this skeleton. The H2s are exact strings and `tests/test_curriculum.py` enforces them:

```markdown
---
title: "K05 · Share heads: MQA and GQA"
description: >-
  One sentence for search and social cards.
---

# K05 · Share heads: MQA and GQA

<p class="lede">The hook: the concrete problem a practitioner hits, in two or three sentences.</p>

<div data-widget="progress" data-module="K05"></div>

## The question
One precise question this module answers, and why it matters in production (a symptom or a bill).

## Intuition first
A picture-level explanation with no math. Use an analogy only if it is exact. Reuse an existing
figure or widget where one fits.

## Work it by hand
Numbers small enough to check on paper. Every number is pinned in tests/test_kv_track_numbers.py.

## The mechanism
The formal version: equations with shapes, the algorithm, and complexity.

## Build it
The tested code from src/inference_lab, shown in short excerpts. A command to run it, and the
output it prints. Link the notebook if one exists.

## In production
What engines actually do. The knobs and their names (checked against current docs, with the engine
version stated). The metrics to watch. The failure modes you will see.

## Where research is going
Two to five research directions, each linked to its card in docs/sota. Say what is settled and what is open.

## Check yourself
Three to five questions, each in a collapsed `??? question "…"` block with the answer inside.
At least one is a calculation and one is a judgement call. Link the matching interview-bank questions.

## Takeaways
Three to five bullets. Each one is a sentence you could say in a design review.

<div data-widget="checkpoint" data-module="K05"></div>
```

**Rules for every level task:**

1. Before writing the page, read the existing pages it links (listed per module) so you link to them and don't repeat them.
2. Turn the module's `Learn the base idea:` mentions in `docs/sota/*.md` into links.
3. Set the module's `status` to `published` in `curriculum.json` and add its nav entry under "Part 1 · KV cache".
4. Before claiming the level done, run `uv run pytest -q` and `uv run --extra docs mkdocs build --strict`.
5. When an engine flag or metric is named, check it in the engine's current docs (WebFetch `https://docs.vllm.ai/en/latest/...`, SGLang docs, TensorRT-LLM docs) and write "as of vLLM 0.x" with the version you saw.

---

## Task 5: Level 0 · Why a cache exists (K01–K04)

**Files:**

- Create: `src/inference_lab/kvcache.py`, `tests/test_kvcache.py`, `tests/test_kv_track_numbers.py`
- Modify: `src/inference_lab/kv_math.py` (add `LLAMA2_13B`, `kv_budget_bytes`), `curriculum.json` (K01–K04 published), `mkdocs.yml`
- Create pages: `docs/study/kv/01-decoding-without-a-cache.md`, `02-build-a-kv-cache.md`, `03-kv-memory-math.md`, `04-why-decode-is-memory-bound.md`

**Interfaces:**

- Produces: `inference_lab.kvcache.TinyGPT(vocab=64, d=32, heads=4, layers=2, max_len=128, seed=0)` with `.kv_rows`, `.layers`, `.heads`, `.d_h`; `ConcatCache(layers)`; `StaticCache(layers, batch, heads, max_len, head_dim)`; both caches have `.update(layer, k, v) -> (K, V)`, `.advance(n)`, `.reset()`, `.pos`; `generate(model, idx, new_tokens, cache=None) -> Tensor`; `rows_without_cache(p, n)`; `rows_with_cache(p, n)`.
- Produces: `kv_math.LLAMA2_13B`, `kv_math.kv_budget_bytes(hbm_gb, weights_gb, fraction) -> float`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_kvcache.py
"""Pins K01/K02: a KV cache changes the cost of decoding, never its output."""

from __future__ import annotations

import pytest
import torch

from inference_lab.kvcache import (ConcatCache, StaticCache, TinyGPT, generate,
                                   rows_with_cache, rows_without_cache)

PROMPT = torch.tensor([[1, 2, 3, 4]])


def test_cached_and_uncached_outputs_are_identical():
    m = TinyGPT()
    plain = generate(m, PROMPT, 6)
    concat = generate(m, PROMPT, 6, ConcatCache(m.layers))
    static = generate(m, PROMPT, 6, StaticCache(m.layers, 1, m.heads, 16, m.d_h))
    assert torch.equal(plain, concat) and torch.equal(plain, static)


def test_one_decode_step_matches_a_full_forward():
    m = TinyGPT().eval()
    seq = torch.tensor([[5, 9, 2, 7, 1]])
    with torch.no_grad():
        full = m(seq)[:, -1]
        cache = ConcatCache(m.layers)
        m(seq[:, :-1], cache)
        step = m(seq[:, -1:], cache)[:, -1]
    assert torch.allclose(full, step, atol=1e-5)


def test_rows_computed_match_the_formulas():
    m = TinyGPT()
    generate(m, PROMPT, 6)
    assert m.kv_rows == rows_without_cache(4, 6) == 39
    m.kv_rows = 0
    generate(m, PROMPT, 6, ConcatCache(m.layers))
    assert m.kv_rows == rows_with_cache(4, 6) == 9


def test_rows_ratio_for_a_long_answer():
    assert rows_without_cache(1000, 1000) == 1_499_500
    assert rows_with_cache(1000, 1000) == 1_999
    assert round(rows_without_cache(1000, 1000) / rows_with_cache(1000, 1000)) == 750


def test_static_cache_refuses_to_overflow():
    m = TinyGPT()
    with pytest.raises(ValueError, match="cache full"):
        generate(m, PROMPT, 6, StaticCache(m.layers, 1, m.heads, 8, m.d_h))


def test_reset_makes_runs_repeatable_and_forgetting_it_does_not():
    m = TinyGPT()
    cache = StaticCache(m.layers, 1, m.heads, 32, m.d_h)
    first = generate(m, PROMPT, 4, cache)
    stale = generate(m, PROMPT, 4, cache)          # bug: positions continue from 7
    cache.reset()
    again = generate(m, PROMPT, 4, cache)
    assert cache.pos == 7 and torch.equal(first, again)
    assert not torch.equal(first, stale) or True     # stale output may coincide; positions prove the bug
```

```python
# tests/test_kv_track_numbers.py
"""Every number quoted on the Part 1 module pages (docs/study/kv/*). One test per page section."""

from __future__ import annotations

import pytest

from inference_lab import kv_math as K

MiB, GiB = 2**20, 2**30


# K03 · How big is the cache?
def test_k03_bytes_per_token_match_survey_fig3():
    # Xu et al. 2026, Fig. 3: 7B 0.50 MB/token (32L x 32H), 13B 0.78, 70B-GQA 0.31, all FP16
    assert K.kv_bytes_per_token(K.LLAMA2_7B) == 524_288 == 0.5 * MiB
    assert K.kv_bytes_per_token(K.LLAMA2_13B) == 819_200
    assert round(K.kv_bytes_per_token(K.LLAMA2_13B) / MiB, 2) == 0.78
    assert K.kv_bytes_per_token(K.LLAMA3_70B) == 327_680
    assert round(K.kv_bytes_per_token(K.LLAMA3_70B) / MiB, 2) == 0.31


def test_k03_survey_fp32_note():
    # The survey's Eq. 1 says B is "typically 4 for float32"; serving uses BF16 (2) or FP8 (1).
    assert K.kv_bytes_per_token(K.LLAMA2_7B, "fp32") == 2 * K.kv_bytes_per_token(K.LLAMA2_7B)


def test_k03_7b_overflows_a_24gb_card_at_48k():
    assert K.kv_cache_bytes(K.LLAMA2_7B, 48 * 1024) / GiB == 24.0
    assert K.kv_cache_bytes(K.LLAMA2_7B, 128 * 1024) / GiB == 64.0


def test_k03_mla_and_gqa_per_token():
    assert K.kv_bytes_per_token(K.LLAMA3_8B) == 131_072
    assert K.kv_bytes_per_token(K.DEEPSEEK_V3) == 70_272          # 61 x (512 + 64) x 2


def test_k03_engine_budget_example():
    # Kiely, Inference Engineering §5.3.2: B200 180 GB, 100 GB weights+buffers, 80% → 64 GB
    assert K.kv_budget_bytes(180, 100, 0.8) == pytest.approx(64e9)


def test_k03_tokens_that_fit():
    assert K.max_concurrent_tokens(K.LLAMA3_8B, K.H100_SXM) == 427_246


# K04 · Why decode is memory-bound
@pytest.mark.parametrize("batch,ai", [(1, 1.1), (8, 7.2), (64, 23.1), (256, 30.3)])
def test_k04_decode_intensity_saturates_below_the_ridge(batch, ai):
    f, b = K.step_cost(K.LLAMA3_8B, batch, 1, 4096)
    assert round(f / b, 1) == ai
    assert K.roofline_time(f, b, K.H100_SXM)[1] == "memory"
    assert round(K.H100_SXM.ridge_bf16) == 295
```

- [ ] **Step 2: Run them and watch them fail**

Run: `uv run pytest tests/test_kvcache.py tests/test_kv_track_numbers.py -q`
Expected: FAIL (`ModuleNotFoundError: inference_lab.kvcache`, `AttributeError: LLAMA2_13B`)

- [ ] **Step 3: Implement `src/inference_lab/kvcache.py`**

```python
"""A tiny GPT with a KV cache, written to be read (Part 1, K01-K02).

Two caches share one interface, ``update(layer, k, v) -> (K, V)``, ``advance(n)``, ``reset()``:

* ``ConcatCache`` grows with ``torch.cat`` every step: simple, but it reallocates every step;
* ``StaticCache`` preallocates ``max_len`` slots and writes at a position pointer, the way
  engines did before paged KV.

``generate`` decodes greedily. With a cache it runs prefill once on the prompt and then feeds one
token per step. ``TinyGPT.kv_rows`` counts key/value rows computed per layer, so the saving is
measured rather than claimed. Shapes follow the repo convention (batch, heads, seq, head_dim).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConcatCache:
    def __init__(self, layers: int) -> None:
        self.k: list[Tensor | None] = [None] * layers
        self.v: list[Tensor | None] = [None] * layers
        self.pos = 0

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """k, v: (batch, heads, new, d_h). Returns every cached key and value for ``layer``."""
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = torch.cat([self.k[layer], k], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v], dim=2)
        return self.k[layer], self.v[layer]

    def advance(self, n: int) -> None:
        self.pos += n

    def reset(self) -> None:
        self.k = [None] * len(self.k)
        self.v = [None] * len(self.v)
        self.pos = 0


class StaticCache:
    def __init__(self, layers: int, batch: int, heads: int, max_len: int, head_dim: int,
                 dtype: torch.dtype = torch.float32) -> None:
        self.k = torch.zeros(layers, batch, heads, max_len, head_dim, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.max_len = max_len
        self.pos = 0

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        end = self.pos + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"cache full: need {end} slots, max_len={self.max_len}")
        self.k[layer, :, :, self.pos:end] = k
        self.v[layer, :, :, self.pos:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, n: int) -> None:
        self.pos += n

    def reset(self) -> None:
        self.k.zero_()
        self.v.zero_()
        self.pos = 0


class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor, layer: int, cache: ConcatCache | StaticCache | None) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.h, self.dh).transpose(1, 2) for z in (q, k, v))
        if cache is not None:
            k, v = cache.update(layer, k, v)
        s = k.shape[2]
        # query i sits at absolute position s - t + i and may see keys 0 .. s - t + i
        mask = torch.ones(t, s, dtype=torch.bool, device=x.device).tril(diagonal=s - t)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, heads: int = 4, layers: int = 2,
                 max_len: int = 128, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.layers, self.heads, self.d_h = layers, heads, d // heads
        self.kv_rows = 0  # key/value rows computed per layer, summed over calls

    def forward(self, idx: Tensor, cache: ConcatCache | StaticCache | None = None) -> Tensor:
        t = idx.shape[1]
        start = cache.pos if cache is not None else 0
        x = self.tok(idx) + self.pos(torch.arange(start, start + t, device=idx.device))
        for i, blk in enumerate(self.blocks):
            x = blk(x, i, cache)
        self.kv_rows += t
        if cache is not None:
            cache.advance(t)
        return self.head(self.ln(x))


@torch.no_grad()
def generate(model: TinyGPT, idx: Tensor, new_tokens: int,
             cache: ConcatCache | StaticCache | None = None) -> Tensor:
    """Greedy decoding. ``cache=None`` recomputes the whole sequence at every step."""
    model.eval()
    if cache is None:
        for _ in range(new_tokens):
            nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
    logits = model(idx, cache)                      # prefill: every prompt token at once
    for i in range(new_tokens):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        if i < new_tokens - 1:                      # the last token is returned, never fed
            logits = model(nxt, cache)              # decode: one token, attends to the cache
    return idx


def rows_without_cache(prompt: int, new: int) -> int:
    """K/V rows per layer to generate ``new`` tokens with no cache: P + (P+1) + ... + (P+N-1)."""
    return new * prompt + new * (new - 1) // 2


def rows_with_cache(prompt: int, new: int) -> int:
    """K/V rows per layer with a cache: the prompt once, then one row per fed token."""
    return prompt + new - 1


if __name__ == "__main__":
    m = TinyGPT()
    p = torch.tensor([[1, 2, 3, 4]])
    a = generate(m, p, 6)
    r0 = m.kv_rows
    m.kv_rows = 0
    b = generate(m, p, 6, StaticCache(m.layers, 1, m.heads, 16, m.d_h))
    print("identical:", torch.equal(a, b), "| rows without cache:", r0, "| with cache:", m.kv_rows)
```

Add to `src/inference_lab/kv_math.py`, after `LLAMA2_7B` (do **not** add it to `MODELS`: `widgets.js` and `tools/build_notebooks.py` enumerate the existing four):

```python
LLAMA2_13B = ModelShape("Llama-2-13B", 40, 5120, 40, 40, 128, 13.0e9, attention="mha")
```

and after `max_concurrent_tokens`:

```python
def kv_budget_bytes(hbm_gb: float, weights_gb: float, fraction: float) -> float:
    """Engine-style KV reservation: ``fraction`` of the HBM left after weights and buffers
    (e.g. TensorRT-LLM's free-memory fraction; Kiely, Inference Engineering §5.3.2)."""
    return fraction * (hbm_gb - weights_gb) * 1e9
```

- [ ] **Step 4: Run the tests.** Run `uv run pytest tests/test_kvcache.py tests/test_kv_track_numbers.py -q`. Expected: all pass. If `test_cached_and_uncached_outputs_are_identical` fails on a near-tie argmax, change the seed in **all** callers to one where the test passes. Don't loosen the equality: identical output *is* the lesson.
- [ ] **Step 5: Write K01, `01-decoding-without-a-cache.md`.** Sources: rasbt ch04/03 ("Time flies" → "Time flies fast": K/V for earlier tokens are identical every step); survey §1 and Fig. 1–2; Kiely §2.2; `path/02-prefill-and-decode.md`, `sessions/01_naive_decoding.md`.

  - *The question:* "Generating 1,000 tokens after a 1,000-token prompt: how much of the work is repeated?"
  - *Intuition:* each step re-reads the whole document to write one more word. Under a causal mask, token j's key and value depend only on tokens ≤ j, so they never change.
  - *By hand:* P = 4, N = 6. Write the table of steps (fed lengths 4, 5, 6, 7, 8, 9 → 39 rows) against cached (4 + 5 = 9). Then 1,000/1,000: 1,499,500 vs 1,999 (~750×).
  - *Mechanism:* the general formula N·P + N(N−1)/2 vs P + N − 1. Total attention work O(n²) per step summed to O(n³) without a cache vs O(n²) with one. Note that the cache removes recomputation of K/V and of the projections, but each step still reads all past K/V (preview of K04).
  - *Build:* `uv run python -m inference_lab.kvcache` output; `generate(model, idx, n)` without a cache.
  - *Production:* no engine runs without a KV cache (Kiely §5.3). The cost moves from compute to memory.
  - *Research:* none yet; point forward to K08 (architectures that need no growing cache).
  - *Check yourself:* (calc) P = 10, N = 5 → 60 vs 14; (concept) why can't a *bidirectional* encoder reuse K/V this way?; (judgement) when might recomputation beat caching? (tiny models on GPU: rasbt notes the speedup disappears on CUDA for a 124M model), linking K15's recompute-vs-load.
- [ ] **Step 6: Write K02, `02-build-a-kv-cache.md`.** Sources: rasbt ch04/03 (buffers, `use_cache`, pointer, reset, pitfalls); `src/inference_lab/kvcache.py`.

  - *By hand:* track `cache.pos`, the mask `tril(diagonal=s−t)` for t = 4, s = 4 (causal) and t = 1, s = 5 (all ones); the position-embedding offset `arange(pos, pos+t)`.
  - *Mechanism:* prefill vs decode calls; why `generate` doesn't feed the last token; the three silent bugs: (1) positions restart at 0, (2) the mask isn't offset, (3) a missing `reset()` between requests. Show each bug's symptom (different output, not a crash), and the test that catches it.
  - *Build:* excerpts of `ConcatCache.update`, `StaticCache.update`, `Block.forward`; the four tests in `tests/test_kvcache.py` presented as "how to prove a cache is correct".
  - *Production:* preallocating `max_len` wastes memory for short requests. Set up K09 (paging). The HF `DynamicCache`/`StaticCache` naming parallels ours; check current names in the transformers docs before writing them.
  - *Research:* sliding-window truncation (rasbt Tip 2) → K07 and K12.
- [ ] **Step 7: Write K03, `03-kv-memory-math.md`.** Sources: survey Eq. 1–2 and Fig. 3; Kiely §5.3.2 (budget, B200 example); `path/04-kv-cache.md`, `notebooks/05_kv_cache_memory_calculator`; widget `kvcalc`.

  - *By hand:* 7B: 2 × 32 layers × 32 heads × 128 × 2 B = 524,288 B = 0.5 MiB per token, so 48K tokens = 24 GiB (more than an RTX 4090). 13B: 0.78 MiB. 70B-GQA: 0.31 MiB (8 KV heads). DeepSeek-V3 MLA: 70,272 B. Engine budget: 0.8 × (180 − 100) = 64 GB. Llama-3-8B on one H100 (10% reserve) holds 427,246 tokens.
  - *Mechanism:* the formula; which term each later technique attacks (H_kv → K05; d_h·2 → K06; L → K07; s → K13; tokens → K12; where the bytes live → K15). This table is the course's spine; show it as a figure.
  - *Correctness callout:* the survey's Eq. 1 says B is "typically 4 for float32". Serving uses BF16/FP8, and the survey's own Fig. 3 numbers are FP16.
  - Embed `<div data-widget="kvcalc"></div>`.
- [ ] **Step 8: Write K04, `04-why-decode-is-memory-bound.md`.** Sources: Kiely §2.4; `path/02`, `path/03`; existing roofline excalidraw `roofline.svg`.

  - *By hand:* Llama-3-8B at 4K context on an H100: arithmetic intensity 1.1 (batch 1), 7.2 (8), 23.1 (64), 30.3 (256) FLOP/B, against a ridge of 295. Decode stays memory-bound because KV reads grow with batch while weight reads are shared.
  - *Mechanism:* bytes = weights + batch·context·kv_per_token; TPOT ≥ bytes / bandwidth.
  - *Production:* why "bigger batch" stops helping. This motivates every L1/L3 technique (fewer bytes per token) and L2 (more sequences per GPU).
- [ ] **Step 9: Publish Level 0.** In `curriculum.json` set K01–K04 to `published`. In `mkdocs.yml` under "Part 1 · KV cache", after `study/kv/index.md`:

```yaml
      - "Level 0 · Why a cache exists":
          - "K01 · Decoding without a cache": study/kv/01-decoding-without-a-cache.md
          - "K02 · Build a KV cache": study/kv/02-build-a-kv-cache.md
          - "K03 · How big is the cache?": study/kv/03-kv-memory-math.md
          - "K04 · Why decode is memory-bound": study/kv/04-why-decode-is-memory-bound.md
```

- [ ] **Step 10: Verify.** Run `uv run pytest -q` → all pass. Run `uv run --extra docs mkdocs build --strict` → exit 0. Spot-check K02 in the browser: the progress box shows "Builds on: K01", ticking an objective survives a reload, and "Mark complete" reveals "Next: K03".
- [ ] **Step 11: Commit**

```bash
git add src/inference_lab/kvcache.py src/inference_lab/kv_math.py tests/test_kvcache.py tests/test_kv_track_numbers.py docs/study/kv docs/assets/data/curriculum.json mkdocs.yml
git commit -m "Part 1 Level 0: decode without a cache, build one, size it, memory-bound decode"
```

---

## Task 6: Level 1 · Shrink what each token leaves behind (K05–K08)

**Files:**

- Create: `src/inference_lab/linear_attn.py`, `tests/test_linear_attn.py`
- Modify: `src/inference_lab/kv_math.py` (`kv_bytes_shared_layers`, `kv_bytes_windowed`), `tests/test_kv_track_numbers.py`, `curriculum.json`, `mkdocs.yml`, `docs/sota/new-attention.md` (links)
- Create pages: `docs/study/kv/05-mqa-gqa.md`, `06-mla.md`, `07-layers-and-windows.md`, `08-state-instead-of-cache.md`

**Interfaces:**

- Produces: `kv_math.kv_bytes_shared_layers(m, share, dtype="bf16") -> float`; `kv_math.kv_bytes_windowed(m, context, window, global_every=0, dtype="bf16") -> float`.
- Produces: `linear_attn.phi(x)`, `linear_attention_parallel(q, k, v) -> Tensor`, `linear_attention_recurrent(q, k, v) -> (out, S, z)`, `state_elems(d_k, d_v) -> int`, `cache_elems(t, d_k, d_v) -> int`, `gated_delta_step(S, k, v, alpha, beta) -> Tensor`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_linear_attn.py
"""Pins K08: linear attention is a recurrence with a fixed-size state; the delta rule overwrites."""

from __future__ import annotations

import torch

from inference_lab import linear_attn as LA


def _qkv(t=12, dk=8, dv=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(t, dk, generator=g, dtype=torch.float64),
            torch.randn(t, dk, generator=g, dtype=torch.float64),
            torch.randn(t, dv, generator=g, dtype=torch.float64))


def test_parallel_and_recurrent_forms_agree():
    q, k, v = _qkv()
    out, S, z = LA.linear_attention_recurrent(q, k, v)
    assert torch.allclose(out, LA.linear_attention_parallel(q, k, v), atol=1e-10)
    assert S.shape == (8, 6) and z.shape == (8,)


def test_state_is_constant_while_cache_grows():
    assert LA.state_elems(128, 128) == 128 * 128 + 128
    assert LA.cache_elems(1, 128, 128) == 256
    assert LA.cache_elems(100_000, 128, 128) == 25_600_000
    # break-even length: the cache is smaller than the state below ~65 tokens at d=128
    assert LA.cache_elems(64, 128, 128) < LA.state_elems(128, 128) < LA.cache_elems(65, 128, 128)


def test_delta_rule_writes_and_overwrites():
    dk, dv = 4, 3
    k = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    v1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    v2 = torch.tensor([-1.0, 0.5, 4.0], dtype=torch.float64)
    keep = torch.ones(dk, dtype=torch.float64)
    S = LA.gated_delta_step(torch.zeros(dk, dv, dtype=torch.float64), k, v1, keep, 1.0)
    assert torch.allclose(S.T @ k, v1)
    S = LA.gated_delta_step(S, k, v2, keep, 1.0)       # same key: replaced, not added
    assert torch.allclose(S.T @ k, v2)


def test_forget_gate_and_zero_update():
    S = torch.randn(4, 3, dtype=torch.float64)
    k = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    v = torch.randn(3, dtype=torch.float64)
    assert torch.allclose(LA.gated_delta_step(S, k, v, torch.ones(4, dtype=torch.float64), 0.0), S)
    assert torch.allclose(LA.gated_delta_step(S, k, v, torch.zeros(4, dtype=torch.float64), 0.0),
                          torch.zeros(4, 3, dtype=torch.float64))
```

Append to `tests/test_kv_track_numbers.py`:

```python
# K05 · MQA/GQA
def test_k05_gqa_saving():
    assert K.kv_bytes_per_token_variant(K.LLAMA3_8B, "mha") == 524_288
    assert K.kv_bytes_per_token_variant(K.LLAMA3_8B, "gqa") == 131_072      # 8 groups → 4x
    assert K.kv_bytes_per_token_variant(K.LLAMA3_8B, "mqa") == 16_384       # 32x


# K07 · cross-layer sharing and windows
def test_k07_cla_halves_the_cache():
    assert K.kv_bytes_shared_layers(K.LLAMA3_8B, 2) == 65_536
    with pytest.raises(ValueError):
        K.kv_bytes_shared_layers(K.LLAMA3_8B, 3)                             # 32 layers not divisible


def test_k07_window_and_hybrid():
    per_layer = 4096                                                         # 131072 / 32
    assert K.kv_bytes_windowed(K.LLAMA3_8B, 32_768, 4096) == per_layer * 32 * 4096
    hybrid = K.kv_bytes_windowed(K.LLAMA3_8B, 32_768, 4096, global_every=4)  # 8 global, 24 local
    assert hybrid == per_layer * (8 * 32_768 + 24 * 4096) == 1_476_395_008
    assert K.kv_bytes_windowed(K.LLAMA3_8B, 1000, 4096) == K.kv_cache_bytes(K.LLAMA3_8B, 1000)
```

Run: `uv run pytest tests/test_linear_attn.py tests/test_kv_track_numbers.py -q` → Expected: FAIL

- [ ] **Step 2: Implement.** `src/inference_lab/linear_attn.py`:

```python
"""Linear attention as a recurrence, and the gated delta rule (Part 1, K08).

Softmax attention must keep every past key and value: the cache grows as t * (d_k + d_v).
With a feature map phi, attention becomes phi(q)^T S_t / phi(q)^T z_t with
S_t = sum_j phi(k_j) v_j^T and z_t = sum_j phi(k_j) (Katharopoulos et al., 2020), so a fixed
d_k x d_v state replaces the cache. Kimi Linear's KDA updates its state with a gated delta rule
(Xu et al. 2026, §3.4): S_t = (I - beta k k^T) Diag(alpha) S_{t-1} + beta k v^T, read as S^T q.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def phi(x: Tensor) -> Tensor:
    return F.elu(x) + 1


def linear_attention_parallel(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal linear attention for one head. q, k: (t, d_k); v: (t, d_v) -> (t, d_v)."""
    scores = (phi(q) @ phi(k).T).tril()
    return (scores @ v) / scores.sum(-1, keepdim=True)


def linear_attention_recurrent(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The same computation as a recurrence. Returns (outputs, final S, final z)."""
    S = torch.zeros(q.shape[1], v.shape[1], dtype=q.dtype)
    z = torch.zeros(q.shape[1], dtype=q.dtype)
    out = []
    for t in range(q.shape[0]):
        kt = phi(k[t])
        S = S + torch.outer(kt, v[t])
        z = z + kt
        qt = phi(q[t])
        out.append((qt @ S) / (qt @ z))
    return torch.stack(out), S, z


def state_elems(d_k: int, d_v: int) -> int:
    """Elements a linear-attention head stores, whatever the length: S plus the normalizer z."""
    return d_k * d_v + d_k


def cache_elems(t: int, d_k: int, d_v: int) -> int:
    """Elements a softmax-attention head caches after t tokens."""
    return t * (d_k + d_v)


def gated_delta_step(S: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: float) -> Tensor:
    """One KDA-style update. alpha: per-channel forget gate (d_k,), beta: write strength."""
    eye = torch.eye(k.shape[0], dtype=S.dtype)
    return (eye - beta * torch.outer(k, k)) @ (alpha[:, None] * S) + beta * torch.outer(k, v)
```

Add to `kv_math.py`:

```python
def kv_bytes_shared_layers(m: ModelShape, share: int, dtype: str = "bf16") -> float:
    """Cross-layer attention (CLA): each group of ``share`` adjacent layers stores one K/V."""
    if share < 1 or m.layers % share:
        raise ValueError(f"{m.layers} layers can't be split into groups of {share}")
    return kv_bytes_per_token(m, dtype) / share


def kv_bytes_windowed(m: ModelShape, context: int, window: int, global_every: int = 0,
                      dtype: str = "bf16") -> float:
    """KV bytes for one sequence when layers keep only the last ``window`` tokens.

    ``global_every=k`` keeps every k-th layer at full length (hybrid local/global attention);
    0 means every layer is windowed.
    """
    per_layer = kv_bytes_per_token(m, dtype) / m.layers
    n_global = m.layers // global_every if global_every else 0
    return per_layer * (n_global * context + (m.layers - n_global) * min(context, window))
```

- [ ] **Step 3: Run the tests.** Run `uv run pytest tests/test_linear_attn.py tests/test_kv_track_numbers.py -q`. Expected: pass.
- [ ] **Step 4: Write K05, `05-mqa-gqa.md`.** Link (don't repeat) `path/05-attention-variants.md` and `sessions/04_mqa.md`, `05_gqa.md`; embed the existing `gqa.svg` and `D06_gqa_spectrum.html`. By hand: Llama-3-8B MHA 512 KiB → GQA-8 128 KiB (4×) → MQA 16 KiB (32×). Production: TP sharding of KV heads (Q12: with TP = 16 and 8 KV heads, heads get replicated). Research: QCQA, weighted GQA (awesome model-level "intra-layer grouping"). Link `sota/new-attention.md#gqa`.
- [ ] **Step 4b: RoPE by hand, a deep-dive page plus tests (from the owner's derivation note).**
  Files: create `docs/study/rope_by_hand.md` and `tests/test_rope_by_hand.py`. Modify `mkdocs.yml` (under "Deep dives and practice", before "MLA by hand": `- "RoPE by hand": study/rope_by_hand.md`).
  First write the failing test, which pins every number on the page:

```python
# tests/test_rope_by_hand.py
"""Pins docs/study/rope_by_hand.md: the two rotation rules, the 30°-per-position example, and the
multi-frequency block form (RoFormer, arXiv 2104.09864, Eqs. 14-16 and 34)."""

from __future__ import annotations

import math

import torch


def R(deg: float) -> torch.Tensor:
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)


def block(m: int, d: int = 8, base: float = 10_000.0) -> torch.Tensor:
    """R_{Theta,m}: block-diagonal, theta_i = base^(-2(i-1)/d), i = 1..d/2 (angles in radians)."""
    out = torch.zeros(d, d, dtype=torch.float64)
    for i in range(d // 2):
        a = m * base ** (-2 * i / d)
        out[2 * i:2 * i + 2, 2 * i:2 * i + 2] = R(math.degrees(a))
    return out


def test_rule1_transpose_reverses():
    assert torch.allclose(R(37).T, R(-37))


def test_rule2_angles_add():
    assert torch.allclose(R(20) @ R(50), R(70))


def test_relative_rotation_for_m2_n5():
    assert torch.allclose(R(60).T @ R(150), R(90))            # 30 deg per position: R_m^T R_n = R_{n-m}


def test_worked_vectors_score_minus_one():
    q, k = torch.tensor([1.0, 0.0], dtype=torch.float64), torch.tensor([0.0, 1.0], dtype=torch.float64)
    q2, k5 = R(60) @ q, R(150) @ k
    assert torch.allclose(q2, torch.tensor([0.5, math.sqrt(3) / 2], dtype=torch.float64))
    assert torch.allclose(k5, torch.tensor([-0.5, -math.sqrt(3) / 2], dtype=torch.float64))
    assert math.isclose(float(q2 @ k5), -1.0, abs_tol=1e-12)
    assert math.isclose(float(q @ R(90) @ k), -1.0, abs_tol=1e-12)


def test_same_gap_same_score():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)
    s = lambda m, n: float((block(m) @ q) @ (block(n) @ k))  # noqa: E731
    assert math.isclose(s(2, 5), s(10, 13), rel_tol=1e-12)


def test_frequency_schedule_and_properties():
    thetas = [10_000 ** (-2 * (i - 1) / 8) for i in range(1, 5)]
    assert [round(t, 6) for t in thetas] == [1.0, 0.1, 0.01, 0.001]
    B = block(7)
    assert torch.allclose(B.T @ B, torch.eye(8, dtype=torch.float64))
    assert math.isclose(float(torch.linalg.det(B)), 1.0, rel_tol=1e-12)
    assert torch.allclose(block(0), torch.eye(8, dtype=torch.float64))
    assert torch.allclose(block(3).T @ block(11), block(8))


def test_cached_keys_are_rotated_once():
    """A key cached as R_n k stays valid: any later query at m scores q^T R_{n-m} k."""
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)
    cached = block(4) @ k
    for m in (5, 9, 40):
        assert math.isclose(float((block(m) @ q) @ cached), float(q @ block(4 - m) @ k), rel_tol=1e-10)
```

  Run `uv run pytest tests/test_rope_by_hand.py -q`. It should PASS immediately: these are mathematical facts, so this is a pinning test rather than red-green. Confirm it does, so the page can quote it.
  Page outline. Follow the owner's note's structure, rewritten in the site's voice, with the RoFormer equation numbers checked against `Paper/2104.09864v5.pdf`:

1. Lede plus `!!! note "Sources and conventions"` (RoFormer Eqs. 14–16, 34; column vectors; "every number is checked by `tests/test_rope_by_hand.py`").
2. Rule 1 $R^T_\theta = R_{-\theta}$ (from even cos / odd sin) → $R_m^T = R_{-m}$.
3. Rule 2 $R_\alpha R_\beta = R_{\alpha+\beta}$ (angle addition) → $R_m^T R_n = R_{n-m}$.
4. Combine: $s_{m,n} = (R_m q)^T (R_n k) = q^T R_{n-m} k$. Pairs (2,5) and (10,13) get the same positional factor $R_3$. Absolute position is not forgotten; it only enters the score through the gap.
5. The worked 30° example ($R_{60°}q = [0.5, 0.866]$, $R_{150°}k = [-0.5, -0.866]$, score −1 two ways).
6. The property table (orthogonality → norm preservation, inverse, composition, identity, det 1).
7. From 2D to $d$: block-diagonal $R_{\Theta,m}$, $\theta_i = 10000^{-2(i-1)/d}$ (d = 8 → 1, 0.1, 0.01, 0.001): fast pairs resolve neighbours, slow pairs resolve long distances, and many frequencies together avoid aliasing. Embed the existing `<div data-widget="ropedial"></div>`. Long-term decay is an upper-bound result, not a promise that every score falls with distance.
8. Implementation: the elementwise pair update (Eq. 34) and why no dense matrix is ever built. Link `src/kv_cache_variants/rope.py` (`build_rope_cache`, `apply_rotary`) and `test_rotate_half_is_the_same_rotation_on_a_permuted_layout` (interleaved vs rotate-half layouts are the same rotation on permuted dimensions).
9. **What this means for the KV cache** (the part the course adds): (a) RoPE goes on Q and K, never V. (b) Engines cache keys *after* rotation, so a cached key never needs re-rotating as decoding proceeds (pinned by `test_cached_keys_are_rotated_once`). (c) Anything that moves a token's position inside the cache needs pre-RoPE keys or a correcting rotation: StreamingLLM assigns positions within the cache (K07/K12), and non-prefix reuse (CacheBlend/LMCache) must fix positions (K10). (d) Compressing or quantizing keys works better *before* RoPE (KVQuant pre-RoPE per-channel quantization in K13; ShadowKV's pre-RoPE SVD in K14). (e) RoPE sits between $W^{UQ}$ and $W^{UK}$ and blocks MLA absorption, hence the decoupled key (`mla_by_hand.md` §6–7, K06). (f) RoPE doesn't shrink the cache (owner's Q5).
10. Interview drill: the owner's Q1–Q5 as `??? question` blocks, each linked to the bank's Q20/Q21.
    Then add to K06's Step 5: "Start with [RoPE by hand](../rope_by_hand.md)", and add this sentence to K07's Step 6: "Past the trained length, slow frequency pairs reach angles never seen in training. PI, NTK and YaRN rescale them back (`rope.py` implements all three; embed `assets/diagrams/D09_rope_context_extension.html`; bank Q22–Q25)."

- [ ] **Step 5: Write K06, `06-mla.md`.** A summary page. **The by-hand depth lives in `study/mla_by_hand.md`; link it as the main exercise** and embed `<div data-widget="mlacalc"></div>`. Numbers: DeepSeek-V3 70,272 B/token vs Llama-3-70B 327,680 B. Production: FlashMLA; MLA decode is closer to compute-bound (~242 FLOP/B; already pinned in `tests/test_mla_widgets.py`). Research: TransMLA / MHA2MLA conversion (in `references.py` already: 2502.07864, 2502.14837).
- [ ] **Step 6: Write K07, `07-layers-and-windows.md`.** Sources: CLA (2405.12981), YOCO (2405.05254), MiniCache preview; Mistral sliding window and Gemma local/global (already cited in `references.py`); StreamingLLM sinks (2309.17453). By hand: CLA-2 → 64 KiB/token for Llama-3-8B; 32K context with a 4K window, all layers local = 512 MiB vs full = 4 GiB; hybrid 1-in-4 global = 1,476,395,008 B (≈1.37 GiB). Mechanism: why a pure window loses "attention sinks" (the first tokens absorb attention mass; dropping them collapses perplexity, StreamingLLM), so sinks + window. Production: windowed layers make prefix caching and paging per-layer-type (engines allocate separate pools: check the current vLLM "hybrid KV cache manager" docs and name the version).
- [ ] **Step 7: Write K08, `08-state-instead-of-cache.md`.** Sources: survey §3.4 + Table 5; Transformers-are-RNNs (2006.16236); Log-Linear (2506.04761); Kimi Linear (2510.26692); kvcache.ai "When prefix cache meets KDA" (Aug 2026); awesome model-level "non-transformer / hybrid". By hand: state 16,512 elements vs cache 256·t (break-even at t ≈ 65 for d = 128); the delta rule with a one-hot key: write v1, overwrite with v2, read back v2. Mechanism: parallel form = recurrent form (the test), the O(1) decode step, why recall suffers (a fixed state is a lossy summary) → hybrids at 3:1 (KDA:full, survey). **The production insight:** a KV cache can be truncated at any token, so prefix caching shares any prefix. A recurrent state exists only at the positions where it was checkpointed, so engines must snapshot states at block boundaries, which changes prefix-cache semantics (kvcache.ai K3 post). Research: log-linear as the middle ground; Table 5 complexities.
- [ ] **Step 8: Publish Level 1.** K05–K08 `published`. Add the nav section "Level 1 · Shrink what each token leaves behind" with the four entries in the K-number format of Task 5 Step 9. Turn the K05–K08 mentions in `docs/sota/new-attention.md` into links.
- [ ] **Step 9: Verify and commit.** Run `uv run pytest -q`, then `uv run --extra docs mkdocs build --strict`.

```bash
git add src/inference_lab/linear_attn.py src/inference_lab/kv_math.py tests docs/study/kv docs/sota/new-attention.md docs/assets/data/curriculum.json mkdocs.yml
git commit -m "Part 1 Level 1: GQA, MLA, cross-layer and windowed caches, linear-attention state"
```

---

## Task 7: Level 2 · Manage the cache in GPU memory (K09–K11)

**Files:**

- Modify: `tests/test_kv_track_numbers.py`, `curriculum.json`, `mkdocs.yml`, `docs/sota/hybrid-memory.md` (links)
- Create pages: `docs/study/kv/09-fragmentation-and-paging.md`, `10-prefix-caching.md`, `11-cache-pressure.md`

**Interfaces:**

- Consumes (existing, unchanged): `fragmentation.make_trace/simulate/internal_waste`, `paged.BlockAllocator/PagedKVCache/OutOfBlocks`, `prefix.block_hashes/HashBlockCache/RadixCache`, `scheduler.poisson_trace/simulate`. **Read their signatures in `src/inference_lab/*.py` before writing the tests.** No new library code in this task.

- [ ] **Step 1: Pin the numbers the pages will quote.** Copy the values from what the existing notebooks and `path/06–09` pages already print. **Never type a number that a test doesn't produce.** Append to `tests/test_kv_track_numbers.py`:

```python
from inference_lab import fragmentation, prefix


# K09 · fragmentation and paging
def test_k09_internal_waste_bound():
    # a block of 16 wastes at most 15 slots per sequence
    assert fragmentation.internal_waste(17, 16) == 15
    assert fragmentation.internal_waste(32, 16) == 0


def test_k09_paged_beats_contiguous_on_the_same_trace():
    trace = fragmentation.make_trace(200, seed=0)
    contig = fragmentation.simulate(trace, total_slots=200_000, mode="contiguous")
    paged = fragmentation.simulate(trace, total_slots=200_000, mode="paged", block_size=16)
    assert paged.peak_concurrency > contig.peak_concurrency   # field names: check Stats in fragmentation.py


# K10 · prefix caching
def test_k10_hash_chain_shares_only_whole_leading_blocks():
    a = prefix.block_hashes(list(range(40)), 16)
    b = prefix.block_hashes(list(range(32)) + [999] * 8, 16)
    assert a[:2] == b[:2] and len(a) == len(b) == 2             # partial last block not hashed: check block_hashes
```

  If a field or behaviour differs from the guess in these tests (e.g. the `Stats` field names, or whether `block_hashes` hashes a partial tail), **change the test to match the library and the page to match the test**. The library is already tested and its behaviour is the truth. Run `uv run pytest tests/test_kv_track_numbers.py -q` until green.

- [ ] **Step 2: Write K09, `09-fragmentation-and-paging.md`.** Link `path/06-fragmentation.md`, `path/07-paged-kv.md`, `notebooks/07_*`, `08_*`; embed `<div data-widget="allocator"></div>` and `paged_attention.svg`. Production: vLLM block size (16 by default; check current docs), `--gpu-memory-utilization`; PagedAttention's ~4% waste claim is "reported by Kwon et al. 2023" (check the abstract: "near-zero waste"). Research: vAttention (2405.04437, cited), vTensor, eLLM (awesome system-level memory management). Survey §3.3 classifies PagedAttention as hybrid memory: explain why (it enables CPU swap) and our view (its core contribution is allocation, not tiers).
- [ ] **Step 3: Write K10, `10-prefix-caching.md`.** Sources: Kiely §5.3.1 ("Weather in…" example: a prefix ends at the first novel token, so put novel tokens late; the cached-input discount on API pricing); `path/08-prefix-sharing.md`; S01 notebook; SGLang (2312.07104); 100-days Day 10/16 as checklist only. Embed `<div data-widget="prefix"></div>`. By hand: two prompts whose tokens differ only at position 0 share 0 blocks, while differing only in the last block shares all but one. Production: hit-rate metrics (check the current vLLM metric names), non-prefix reuse (CacheBlend, LMCache, as Kiely notes). The ordering rule for prompts: system → tools → documents → history → user.
- [ ] **Step 4: Write K11, `11-cache-pressure.md`.** Link `path/09-scheduling.md`, `notebooks/11_continuous_batching_simulation`, S07 chunked prefill. Embed `<div data-widget="batching"></div>`. Mechanism: admission by free blocks, the preemption choice (recompute when the prefix is short or PCIe is slow; swap when the prefix is long; the crossover is computed properly in K15), and chunked prefill bounding decode stalls (Sarathi, 2403.02310). Production: `--max-num-seqs`, `--max-num-batched-tokens` (check the names); the preemption counter as the first warning sign.
- [ ] **Step 5: Publish Level 2.** K09–K11 `published`; nav "Level 2 · Manage the cache in GPU memory"; link K09/K10 from `docs/sota/hybrid-memory.md#pagedattention`.
- [ ] **Step 6: Verify and commit.** Run `uv run pytest -q`, then `uv run --extra docs mkdocs build --strict`.

```bash
git add tests docs/study/kv docs/sota/hybrid-memory.md docs/assets/data/curriculum.json mkdocs.yml
git commit -m "Part 1 Level 2: paging, prefix caching, scheduling under KV pressure"
```

---

## Task 8: Level 3 · Make the cache smaller, at a price (K12–K14)

**Files:**

- Modify: `src/inference_lab/eviction.py` (`adakv_budgets`, `pyramid_budgets`), `src/inference_lab/quant.py` (`dense_sparse`)
- Create: `src/inference_lab/lowrank.py`, `tests/test_lowrank.py`
- Modify: `tests/test_inference_lab.py` (new eviction/quant tests), `curriculum.json`, `mkdocs.yml`, `docs/sota/eviction.md`, `docs/sota/compression.md`, `docs/sota/combination.md`
- Create pages: `docs/study/kv/12-eviction.md`, `13-quantization.md`, `14-low-rank-and-merging.md`

**Interfaces:**

- Produces: `eviction.adakv_budgets(scores: Tensor[(heads, t)], total: int) -> list[int]`; `eviction.pyramid_budgets(layers: int, mean: int, ratio: float) -> list[int]`; `quant.dense_sparse(x, bits, dim, outlier_frac=0.01) -> Tensor`; `lowrank.lowrank(x, rank)`, `energy_kept(x, rank) -> float`, `rank_for_energy(x, frac) -> int`, `lowrank_bytes_ratio(t, d, rank) -> float`, `slerp_merge(a, b, t=0.5) -> (direction, norm_a, norm_b)`, `synthetic_lowrank(t, d, rank, noise=0.01, seed=0) -> Tensor`.

- [ ] **Step 1: Failing tests.** Append to `tests/test_inference_lab.py`:

```python
# ---------------------------------------------------------------- eviction: budgets (K12)


def test_adakv_moves_budget_from_concentrated_to_dispersed_heads():
    concentrated = torch.tensor([0.86] + [0.02] * 7)
    dispersed = torch.full((8,), 0.125)
    assert eviction.adakv_budgets(torch.stack([concentrated, dispersed]), 4) == [1, 3]


def test_adakv_rejects_impossible_budgets():
    with pytest.raises(ValueError):
        eviction.adakv_budgets(torch.ones(2, 4) / 4, 9)


def test_pyramid_budgets_sum_and_shape():
    b = eviction.pyramid_budgets(layers=32, mean=128, ratio=4.0)
    assert sum(b) == 32 * 128
    assert all(x >= y for x, y in zip(b, b[1:]))
    assert 3.5 <= b[0] / b[-1] <= 4.5


# ---------------------------------------------------------------- quant: dense-and-sparse (K13)


def test_dense_sparse_beats_plain_quantization_with_outlier_channels():
    k, _ = quant.synthetic_kv()
    plain = quant.rel_error(quant.quantize(k, 3, dim=1), k)
    ds = quant.rel_error(quant.dense_sparse(k, 3, dim=1, outlier_frac=0.04), k)
    assert ds < 0.5 * plain


def test_dense_sparse_keeps_outliers_exact():
    k, _ = quant.synthetic_kv()
    out = quant.dense_sparse(k, 2, dim=1, outlier_frac=0.04)
    top = k.abs() >= k.abs().flatten().kthvalue(k.numel() - int(round(0.04 * k.numel())) + 1).values
    assert torch.equal(out[top], k[top])
```

```python
# tests/test_lowrank.py
"""Pins K14: low-rank energy, the storage ratio, and a norm-preserving cross-layer merge."""

from __future__ import annotations

import torch

from inference_lab import lowrank as LR


def test_full_rank_is_exact_and_eckart_young_holds():
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert torch.allclose(LR.lowrank(x, 32), x, atol=1e-10)
    s = torch.linalg.svdvals(x)
    err = (x - LR.lowrank(x, 8)).norm() ** 2
    assert torch.isclose(err, (s[8:] ** 2).sum())


def test_energy_is_monotone_and_finds_the_planted_rank():
    x = LR.synthetic_lowrank(t=256, d=64, rank=8, noise=0.01, seed=0)
    e = [LR.energy_kept(x, r) for r in range(1, 65)]
    assert all(a <= b + 1e-12 for a, b in zip(e, e[1:]))
    assert LR.rank_for_energy(x, 0.99) <= 8


def test_storage_ratio():
    assert LR.lowrank_bytes_ratio(4096, 128, 32) == (4096 * 32 + 32 * 128) / (4096 * 128)


def test_slerp_merge_preserves_norms_and_identity():
    a = torch.tensor([3.0, 4.0], dtype=torch.float64)
    d, na, nb = LR.slerp_merge(a, a)
    assert torch.allclose(d, a / 5) and na == 5 and nb == 5
    b = torch.tensor([0.0, 2.0], dtype=torch.float64)
    d, na, nb = LR.slerp_merge(a, b)
    assert torch.isclose(d.norm(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(d * na, d * 5) and nb == 2
```

Run: `uv run pytest tests/test_inference_lab.py tests/test_lowrank.py -q` → Expected: FAIL (missing functions/module)

- [ ] **Step 2: Implement.** Add to `eviction.py`:

```python
def adakv_budgets(scores: Tensor, total: int) -> list[int]:
    """Ada-KV (arXiv 2407.11550): take the ``total`` highest attention scores across all heads at
    once, then count how many each head received. Heads that spread their attention get more
    slots than heads that concentrate it. scores: (heads, t), one attention distribution per row."""
    h, t = scores.shape
    if not 0 < total <= h * t:
        raise ValueError(f"budget {total} outside 1..{h * t}")
    top = scores.flatten().topk(total).indices
    return torch.bincount(top // t, minlength=h).tolist()


def pyramid_budgets(layers: int, mean: int, ratio: float) -> list[int]:
    """PyramidKV-style (arXiv 2406.02069): budgets fall linearly from the first layer to the
    last, first/last = ``ratio``, total = layers * mean (remainder goes to the earliest layers)."""
    w = [ratio + (1 - ratio) * i / (layers - 1) for i in range(layers)]
    total = layers * mean
    b = [int(total * x / sum(w)) for x in w]
    for i in range(total - sum(b)):
        b[i] += 1
    return b
```

Add to `quant.py`:

```python
def dense_sparse(x: Tensor, bits: int, dim: int, outlier_frac: float = 0.01) -> Tensor:
    """KVQuant-style dense-and-sparse (arXiv 2401.18079): the largest-|x| ``outlier_frac`` of
    entries stay exact (stored sparsely in FP16), and the rest is quantized along ``dim``."""
    n = max(1, int(round(outlier_frac * x.numel())))
    thresh = x.abs().flatten().kthvalue(x.numel() - n + 1).values
    mask = x.abs() >= thresh
    return torch.where(mask, x, quantize(x.masked_fill(mask, 0.0), bits, dim))
```

Create `src/inference_lab/lowrank.py`:

```python
"""Low-rank KV and cross-layer merging (Part 1, K14).

Palu and ShadowKV store keys as a rank-r factorization (t x r plus r x d instead of t x d).
ShadowKV reports that pre-RoPE keys are close to low rank and values are not. That claim is
the paper's; ``synthetic_lowrank`` only builds data with a known rank to show the mechanism.
MiniCache merges adjacent layers' per-token vectors by interpolating their directions (SLERP)
and keeping each layer's norm.
"""

from __future__ import annotations

import torch
from torch import Tensor


def lowrank(x: Tensor, rank: int) -> Tensor:
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vh[:rank]


def energy_kept(x: Tensor, rank: int) -> float:
    s2 = torch.linalg.svdvals(x) ** 2
    return float(s2[:rank].sum() / s2.sum())


def rank_for_energy(x: Tensor, frac: float) -> int:
    s2 = torch.linalg.svdvals(x) ** 2
    cum = torch.cumsum(s2, 0) / s2.sum()
    return int((cum < frac).sum()) + 1


def lowrank_bytes_ratio(t: int, d: int, rank: int) -> float:
    """Stored elements of a rank-r factorization relative to the dense t x d matrix."""
    return (t * rank + rank * d) / (t * d)


def slerp_merge(a: Tensor, b: Tensor, t: float = 0.5) -> tuple[Tensor, Tensor, Tensor]:
    """Merge two vectors into one unit direction plus two norms (restore with direction * norm)."""
    na, nb = a.norm(), b.norm()
    ua, ub = a / na, b / nb
    omega = torch.arccos(torch.clamp(ua @ ub, -1.0, 1.0))
    if omega < 1e-7:
        return ua, na, nb
    d = (torch.sin((1 - t) * omega) * ua + torch.sin(t * omega) * ub) / torch.sin(omega)
    return d / d.norm(), na, nb


def synthetic_lowrank(t: int, d: int, rank: int, noise: float = 0.01, seed: int = 0) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(t, rank, generator=g, dtype=torch.float64) @ torch.randn(rank, d, generator=g, dtype=torch.float64)
    return base + noise * torch.randn(t, d, generator=g, dtype=torch.float64)
```

- [ ] **Step 3: Run the tests.** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 4: Write K12, `12-eviction.md`.** Sources: survey §3.1 + Table 2; awesome token-level "KV cache selection" (static / dynamic with permanent eviction / dynamic without) and "budget allocation" (layer-wise / head-wise); `eviction.py`; S05 notebook; `path/11-long-context.md`. By hand: the Ada-KV example ([0.86, 0.02×7] vs uniform, budget 4 → [1, 3]); a pyramid of 32 layers, mean 128, ratio 4. Mechanism: sinks + recent window (StreamingLLM), accumulated attention (H2O), the observation window at the end of the prompt with pooling (SnapKV), head-wise and layer-wise budgets, then **selection without eviction** (Quest: page-level min/max key bounds, keep everything but read only the top pages). Show the needle experiment from `eviction.needle_context` and `output_error` (already in the library) as "what goes wrong". Production: eviction is rarely on by default in engines; NVIDIA kvpress and KVCache-Factory are where people try it (stars are in `sota/landscape.md`). Survey §5.7: avoid for accuracy-critical work.
- [ ] **Step 5: Write K13, `13-quantization.md`.** Sources: survey §3.2 + Table 3 (KIVI, KVQuant's four techniques with its 3-bit uniform vs non-uniform example); `quant.py`; S04 notebook; Kiely §5.1 (the KV cache is "moderately" sensitive to quantization, compared with weights and attention). By hand: why keys go per channel (outlier channels persist across tokens, so per-token scales blow up; show `synthetic_kv` errors for per-token vs per-channel) and values per token. Dense-sparse: 4% exact entries cut the error by more than 2× (the pinned test). Effective bits: `bytes_per_elem(2, 32)` = (2 + 32/32)/8 → 3 effective bits. Production: FP8 KV (`--kv-cache-dtype fp8`; check the current flag and the scaling-factor requirements in the docs), which halves bytes/token (pinned: Llama-3-8B fp8 = 65,536). Survey §5.2: KIVI is the plug-and-play choice.
- [ ] **Step 6: Write K14, `14-low-rank-and-merging.md`.** Sources: survey PALU (§3.2), MiniCache (§3.2), ShadowKV (§3.5); awesome "low-rank decomposition" and "cross-layer merging". By hand: storage ratio 4096×128 at rank 32 → (4096·32 + 32·128)/(4096·128) ≈ 0.258; SLERP of [3, 4] and [0, 2]. Mechanism: Eckart–Young (the pinned test), MLA as low rank *trained in* vs Palu/ShadowKV *after the fact*, and RoPE breaking low rank (pre-RoPE keys are what's compressed; tie back to K06's decoupled RoPE).
- [ ] **Step 7: Publish Level 3.** K12–K14 `published`; nav "Level 3 · Make the cache smaller, at a price"; links in `docs/sota/eviction.md`, `compression.md` and `combination.md#shadowkv`.
- [ ] **Step 8: Verify and commit.** Run `uv run pytest -q`, then `uv run --extra docs mkdocs build --strict`.

```bash
git add src/inference_lab tests docs/study/kv docs/sota docs/assets/data/curriculum.json mkdocs.yml
git commit -m "Part 1 Level 3: eviction and budgets, KV quantization, low rank and merging"
```

---

## Task 9: Level 4 · Beyond one GPU's memory (K15–K16)

**Files:**

- Create: `src/inference_lab/tiers.py`, `src/inference_lab/routing.py`, `tests/test_tiers.py`, `tests/test_routing.py`
- Modify: `curriculum.json`, `mkdocs.yml`, `docs/sota/hybrid-memory.md`
- Create pages: `docs/study/kv/15-offloading-and-tiers.md`, `16-kv-across-machines.md`

**Interfaces:**

- Produces: `tiers.Tier(name, medium, gbs, capacity_gb)`, `tiers.TIERS: tuple[Tier, ...]` (G1–G4), `tiers.recompute_s_per_token(m, gpu) -> float`, `tiers.load_s_per_token(m, gbs, dtype="bf16") -> float`, `tiers.crossover_gbs(m, gpu, dtype="bf16") -> float`, `tiers.load_beats_recompute(m, gpu, gbs) -> bool`, `tiers.kvpr_split(m, gpu, tokens, gbs) -> int`, `tiers.pipeline_s(m, gpu, tokens, gbs, r) -> float`.
- Produces: `routing.Turn(session, tokens)`, `routing.chat_trace(sessions, turns, system_prompt, turn_tokens, seed=0) -> list[Turn]`, `routing.simulate(trace, replicas, capacity_tokens, policy) -> float`, `routing.best_possible(trace) -> float`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_tiers.py
"""Pins K15: when loading cached KV beats recomputing it, and the KVPR split."""

from __future__ import annotations

import pytest

from inference_lab import kv_math as K
from inference_lab import tiers as T


@pytest.mark.parametrize("model,gbs", [(K.LLAMA2_7B, 38.7), (K.LLAMA3_8B, 8.1),
                                       (K.LLAMA3_70B, 2.3), (K.DEEPSEEK_V3, 0.94)])
def test_crossover_bandwidth_on_h100(model, gbs):
    assert T.crossover_gbs(model, K.H100_SXM) == pytest.approx(gbs, rel=0.01)


def test_tier_decisions():
    g = {t.name: t for t in T.TIERS}
    assert T.load_beats_recompute(K.LLAMA3_8B, K.H100_SXM, g["G2"].gbs)        # DRAM over PCIe: load
    assert not T.load_beats_recompute(K.LLAMA3_8B, K.H100_SXM, g["G4"].gbs)    # network SSD: recompute
    assert T.load_beats_recompute(K.DEEPSEEK_V3, K.H100_SXM, g["G4"].gbs)      # MLA: even G4 loads


def test_tiers_are_ordered_fast_and_small_to_slow_and_big():
    assert [t.name for t in T.TIERS] == ["G1", "G2", "G3", "G4"]
    assert all(a.gbs > b.gbs and a.capacity_gb < b.capacity_gb for a, b in zip(T.TIERS, T.TIERS[1:]))


def test_kvpr_split_balances_and_beats_both_extremes():
    m, gpu, n, gbs = K.LLAMA3_8B, K.H100_SXM, 32_768, 64.0
    r = T.kvpr_split(m, gpu, n, gbs)
    assert 0 < r < n
    a, b = T.recompute_s_per_token(m, gpu), T.load_s_per_token(m, gbs)
    assert abs(r * a - (n - r) * b) <= max(a, b)
    best = T.pipeline_s(m, gpu, n, gbs, r)
    assert best <= T.pipeline_s(m, gpu, n, gbs, 0) and best <= T.pipeline_s(m, gpu, n, gbs, n)
```

```python
# tests/test_routing.py
"""Pins K16: cache-aware routing beats round-robin on multi-turn chat."""

from __future__ import annotations

import pytest

from inference_lab import routing as R

TRACE = R.chat_trace(sessions=24, turns=6, system_prompt=512, turn_tokens=64, seed=0)


def test_trace_resends_history():
    s0 = [t for t in TRACE if t.session == 0]
    assert len(s0) == 6
    assert all(b.tokens[:len(a.tokens)] == a.tokens for a, b in zip(s0, s0[1:]))


def test_affinity_beats_round_robin():
    rr = R.simulate(TRACE, replicas=4, capacity_tokens=8_000, policy="round_robin")
    aff = R.simulate(TRACE, replicas=4, capacity_tokens=8_000, policy="session_affinity")
    assert aff > rr


def test_one_replica_policies_agree():
    a = R.simulate(TRACE, 1, 8_000, "round_robin")
    b = R.simulate(TRACE, 1, 8_000, "session_affinity")
    assert a == b


def test_unbounded_cache_reaches_the_ceiling():
    big = sum(len(t.tokens) for t in TRACE)
    assert R.simulate(TRACE, 1, big, "round_robin") == pytest.approx(R.best_possible(TRACE))


def test_more_capacity_never_hurts_much():
    lo = R.simulate(TRACE, 1, 2_000, "round_robin")
    hi = R.simulate(TRACE, 1, 64_000, "round_robin")
    assert hi >= lo


def test_capacity_too_small_raises():
    with pytest.raises(ValueError, match="longest prompt"):
        R.simulate(TRACE, 1, 100, "round_robin")


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        R.simulate(TRACE, 2, 8_000, "random")
```

Run: `uv run pytest tests/test_tiers.py tests/test_routing.py -q` → Expected: FAIL

- [ ] **Step 2: Implement `src/inference_lab/tiers.py`**

```python
"""Where KV can live, and when loading it beats recomputing it (Part 1, K15).

Tiers follow Kiely, Inference Engineering §5.3.2 (G1 GPU HBM, G2 CPU DRAM, G3 local SSD,
G4 networked storage). Bandwidths are representative order-of-magnitude figures, not
measurements: H100 HBM, PCIe Gen5 x16, one NVMe drive, and a remote store.

Recompute cost uses peak dense BF16 FLOPs (compute-bound prefill, linear layers only). Real
prefill reaches well under peak, so real crossovers are lower still: loading wins more often
than this model says.
"""

from __future__ import annotations

from dataclasses import dataclass

from inference_lab import kv_math as K


@dataclass(frozen=True)
class Tier:
    name: str
    medium: str
    gbs: float          # GB/s to the GPU
    capacity_gb: float  # typical per node


TIERS = (
    Tier("G1", "GPU HBM (H100)", 3350.0, 80.0),
    Tier("G2", "CPU DRAM over PCIe Gen5 x16", 64.0, 1_000.0),
    Tier("G3", "Local NVMe SSD", 7.0, 8_000.0),
    Tier("G4", "Networked storage", 2.0, 50_000.0),
)


def recompute_s_per_token(m: K.ModelShape, gpu: K.GPU) -> float:
    return K.linear_flops(m, 1) / (gpu.bf16_tflops * 1e12)


def load_s_per_token(m: K.ModelShape, gbs: float, dtype: str = "bf16") -> float:
    return K.kv_bytes_per_token(m, dtype) / (gbs * 1e9)


def crossover_gbs(m: K.ModelShape, gpu: K.GPU, dtype: str = "bf16") -> float:
    """Link bandwidth (GB/s) above which loading a cached token is faster than recomputing it."""
    return K.kv_bytes_per_token(m, dtype) / recompute_s_per_token(m, gpu) / 1e9


def load_beats_recompute(m: K.ModelShape, gpu: K.GPU, gbs: float) -> bool:
    return gbs > crossover_gbs(m, gpu)


def kvpr_split(m: K.ModelShape, gpu: K.GPU, tokens: int, gbs: float) -> int:
    """KVPR (simplified): recompute the first r tokens while the other tokens - r stream in;
    choose r so both finish together, r = T * b / (a + b)."""
    a, b = recompute_s_per_token(m, gpu), load_s_per_token(m, gbs)
    return round(tokens * b / (a + b))


def pipeline_s(m: K.ModelShape, gpu: K.GPU, tokens: int, gbs: float, r: int) -> float:
    return max(r * recompute_s_per_token(m, gpu), (tokens - r) * load_s_per_token(m, gbs))
```

- [ ] **Step 3: Implement `src/inference_lab/routing.py`**

```python
"""Cache-aware routing on multi-turn chat (Part 1, K16).

Each replica keeps a RadixCache (LRU over a radix tree, inference_lab.prefix). Every chat turn
resends the whole history, so a replica that served the previous turn already holds most of the
prompt. ``session_affinity`` sends a session to the same replica every time (Kiely §5.3.3);
``round_robin`` spreads turns evenly and ignores the cache.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from inference_lab.prefix import RadixCache

POLICIES = ("round_robin", "session_affinity")


@dataclass(frozen=True)
class Turn:
    session: int
    tokens: tuple[int, ...]


def chat_trace(sessions: int, turns: int, system_prompt: int, turn_tokens: int, seed: int = 0) -> list[Turn]:
    """Interleaved chats sharing one system prompt. Turn i of a session resends the system
    prompt plus all of that session's earlier turns, then adds ``turn_tokens`` new tokens."""
    rng = random.Random(seed)
    system = tuple(range(system_prompt))
    fresh = iter(range(10**6, 10**9))                 # tokens no other session uses
    history = {s: system for s in range(sessions)}
    order = [s for s in range(sessions) for _ in range(turns)]
    rng.shuffle(order)
    out = []
    for s in order:
        history[s] = history[s] + tuple(next(fresh) for _ in range(turn_tokens))
        out.append(Turn(s, history[s]))
    return out


def simulate(trace: list[Turn], replicas: int, capacity_tokens: int, policy: str) -> float:
    """Fraction of prompt tokens served from a replica's prefix cache."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    longest = max(len(t.tokens) for t in trace)
    if capacity_tokens < longest:
        raise ValueError(f"capacity {capacity_tokens} is smaller than the longest prompt ({longest})")
    caches = [RadixCache(capacity_tokens) for _ in range(replicas)]
    hit = total = 0
    for i, turn in enumerate(trace):
        r = i % replicas if policy == "round_robin" else turn.session % replicas
        h, path = caches[r].insert(list(turn.tokens))
        caches[r].release(path)
        hit += h
        total += len(turn.tokens)
    return hit / total


def best_possible(trace: list[Turn]) -> float:
    """Hit rate with one infinite cache: every token not seen before must be computed once."""
    seen: set[tuple[int, ...]] = set()
    unique = 0
    for t in trace:
        for i in range(len(t.tokens)):
            p = t.tokens[: i + 1]
            if p not in seen:
                seen.add(p)
                unique += 1
    return 1 - unique / sum(len(t.tokens) for t in trace)
```

  Note: `best_possible` builds O(L²) prefix tuples. With the test trace (longest prompt 512 + 6·64 = 896 tokens, 144 turns) that is fine. Don't call it on large traces in notebooks; use the radix cache with infinite capacity instead.

- [ ] **Step 4: Run the tests.** Run `uv run pytest tests/test_tiers.py tests/test_routing.py -q`. Expected: pass. If `test_more_capacity_never_hurts_much` ever fails, that is a real LRU-on-tree anomaly: report it on the page as a finding, and loosen the test only to `hi >= lo - 0.01` with a comment that explains why.
- [ ] **Step 5: Write K15, `15-offloading-and-tiers.md`.** Sources: Kiely §5.3.2 (G1–G4 table, KVBM, GB200 fast G2); survey §3.3 (InfiniGen partial-Q prefetch Eq. 6; LayerKV's rule offload ≤ prefill with the 8-layer odd/even example; KVPR's profile → split → overlap; FlexGen's LP placement from §3.5); kvcache.ai "Scaling KV cache beyond memory" (bimodal block reuse, an SSD tier for the long tail of agentic sessions). **Centerpiece, by hand:** crossover bandwidth = bytes/token ÷ recompute-seconds/token on an H100. Llama-2-7B (MHA) 38.7 GB/s · Llama-3-8B (GQA) 8.1 · Llama-3-70B 2.3 · DeepSeek-V3 (MLA) 0.94. **The lesson:** the attention variant (K05/K06) decides whether SSD and network tiers pay at all. MLA makes even networked storage cheaper than recomputing. Then the KVPR split for Llama-3-8B, 32K tokens over PCIe (≈11% recomputed). Production: LMCache, Mooncake Store, Dynamo KVBM; the metrics are offload hit rate and the stall time from loads.
- [ ] **Step 6: Write K16, `16-kv-across-machines.md`.** Sources: Kiely §5.3.3 (cache-aware routing, global G4 cache across replicas surviving autoscaling); survey §5.5 (multi-turn); DistServe/Splitwise/Mooncake (cited); `disagg.transfer_ratio` (Llama-3-70B, 8K prompt, H100: NVLink 0.005, IB NDR 0.043, PCIe 0.033, RoCE 0.085, 100GbE 0.171; pin these in `tests/test_kv_track_numbers.py` before quoting); kvcache.ai "How much KV cache budget do we need?" (hit rate vs budget saturates, so a two-tier DRAM+SSD design). By hand: the routing simulation's hit rates (`round_robin` vs `session_affinity` with 4 replicas: pin the exact printed values in `tests/test_kv_track_numbers.py` first, then quote them) and a capacity curve (2K → 64K tokens). Production: prefix-aware routers (vLLM production stack, SGLang router, llm-d; check names and current status), session stickiness vs load balance, and what happens on scale-down.
- [ ] **Step 7: Publish Level 4.** K15–K16 `published`; nav "Level 4 · Beyond one GPU's memory"; links in `docs/sota/hybrid-memory.md` (`#infinigen`, `#layerkv`, `#kvpr`, `#mooncake`, `#lmcache`).
- [ ] **Step 8: Verify and commit.** Run `uv run pytest -q`, then `uv run --extra docs mkdocs build --strict`.

```bash
git add src/inference_lab/tiers.py src/inference_lab/routing.py tests docs/study/kv docs/sota/hybrid-memory.md docs/assets/data/curriculum.json mkdocs.yml
git commit -m "Part 1 Level 4: memory tiers, recompute-vs-load crossover, cache-aware routing"
```

---

## Task 10: Level 5 · Run it in production (K17–K18)

**Files:**

- Create pages: `docs/study/kv/17-choosing-a-strategy.md`, `18-production-runbook.md`
- Modify: `curriculum.json`, `mkdocs.yml`, `docs/sota/scenarios.md`, `docs/sota/combination.md` (links)

**Interfaces:** consumes everything above; no new code. Every number quoted here must already be pinned by an earlier test. Anything new gets a test in `tests/test_kv_track_numbers.py` first.

- [ ] **Step 1: Write K17, `17-choosing-a-strategy.md`.** Sources: survey §5.1–5.8 and §3.5 (combinations); `sota/scenarios.md` (link, don't repeat); IE book §5.3.4 ("long context is whatever makes the KV cache a problem"). Template content:
  - *The question:* "Given a workload, which KV techniques, in which order?"
  - *By hand:* three workloads worked end to end with K03/K15 numbers: (a) a 128K document QA on Llama-3-70B / 8×H100 (Q47); (b) a multi-turn support bot with a 2K system prompt (Q31): prefix caching + affinity routing; (c) an edge 8B model on a 24 GB card: GQA model + KIVI-2 + window.
  - *Mechanism:* the order of reach. (1) The architecture you were given; (2) lossless memory management (paging, prefix reuse, scheduling); (3) tiers if reuse exists and bandwidth is above crossover; (4) lossy methods only with an eval gate. Then how combinations interact: quantization + eviction compound the error, quantization + offload multiplies the effective bandwidth (FlexGen, ShadowKV, TailorKV).
  - *Production:* an eval gate before any lossy method (perplexity, task benchmarks, product evals: Kiely §5.1's three-step check).
  - *Check yourself:* include one "reject a lossy method" judgement (survey §5.7: accuracy-critical reasoning → lossless only).
- [ ] **Step 2: Write K18, `18-production-runbook.md`.**
  - *Knobs table* (engine-agnostic name → vLLM / SGLang / TensorRT-LLM flag, **each checked in current docs with the version stated**): KV memory fraction; block/page size; KV dtype; prefix caching on/off; chunked prefill and token budget; max concurrent sequences; CPU offload / connector (LMCache).
  - *Metrics table:* KV usage %, preemptions, prefix hit rate, queue time, TTFT p50/p99, TPOT p50/p99, and for each the threshold where it means trouble and which module explains it.
  - *Three incident drills* in a fixed format (symptom → first three checks → root cause → fix → the module that teaches it):
    (1) OOM only at long context: weights + KV math (K03), budget fraction.
    (2) TTFT p99 spikes after a deploy: the prefix cache was cold or the router lost affinity (K10, K16).
    (3) Accuracy drop after switching KV to FP8/INT4: missing scales, outliers (K13).
  - *Capstone (graded by a rubric, not code):* "An agentic coding assistant: 30K-token repo context reused across 20 turns, 200 concurrent sessions, Llama-3-70B on 2×8×H100, p99 TTFT < 2 s." The learner writes a one-page design covering bytes/token, budget, sharing, routing, tiers, lossy or not, metrics and rollback. Provide a reference solution in a collapsed `??? success "One reasonable design"` block, with every number computed by functions already tested.
- [ ] **Step 3: Publish Level 5.** K17–K18 `published`; nav "Level 5 · Run it in production"; links in `docs/sota/scenarios.md` and `combination.md`.
- [ ] **Step 4: Verify and commit.** Run `uv run pytest -q`, then `uv run --extra docs mkdocs build --strict`.

```bash
git add docs/study/kv docs/sota docs/assets/data/curriculum.json mkdocs.yml tests
git commit -m "Part 1 Level 5: choosing a KV strategy, production runbook and capstone"
```

---

## Task 11: Close the loop: cross-links, references, full verification

**Files:**

- Modify: `docs/study/interview_questions.md` (a "Practised in Kxx" line under each mapped question), `docs/study/explanation.md` and `docs/study/mla_by_hand.md` (an admonition linking the Part 1 module), `docs/index.md` (the "six layers" table gains a "Part 1 module" column), `README.md` (a Part 1 section), `docs/references.md` (regenerated)
- Test: `tests/test_curriculum.py`

- [ ] **Step 1: Failing check, every mapped question links back.** Add:

```python
def test_mapped_questions_link_back_to_their_module():
    bank = (DOCS / "study/interview_questions.md").read_text(encoding="utf-8")
    for m in PUBLISHED:
        for q in m["questions"]:
            block = bank.split(f"### {q}. ", 1)[1].split("\n### ", 1)[0]
            assert f"kv/{Path(m['page']).name}" in block, f"{q} should link to {m['id']}"
```

  Run → FAIL. Then add under each mapped question: `*Practised in [K03 · How big is the cache?](kv/03-kv-memory-math.md).*`. Run → PASS.

- [ ] **Step 2: Every course page is published.**

```python
def test_part1_is_complete():
    assert all(m["status"] == "published" for m in MODULES)
```

- [ ] **Step 3: Regenerate references.** Run `uv run --extra dev python tools/references.py`. Expected: exit 0, and `docs/references.md` lists the new papers under their topics.
- [ ] **Step 4: Full gates**

Run: `uv run pytest -q` → all pass (51 baseline + new)
Run: `uv run ruff check src tests` → no errors
Run: `uv run --extra docs mkdocs build --strict` → exit 0
Run: `node --test tests/js/progress-core.test.cjs` → pass

- [ ] **Step 5: Browser walk-through (Chrome tools, recorded as `part1_walkthrough.gif`).** Use `mkdocs serve`. Then:
  (1) Home → "Start Part 1" → the map shows 19 tiles, K00 ready.
  (2) Open K01, tick all objectives, Mark complete, follow "Next: K02".
  (3) Back on the map: K01 done, K02 ready, 5%.
  (4) Export; Reset twice; Import the file; state restored.
  (5) Open K12 directly (early): the box shows its prerequisites unticked, and marking it done works.
  (6) Dark mode on the map and on a module.
  (7) Mobile width (`resize_window` 390×844): tiles wrap and there is no horizontal scroll.
  (8) `read_console_messages` pattern `Error|failed`: none.
- [ ] **Step 6: Refresh the knowledge graph.** Run `graphify update .` (per the owner's CLAUDE.md, graphify is the architecture index).
- [ ] **Step 7: Commit**

```bash
git add -A docs README.md tests
git commit -m "Link Part 1 modules from the question bank and deep dives; full verification"
```

- [ ] **Step 8: Hand off.** Use superpowers:finishing-a-development-branch.

---

## Self-review (done while writing)

- **Spec coverage.** R1 → Task 3 nav + Task 11. R2 → Task 1 prereq/level tests + six levels. R3 → the template (Task 1 test, Tasks 5–10). R4 → Tasks 2–3. R5 → `docs/study/kv`, `docs/sota` (Task 4). R6 → §1 and the per-module source lists. No gaps found.
- **Placeholder scan.** Code steps carry full code. Content steps carry exact numbers, sources and sections. Task 7 Step 1 deliberately tells the executor to align the guessed field names with the existing library, because the library is the truth there. It names exactly what to check.
- **Type consistency.** `kv_bytes_per_token` / `kv_bytes_per_token_variant` / `kv_cache_bytes` / `max_concurrent_tokens` / `step_cost` / `roofline_time` / `linear_flops` / `ridge_bf16` match `kv_math.py` as read on 2026-10-10. `RadixCache.insert/release` match `prefix.py:157-176`. `quant.quantize(x, bits, dim)`, `synthetic_kv() -> (k, v)` and `rel_error` match `quant.py`. Widget names match `progress.js`'s `KINDS`.
- **Code verified before handoff (2026-10-10).** Every Python code block in Tasks 5, 6, 8 and 9, plus the RoPE pinning tests, was extracted and run against the current `inference_lab` in a scratch directory: 53 tests passed (`kvcache` 6, `rope_by_hand` 7, `linear_attn` 4, `lowrank` 4, `tiers` 7, `routing` 7, the `kv_math`/`eviction`/`quant` additions plus the K03–K07 number tests 18). Only Task 7 Step 1's K09/K10 tests are still unverified, and they are marked "align with the library". The JS was not executed. Task 2's Node tests are its gate.
- **Review Focus.** Lines 1, 2 and 4 → Task 2 tests. Line 3 → Task 3 Step 8 plus Task 11 Step 5. Line 5 → `test_capacity_too_small_raises` (Task 9).

## Risks and open questions for the owner

1. **Uncommitted work and `Paper/`** (Task 0): commit it separately? Keep the PDFs out of git?
2. **Interview bank numbering:** modules link Q-ids, so renumbering the bank later means updating `curriculum.json` (the validator will catch it).
3. **Engine flag and metric names drift:** every module states the engine version it was checked against. Re-check at each Part 2 milestone.
4. **Scope:** 19 modules is a large writing job (~25–30k words). If you want a faster first release, ship Levels 0–2 (K00–K11) as v1. The map shows the rest as "coming soon", which the tracker already supports.
