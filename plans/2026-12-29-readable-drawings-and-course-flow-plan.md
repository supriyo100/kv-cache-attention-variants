# Readable drawings and course flow: implementation plan (navigation and pilot)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkboxes.

**Goal:** Put Back, Next and a clickable strip on every lesson, fix the course order, and finish K03, K05
and K06 with readable drawings and opening animations, ready for the user's review.

**Architecture:** A new MkDocs hook builds the course bar and the template prints it above the content. The
existing Excalidraw exporter gets a layout module that rebuilds each section at 720 px. Clips are Manim
scenes rendered by the existing `render.py`.

**Tech stack:** MkDocs Material, Python hooks, plain CSS/JS, Node + playwright-core, Manim, pytest.

**Spec:** `plans/2026-12-29-readable-drawings-and-course-flow-design.md`

**Scope:** stages 1 and 2 of the spec. Stages 3 to 5 get their own plan after the user reviews the pilot,
because the review decides the layout rules they use.

## Global constraints

- No page address changes. No `git push`. Drawing wording and numbers do not change.
- Panel width at most 760 px; text at least 14 px; phone minimum width 560 px.
- Clips: 15 to 20 s, at most 1.5 MB, VP9 webm plus PNG poster, numbers from `inference_lab`, no LaTeX.
- Bar targets are at least 44 px high.

## Review focus

1. First and last pages: the hub has no Back lesson, K18's Next leaves Part 1. Links must still be right.
2. The metrics page is in the menu but is not a numbered lesson: it needs a bar with no wrong "current" cell.
3. Saved progress from before the change, with K00 done, must still count.
4. A reader without JavaScript still gets Back, Next and the strip.
5. A heading reached through a contents link must not hide under the bar.

---

### Task 1: Course order

**Files:** `docs/assets/data/curriculum.json`, `mkdocs.yml`, `docs/study/kv/index.md`,
`docs/study/kv/00-attention-and-transformers.md`, `docs/study/kv/metrics.md`, `overrides/home.html`,
`tests/test_curriculum.py`

**Produces:** K00 with `"kind": "primer"`, page `study/kv/00-attention-and-transformers.md`.

- [ ] Change the tests: `test_k00_is_the_primer_not_the_hub` (K00's page is not `index.md`, kind is `primer`,
  the page mounts progress and checkpoint, `index.md` mounts neither) and
  `test_nav_puts_metrics_between_k04_and_k05`. Run; expect both to fail.
- [ ] Update the data, menu and pages. Run `pytest -q`; expect all to pass.

### Task 2: Course bar

**Files:** create `hooks/course_nav.py`, `docs/assets/stylesheets/course-nav.css`,
`tests/test_course_nav.py`; modify `mkdocs.yml`, `overrides/main.html`, `hooks/embeds.py` (drop
`_step_header`), `docs/assets/stylesheets/ie.css`, `docs/assets/javascripts/progress.js`

**Produces:** `course_nav.render_bar(items, current, prev, nxt) -> str`, where `items` is a list of
`{"id", "title", "url", "group"}`, `current` is an id or `None`, `prev`/`nxt` are `(label, title, url)` or
`None`; `on_page_context` sets `context["course_bar"]`.

- [ ] Tests: 19 cells in Part 1 and 12 in Part 2; one `aria-current="page"`, none for metrics; Back/Next match
  the menu order; `None` renders no link. Run; expect failure.
- [ ] Implement. Finished cells are filled by `progress.js` from saved progress.
- [ ] Build strictly and check in a browser.

### Task 3: Two faults

- [ ] Test: no Markdown page has an inline SVG `<a href=` with a relative address (use `xlink:href`; the theme
  assigns `href`, which SVG links do not allow). Test: no built contents list has `\(`.
- [ ] Fix both, build, confirm in the browser console.

### Task 4: Drawing layout

**Files:** create `tools/excalidraw_export/layout.mjs`, `tools/excalidraw_export/layouts.json`,
`tests/js/excalidraw-layout.test.cjs`; modify `export.mjs`, `hooks/embeds.py`, `story.css`,
`tests/test_embeds.py`

**Produces:** `layoutSection(elements, {width, minFont, measure, hints}) -> {elements, problems}`;
`panels.json` entries `{n, file, title, width, height, minFont}`; a `.xpanel` figure with links to its
neighbours.

- [ ] Tests for heading styles, box ownership, chain wrapping, label wrapping, arrow ends, and one for each
  check in the spec (wide, small, lost label, overlap, loose arrow).
- [ ] Implement, then cut `vram_budget_a100`, `mqa`, `gqa`, `mla`. Look at every panel beside its source.

### Task 5: Three technique clips and the K03 opener

**Files:** create `tools/manim/{mqa_share,gqa_groups,mla_latent,cache_growth}.py`; modify `render.py`,
`tests/test_manim_assets.py`

- [ ] Add names to the tests; expect failure. Write, preview stills, render, look at frames.

### Task 6: K03, K05 and K06 pages

- [ ] Clip after the opening sentence; each chosen panel beside its paragraph; big sheets removed from these
  three pages. Full suite, strict build, then Chrome at 375, 768, 1366 and 1920 px, light and dark.
- [ ] Stop. Hand the preview to the user.
