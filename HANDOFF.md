# Handoff

Written 2026-12-28 for whoever picks this up in a new session. Updated 2026-12-29.

## Readable drawings and course flow (branch `feat/readable-drawings-and-flow`)

**Live since commit `df603b5`:** the course bar and K05, with the shared parts it needs. **Everything else below
is done but not committed or pushed**; it waits for the user's go-ahead. Pushing to `main` deploys the site.
Design and plan: `plans/2026-12-29-readable-drawings-and-course-flow-*.md`.

- **Course bar** on every lesson and Part 2 step: Back, Next, progress strip, lesson list
  (`hooks/course_nav.py`, `course-nav.css`). K00 is the first lesson; metrics follows K04.
- **All 19 drawings cut into sketches** from the `.excalidraw` files, 720 px wide with text at 13 px or more:
  `tools/excalidraw_export/layout.cjs`, hints per section in `layouts.json` (documented at the top of `export.mjs`).
- **Lessons** show single sketches beside the paragraph they explain (`{ .xpanel }`), never a whole sheet.
- **Reference and session pages** keep the `{ .excalidraw }` marker. It now gives the drawing's sketches in order,
  one open at a time with Back and Next, and the whole sheet folded away below. `#sheet-<name>@<n>` links open the
  matching sketch; `#sheet-<name>-<NN>` names one directly. The gallery shows each drawing's first sketch.
- Sketches are inlined, not `<img>`: an image cannot load the shared fonts, and the typed tables lose their columns.
- **An animation opens every lesson and every Part 2 step** (`OPENERS` in `tests/test_manim_assets.py`). New clips:
  `cache_growth`, `mla_latent`, `attention_read`, `window_layers`, `state_vs_cache`, `lowrank_merge`, `tier_ladder`,
  `kv_transfer`, `strategy_picker`, `runbook_alarm`, `attention_cost`, `flash_tiles`.

```bash
cd tools/excalidraw_export && node export.mjs --panels mla    # cut one drawing again; fails if a label is lost
```

## State of `main`

- **Committed and pushed to `main`** with the user's approval, from the branch `feat/story-navigation`.
  Check the latest GitHub Actions run to confirm the deploy.
- **All checks pass:** 293 tests, ruff, and `mkdocs build --strict`.
- Pushing to `main` on `downstream` (github.com/supriyo100/kv-cache-attention-variants) deploys the site
  through GitHub Actions. `upstream` is the original course repo; pushing there is disabled.

## What was asked for, and what was done

### 1. A LinkedIn post about the KV cache, with an image: done, not posted
- `meta/linkedin/kv-cache-post.md`: the text, about 2,600 characters (LinkedIn's limit is 3,000).
- `meta/linkedin/kv-cache.png`: the image, drawn by `tools/linkedin_card.py`. No AI image tool was available.

### 2. Rearrange the site into one story: done
- `mkdocs.yml`: tabs are now Home, Part 1, Part 2, Practice, Research, Reference. No page path changed,
  so old links still work.
- `overrides/home.html`, `docs/index.md`: the home page tells Part 1 as six levels with to-scale bars,
  then a symptom table. `tests/test_home_story.py` recomputes its numbers.
- `docs/assets/data/curriculum.json`: every module except the last has a `bridge` sentence.
  `progress.js` shows it at the end of the module with a link to the next one.
- The course hub was reordered. The "six layers" table moved from the home page to `docs/path/index.md`,
  which also maps Part 2 steps to Part 1 modules.

### 3. Small animations of TTFT, TPOT, other metrics and techniques: done
- New page `docs/study/kv/metrics.md`, in the Part 1 menu, linked from the home page, hub and glossary.
- Seven clips in `docs/assets/video/`, 17 to 21 s and 0.5 to 1.1 MB each, with posters:

| Clip | Shows | Also embedded in |
|---|---|---|
| `metrics_timeline` | TTFT, ITL, TPOT, E2E, tokens/s | K04, path 01 |
| `batch_tradeoff` | throughput, TPOT, goodput | K04 |
| `tpot_bytes` | MHA, GQA and FP8 lowering TPOT | K05 |
| `prefix_ttft` | a prefix hit cutting TTFT | K10 |
| `batching_slots` | static and continuous batching | K11 |
| `chunked_prefill` | a long prompt stalling ITL | K11 |
| `spec_decode` | speculative decoding | path 12 |

- Scenes are `tools/manim/<clip>.py`. Most numbers come from the new `src/inference_lab/metrics.py`;
  `spec_decode` uses `specdec.py`. `tests/test_metrics.py` checks the figures quoted on the page.
- `scheduler.Result` gained a `requests` field that holds each request's token times.
- All seven clips were played in a browser from the built page, with no errors.

## Commands

```bash
PY=.venv/Scripts/python                              # Windows venv, run from the repo root
$PY -m pytest -q                                     # about 20 s; test files can run in parallel
$PY -m ruff check src/inference_lab tests tools
$PY -m mkdocs build --strict -d <temp folder>
$PY -m mkdocs serve                                  # preview at http://127.0.0.1:8000
$PY tools/manim/render.py <clip>                     # re-render one clip
$PY tools/manim/render.py <clip> --frames 7 -1       # quick stills in build/manim_preview
PYTHONPATH=src $PY tools/linkedin_card.py            # redraw the LinkedIn image
```

Each clip renders into its own media folder, so several `render.py` processes can run at once. All seven
in parallel take one to two minutes.

## Rules the tests enforce

- A new clip must be added to `SCENES` in `render.py` and to the lists in `tests/test_manim_assets.py`.
- Embeds use `<figure class="ie-fig ie-anim">` with a poster, an `aria-label` and a caption of 20 or more words.
- A new course module needs a `curriculum.json` entry (with a `bridge`), a place in the menu and on the
  home page, and the fixed section headings.
- Numbers on the site are computed, not benchmarked, and labelled measured, theoretical or expected trend.

## Next steps

1. Check the home page and `study/kv/metrics.html` on the live site.
2. The user posts to LinkedIn once the new site is live.

## Open points

- **`excalidraw/` in the repo root is untracked and was not created by this work.** It appeared at 23:36 on
  2026-12-28 and is an exact copy of `docs/assets/excalidraw/`. Ask the user before deleting or committing it.
- The course hub logs a script error, `Cannot set property href of #<SVGAElement>`. The live site has it
  too, so it is older than this work. The likely cause is the theme's instant navigation meeting links
  inside inline SVG; that has not been confirmed.
- README, `docs/lab/index.md` and `docs/about.md` still say "37 tests" and "11 modules". Both are out of date.
- `extra.author.linkedin` in `mkdocs.yml` is empty. Setting it adds a LinkedIn link to the footer.
