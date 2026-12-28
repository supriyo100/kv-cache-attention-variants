# Readable drawings, opening animations and course flow: design

Status: waiting for approval. Nothing here is built yet.
It lives in `plans/` because everything under `docs/` is published to the site.

## Why

A reader new to the KV cache should be able to:

1. read every drawing in the page without zooming,
2. see an idea move before reading about it,
3. always know which lesson they are on, and how to go back or on.

Today they cannot. Measured on the live site on 2026-12-29:

| Problem | Measurement |
|---|---|
| Drawing text is too small | The MQA sheet is 3,020 px wide and is shown at 42% on a 1920 px screen: 16 px text appears at about 7 px. On a 1366 px laptop it is about 4 px. |
| Next and Back are hard to find | They exist only in the footer. In K05 that is 16,000 to 18,000 px down on a computer and 22,000 px down on a phone. |
| The step strip does little | "Step 5 of 12" shows only in Part 2 and cannot be clicked. It does fit on a phone (170 px). |
| The order is confusing at the start | "Continue: K00" points at the page it is on. The metrics page comes before K01 but uses GQA, prefix hits and speculative decoding. |
| Animations are missing or late | 9 of 19 lesson pages have none. In most others the first one is far down the page. MQA, GQA and MLA share one bar chart; none shows how it works. |

## Goals

- Every section of the 19 drawings becomes its own SVG, rebuilt from the `.excalidraw` data.
- In lessons, each drawing sits next to the paragraph it explains and links to the one before and after.
- Every lesson in Part 1 and every step in Part 2 opens with an animation.
- MQA, GQA and MLA each get their own animation of the mechanism.
- Back, Next and the strip are visible on every lesson and step at any scroll position.

## Not goals

- No change to page addresses. Old links keep working.
- No change to the wording, numbers or colours inside the drawings.
- No new animations for the upstream course pages (`docs/sessions/`). They get readable drawings only.
- No new site theme.

## What would make this a failure

- Drawings that are readable but have lost a label, or have an arrow pointing at the wrong box.
- Lessons that become longer and harder to follow because every section of every drawing was added.
- Animations that decorate instead of explain.

## Approaches considered

**How drawings appear in a page**

- **A. In the text (chosen by the user).** Each section sits beside its paragraph. Reads as one story;
  the text on each page has to be rearranged.
- B. A slideshow per drawing. Quicker, but the pictures stay apart from the explanation.

**How the SVGs are made**

- Cut sections out of the exported SVG. Rejected: sections stay up to 1,500 px wide, and the text column
  is 748 px on a 1366 px laptop, so text would still shrink by half.
- **Rebuild from the `.excalidraw` data (chosen by the user).** Keeps the drawings editable and the
  text readable.
- Redraw every section by hand. Rejected: about 150 sections, and the two versions would drift apart.

## 1. Drawings

**Source.** `docs/assets/excalidraw/*.excalidraw`. The `excalidraw/` folder in the repo root is an exact
copy; it is left alone and not used by the tool.

**Tool.** Extend `tools/excalidraw_export/export.mjs --panels`, which already parses the files, splits
them by heading and stacks blocks. For each section it will:

1. Find the section. Accept all heading styles in use: `1 Title`, `1. Title`, `1 · Title`, `① Title` and
   unnumbered headings.
2. Work out what belongs together. Only 12 of 652 arrows are attached to boxes in the files, and nothing
   is grouped, so this uses position: a label inside a box belongs to it, and an arrow belongs to the boxes
   at its two ends. A first test matched 577 of 652 arrows this way. The other 75 are listed by the tool
   and settled in the layout file below.
3. Lay it out for a 720 px width. Side-by-side blocks stack. Long chains wrap into rows, with arrows
   redrawn between the new positions. 184 labels wider than 860 px are wrapped onto several lines.
4. Raise any text under 14 px to 14 px, and grow its box to fit.
5. Write `panels/<drawing>/NN.svg` and `panels.json`.

**Layout file.** `tools/excalidraw_export/layouts.json` holds manual settings for sections that automatic
layout gets wrong, such as wide tables. A table that cannot fit 720 px is split into two, with its row
labels repeated.

**Checks.** The tool stops with an error, and a test fails, if a section:

- is wider than 760 px, or has text under 14 px,
- has lost or changed a label compared with the source,
- has labels that overlap each other or stick out of their box,
- has an arrow end that touches nothing.

**In a page.** Each drawing shows its place in the sequence:

```
Sketch 2 of 7 · Weights first                              Full sheet ↗
┌────────────────────────────────────────────────────────────────────┐
│                      (drawing, text at 14 px or more)              │
└────────────────────────────────────────────────────────────────────┘
← 1 Where 40 GB goes                       3 MHA vs GQA vs MQA →
```

The links go to the neighbouring sketch, on this page or on the lesson that has it.

**Which sections go where.** Each section appears in full in one Part 1 lesson at most, beside the text it
explains. Sections that only repeat the lesson's own table or text are not added; they stay in the
[gallery](../docs/gallery.md), which shows every drawing as its full sequence. Reference and session pages
use the same small drawings in place of the big sheets.

**Phones.** The column is 324 px, so drawings keep a minimum width of 560 px and scroll sideways inside
their frame, with a visible hint. Text then shows at about 11 px.

## 2. Back, Next and the strip

One slim bar on every Part 1 lesson and Part 2 step. It stays under the header while scrolling:

```
← Back: K04    [■■■■■ ■□□□ □□□ □□□ □□ □□]  K05 · 6 of 19    Next: K06 →
```

- Part 1 has 19 cells grouped by level; Part 2 has 12. Each cell links to its lesson and names it on
  hover and focus. Finished lessons are filled, using the progress already saved in the browser.
- On phones the cells become a button, "K05 · 6 of 19", that opens the list of lessons. Back and Next
  stay visible as arrows. All targets are at least 44 px high.
- The bar works without JavaScript; only the "finished" fill needs it.
- The large Back and Next in the footer stay.

## 3. Course order

- **K00 becomes "How attention and the transformer work".** The course hub is then only a map, and
  "Continue: K00" opens a real lesson. Saved progress for K00 is kept.
- **The metrics page moves after K04**, where TTFT and TPOT are first needed. Its technique clips say
  which lesson teaches each one.
- Final order: hub, K00, K01 to K04, metrics, K05 to K18, then Part 2.
- Every lesson reads in this order: opening sentence, animation, objectives, the question, intuition with
  drawings, then the rest of today's fixed headings.

Two faults found on the way are fixed too:

- The hub logs `Cannot set property href of #<SVGAElement>`. Confirm the cause before fixing it.
- The contents list on Part 2 step 5 shows raw code such as `\(W_{UK}\)`.

## 4. Animations

Made with Manim, like the current eleven: 15 to 20 s, under 1.5 MB, a still poster, no autoplay for
readers who ask for reduced motion, and numbers from `inference_lab`. ("merim" in the request was read as
Manim, because Mermaid draws still diagrams.)

**The three techniques**

| Clip | What moves |
|---|---|
| `mqa_share` | Four query heads each read their own K/V. The K/V pairs slide into one. All queries now read it, and the stored bytes fall 32 times. |
| `gqa_groups` | The same heads form groups, each around one K/V pair. The group count moves from MHA to GQA-8 to MQA and the cache bar follows. |
| `mla_latent` | A token is squeezed into a small latent and stored. The key recipe folds into the query, so attention reads the latent directly. The small RoPE key arrives beside it. |

**Openers for lessons with none**

| Lesson | Clip | Shows |
|---|---|---|
| K00 | `attention_read` | one query scoring keys, then mixing values |
| K03 | `cache_growth` | the cache filling GPU memory token by token |
| K07 | `window_layers` | a sliding window dropping old tokens; layers sharing one cache |
| K08 | `state_vs_cache` | a growing cache beside a fixed-size state |
| K14 | `lowrank_merge` | a matrix split into two thin ones; similar layers merging |
| K15 | `tier_ladder` | blocks moving between HBM, DRAM and SSD, with load times |
| K16 | `kv_transfer` | a prefill machine handing its cache to a decode machine |
| K17 | `strategy_picker` | a workload moving through the choices to a strategy |
| K18 | `runbook_alarm` | a memory alarm, the check, the fix, recovery |

**Part 2** steps reuse these clips where the subject matches. Two are new: `attention_cost` (step 3) and
`flash_tiles` (step 10).

That makes 14 new clips. Lessons that already have a suitable clip get it moved to the top.

## 5. Order of work

1. **Navigation and order**: the bar, the strip, K00, metrics, and the two faults.
2. **Pilot**: the drawing tool, then K03 (`vram_budget_a100`), K05 and K06 finished completely, with the
   three technique clips. **The user reviews these three lessons before the rest is done.**
3. **Remaining drawings** and lessons.
4. **Remaining clips.**
5. **Reference, session and gallery pages.**

Work happens on a new branch. Nothing is pushed to `main`, which publishes the site, without approval.

## 6. How it is checked

- The tool checks above, run as tests, plus the existing suite and `mkdocs build --strict`.
- Tests that fix the old K00 page and the 1,700 px drawing limit are updated on purpose.
- In Chrome at 375, 768, 1366 and 1920 px: every lesson is clicked through from the hub to K18 with Next,
  and back; no sideways page scroll; no console errors; drawing text measured at 14 px or more from
  1366 px up; light and dark themes.
- Every drawing is compared by eye with its section in the original sheet.

## My calls, open to change

- 720 px as the drawing width, set by the 748 px column on a 1366 px laptop.
- The bar stays visible while scrolling, rather than showing only at the top of the page.
- Not every section goes into a lesson; repeats stay in the gallery.
- The upstream session pages get no new animations.
