"""MkDocs hook: the course bar at the top of every Part 1 lesson and Part 2 step.

    ← Back K04   [strip: one cell per lesson, grouped by level]   K05 · 6 of 19   Next K06 →

Back and Next follow the menu order in mkdocs.yml. The strip comes from curriculum.json (Part 1) or
the pages with ``step`` front matter (Part 2). It is plain HTML, so it works without JavaScript;
progress.js only fills the cells of finished lessons. overrides/main.html prints it.
"""

from __future__ import annotations

import html
import json
import posixpath
import re
from functools import lru_cache
from itertools import groupby
from pathlib import Path

CURRICULUM = Path(__file__).resolve().parents[1] / "docs" / "assets" / "data" / "curriculum.json"
HUBS = {"study/kv/index.md", "path/index.md"}
# In the story, but not a numbered lesson: (short label, status)
EXTRAS = {"study/kv/metrics.md": ("Metrics", "Between K04 and K05"), "story.md": ("Visual story", "Before Step 1")}


@lru_cache(maxsize=1)
def _curriculum() -> dict:
    return json.loads(CURRICULUM.read_text(encoding="utf-8"))


def _rel(url: str, page_url: str) -> str:
    return posixpath.relpath(url, posixpath.dirname(page_url) or ".")


def _name(page) -> tuple[str, str]:
    """Short label and title: ("K05", "Share heads: MQA and GQA"), ("Step 4", "The KV cache")."""
    src, title = page.file.src_uri, str(page.title)
    for m in _curriculum()["modules"]:
        if m["page"] == src:
            return m["id"], m["title"]
    if src in EXTRAS:
        return EXTRAS[src][0], title
    step = re.match(r"(\d+)\. (.+)", title)
    if step and src.startswith("path/"):
        return f"Step {step[1]}", step[2]
    if src == "study/kv/index.md":
        return "Course map", "Part 1: KV cache course"
    if src == "path/index.md":
        return "Part 2", "One request"
    return title.split(":")[0], title


def _go(kind: str, target: tuple[str, str, str] | None) -> str:
    if target is None:
        return f'<span class="cb-gap cb-gap--{kind}"></span>'
    label, title, url = (html.escape(t) for t in target)
    word = "Back" if kind == "back" else "Next"
    arrow = f'<span class="cb-arrow" aria-hidden="true">{"←" if kind == "back" else "→"}</span>'
    text = f'<span class="cb-word">{word}</span> <span class="cb-to">{label}</span>'
    inner = arrow + text if kind == "back" else text + arrow
    return (f'<a class="cb-go cb-go--{kind}" href="{url}" rel="{"prev" if kind == "back" else "next"}"'
            f' title="{title}" aria-label="{word}: {label}, {title}">{inner}</a>')


def render_bar(items: list[dict], current: str | None, prev: tuple[str, str, str] | None,
               nxt: tuple[str, str, str] | None, status: str = "") -> str:
    """The bar's HTML. ``items`` are {"id", "title", "url", "group"}; prev/nxt are (label, title, url)."""
    ids = [i["id"] for i in items]
    if current in ids:
        n = ids.index(current) + 1
        status = f"{current} of {len(ids)}" if current.startswith("Step") else f"{current} · {n} of {len(ids)}"

    def link(i: dict, body: str) -> str:
        here = ' aria-current="page"' if i["id"] == current else ""
        full = html.escape(f'{i["id"]}: {i["title"]}')
        return (f'<a href="{html.escape(i["url"])}" data-module="{i["id"]}"{here}'
                f' title="{full}" aria-label="{full}">{body}</a>')

    strip, menu = [], []
    for _, group in groupby(items, key=lambda i: i["group"]):
        for k, i in enumerate(group):
            first = ' class="cb-first"' if k == 0 else ""
            strip.append(f'<li{first}>{link(i, "<i></i>")}</li>')
            menu.append(f'<li{first}>{link(i, f"<b>{i["id"]}</b> {html.escape(i["title"])}")}</li>')
    return (
        '<nav class="course-bar" aria-label="Course">'
        f'{_go("back", prev)}'
        f'<ol class="cb-strip">{"".join(strip)}</ol>'
        f'<details class="cb-menu"><summary>{html.escape(status)}</summary><ol>{"".join(menu)}</ol></details>'
        f'{_go("next", nxt)}</nav>'
    )


def on_page_context(context, page=None, config=None, nav=None, **kwargs):
    src = page.file.src_uri
    modules = _curriculum()["modules"]
    steps = [p for p in nav.pages if re.fullmatch(r"path/\d\d-[\w\-]+\.md", p.file.src_uri)]
    by_src = {p.file.src_uri: p for p in nav.pages}
    current, status = None, EXTRAS.get(src, ("", ""))[1]
    if src in {m["page"] for m in modules} | {s for s in EXTRAS if s.startswith("study/")} | {"study/kv/index.md"}:
        items = [{"id": m["id"], "title": m["title"], "url": _rel(by_src[m["page"]].url, page.url),
                  "group": m["level"]} for m in modules]
        current = next((m["id"] for m in modules if m["page"] == src), None)
    elif src in {"path/index.md", "story.md"} or page in steps:
        items = []
        for p in steps:
            label, title = _name(p)
            items.append({"id": label, "title": title, "url": _rel(p.url, page.url),
                          "group": getattr(getattr(p, "parent", None), "title", "")})
        current = _name(page)[0] if page in steps else None
    else:
        return context
    if src in HUBS:
        status = "All lessons" if src.startswith("study") else "All steps"

    def target(p):
        return None if p is None else (*_name(p), _rel(p.url, page.url))

    context["course_bar"] = render_bar(items, current, target(page.previous_page), target(page.next_page), status)
    return context
