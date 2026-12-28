"""The course bar (hooks/course_nav.py): Back, Next and the clickable strip on every lesson."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("course_nav", ROOT / "hooks" / "course_nav.py")
course_nav = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(course_nav)

MODULES = json.loads((ROOT / "docs/assets/data/curriculum.json").read_text(encoding="utf-8"))["modules"]


def _nav():
    """Pages in mkdocs.yml order, linked like MkDocs links them."""
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    rows = re.findall(r'^\s+- (?:"([^"]+)": |([\w ]+): )?([\w\-/]+\.md)$', text[text.index("nav:"):], flags=re.MULTILINE)
    pages = [SimpleNamespace(title=a or b or src, url=src.replace(".md", ".html"), meta={},
                             file=SimpleNamespace(src_uri=src)) for a, b, src in rows]
    for i, p in enumerate(pages):
        p.previous_page = pages[i - 1] if i else None
        p.next_page = pages[i + 1] if i + 1 < len(pages) else None
        m = re.fullmatch(r"path/(\d\d)-.+\.md", p.file.src_uri)
        if m:
            p.meta["step"] = int(m[1])
    return SimpleNamespace(pages=pages)


NAV = _nav()


def bar(src: str) -> str:
    page = next(p for p in NAV.pages if p.file.src_uri == src)
    return course_nav.on_page_context({}, page=page, config=None, nav=NAV).get("course_bar", "")


def strip(html: str) -> str:
    return html[html.index('class="cb-strip"'):].split("</ol>", 1)[0]


@pytest.mark.parametrize("m", MODULES, ids=lambda m: m["id"])
def test_every_module_has_19_cells_and_marks_itself(m):
    html = bar(m["page"])
    cells = re.findall(r"<a [^>]*>", strip(html))
    assert len(cells) == 19
    current = [c for c in cells if 'aria-current="page"' in c]
    assert len(current) == 1 and f'data-module="{m["id"]}"' in current[0]
    assert f'{m["id"]} · {MODULES.index(m) + 1} of 19' in html


def test_every_part_2_step_has_12_cells():
    steps = [p for p in NAV.pages if "step" in p.meta]
    assert len(steps) == 12
    for n, p in enumerate(steps, 1):
        html = bar(p.file.src_uri)
        assert len(re.findall(r"<a ", strip(html))) == 12 and f"Step {n} of 12" in html


def test_back_and_next_follow_the_menu():
    html = bar("study/kv/05-mqa-gqa.md")
    assert re.search(r'class="cb-go cb-go--back" href="metrics.html"', html)
    assert re.search(r'class="cb-go cb-go--next" href="06-mla.html"', html) and "K06" in html
    assert 'href="00-attention-and-transformers.html"' in bar("study/kv/index.md")
    assert 'href="../../path/index.html"' in bar("study/kv/18-production-runbook.md")


def test_metrics_has_a_bar_but_no_current_lesson():
    html = bar("study/kv/metrics.md")
    assert 'aria-current' not in html and "04-why-decode" in html and "05-mqa-gqa" in html


def test_part_2_has_no_dead_end_between_its_map_and_step_1():
    assert 'href="../story.html"' in bar("path/index.md")
    html = bar("story.md")
    assert re.search(r'class="cb-go cb-go--next" href="path/01-the-request.html"', html)
    assert 'aria-current' not in html and "Before Step 1" in html


def test_a_missing_neighbour_has_no_link():
    html = course_nav.render_bar([{"id": "K00", "title": "T", "url": "a.html", "group": "L0"}], "K00", None, None)
    assert "cb-go--back" not in html and "cb-go--next" not in html


def test_pages_outside_the_courses_have_no_bar():
    assert bar("references.md") == "" and bar("index.md") == ""


def test_bar_is_printed_and_styled():
    assert "{{ course_bar }}" in (ROOT / "overrides/main.html").read_text(encoding="utf-8")
    css = (ROOT / "docs/assets/stylesheets/course-nav.css").read_text(encoding="utf-8")
    assert "position: sticky" in css and "min-height: 44px" in css and "scroll-margin-top" in css
    yml = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "hooks/course_nav.py" in yml and "assets/stylesheets/course-nav.css" in yml
