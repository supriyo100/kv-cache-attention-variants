"""The Excalidraw poster markup from hooks/embeds.py carries the live viewer's full-screen controls."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("embeds", ROOT / "hooks" / "embeds.py")
embeds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(embeds)


def _poster(name: str = "gqa") -> str:
    md = f"![GQA](../assets/excalidraw/{name}.svg){{ .excalidraw }}"
    m = embeds.EXCALIDRAW.search(md)
    assert m
    return embeds._excalidraw(m, ROOT / "docs" / "study")


def test_poster_has_live_toggle_and_live_full_screen():
    html = _poster()
    assert 'data-act="live"' in html and 'aria-pressed="false"' in html   # Live toggle in the toolbar
    assert 'data-act="full"' in html                                      # poster full screen
    assert 'data-act="live-full"' in html                                 # live panel full screen
    assert "allowfullscreen" in html


def test_live_iframe_still_lazy_loads():
    html = _poster()
    assert '<iframe data-src="../assets/viewer/excalidraw.html?file=gqa"' in html
    assert ' src="../assets/viewer' not in html.split("<iframe", 1)[1].split(">", 1)[0]
    assert html.index('class="xd-live"') < html.index('class="xd-live__panel"') < html.index("<iframe")


def _sketch(n: str = "03") -> str:
    md = f"![Block table](../assets/excalidraw/panels/paged_attention/{n}.svg){{ .xpanel }}"
    m = embeds.PANEL.search(md)
    assert m and not embeds.EXCALIDRAW.search(md)
    return embeds._panel(m, ROOT / "docs" / "sessions")


def test_sketch_is_inlined_at_its_own_scale():
    html = _sketch()
    assert html.count("<svg") == 1 and 'role="img" aria-label="Block table"' in html
    assert "style-fonts" not in html and "@font-face" not in html   # fonts come from story.css
    svg_tag = html[html.index("<svg"):].split(">", 1)[0]
    assert "viewBox=" in svg_tag and " width=" not in svg_tag    # scales with the column
    assert 'style="--xd-w: ' in html                              # capped at natural size
    assert "viewer/excalidraw.html?file=paged_attention" in html  # link to the whole sheet


PANELS = ROOT / "docs" / "assets" / "excalidraw" / "panels"
PILOT = ("vram_budget_a100", "mqa", "gqa", "mla")


def test_every_panel_index_names_files_that_exist():
    for index in PANELS.glob("*/panels.json"):
        for p in json.loads(index.read_text(encoding="utf-8")):
            assert (index.parent / p["file"]).is_file()
            assert p["width"] <= 1700, f"{index.parent.name}/{p['file']} is {p['width']} px wide"


@pytest.mark.parametrize("name", PILOT)
def test_relaid_panels_fit_the_text_column(name):
    """The column is 748 px on a 1366 px laptop; a panel is 720 px of drawing plus 12 px each side."""
    panels = json.loads((PANELS / name / "panels.json").read_text(encoding="utf-8"))
    assert [p["n"] for p in panels] == [f"{i + 1:02d}" for i in range(len(panels))]
    for p in panels:
        assert p["width"] <= 760, f"{name}/{p['file']} is {p['width']:.0f} px wide"
        assert p["minFont"] >= 13, f"{name}/{p['file']} has {p['minFont']} px text"


def _on_page(*numbers: str) -> str:
    md = "\n\n".join(f"![S{n}](../assets/excalidraw/panels/mla/{n}.svg){{ .xpanel }}" for n in numbers)
    return embeds.on_page_markdown(md, page=SimpleNamespace(file=SimpleNamespace(
        abs_src_path=str(ROOT / "docs" / "study" / "x.md"))))


def test_sketch_links_to_its_neighbours():
    figures = _on_page("04", "05").split("<figure")[1:]
    assert "Sketch 4 of 14" in figures[0] and "Sketch 5 of 14" in figures[1]
    assert 'href="#sketch-mla-05"' in figures[0]                        # on this page: jump to it
    assert 'href="#sketch-mla-04"' in figures[1]
    assert 'href="../assets/excalidraw/panels/mla/06.svg"' in figures[1]  # not here: open the image


def test_first_and_last_sketch_have_one_neighbour():
    first, last = _on_page("01", "14").split("<figure")[1:]
    assert "Previous sketch" not in first and "Next sketch" in first
    assert "Next sketch" not in last and "Previous sketch" in last
