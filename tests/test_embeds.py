"""The Excalidraw poster markup from hooks/embeds.py carries the live viewer's full-screen controls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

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


def test_every_cut_panel_fits_a_column():
    import json
    for index in (ROOT / "docs" / "assets" / "excalidraw" / "panels").glob("*/panels.json"):
        for p in json.loads(index.read_text(encoding="utf-8")):
            assert (index.parent / p["file"]).is_file()
            assert p["width"] <= 1700, f"{index.parent.name}/{p['file']} is {p['width']} px wide"
