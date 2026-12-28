"""MkDocs hook: turn three Markdown markers into embedded figures.

Excalidraw drawing (a pan/zoom poster with section jumps, plus a live viewer on demand)::

    ![GQA: g query heads share each K/V head](../assets/excalidraw/gqa.svg){ .excalidraw }

One section of a drawing, cut out at readable scale (``node export.mjs --panels <name>``)::

    ![Block table](../assets/excalidraw/panels/paged_attention/03.svg){ .xpanel }

Story plate (an SVG from tools/story_plates.py, inlined so it follows the site's colors)::

    ![Count the cells](../assets/plates/cells.svg){ .plate }

Interactive HTML diagram (iframe)::

    [D06: GQA group-sharing spectrum](../assets/diagrams/D06_gqa_spectrum.html){ .diagram }

All stay readable on GitHub (an image or a link). Paths are relative to the Markdown
file; that matches the built site because mkdocs.yml sets use_directory_urls: false.
The Excalidraw SVGs come from tools/excalidraw_export (re-run it after editing a drawing).
"""

from __future__ import annotations

import html
import json
import posixpath
import re
from functools import lru_cache
from pathlib import Path

EXCALIDRAW = re.compile(r"!\[([^\]]*)\]\(([^)\s]+?/excalidraw/([\w\-]+)\.svg)\)\{\s*\.excalidraw\s*\}")
PANEL = re.compile(r"!\[([^\]]*)\]\(([^)\s]+?/excalidraw/panels/([\w\-]+)/(\d+)\.svg)\)\{\s*\.xpanel\s*\}")
PLATE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+?/plates/([\w\-]+)\.svg)\)\{\s*\.plate\s*\}")
DIAGRAM = re.compile(r"\[([^\]]+)\]\(([^)\s]+?\.html)\)\{\s*\.diagram\s*\}")
SECTION_FONT = 26  # drawing text at this size or larger, below the title, starts a section
EXPORT_PAD = 10  # tools/excalidraw_export pads the scene by this many px on every side
READ_ZOOM = 0.7  # default poster zoom: 15 px drawing text shows at ~10.5 px


@lru_cache(maxsize=64)
def _sheet(path: str) -> tuple[float, float, tuple[tuple[str, float, float], ...]]:
    """Width, height and section anchors (label, x, y as fractions) of an .excalidraw scene."""
    scene = json.loads(Path(path).read_text(encoding="utf-8"))
    els = [e for e in scene["elements"] if not e.get("isDeleted")]
    xs: list[float] = []
    ys: list[float] = []
    for e in els:
        xs += [e["x"], e["x"] + e["width"]]
        ys += [e["y"], e["y"] + e["height"]]
        for px, py in e.get("points", ()):
            xs.append(e["x"] + px)
            ys.append(e["y"] + py)
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0 + 2 * EXPORT_PAD, max(ys) - y0 + 2 * EXPORT_PAD
    texts = [e for e in els if e["type"] == "text" and (e.get("fontSize") or 0) >= SECTION_FONT]
    title_size = max((e["fontSize"] for e in texts), default=0)
    sections = []
    for e in sorted(texts, key=lambda e: (round(e["y"] / 40), e["x"])):
        label = " ".join(e["text"].split())
        if e["fontSize"] == title_size or len(label) < 6 or label.startswith(("M_KV", "OBJECTIVE")):
            continue
        label = re.split(r"[:(—]| - |\|", label)[0].strip()
        if len(label) > 44:
            label = label[:42].rsplit(" ", 1)[0] + " …"
        sections.append((label, (e["x"] - x0 + EXPORT_PAD) / w, (e["y"] - y0 + EXPORT_PAD) / h))
    return w, h, tuple(sections)


def _excalidraw(m: re.Match[str], src_dir: Path) -> str:
    caption, svg, name = html.escape(m[1]), m[2], m[3]
    folder = posixpath.dirname(svg)
    viewer = f"{posixpath.dirname(folder)}/viewer/excalidraw.html?file={name}"
    source = f"{folder}/{name}.excalidraw"
    w = h = 0.0
    sections: tuple[tuple[str, float, float], ...] = ()
    scene = src_dir / source
    if scene.is_file():
        w, h, sections = _sheet(str(scene.resolve()))
    size = f' width="{w:.0f}" height="{h:.0f}"' if w else ""
    chips = "".join(
        f'<button type="button" data-x="{x:.4f}" data-y="{y:.4f}">{html.escape(label)}</button>'
        for label, x, y in sections
    )
    nav = (f'<nav class="xd-sections" aria-label="Jump to a section of the drawing">'
           f'<span class="xd-sections__label">Sections</span>{chips}</nav>\n' if chips else "")
    return (
        f'\n<figure class="xd-embed xd-poster" data-zoom="{READ_ZOOM}">\n'
        f'<div class="xd-bar"><strong class="xd-title">{caption}</strong>'
        '<span class="xd-tools" role="toolbar" aria-label="Zoom">'
        '<button type="button" data-act="out" aria-label="Zoom out" title="Zoom out (−)">−</button>'
        '<output class="xd-level" aria-live="polite">Fit</output>'
        '<button type="button" data-act="in" aria-label="Zoom in" title="Zoom in (+)">+</button>'
        '<button type="button" data-act="fit" title="Fit the whole drawing (0)">Fit</button>'
        '<button type="button" data-act="live" aria-pressed="false"'
        ' title="Swap the image for the live Excalidraw canvas (L)">Live</button>'
        '<button type="button" data-act="full" title="Full screen (F)">Full screen</button></span></div>\n'
        f"{nav}"
        f'<div class="xd-stage" tabindex="0" aria-label="{caption}. Click to zoom in; drag or scroll to pan.">'
        f'<img class="xd-svg" src="{svg}" alt="{caption}" loading="lazy" draggable="false"{size}></div>\n'
        '<figcaption><span class="xd-hint">Click to zoom · drag to pan · Ctrl + wheel to zoom at the cursor</span>'
        f'<span class="xd-actions"><a href="{svg}" target="_blank" rel="noopener">Open image ↗</a>'
        f' · <a href="{viewer}" target="_blank" rel="noopener">Excalidraw viewer ↗</a>'
        f' · <a href="{source}" download>Download .excalidraw</a></span></figcaption>\n'
        '<details class="xd-live"><summary>Explore here: live Excalidraw pan &amp; zoom</summary>'
        '<div class="xd-live__panel"><div class="xd-live__bar">'
        '<button type="button" data-act="live-full" title="Full screen">Full screen</button></div>'
        f'<iframe data-src="{viewer}" title="{caption} (interactive)" allowfullscreen></iframe>'
        "</div></details>\n"
        "</figure>\n"
    )


def _panel(m: re.Match[str], src_dir: Path, on_page: frozenset[tuple[str, str]] = frozenset()) -> str:
    """Inline one Excalidraw section so it scales with the column and uses the site's fonts.

    ``on_page`` holds the (sheet, number) of every sketch on the page: Back and Next jump to a
    neighbour that is on the page and open the image of one that is not.
    """
    caption, svg, name, n = html.escape(m[1]), m[2], m[3], m[4]
    path = src_dir / svg
    if not path.is_file():
        return m[0]
    markup = path.read_text(encoding="utf-8")
    markup = re.sub(r'<style class="style-fonts">.*?</style>', "", markup, flags=re.DOTALL)  # fonts: story.css
    markup = re.sub(r"<!--.*?-->", "", markup, flags=re.DOTALL)
    vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', markup)
    width = float(vb[1]) if vb else 1200.0
    markup = re.sub(r'<svg([^>]*?) width="[\d.]+" height="[\d.]+"',
                    rf'<svg\1 role="img" aria-label="{caption}"', markup, count=1).strip()
    sheet = posixpath.dirname(posixpath.dirname(posixpath.dirname(svg)))
    viewer = f"{posixpath.dirname(sheet)}/viewer/excalidraw.html?file={name}"
    index = path.parent / "panels.json"
    panels = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []

    def step(offset: int, label: str, arrow: str) -> str:
        k = int(n) - 1 + offset
        if not 0 <= k < len(panels):
            return ""
        other = Path(panels[k]["file"]).stem
        title = html.escape(f"{label} sketch: {panels[k]['title']}", quote=True)
        here = (name, other) in on_page
        href = f"#sketch-{name}-{other}" if here else f"{posixpath.dirname(svg)}/{panels[k]['file']}"
        new_tab = "" if here else ' target="_blank" rel="noopener"'
        return f'<a class="xd-panel__step" href="{href}"{new_tab} title="{title}" aria-label="{title}">{arrow}</a>'

    count = f" of {len(panels)}" if panels else ""
    return (
        f'\n<figure class="vs-plate xd-panel" id="sketch-{name}-{n}" style="--xd-w: {width:.0f}">\n'
        f'<div class="vs-plate__bar"><span class="xd-panel__pos">{step(-1, "Previous", "←")}'
        f'<span class="vs-plate__no">Sketch {int(n)}{count}</span>{step(1, "Next", "→")}</span>'
        f'<span class="vs-plate__title">{caption}</span>'
        f'<a class="xd-panel__sheet" href="{viewer}" target="_blank" rel="noopener"'
        ' title="The whole hand-drawn sheet in the Excalidraw viewer">Full sheet</a>'
        f'<a class="vs-plate__open" href="{svg}" target="_blank" rel="noopener" title="Open this sketch on its own"'
        ' aria-label="Open this sketch on its own">↗</a></div>\n'
        '<p class="xd-panel__hint">Swipe sideways to see the whole sketch.</p>\n'
        f'<div class="vs-plate__canvas" tabindex="0" role="group" aria-label="Sketch: {caption}">{markup}</div>\n'
        "</figure>\n"
    )


def _plate(m: re.Match[str], src_dir: Path, counter: list[int]) -> str:
    title, svg, name = html.escape(m[1]), m[2], m[3]
    path = src_dir / svg
    if not path.is_file():
        return m[0]
    counter[0] += 1
    markup = path.read_text(encoding="utf-8").strip()
    return (
        f'\n<figure class="vs-plate" id="plate-{name}">\n'
        f'<div class="vs-plate__bar"><span class="vs-plate__no">Plate {counter[0]:02d}</span>'
        f'<span class="vs-plate__title">{title}</span>'
        f'<a class="vs-plate__open" href="{svg}" target="_blank" rel="noopener" title="Open the plate on its own">↗</a></div>\n'
        f'<div class="vs-plate__canvas">{markup}</div>\n'
        "</figure>\n"
    )


def _diagram(m: re.Match[str]) -> str:
    title, src = html.escape(m[1]), m[2]
    return (
        '\n<figure class="dg-embed">\n'
        f'<iframe src="{src}" title="{title}" loading="lazy"></iframe>\n'
        f'<figcaption><strong>{title}</strong><span class="xd-actions">'
        f'<a href="{src}" target="_blank" rel="noopener">Full screen ↗</a></span></figcaption>\n'
        "</figure>\n"
    )


def on_page_markdown(markdown: str, page=None, **kwargs) -> str:
    src_dir = Path(page.file.abs_src_path).parent if page is not None and page.file.abs_src_path else Path(".")
    counter = [0]
    markdown = EXCALIDRAW.sub(lambda m: _excalidraw(m, src_dir), markdown)
    on_page = frozenset((m[3], m[4]) for m in PANEL.finditer(markdown))
    markdown = PANEL.sub(lambda m: _panel(m, src_dir, on_page), markdown)
    markdown = PLATE.sub(lambda m: _plate(m, src_dir, counter), markdown)
    markdown = DIAGRAM.sub(_diagram, markdown)
    return markdown
