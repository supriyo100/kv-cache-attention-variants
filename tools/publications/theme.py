"""Shared look for the PDF guides: page frame, colors, SVG helpers.

Pages are 1080 x 1350 px (LinkedIn's portrait document size). Body text is 25 px or larger so it
stays readable in the phone viewer. Colors carry meaning: blue = architecture and systems,
purple = attention and the cache, orange = numbers and warnings, green = savings and advice.
"""

from __future__ import annotations

from html import escape

W, H = 1080, 1350
SERIES = "AI Inference Engineering"
SITE = "https://supriyo100.github.io/kv-cache-attention-variants"
REPO = "https://github.com/supriyo100/kv-cache-attention-variants"
C = {
    "navy": "#0d1b3e", "ink": "#1b2742", "mute": "#51607d", "line": "#cfd8e8", "wash": "#f4f7fc",
    "blue": "#1a5fd0", "blue_bg": "#e4eeff", "purple": "#6a35c9", "purple_bg": "#efe8ff",
    "orange": "#b94e00", "orange_bg": "#ffeedd", "green": "#17763c", "green_bg": "#e0f5e7",
}
FONT = "'Segoe UI','Open Sans',Arial,sans-serif"
MONO = "'Cascadia Mono',Consolas,'DejaVu Sans Mono',monospace"

CSS = f"""
@page{{size:{W}px {H}px;margin:0}}
*{{box-sizing:border-box;margin:0;padding:0}}
html{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
body{{font-family:{FONT};color:{C['ink']};font-size:26px;line-height:1.42;background:#fff}}
.page{{width:{W}px;height:{H}px;padding:56px 68px 0;position:relative;overflow:hidden;break-after:page}}
.page:last-child{{break-after:auto}}
.kicker{{color:{C['purple']};font-size:24px;font-weight:700}}
h1{{font-size:54px;line-height:1.1;color:{C['navy']};letter-spacing:-1.2px;margin:4px 0 18px}}
h2{{font-size:32px;line-height:1.2;color:{C['navy']};margin:24px 0 10px}}
p{{margin:0 0 14px}} a{{color:{C['blue']};text-decoration:none}}
b{{color:{C['navy']}}} .o{{color:{C['orange']}}} .g{{color:{C['green']}}} .p{{color:{C['purple']}}} .bl{{color:{C['blue']}}}
svg{{display:block;margin:10px 0 14px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:8px 0 14px}}
.card{{background:{C['wash']};border-top:5px solid {C['blue']};padding:16px 22px 18px}}
.card h3{{font-size:28px;color:{C['navy']};margin-bottom:4px}}
.card.purple{{border-color:{C['purple']}}} .card.orange{{border-color:{C['orange']}}} .card.green{{border-color:{C['green']}}}
.note{{background:{C['orange_bg']};padding:16px 22px;margin:12px 0}}
.good{{background:{C['green_bg']};padding:16px 22px;margin:12px 0}}
.formula{{background:{C['purple_bg']};color:{C['navy']};font-size:36px;font-weight:700;text-align:center;padding:16px;margin:10px 0 14px}}
pre{{font-family:{MONO};font-size:22px;line-height:1.38;background:{C['navy']};color:#eaf0ff;padding:18px 24px;margin:10px 0 14px}}
pre i{{font-style:normal;color:#9fb3df}} code{{font-family:{MONO};font-size:.92em}}
table{{border-collapse:collapse;width:100%;margin:8px 0 14px}}
th{{text-align:left;color:{C['mute']};font-size:24px;border-bottom:3px solid {C['navy']};padding:6px 10px}}
td{{border-bottom:1px solid {C['line']};padding:8px 10px;vertical-align:top}}
.num td:not(:first-child),.num th:not(:first-child){{text-align:right}}
ul,ol{{padding-left:32px}} li{{margin-bottom:7px}}
.src{{color:{C['mute']};font-size:24px}}
footer{{position:absolute;left:68px;right:68px;bottom:26px;border-top:2px solid {C['line']};padding-top:12px;
  display:flex;justify-content:space-between;color:{C['mute']};font-size:22px}}
"""


def page(section: str, title: str, body: str, number: int, total: int, guide: str) -> str:
    return (f'<section class="page"><div class="body"><div class="kicker">{section}</div><h1>{title}</h1>{body}</div>'
            f"<footer><span>{SERIES} · {guide}</span><span>{number} / {total}</span></footer></section>")


def document(title: str, pages: list[str], css: str = "") -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>'
            f'<meta name="author" content="Supriyo Chakraborty"><style>{CSS}{css}</style></head><body>{"".join(pages)}</body></html>')


# --- SVG ------------------------------------------------------------------------------------------
def svg(w: int, h: int, label: str, *parts: str) -> str:
    """A standalone SVG: the PDF inlines it and the site serves it as a file, so it has a white base."""
    marker = "".join(
        f'<marker id="a-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 0L10 5L0 10z" fill="{C[k]}"/></marker>' for k in ("mute", "purple", "green", "blue"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{escape(label, quote=True)}" font-family="{FONT}"><defs>{marker}</defs>'
            f'<rect width="{w}" height="{h}" fill="#fff"/>{"".join(parts)}</svg>')


def text(x: float, y: float, s: str, size: int = 24, color: str = "ink", anchor: str = "start", bold: bool = False) -> str:
    weight = ' font-weight="700"' if bold else ""
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{C.get(color, color)}" text-anchor="{anchor}"{weight}>{s}</text>'


def box(x: float, y: float, w: float, h: float, color: str = "blue", label: str = "", sub: str = "",
        size: int = 26, solid: bool = False, dash: bool = False) -> str:
    fill = C[color] if solid else C.get(f"{color}_bg", C["wash"])
    ink = "#fff" if solid else (color if color != "line" else "mute")
    d = ' stroke-dasharray="7 6"' if dash else ""
    out = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="6" fill="{fill}" stroke="{C[color]}" stroke-width="2"{d}/>'
    cy = y + h / 2 + size * 0.35
    if label:
        out += text(x + w / 2, cy - (16 if sub else 0), label, size, ink, "middle", True)
    if sub:
        out += text(x + w / 2, cy + 17, sub, 22, "#fff" if solid else "ink", "middle")
    return out


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "mute") -> str:
    return (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{C[color]}" stroke-width="3" '
            f'marker-end="url(#a-{color})"/>')
