"""Shared look for the Part 1 animations (tools/manim/*.py).

Colors are the dark-theme tokens of docs/assets/stylesheets/ie.css (tests/test_manim_assets.py
checks they still match). The videos use the dark paper as background: in the dark theme they sit
flush with the page, in the light theme they read as a framed screen (ie.css gives .ie-anim video
a rule-colored border). Color is meaning, as on the rest of the site:
compute = teal, memory/KV = amber, waste/dropped = crimson, shared = violet.
"""

from __future__ import annotations

from manim import LEFT, UL, FadeOut, Group, Mobject, RoundedRectangle, Scene, Text

# --- tokens from ie.css, [data-md-color-scheme="slate"] block -------------------------------------
BG = "#1b2128"  # --ie-paper-2
INK = "#e4e7ea"  # --ie-ink
INK2 = "#a4adb7"  # --ie-ink-2
RULE = "#2e3740"  # --ie-rule
FREE = "#1f262e"  # --ie-free
COMPUTE = "#3cc4b5"  # --ie-compute
MEMORY = "#e8b34a"  # --ie-memory
WASTE = "#f06f82"  # --ie-waste
SHARED = "#9c8cff"  # --ie-shared
COMPUTE_BG = "#133a37"  # --ie-compute-bg
MEMORY_BG = "#3b2f14"  # --ie-memory-bg
WASTE_BG = "#40202a"  # --ie-waste-bg
SHARED_BG = "#2a2550"  # --ie-shared-bg

FILL = {COMPUTE: COMPUTE_BG, MEMORY: MEMORY_BG, WASTE: WASTE_BG, SHARED: SHARED_BG, RULE: FREE}

# Fonts every Windows/macOS/Linux renderer has; the site's Archivo / Plex Mono are web fonts.
UI = "Arial"
MONO = "Consolas"


def txt(s: str, size: float = 30, color: str = INK, mono: bool = False, bold: bool = False) -> Text:
    """Text sized for a 720p frame that is often shown ~390 px wide: keep sizes >= 24."""
    return Text(s, font=MONO if mono else UI, font_size=size, color=color,
                weight="BOLD" if bold else "NORMAL")


def cell(w: float, h: float, color: str, solid: bool = False) -> RoundedRectangle:
    """One KV entry / block: tinted fill with a colored edge, like the SVG figures' classes."""
    return RoundedRectangle(width=w, height=h, corner_radius=min(0.06, w / 4, h / 4),
                            stroke_color=color, stroke_width=2.5,
                            fill_color=color if solid else FILL.get(color, FREE), fill_opacity=1)


def at(m: Mobject, x: float, y: float) -> Mobject:
    """Put the middle of ``m``'s left edge at (x, y). The frame's usable x runs from -6.35 to 6.35."""
    return m.move_to([x, y, 0], aligned_edge=LEFT)


class IEScene(Scene):
    """Scene on the site's dark paper with a title line at the top left."""

    def setup(self) -> None:
        self.camera.background_color = BG

    def title(self, s: str) -> Text:
        return txt(s, 34, INK, bold=True).to_corner(UL, buff=0.45)

    def close(self, hold: float = 3.0) -> None:
        """Hold the summary (the poster is taken here), then fade out so the loop restarts cleanly."""
        self.wait(hold)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
