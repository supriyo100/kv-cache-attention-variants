"""cache_growth: the weights stay put, the KV cache grows with every token, until the card is full.

inference_lab.kv_math: the teaching 7B (K03) on a 40 GB A100, sequences of 100,000 tokens. The
4 GB for activations, workspace and runtime is the estimate K03 uses.
"""

from __future__ import annotations

from ie_style import INK, INK2, MEMORY, RULE, WASTE, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    UP,
    DashedLine,
    FadeIn,
    FadeOut,
    Group,
    Rectangle,
    ValueTracker,
    VGroup,
    always_redraw,
)

from inference_lab.kv_math import TOY_7B, kv_cache_bytes, weight_bytes

CARD, OTHER, TOKENS = 40.0, 4.0, 100_000  # GB, GB, tokens per conversation
WEIGHTS = weight_bytes(TOY_7B) / 1e9
PER_SEQ = kv_cache_bytes(TOY_7B, TOKENS) / 1e9
X0, SCALE, Y, H = -6.3, 0.285, 0.55, 1.3  # SCALE: scene units per GB


class CacheGrowth(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("The weights stay the same. The cache grows.")), run_time=0.6)
        sub = txt(f"A 7B model on a {CARD:.0f} GB card, drawn to scale", 26, INK2)
        sub.move_to([X0, 2.55, 0], aligned_edge=LEFT)
        card = Rectangle(width=CARD * SCALE, height=H, stroke_color=INK2, stroke_width=3)
        card.move_to([X0, Y, 0], aligned_edge=LEFT)
        edge = txt(f"{CARD:.0f} GB", 26, INK2, mono=True).next_to(card, UP, buff=0.12).align_to(card, [1, 0, 0])
        self.play(FadeIn(sub), FadeIn(card), FadeIn(edge), run_time=0.7)

        def part(gb: float, start: float, color: str):
            return cell(gb * SCALE, H, color).move_to([X0 + start * SCALE, Y, 0], aligned_edge=LEFT)

        w, o = part(WEIGHTS, 0, RULE).set_stroke(INK2), part(OTHER, WEIGHTS, RULE).set_stroke(INK2)
        wl = txt(f"weights\n{WEIGHTS:.0f} GB", 26).move_to(w)
        ol = txt(f"other\n~{OTHER:.0f}", 22, INK2).move_to(o)
        self.play(FadeIn(w), FadeIn(wl), run_time=0.6)
        self.play(FadeIn(o), FadeIn(ol), run_time=0.6)

        base = WEIGHTS + OTHER
        t = ValueTracker(0)
        grow = always_redraw(lambda: part(max(0.05, PER_SEQ * t.get_value() / TOKENS), base, MEMORY))
        count = always_redraw(lambda: VGroup(
            txt(f"{t.get_value():>7,.0f} tokens", 34, INK, mono=True, bold=True),
            txt(f"{PER_SEQ * t.get_value() / TOKENS:.2f} GB of cache", 34, MEMORY, mono=True, bold=True),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([X0, -1.25, 0], aligned_edge=LEFT))
        self.add(grow, count)
        self.play(t.animate.set_value(TOKENS), run_time=4.0, rate_func=lambda x: x)
        grow.clear_updaters()
        self.wait(0.8)

        room = int((CARD - base) // PER_SEQ)
        name = txt("1 conversation", 34, INK, mono=True, bold=True)
        size = txt(f"{PER_SEQ:.2f} GB of cache", 34, MEMORY, mono=True, bold=True)
        lines = VGroup(name, size).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([X0, -1.25, 0], aligned_edge=LEFT)
        count.clear_updaters()
        self.play(FadeOut(count), FadeIn(lines), run_time=0.4)
        for n in range(2, room + 2):
            over = n > room
            c = WASTE if over else MEMORY
            seq = part(PER_SEQ, base + (n - 1) * PER_SEQ, c)
            new = VGroup(txt(f"{n} conversations", 34, INK, mono=True, bold=True),
                         txt(f"{n * PER_SEQ:.1f} GB of cache", 34, c, mono=True, bold=True))
            new.arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([X0, -1.25, 0], aligned_edge=LEFT)
            self.play(FadeIn(seq), FadeOut(lines), FadeIn(new), run_time=0.8)
            lines = new
            self.wait(0.7)
        limit = DashedLine([X0 + CARD * SCALE, Y - H / 2 - 0.25, 0], [X0 + CARD * SCALE, Y + H / 2 + 0.1, 0],
                           color=WASTE, stroke_width=5)
        oom = txt("does not fit", 28, WASTE, bold=True).next_to(limit, DOWN, buff=0.1).align_to(limit, [1, 0, 0])
        self.play(FadeIn(limit), FadeIn(oom), run_time=0.5)
        note = txt(f"{TOKENS:,} tokens each: {room} conversations fit, number {room + 1} does not.", 28, INK, bold=True)
        note.to_edge(DOWN, buff=0.45)
        self.play(FadeIn(note), run_time=0.5)
        self.wait(3.2)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
