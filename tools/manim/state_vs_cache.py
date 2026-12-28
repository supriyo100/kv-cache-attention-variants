"""state_vs_cache: a cache gains one row per token, a linear-attention state never changes size.

Element counts come from inference_lab.linear_attn for one head with d_k = d_v = 128 (K08).
Both bars are to scale.
"""

from __future__ import annotations

from ie_style import INK, INK2, MEMORY, SHARED, WASTE, IEScene, at, cell, txt
from manim import UP, DashedLine, FadeIn, FadeOut, ValueTracker, VGroup, always_redraw, linear

from inference_lab.linear_attn import cache_elems, state_elems

D = 128
STATE = state_elems(D, D)
CROSS = next(t for t in range(1, 1000) if cache_elems(t, D, D) > STATE)
SHOW, LONG = 120, 100_000
X0, SPAN = -6.35, 12.7
UNIT = SPAN / cache_elems(SHOW, D, D)


class StateVsCache(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("A cache grows. A state does not.")), run_time=0.6)
        t = ValueTracker(1)

        def n() -> int:
            return max(1, round(t.get_value()))

        count = always_redraw(lambda: at(txt(f"tokens read: {n()}", 30, INK2, mono=True), X0, 2.2))
        c_head = at(txt("cache: a key and a value for every token", 26, MEMORY), X0, 1.45)
        c_bar = always_redraw(lambda: at(cell(UNIT * cache_elems(n(), D, D), 0.7, MEMORY), X0, 0.8))
        c_num = always_redraw(lambda: at(txt(f"{cache_elems(n(), D, D):,} numbers", 28, bold=True, mono=True), X0, 0.1))
        s_head = at(txt("state: one matrix, every token is folded in", 26, SHARED), X0, -0.7)
        s_bar = at(cell(UNIT * STATE, 0.7, SHARED), X0, -1.35)
        s_num = at(txt(f"{STATE:,} numbers, always", 28, bold=True, mono=True), X0, -2.05)
        self.play(*[FadeIn(m) for m in (count, c_head, c_bar, c_num)], run_time=0.6)
        self.play(*[FadeIn(m) for m in (s_head, s_bar, s_num)], run_time=0.6)
        self.wait(0.8)
        self.play(t.animate.set_value(CROSS), run_time=3.6, rate_func=linear)
        x = X0 + UNIT * STATE
        mark = DashedLine([x, 1.25, 0], [x, -1.75, 0], color=INK2, stroke_width=3)
        ml = at(txt(f"equal at about {CROSS} tokens", 24, INK), x + 0.2, -0.05)
        self.play(FadeIn(mark), FadeIn(ml), run_time=0.5)
        self.wait(1.4)
        self.play(t.animate.set_value(SHOW), s_bar.animate.set_stroke(width=5), run_time=2.6, rate_func=linear)
        self.wait(0.4)
        far = VGroup(txt(f"At {LONG:,} tokens the cache holds {cache_elems(LONG, D, D):,} numbers.", 26, MEMORY, bold=True),
                     txt("The price: a state blends the past, so it can't look up one exact word.", 26, WASTE, bold=True))
        at(far[0], X0, -2.75), at(far[1], X0, -3.3)
        self.play(FadeOut(ml), FadeIn(far[0], shift=0.1 * UP), run_time=0.5)
        self.wait(1.4)
        self.play(FadeIn(far[1], shift=0.1 * UP), run_time=0.5)
        self.close(3.2)
