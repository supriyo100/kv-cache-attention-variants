"""chunked_prefill: a 4,096-token prompt arrives while another request is streaming.

inference_lab.metrics.long_prompt_arrives runs the scheduler simulator (Llama-3-8B on an H100,
roofline step times) with prefill-only iterations and with a 512-token budget per iteration.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, WASTE, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    UP,
    Brace,
    FadeIn,
    FadeOut,
    Group,
    Line,
    ValueTracker,
    VGroup,
    always_redraw,
    linear,
)

from inference_lab.metrics import long_prompt_arrives

PROMPT, BUDGET, SPAN = 4096, 512, 0.24  # seconds shown
X0, SCALE = -4.9, 11.4 / SPAN


def x(t: float) -> float:
    return X0 + t * SCALE


class ChunkedPrefill(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title(f"B's {PROMPT:,}-token prompt arrives while A is streaming")), run_time=0.6)
        now = ValueTracker(0.0)
        runs = [("Whole prompt at once", long_prompt_arrives("continuous", PROMPT, BUDGET), 2.35),
                (f"In chunks, {BUDGET} tokens per step", long_prompt_arrives("chunked", PROMPT, BUDGET), -0.65)]
        for head, (_, lb, times, arrive), top in runs:
            self.play(FadeIn(txt(head, 27, INK, bold=True).move_to([-6.6, top, 0], aligned_edge=LEFT)),
                      FadeIn(txt("A's tokens", 24, MEMORY).move_to([-6.6, top - 0.7, 0], aligned_edge=LEFT)),
                      FadeIn(txt("B's prefill", 24, COMPUTE).move_to([-6.6, top - 1.3, 0], aligned_edge=LEFT)),
                      run_time=0.5)

            def draw(times=times, arrive=arrive, ttft=lb.ttft, y=top):
                t, g = now.get_value(), VGroup()
                g.add(Line([x(0), y - 0.95, 0], [x(max(t, 0.001)), y - 0.95, 0], color=INK2, stroke_width=1.5))
                g.add(*[Line([x(s), y - 0.9, 0], [x(s), y - 0.5, 0], color=MEMORY, stroke_width=4)
                        for s in times if s <= t])
                if t > arrive + 0.002:
                    w = (min(t, arrive + ttft) - arrive) * SCALE
                    g.add(cell(w, 0.36, COMPUTE).move_to([x(arrive), y - 1.3, 0], aligned_edge=LEFT))
                return g

            self.add(always_redraw(draw))
        self.play(now.animate.set_value(SPAN), run_time=8, rate_func=linear)
        for (_, (la, lb, times, arrive), top) in runs:
            i = max(range(len(la.itl)), key=lambda j: la.itl[j])
            span = Line([x(times[i]), top - 0.5, 0], [x(times[i + 1]), top - 0.5, 0])
            bad = la.itl[i] > 0.02
            b = Brace(span, UP, buff=0.05, color=WASTE if bad else INK2)
            lab = txt(f"longest gap {1e3 * la.itl[i]:.0f} ms", 25, WASTE if bad else INK, bold=True)
            lab.next_to(b, UP, buff=0.05)
            ttft = txt(f"B's TTFT {1e3 * lb.ttft:.0f} ms", 25, INK).move_to(
                [x(arrive + lb.ttft) + 0.2, top - 1.3, 0], aligned_edge=LEFT)
            self.play(FadeIn(b), FadeIn(lab), FadeIn(ttft), run_time=0.6)
            self.wait(1.8)
        t1, t2 = (r[1][1].ttft for r in runs)
        tail = VGroup(txt(f"A never freezes, and B waits only {1e3 * (t2 - t1):.0f} ms longer.", 27, INK, bold=True),
                      txt("Calculated: Llama-3-8B on an H100, at best. Real servers are slower.", 24, INK2))
        tail.arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.2)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
