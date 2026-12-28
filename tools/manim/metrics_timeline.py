"""metrics_timeline: TTFT, ITL, TPOT, E2E and tokens/s read off one request's timeline.

The arrival, queue, prefill and token times are a made-up example (said on screen); every metric
is computed from them by inference_lab.metrics.latency.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, WASTE, IEScene, cell, txt
from manim import DOWN, LEFT, RIGHT, UP, Brace, FadeIn, FadeOut, Group, GrowFromEdge, VGroup, linear

from inference_lab.metrics import latency

QUEUE, PREFILL = 40, 120  # ms
TIMES = [160, 185, 210, 235, 330, 355, 380, 405]  # ms after arrival; another prompt stalls token 5
X0, SCALE, Y = -6.35, 12.6 / TIMES[-1], 1.35


def x(ms: float) -> float:
    return X0 + ms * SCALE


def bar(a: float, b: float, color: str, h: float = 0.6):
    return cell((b - a) * SCALE, h, color).move_to([x(a), Y, 0], aligned_edge=LEFT)


class MetricsTimeline(IEScene):
    def construct(self) -> None:
        m = latency(0, TIMES)
        n = len(TIMES)
        self.play(FadeIn(self.title("One request, five numbers")),
                  FadeIn(txt("example times in ms", 24, INK2).to_corner(UP + RIGHT, buff=0.5)), run_time=0.6)
        rows: list = []

        def result(name: str, value: str, why: str) -> None:
            y = -0.85 - 0.56 * len(rows)
            r = VGroup(txt(name, 27, INK, bold=True).move_to([X0, y, 0], aligned_edge=LEFT),
                       txt(value, 27, INK, mono=True).move_to([X0 + 1.5, y, 0], aligned_edge=LEFT),
                       txt(why, 24, INK2).move_to([X0 + 7.1, y, 0], aligned_edge=LEFT))
            rows.append(r)
            self.play(FadeIn(r, shift=0.1 * UP), run_time=0.5)

        q, p = bar(0, QUEUE, WASTE), bar(QUEUE, QUEUE + PREFILL, COMPUTE)
        ql = txt("queue", 24, WASTE).next_to(q, UP, buff=0.12)
        pl = txt("prefill: read the prompt", 24, COMPUTE).next_to(p, UP, buff=0.12)
        self.play(GrowFromEdge(q, LEFT), FadeIn(ql), run_time=0.6, rate_func=linear)
        self.play(GrowFromEdge(p, LEFT), FadeIn(pl), run_time=1.2, rate_func=linear)

        def token(i: int):
            c = cell(0.3, 0.6, MEMORY).move_to([x(TIMES[i]) + 0.15, Y, 0])
            return VGroup(c, txt(str(i + 1), 24, INK).move_to(c))

        toks = [token(0)]
        self.play(FadeIn(toks[0]), run_time=0.3)
        b1 = Brace(VGroup(q, p), DOWN, buff=0.1, color=INK)
        l1 = txt("TTFT", 28, INK, bold=True).next_to(b1, DOWN, buff=0.08)
        self.play(FadeIn(b1), FadeIn(l1), run_time=0.5)
        result("TTFT", f"{m.ttft} ms", f"wait for the first token: {QUEUE} + {PREFILL}")
        self.wait(1.4)

        for i in range(1, n):
            toks.append(token(i))
            self.play(FadeIn(toks[i]), run_time=0.18 * m.itl[i - 1] / 25)
        worst = max(range(n - 1), key=lambda i: m.itl[i])
        gap = VGroup(toks[worst], toks[worst + 1])
        b2 = Brace(gap, UP, buff=0.1, color=WASTE)
        l2 = txt(f"{m.itl[worst]} ms stall", 24, WASTE).next_to(b2, UP, buff=0.06)
        self.play(FadeIn(b2), FadeIn(l2), run_time=0.5)
        result("ITL", ", ".join(str(g) for g in m.itl), "every gap between tokens")
        self.wait(1.6)
        b3 = Brace(VGroup(*toks), DOWN, buff=0.1, color=INK)
        l3 = txt(f"{n - 1} gaps", 28, INK, bold=True).next_to(b3, DOWN, buff=0.08)
        self.play(FadeIn(b3), FadeIn(l3), run_time=0.5)
        result("TPOT", f"{sum(m.itl)} / {n - 1} = {m.tpot:g} ms", "the average gap")
        self.wait(1.4)
        result("E2E", f"{m.ttft} + {n - 1} × {m.tpot:g} = {m.e2e} ms", "the whole answer")
        self.wait(1.2)
        result("Speed", f"1000 / {m.tpot:g} = {1000 / m.tpot:.1f} tok/s", "what one user sees")
        self.wait(1.2)
        tail = txt(f"The average, {m.tpot:g} ms, hides the {max(m.itl)} ms stall. That is why teams also watch p99 ITL.",
                   24, WASTE)
        tail.to_edge(DOWN, buff=0.2)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.2)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
