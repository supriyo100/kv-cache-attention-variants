"""batch_tradeoff: a bigger batch raises throughput and TPOT together; goodput picks the batch.

inference_lab.metrics.decode_point: Llama-3-8B on an H100, 4,096 cached tokens per sequence.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, WASTE, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    DashedLine,
    FadeIn,
    FadeOut,
    Group,
    GrowFromEdge,
    SurroundingRectangle,
    VGroup,
)

from inference_lab.kv_math import H100_SXM, LLAMA3_8B
from inference_lab.metrics import best_batch, decode_point

BATCHES, CONTEXT, TARGET = (1, 4, 16, 32, 64), 4096, 0.010
LX, RX, MAXW, H = -5.2, 1.3, 3.9, 0.5


class BatchTradeoff(IEScene):
    def construct(self) -> None:
        pts = [decode_point(LLAMA3_8B, H100_SXM, b, CONTEXT) for b in BATCHES]
        tmax, qmax = max(p.tpot for p in pts), max(p.tokens_per_s for p in pts)
        self.play(FadeIn(self.title("How many requests should run together?")), run_time=0.6)
        self.play(FadeIn(txt("Batch", 25, INK2).move_to([-6.7, 2.45, 0], aligned_edge=LEFT)),
                  FadeIn(txt("TPOT: wait per token", 25, MEMORY, bold=True).move_to([LX, 2.45, 0], aligned_edge=LEFT)),
                  FadeIn(txt("Throughput: all users", 25, COMPUTE, bold=True).move_to([RX, 2.45, 0], aligned_edge=LEFT)),
                  run_time=0.5)
        rows = []
        for i, p in enumerate(pts):
            y = 1.75 - 0.78 * i
            a = cell(MAXW * p.tpot / tmax, H, MEMORY).move_to([LX, y, 0], aligned_edge=LEFT)
            b = cell(MAXW * p.tokens_per_s / qmax, H, COMPUTE).move_to([RX, y, 0], aligned_edge=LEFT)
            n = txt(str(p.batch), 30, INK, mono=True, bold=True).move_to([-6.6, y, 0], aligned_edge=LEFT)
            al = txt(f"{1e3 * p.tpot:.1f} ms", 24, INK, mono=True).move_to(a).align_to(a, LEFT).shift(0.12 * RIGHT)
            bl = txt(f"{p.tokens_per_s:,.0f}/s", 24, INK, mono=True).next_to(b, RIGHT, buff=0.15)
            self.play(FadeIn(n), GrowFromEdge(a, LEFT), GrowFromEdge(b, LEFT), FadeIn(al), FadeIn(bl), run_time=0.9)
            self.wait(0.6)
            rows.append(VGroup(n, a, b, al, bl))
        tx = LX + MAXW * TARGET / tmax
        line = DashedLine([tx, 2.15, 0], [tx, -1.75, 0], color=SHARED, stroke_width=3)
        ll = txt(f"target: {1e3 * TARGET:.0f} ms", 24, SHARED).next_to(line, DOWN, buff=0.08)
        self.play(FadeIn(line), FadeIn(ll), run_time=0.6)
        self.wait(1.0)
        best = best_batch(pts, TARGET)
        for r, p in zip(rows, pts):
            if p.tpot > TARGET:
                self.play(r[1].animate.set_stroke(WASTE).set_fill(WASTE, opacity=0.35),
                          r[2].animate.set_stroke(WASTE).set_fill(WASTE, opacity=0.35), run_time=0.5)
        box = SurroundingRectangle(rows[pts.index(best)], color=INK, buff=0.1, stroke_width=2.5)
        self.play(FadeIn(box), run_time=0.5)
        self.wait(1.0)
        tail = VGroup(txt(f"Batch {pts[-1].batch} is busier but misses the target. Batch {best.batch} has the best goodput.",
                          27, INK, bold=True),
                      txt("Goodput counts only the tokens that arrive on time.", 25, INK),
                      txt(f"Calculated: {LLAMA3_8B.name} on an H100, {CONTEXT:,} tokens each, at best.", 24, INK2))
        tail.arrange(DOWN, buff=0.13).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.4)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
