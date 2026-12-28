"""mqa_share: four query heads read one shared K/V head, and still look at different tokens.

The queries and shared keys are the default numbers of the K05 gqa-diversity widget
(tests/test_kv_track_numbers.py::test_k05_gqa_diversity_widget_default); the weights are computed
here with inference_lab.transformer_basics.softmax.
"""

from __future__ import annotations

import math

from ie_style import COMPUTE, INK, INK2, MEMORY, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    FadeOut,
    Group,
    GrowFromEdge,
    LaggedStart,
    Line,
    Rectangle,
    ReplacementTransform,
    VGroup,
)

from inference_lab.transformer_basics import softmax

Q = [[1, 0], [0, 1], [1, 1], [-1, 0.5]]
K0 = [[1, 0], [0, 1], [0.5, 0.5]]
ROWS = [softmax([sum(a * b for a, b in zip(q, k, strict=True)) / math.sqrt(2) for k in K0]) for q in Q]
HEADS, TOKENS = len(Q), len(K0)
QX, KX, AX = -5.7, -1.85, 2.0  # left edges: queries, K/V strips, attention rows
CW = 0.95


def y_of(i: int) -> float:
    return 1.35 - 1.0 * i


def strip(y: float) -> VGroup:
    return VGroup(*[cell(CW - 0.06, 0.6, MEMORY) for _ in range(TOKENS)]).arrange(RIGHT, buff=0.06).move_to([KX, y, 0], aligned_edge=LEFT)


class MqaShare(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("MQA: one shared memory, many questions")), run_time=0.6)
        qs = VGroup(*[cell(1.7, 0.6, COMPUTE).move_to([QX - 0.6, y_of(i), 0], aligned_edge=LEFT) for i in range(HEADS)])
        qt = VGroup(*[txt(f"query {i + 1}", 26).move_to(qs[i]) for i in range(HEADS)])
        head_k = txt("K/V kept in the cache", 26, MEMORY).move_to([KX, 2.2, 0], aligned_edge=LEFT)
        strips = VGroup(*[strip(y_of(i)) for i in range(HEADS)])

        def wire(i: int, y: float) -> Line:
            return Line(qs[i].get_right() + 0.08 * RIGHT, [KX - 0.1, y, 0], color=INK2, stroke_width=3)

        wires = VGroup(*[wire(i, y_of(i)) for i in range(HEADS)])
        cap = txt(f"MHA: {HEADS} heads, {HEADS} separate copies of the past", 28, INK, bold=True).to_edge(DOWN, buff=1.0)
        self.play(FadeIn(qs), FadeIn(qt), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(s) for s in strips], lag_ratio=0.15), FadeIn(wires), FadeIn(head_k), FadeIn(cap), run_time=1.0)
        self.wait(2.0)

        mid = (y_of(0) + y_of(HEADS - 1)) / 2
        one, new_wires = strip(mid), VGroup(*[wire(i, mid) for i in range(HEADS)])
        cap2 = txt(f"MQA: {HEADS} heads, 1 shared copy. {HEADS}× less cache.", 28, INK, bold=True).to_edge(DOWN, buff=1.0)
        self.play(*[ReplacementTransform(strips[i], one if i == 0 else one.copy()) for i in range(HEADS)],
                  ReplacementTransform(wires, new_wires), FadeOut(cap), FadeIn(cap2), run_time=1.6)
        self.wait(1.8)

        head_a = txt("where each head looks", 26, COMPUTE).move_to([AX, 2.2, 0], aligned_edge=LEFT)
        toks = VGroup(*[txt(f"token {j + 1}", 22, INK2).move_to([AX + 1.45 * j + 0.65, y_of(0) + 0.45, 0]) for j in range(TOKENS)])
        self.play(FadeIn(head_a), FadeIn(toks), run_time=0.5)
        for i, row in enumerate(ROWS):
            bars, nums = VGroup(), VGroup()
            for j, p in enumerate(row):
                x = AX + 1.45 * j
                track = Rectangle(width=1.3, height=0.26, stroke_color=INK2, stroke_width=1.5).move_to([x, y_of(i) + 0.1, 0], aligned_edge=LEFT)
                fill = Rectangle(width=1.3 * p, height=0.26, stroke_width=0, fill_color=COMPUTE, fill_opacity=1).move_to([x, y_of(i) + 0.1, 0], aligned_edge=LEFT)
                self.add(track)
                bars.add(fill)
                nums.add(txt(f"{100 * p:.0f}%", 24, INK, mono=True).move_to([x + 0.65, y_of(i) - 0.25, 0]))
            self.play(*[GrowFromEdge(b, LEFT) for b in bars], FadeIn(nums), qs[i].animate.set_stroke(INK, width=5), run_time=0.8)
            self.wait(0.5)
        note = txt("Same keys, different questions, so four different answers.", 26, INK2).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(note, shift=0.1 * UP), run_time=0.5)
        self.wait(3.2)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
