"""strategy_picker: compute a number, find what runs out, fix that, compute again.

The walk is K17's workload (a): 128K-token documents, Llama-3-70B on eight H100s. Every number
comes from inference_lab.kv_math.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, RULE, SHARED, WASTE, IEScene, at, cell, txt
from manim import FadeIn, FadeOut, LaggedStart, VGroup

from inference_lab.kv_math import (
    H100_SXM,
    LLAMA3_70B,
    kv_budget_bytes,
    kv_cache_bytes,
    weight_bytes,
)

M, N, DOC = LLAMA3_70B, 8, 131_072
WEIGHTS = weight_bytes(M) / 1e9
TOTAL = N * H100_SXM.hbm_gb
FREE = kv_budget_bytes(TOTAL, WEIGHTS, 0.9) / 1e9
ONE, HALF = kv_cache_bytes(M, DOC) / 1e9, kv_cache_bytes(M, DOC, "fp8") / 1e9
FITS, FITS8 = int(FREE // ONE), int(FREE // HALF)
X0, SPAN = -6.35, 12.7
UNIT = SPAN / TOTAL


class StrategyPicker(IEScene):
    def ask(self, i: int, q: str, a: str, color: str) -> None:
        y = 2.2 - 0.72 * i
        question = at(txt(q, 27), X0, y)
        self.play(FadeIn(question), run_time=0.5)
        self.wait(0.7)
        self.play(FadeIn(at(txt(a, 27, color, bold=True), 0.35, y)), run_time=0.4)

    def docs(self, n: int, gb: float, y: float, h: float) -> VGroup:
        return VGroup(*[at(cell(UNIT * gb - 0.05, h, MEMORY), X0 + UNIT * (WEIGHTS + i * gb) + 0.03, y) for i in range(n)])

    def construct(self) -> None:
        self.play(FadeIn(self.title("Find what runs out first, then fix that")), run_time=0.6)
        y = -1.75
        frame = at(cell(SPAN, 1.0, RULE), X0, y)
        cap = at(txt(f"{N} GPUs, {TOTAL:g} GB together", 24, INK2), X0, -0.95)
        self.play(FadeIn(frame), FadeIn(cap), run_time=0.6)
        self.ask(0, "Do the weights fit?", f"yes, {WEIGHTS:.0f} GB of {TOTAL:g}", COMPUTE)
        w = at(cell(UNIT * WEIGHTS, 1.0, COMPUTE), X0, y)
        self.play(FadeIn(w), FadeIn(txt("weights", 24).move_to(w)), run_time=0.5)
        self.wait(0.6)
        self.ask(1, "How big is one 128K document?", f"{ONE:.0f} GB of cache", MEMORY)
        d = self.docs(FITS, ONE, y, 0.86)
        self.play(FadeIn(d[0]), run_time=0.5)
        self.wait(0.6)
        self.ask(2, "How many fit at once?", f"{FITS}, then memory runs out", WASTE)
        reserve = at(txt("10% kept free", 22, INK2), 0, -2.6)
        reserve.move_to([X0 + SPAN - 1.0, -2.55, 0])
        self.play(LaggedStart(*[FadeIn(c) for c in d[1:]], lag_ratio=0.35), FadeIn(reserve), run_time=1.8)
        self.wait(1.2)
        self.ask(3, "Need more? Halve each number.", f"8-bit cache: {FITS8} fit", SHARED)
        small = self.docs(FITS8, HALF, y, 0.86)
        self.play(FadeOut(d), LaggedStart(*[FadeIn(c) for c in small], lag_ratio=0.12), run_time=1.8)
        self.wait(0.8)
        note = txt("Try the fixes that can't change an answer first. Test the others.", 26, INK, bold=True)
        note.move_to([0, -3.2, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.close(3.2)
