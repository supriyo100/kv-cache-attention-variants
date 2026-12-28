"""runbook_alarm: requests fill the memory budget until one does not fit, then two ways out.

The budget is K18's capacity check: the toy 7B with 100,000-token requests on an A100 40 GB, with
4 GB of workspace. Sizes come from inference_lab.kv_math.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, RULE, SHARED, WASTE, IEScene, at, cell, txt
from manim import RIGHT, DashedLine, FadeIn, FadeOut, Indicate, Transform, VGroup

from inference_lab.kv_math import TOY_7B, kv_cache_bytes, weight_bytes

M, TOKENS, CARD, WORK, WANT = TOY_7B, 100_000, 40.0, 4.0, 4
WEIGHTS = weight_bytes(M, "fp16") / 1e9
ONE, HALF = kv_cache_bytes(M, TOKENS, "fp16") / 1e9, kv_cache_bytes(M, TOKENS, "fp8") / 1e9
BASE = WEIGHTS + WORK
FITS = int((CARD - BASE) // ONE)
X0, UNIT, H = -6.35, 12.7 / 46, 0.95


class RunbookAlarm(IEScene):
    def reqs(self, gb: float, y: float, n: int) -> VGroup:
        out = VGroup()
        for i in range(n):
            c = at(cell(UNIT * gb - 0.05, H, MEMORY), X0 + UNIT * (BASE + i * gb) + 0.03, y)
            out.add(VGroup(c, txt(str(i + 1), 26, bold=True).move_to(c)))
        return out

    def base(self, y: float) -> VGroup:
        w, k = at(cell(UNIT * WEIGHTS, H, COMPUTE), X0, y), at(cell(UNIT * WORK, H, SHARED), X0 + UNIT * WEIGHTS, y)
        return VGroup(w, k, txt(f"weights {WEIGHTS:g} GB", 25).move_to(w), txt("work", 24).move_to(k))

    def construct(self) -> None:
        self.play(FadeIn(self.title("The alarm: request 4 does not fit")), run_time=0.6)
        y = 1.2
        end = X0 + UNIT * CARD
        limit = DashedLine([end, 2.1, 0], [end, -2.7, 0], color=INK, stroke_width=4)
        ll = txt(f"the card ends at {CARD:g} GB", 24, INK).move_to([end + 0.1, 2.35, 0], aligned_edge=RIGHT)
        b = self.base(y)
        self.play(FadeIn(b), FadeIn(limit), FadeIn(ll), run_time=0.9)
        self.wait(0.8)
        r = self.reqs(ONE, y, WANT)
        for q in r[:FITS]:
            self.play(FadeIn(q, shift=0.25 * RIGHT), run_time=0.5)
            self.wait(0.25)
        used = at(txt(f"{BASE + FITS * ONE:.1f} GB used: fine", 26, INK2), X0, 0.4)
        self.play(FadeIn(used), run_time=0.3)
        self.wait(0.8)
        bad = r[FITS]
        bad[0].set_stroke(WASTE).set_fill("#40202a")
        over = at(txt(f"{BASE + WANT * ONE:.1f} GB needed: out of memory", 26, WASTE, bold=True), X0, 0.4)
        self.play(FadeIn(bad, shift=0.25 * RIGHT), FadeOut(used), FadeIn(over), run_time=0.6)
        self.play(Indicate(bad, color=WASTE, scale_factor=1.12), run_time=0.8)
        self.wait(1.4)

        f1 = at(txt("Fix 1: let it wait. Memory is safe, request 4 starts later.", 26, INK, bold=True), X0, 0.4)
        wait_box = at(cell(1.5, 0.45, RULE), end + 0.12, 0.4)
        self.play(FadeOut(over), FadeIn(f1), Transform(bad, VGroup(wait_box, txt("4 waits", 22).move_to(wait_box))), run_time=1.1)
        self.wait(1.8)
        y2 = -1.35
        b2, small = self.base(y2), self.reqs(HALF, y2, WANT)
        self.play(FadeIn(b2), run_time=0.5)
        for q in small:
            self.play(FadeIn(q, shift=0.2 * RIGHT), run_time=0.3)
        f2 = at(txt(f"Fix 2: store the cache in 8 bits. All {WANT} fit in {BASE + WANT * HALF:.1f} GB.", 26, INK, bold=True), X0, -2.15)
        self.play(FadeIn(f2), run_time=0.5)
        self.wait(1.0)
        note = txt("Same budget every time: weights + work + cache must stay under the line.", 25, INK2).move_to([0, -3.15, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.close(3.2)
