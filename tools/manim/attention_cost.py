"""attention_cost: every token compares itself with every earlier one, so the work grows as a square.

The grid counts are drawn; the FLOP comparison comes from inference_lab.kv_math for Llama-3-8B.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, RULE, WASTE, IEScene, at, cell, txt
from manim import LEFT, FadeIn, FadeOut, GrowFromEdge, LaggedStart, VGroup

from inference_lab.kv_math import LLAMA3_8B, attention_flops, linear_flops

M = LLAMA3_8B
LIN = linear_flops(M, 1) / 1e9
CTX = (8_192, 32_768, 131_072)
ATT = [attention_flops(M, 1, t) / 1e9 for t in CTX]
SIDE = 3.6
GX, GY = -6.1, 1.75
BX, UNIT = 0.2, 5.0 / max(ATT)


def grid(n: int) -> VGroup:
    s = SIDE / n
    return VGroup(*[cell(s * 0.88, s * 0.88, COMPUTE).move_to([GX + s * (c + 0.5), GY - s * (r + 0.5), 0])
                    for r in range(n) for c in range(r + 1)])


class AttentionCost(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("Twice the text, about four times the comparisons")), run_time=0.6)
        g, lab = None, None
        for n in (4, 8, 16):
            new = grid(n)
            nl = at(txt(f"{n} tokens: {len(new)} comparisons", 27, INK, bold=True), GX, -2.25)
            out = [FadeOut(g), FadeOut(lab)] if g else []
            self.play(*out, FadeIn(nl), LaggedStart(*[FadeIn(c) for c in new], lag_ratio=1.5 / len(new)), run_time=1.5)
            self.wait(1.0)
            g, lab = new, nl
        side = at(txt("each row: one token looking back", 24, INK2), GX, 2.15)
        self.play(FadeIn(side), run_time=0.4)

        head = at(txt(f"{M.name}: work for one new token", 27, INK, bold=True), BX, 2.15)
        l1 = at(txt("everything else, at any length", 24, INK2), BX, 1.6)
        lin = at(cell(UNIT * LIN, 0.45, RULE), BX, 1.15)
        lv = at(txt(f"{LIN:.0f} GFLOP", 24, INK), BX + UNIT * LIN + 0.15, 1.15)
        self.play(FadeIn(head), FadeIn(l1), GrowFromEdge(lin, LEFT), FadeIn(lv), run_time=0.9)
        self.wait(0.8)
        for i, (t, a) in enumerate(zip(CTX, ATT, strict=True)):
            y = 0.45 - 1.0 * i
            color = WASTE if a > LIN else COMPUTE
            name = at(txt(f"attention after {t // 1024}K tokens", 24, INK2), BX, y)
            b = at(cell(UNIT * a, 0.45, color), BX, y - 0.43)
            v = txt(f"{a:.0f} GFLOP", 24, INK, bold=True)
            v.move_to(b) if UNIT * a > 3 else at(v, BX + UNIT * a + 0.15, y - 0.43)
            self.play(FadeIn(name), GrowFromEdge(b, LEFT), FadeIn(v), run_time=0.9)
            self.wait(0.6)
        note = txt("Only attention grows with the text. Past about 30K tokens it is most of the work.", 26, INK, bold=True)
        note.move_to([0, -3.15, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.close(3.2)
