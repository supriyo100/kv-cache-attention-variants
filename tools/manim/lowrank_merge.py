"""lowrank_merge: fewer numbers per token (low rank), or one direction for two layers (merging).

Low-rank sizes come from inference_lab.lowrank (4,096 tokens, 128 channels, rank 32); the merge is
K14's pencil example a = (3, 4), b = (0, 2) through lowrank.slerp_merge.
"""

from __future__ import annotations

import torch
from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, IEScene, at, cell, txt
from manim import DOWN, UP, Arrow, FadeIn, FadeOut, ReplacementTransform, Transform, VGroup

from inference_lab.lowrank import lowrank_bytes_ratio, slerp_merge

T, D, R = 4096, 128, 32
DENSE, SMALL = T * D, round(lowrank_bytes_ratio(T, D, R) * T * D)
A, B = (3.0, 4.0), (0.0, 2.0)
DIR, NA, NB = slerp_merge(torch.tensor(A, dtype=torch.float64), torch.tensor(B, dtype=torch.float64))
W, H = 3.2, 3.2
X0, TOP = -6.2, 1.5
O, U = (2.3, -1.75), 0.72


def vec(x: float, y: float, color: str, width: float = 7) -> Arrow:
    return Arrow([*O, 0], [O[0] + U * x, O[1] + U * y, 0], buff=0, color=color, stroke_width=width,
                 max_tip_length_to_length_ratio=0.12)


class LowrankMerge(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("Store fewer numbers, not fewer tokens")), run_time=0.6)
        h1 = at(txt("Low rank: few directions", 27, SHARED, bold=True), X0, 2.2)
        dense = cell(W, H, MEMORY).move_to([X0 + W / 2, TOP - H / 2, 0])
        dl = VGroup(txt(f"{T:,} tokens", 24), txt(f"× {D} channels", 24)).arrange(DOWN, buff=0.12).move_to(dense)
        num = at(txt(f"{DENSE:,} numbers", 26, INK, bold=True), X0, -2.15)
        self.play(FadeIn(h1), FadeIn(dense), FadeIn(dl), FadeIn(num), run_time=0.8)
        self.wait(1.4)
        thin = cell(W * R / D, H, SHARED).move_to([X0 + W * R / D / 2, TOP - H / 2, 0])
        basis = cell(W, 0.35, SHARED).move_to([X0 + W * R / D + 0.3 + W / 2, TOP - 0.175, 0])
        tl = at(txt(f"{R} per token", 24), X0 + W * R / D + 0.3, TOP - 1.7)
        bl = at(txt("one shared basis", 24), X0 + W * R / D + 0.3, TOP - 0.65)
        num2 = at(txt(f"{SMALL:,} numbers, {100 * SMALL / DENSE:.0f}%", 26, INK, bold=True), X0, -2.15)
        self.play(FadeOut(dl), ReplacementTransform(dense, VGroup(thin, basis)), run_time=1.5)
        self.play(FadeIn(tl), FadeIn(bl), FadeOut(num), FadeIn(num2), run_time=0.6)
        self.wait(2.0)

        h2 = at(txt("Merging: two layers, one direction", 27, SHARED, bold=True), 0.35, 2.2)
        a, b = vec(*A, MEMORY), vec(*B, COMPUTE)
        al = txt("layer 8", 24, MEMORY).next_to(a.get_end(), buff=0.15)
        bl2 = txt("layer 9", 24, COMPUTE).next_to(b.get_end(), UP, buff=0.12).shift([-0.5, 0, 0])
        self.play(FadeIn(h2), FadeIn(a), FadeIn(b), FadeIn(al), FadeIn(bl2), run_time=0.9)
        self.wait(1.4)
        dx, dy = (float(v) for v in DIR)
        self.play(Transform(a, vec(dx * float(NA), dy * float(NA), SHARED, 6)),
                  Transform(b, vec(dx * float(NB), dy * float(NB), SHARED, 12)),
                  FadeOut(al), FadeOut(bl2), run_time=1.6)
        keep = VGroup(*[at(txt(s, 25), 3.75, y) for s, y in (
            ("stored:", 0.45), ("one direction", 0.0), (f"two lengths, {float(NA):g}, {float(NB):g}", -0.45))])
        num3 = at(txt(f"{D + 2} numbers for {2 * D}, {100 * (D + 2) / (2 * D):.0f}%", 26, INK, bold=True), 0.95, -2.15)
        self.play(FadeIn(keep), FadeIn(num3), run_time=0.6)
        self.wait(1.4)
        note = txt("Both rebuild an approximation, so check the answers before you ship it.", 26, INK2)
        note.move_to([0, -3.1, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.close(3.2)
