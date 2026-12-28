"""gqa_groups: the same 32 query heads while the K/V heads they read go from 32 to 8 to 1.

Head counts and bytes come from inference_lab.kv_math (the Llama-3-8B shape in BF16).
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    FadeOut,
    Group,
    LaggedStart,
    Line,
    ReplacementTransform,
    VGroup,
)

from inference_lab.kv_math import LLAMA3_8B, kv_bytes_per_token_variant

M = LLAMA3_8B
STEPS = [("MHA", "mha", M.q_heads), (f"GQA-{M.kv_heads}", "gqa", M.kv_heads), ("MQA", "mqa", 1)]
X0, WIDE, QY, KY = -6.35, 12.7, 1.55, -0.35
PITCH = WIDE / M.q_heads


def kv_row(heads: int) -> VGroup:
    """`heads` boxes, each as wide as one head's K and V, centred over the group that reads it."""
    group = WIDE / heads
    w = PITCH - 0.08
    return VGroup(*[cell(w, 0.62, MEMORY).move_to([X0 + group * (i + 0.5), KY, 0]) for i in range(heads)])


def wires(heads: int) -> VGroup:
    g = M.q_heads // heads
    return VGroup(*[Line([X0 + PITCH * (i + 0.5), QY - 0.33, 0], [X0 + PITCH * g * (i // g + 0.5), KY + 0.33, 0],
                         color=INK2, stroke_width=2.5) for i in range(M.q_heads)])


class GqaGroups(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("Query heads stay. K/V heads are shared.")), run_time=0.6)
        q = VGroup(*[cell(PITCH - 0.08, 0.62, COMPUTE).move_to([X0 + PITCH * (i + 0.5), QY, 0]) for i in range(M.q_heads)])
        ql = txt(f"{M.q_heads} query heads: each asks its own question", 26, COMPUTE).move_to([X0, 2.2, 0], aligned_edge=LEFT)
        self.play(FadeIn(ql), LaggedStart(*[FadeIn(c) for c in q], lag_ratio=0.02), run_time=0.9)

        full = kv_bytes_per_token_variant(M, "mha")
        row = line = label = None
        for name, variant, heads in STEPS:
            b = kv_bytes_per_token_variant(M, variant)
            g = M.q_heads // heads
            new_row, new_line = kv_row(heads), wires(heads)
            what = {1: "every query head has its own"}.get(g, f"{g} query heads read {'each one' if heads > 1 else 'it'}")
            new_label = VGroup(
                VGroup(txt(name, 40, INK, bold=True),
                       txt(f"{heads} K/V head{'s' if heads > 1 else ''}: {what}", 28, MEMORY)).arrange(RIGHT, buff=0.4),
                txt(f"cache per token: {b / 1024:,.0f} KiB" + (f"   {full / b:.0f}× smaller" if g > 1 else ""),
                    32, INK, mono=True),
            ).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([X0, -1.75, 0], aligned_edge=LEFT)
            if row is None:
                self.play(LaggedStart(*[FadeIn(c) for c in new_row], lag_ratio=0.02), FadeIn(new_line), run_time=1.0)
                self.play(FadeIn(new_label, shift=0.1 * UP), run_time=0.5)
            else:  # neighbours slide together until one box is left in each group
                k = len(row) // heads
                self.play(FadeOut(label), run_time=0.3)
                self.play(*[ReplacementTransform(VGroup(*row[i * k:(i + 1) * k]), new_row[i]) for i in range(heads)],
                          ReplacementTransform(line, new_line), run_time=1.6)
                self.play(FadeIn(new_label, shift=0.1 * UP), run_time=0.5)
            row, line, label = new_row, new_line, new_label
            self.wait(2.2)
        note = txt(f"{M.name} ships GQA-{M.kv_heads}: {M.q_heads // M.kv_heads}× less cache, with all {M.q_heads} query heads.",
                   26, INK2).to_edge(DOWN, buff=0.4)
        self.play(FadeIn(note), run_time=0.5)
        self.wait(3.0)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
