"""mla_latent: squeeze a token's 128 key/value views into one latent, cache that, read it directly.

Shapes and bytes come from inference_lab.kv_math (DeepSeek-V3: 128 heads of 128, latent 512,
RoPE key 64). The first bar pair is to scale; the cache rows below are zoomed so they can be read.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, IEScene, cell, txt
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

from inference_lab.kv_math import DEEPSEEK_V3, LLAMA3_70B, kv_bytes_per_token

M = DEEPSEEK_V3
FULL = 2 * M.q_heads * M.head_dim  # numbers MHA would cache per token per layer
D_C, D_R = M.mla_latent, M.mla_rope
SMALL = D_C + D_R
X0, WIDE, H = -6.35, 12.7, 0.62
ROWS, ROW_W, SHOWN = 4, 4.6, 6  # cached tokens drawn, zoomed row width, query heads drawn


def latent(width: float, h: float) -> VGroup:
    return VGroup(cell(width * D_C / SMALL, h, SHARED), cell(width * D_R / SMALL, h, COMPUTE)).arrange(RIGHT, buff=0)


class MlaLatent(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("MLA: store one compressed copy per token")), run_time=0.6)
        full = cell(WIDE, H, MEMORY).move_to([X0, 1.75, 0], aligned_edge=LEFT)
        fl = txt(f"one token, {M.q_heads} heads of keys and values: {FULL:,} numbers", 26, INK).move_to(full)
        self.play(FadeIn(full), FadeIn(fl), run_time=0.8)
        self.wait(1.6)
        small = latent(WIDE * SMALL / FULL, H).move_to([X0, 1.75, 0], aligned_edge=LEFT)
        sl = txt(f"compressed: {D_C} + {D_R} = {SMALL} numbers, {FULL / SMALL:.0f}× fewer (to scale)", 26, INK, bold=True)
        sl.next_to(small, RIGHT, buff=0.3)
        self.play(FadeOut(fl), ReplacementTransform(full, small), run_time=1.5)
        self.play(FadeIn(sl), run_time=0.5)
        self.wait(1.2)

        # the cache, zoomed: one short row per token
        cx = 6.35 - ROW_W
        head = txt("the cache (zoomed)", 26, INK2).move_to([cx, 0.85, 0], aligned_edge=LEFT)
        rows = VGroup(*[latent(ROW_W, 0.5).move_to([cx, 0.3 - 0.62 * i, 0], aligned_edge=LEFT) for i in range(ROWS)])
        names = VGroup(*[txt(f"token {i + 1}", 22, INK2).next_to(r, LEFT, buff=0.15) for i, r in enumerate(rows)])
        self.play(FadeIn(head), ReplacementTransform(small.copy(), rows[0]), FadeIn(names[0]), run_time=1.0)
        lab = VGroup(txt(f"content, {D_C}", 24).move_to(rows[0][0]), txt(f"{D_R}", 22).move_to(rows[0][1]))
        pos = txt("position", 22, COMPUTE).move_to([6.35, 0.85, 0], aligned_edge=RIGHT)
        self.play(FadeIn(lab), FadeIn(pos), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(VGroup(rows[i], names[i]), shift=0.15 * DOWN) for i in range(1, ROWS)], lag_ratio=0.35), run_time=1.3)
        self.wait(0.8)

        # reading: every head keeps its own view, folded into its query
        qx = X0
        qs = VGroup(*[cell(1.9, 0.36, COMPUTE).move_to([qx, 0.35 - 0.42 * i, 0], aligned_edge=LEFT) for i in range(SHOWN)])
        qt = VGroup(*[txt(f"head {i + 1}" if i < SHOWN - 1 else f"… head {M.q_heads}", 20).move_to(q) for i, q in enumerate(qs)])
        ql = txt("each head's own question", 26, COMPUTE).move_to([qx, 0.85, 0], aligned_edge=LEFT)
        to = names.get_left()[0] - 0.12
        wires = VGroup(*[Line(q.get_right() + 0.06 * RIGHT, [to, -0.63, 0], color=INK2, stroke_width=2.5) for q in qs])
        self.play(FadeIn(ql), LaggedStart(*[FadeIn(VGroup(q, t)) for q, t in zip(qs, qt, strict=True)], lag_ratio=0.1), run_time=0.9)
        self.play(FadeIn(wires), *[r.animate.set_stroke(INK) for r in rows], run_time=0.7)
        direct = txt("All heads read the compressed rows directly. No full keys or values are rebuilt.", 24, INK, bold=True)
        direct.move_to([X0, -2.45, 0], aligned_edge=LEFT)
        self.play(FadeIn(direct, shift=0.1 * UP), run_time=0.5)
        self.wait(2.0)
        a, b = kv_bytes_per_token(M), kv_bytes_per_token(LLAMA3_70B)
        note = txt(f"{M.name}: {a:,.0f} B per token. {LLAMA3_70B.name} with GQA: {b:,.0f} B, {b / a:.1f}× as much.", 25, INK2)
        note.move_to([X0, -3.1, 0], aligned_edge=LEFT)
        self.play(FadeIn(note), run_time=0.5)
        self.wait(3.2)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
