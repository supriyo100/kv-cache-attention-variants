"""cache_shrink: KV bytes per token for the Llama-3-8B shape as MHA -> GQA-8 -> MQA -> MLA, to scale.

Every value comes from inference_lab.kv_math: kv_bytes_per_token_variant(LLAMA3_8B, variant) in
BF16 (MLA with DeepSeek-V2's ratios d_c = 4 d_h, d_R = d_h / 2, as in K06's "four ways" table).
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
    GrowFromEdge,
    ReplacementTransform,
    VGroup,
)

from inference_lab.kv_math import DTYPE_BYTES, LLAMA3_8B, kv_bytes_per_token_variant

M = LLAMA3_8B
S = DTYPE_BYTES["bf16"]
D_C, D_R = 4 * M.head_dim, M.head_dim // 2  # kv_bytes_per_token_variant's MLA shape
VARIANTS = [  # (label, variant, KV heads text)
    ("MHA", "mha", f"{M.q_heads} K/V heads"),
    ("GQA-8", "gqa", f"{M.kv_heads} K/V heads"),
    ("MQA", "mqa", "1 K/V head"),
    ("MLA", "mla", f"latent {D_C} + RoPE {D_R}"),
]
X0, MAXW, BAR_H = -3.3, 9.6, 0.62


def kib(b: float) -> str:
    return f"{b / 1024:,.0f} KiB" if b % 1024 == 0 else f"{b / 1024:,.1f} KiB"


class CacheShrink(IEScene):
    def construct(self) -> None:
        title = self.title(f"KV bytes per token, {M.name} shape, BF16, to scale")
        sub = txt(f"L = {M.layers}   H_q = {M.q_heads}   d_h = {M.head_dim}", 26, INK2, mono=True)
        sub.next_to(title, DOWN, buff=0.22).align_to(title, LEFT)
        self.play(FadeIn(title), FadeIn(sub), run_time=0.7)

        sizes = {v: kv_bytes_per_token_variant(M, v) for _, v, _ in VARIANTS}
        top = max(sizes.values())
        prev_bar = None
        for i, (name, v, heads) in enumerate(VARIANTS):
            y = 1.35 - i * 1.25
            b = sizes[v]
            w = MAXW * b / top
            if v == "mla":  # the latent (violet) and the shared rotated key (teal), as in K06
                latent = M.layers * D_C * S
                bar = VGroup(cell(w * latent / b, BAR_H, SHARED), cell(w * (b - latent) / b, BAR_H, COMPUTE))
                bar.arrange(RIGHT, buff=0)
            else:
                bar = cell(w, BAR_H, MEMORY)
            bar.move_to([X0, y, 0], aligned_edge=LEFT)
            label = txt(name, 32, INK, bold=True).move_to([X0 - 0.3, y + 0.14, 0], aligned_edge=RIGHT)
            hl = txt(heads, 22, INK2).move_to([X0 - 0.3, y - 0.24, 0], aligned_edge=RIGHT)
            value = txt(f"{b:,.0f} B = {kib(b)}", 28, INK, mono=True)
            ratio = top / b
            if i:
                value = VGroup(value, txt(f"{ratio:,.1f}× smaller".replace(".0×", "×"), 26, INK))
                value.arrange(RIGHT, buff=0.35)
            if X0 + w + 0.3 + value.width < 6.9:
                value.next_to(bar, RIGHT, buff=0.3)
            else:  # the bar is too long for a label beside it: write the label inside
                value.move_to(bar).align_to(bar, LEFT).shift(0.25 * RIGHT)
            if prev_bar is None:
                self.play(FadeIn(label), FadeIn(hl), GrowFromEdge(bar, LEFT), run_time=1.0)
            else:
                ghost = prev_bar.copy().set_opacity(0.6)
                self.add(ghost)
                self.play(FadeIn(label), FadeIn(hl), ReplacementTransform(ghost, bar), run_time=1.3)
            self.play(FadeIn(value, shift=0.1 * UP), run_time=0.5)
            self.wait(1.4)
            prev_bar = bar

        note = txt("MLA caches more than MQA, but every head keeps its own key and value view.", 24, INK2)
        note.to_edge(DOWN, buff=0.3)
        self.play(FadeIn(note), run_time=0.6)
        self.wait(3.0)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
