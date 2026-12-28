"""tpot_bytes: TPOT is bytes read per step over bandwidth, so a smaller cache means faster tokens.

inference_lab.metrics.decode_point for 16 sequences of 4,096 tokens: the Llama-3-8B shape with one
K/V head per query head, the real 8 K/V heads, and the real model with an FP8 cache.
"""

from __future__ import annotations

from ie_style import INK, INK2, MEMORY, RULE, IEScene, cell, txt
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

from inference_lab.kv_math import H100_SXM, LLAMA3_8B
from inference_lab.metrics import decode_point, mha_shape

BATCH, CONTEXT = 16, 4096
X0, MAXW, H = -6.35, 9.6, 0.62


class TpotBytes(IEScene):
    def construct(self) -> None:
        m, g = LLAMA3_8B, H100_SXM
        rows = [("Every head keeps its own copy (MHA)", decode_point(mha_shape(m), g, BATCH, CONTEXT)),
                ("Four heads share one copy (GQA)", decode_point(m, g, BATCH, CONTEXT)),
                ("GQA, cache stored in 8 bits (FP8)", decode_point(m, g, BATCH, CONTEXT, "fp8"))]
        top = max(p.weight_bytes + p.kv_bytes for _, p in rows)
        self.play(FadeIn(self.title("Why a smaller cache means faster tokens")), run_time=0.6)
        rule = txt(f"time per token = bytes read each step ÷ memory bandwidth ({g.bandwidth_tbs} TB/s)", 26, INK)
        rule.move_to([X0, 2.65, 0], aligned_edge=LEFT)
        self.play(FadeIn(rule), run_time=0.6)
        self.wait(1.4)
        prev = None
        for i, (name, p) in enumerate(rows):
            y = 1.15 - 1.4 * i
            w = cell(MAXW * p.weight_bytes / top, H, RULE).set_stroke(INK2).move_to([X0, y, 0], aligned_edge=LEFT)
            k = cell(MAXW * p.kv_bytes / top, H, MEMORY).next_to(w, RIGHT, buff=0)
            wl = txt(f"weights {p.weight_bytes / 1e9:.0f} GB", 24, INK2).move_to(w)
            kl = txt(f"{'cache ' if i < 2 else ''}{p.kv_bytes / 1e9:.1f} GB", 24, INK)
            kl.move_to(k) if kl.width < k.width - 0.1 else kl.next_to(k, RIGHT, buff=0.12)
            head = txt(name, 26, INK, bold=True).move_to([X0, y + 0.58, 0], aligned_edge=LEFT)
            t = txt(f"{1e3 * p.tpot:.1f} ms", 34, INK, mono=True, bold=True).move_to([6.75, y, 0], aligned_edge=RIGHT)
            self.play(FadeIn(head), FadeIn(w), FadeIn(wl), run_time=0.5)
            if prev is None:
                self.play(GrowFromEdge(k, LEFT), run_time=1.0)
            else:
                ghost = prev.copy().set_opacity(0.6)
                self.add(ghost)
                self.play(ReplacementTransform(ghost, k), run_time=1.2)
            self.play(FadeIn(kl), FadeIn(t, shift=0.1 * UP), run_time=0.5)
            self.wait(1.4)
            prev = k
        tail = VGroup(txt("Once the cache is small, the weights set the limit.", 27, INK, bold=True),
                      txt(f"Calculated: {m.name} shape on an H100, {BATCH} requests of {CONTEXT:,} tokens, at best.", 24, INK2))
        tail.arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.4)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
