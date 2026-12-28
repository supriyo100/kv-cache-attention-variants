"""prefix_ttft: a prefix-cache hit shortens TTFT and leaves TPOT alone.

inference_lab.metrics.prefill_s and decode_point: K10's 2,000 shared + 200 private tokens,
Llama-3-8B on an H100, no queue.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    FadeIn,
    FadeOut,
    Group,
    GrowFromEdge,
    LaggedStart,
    VGroup,
    linear,
)

from inference_lab.kv_math import H100_SXM, LLAMA3_8B
from inference_lab.metrics import decode_point, prefill_s

SHARED_TOK, OWN = 2000, 200
X0, PW = -6.35, 8.4
MS = 8.4 / 40.0  # units per ms


class PrefixTtft(IEScene):
    def construct(self) -> None:
        total = SHARED_TOK + OWN
        cold = 1e3 * prefill_s(LLAMA3_8B, H100_SXM, total)
        hit = 1e3 * prefill_s(LLAMA3_8B, H100_SXM, total, SHARED_TOK)
        tpot = 1e3 * decode_point(LLAMA3_8B, H100_SXM, 1, total).tpot
        self.play(FadeIn(self.title("Two users, the same system prompt")), run_time=0.6)
        for who, top, cached, ms in (("First user", 2.5, False, cold), ("Second user", -0.35, True, hit)):
            y = top - 0.6
            head = txt(f"{who}: {'the shared part is already in the cache' if cached else 'nothing cached yet'}",
                       27, INK, bold=True).move_to([X0, top, 0], aligned_edge=LEFT)
            a = cell(PW * SHARED_TOK / total, 0.5, SHARED if cached else COMPUTE).move_to([X0, y, 0], aligned_edge=LEFT)
            b = cell(PW * OWN / total, 0.5, COMPUTE).next_to(a, RIGHT, buff=0)
            al = txt(f"{SHARED_TOK:,} shared tokens: {'reused' if cached else 'computed'}", 24, INK).move_to(a)
            bl = txt(f"{OWN} own: computed", 24, INK).next_to(b, RIGHT, buff=0.15)
            self.play(FadeIn(head), run_time=0.4)
            self.play(FadeIn(a), FadeIn(al), FadeIn(b), FadeIn(bl), run_time=0.6)
            self.wait(0.8)
            ty = y - 0.85
            t = cell(ms * MS, 0.42, COMPUTE).move_to([X0, ty, 0], aligned_edge=LEFT)
            self.play(GrowFromEdge(t, LEFT), run_time=max(0.4, 2.4 * ms / cold), rate_func=linear)
            ticks = VGroup(*[cell(0.14, 0.42, MEMORY).move_to([X0 + (ms + i * tpot) * MS + 0.07, ty, 0]) for i in range(5)])
            lab = txt(f"TTFT {ms:.1f} ms", 27, INK, bold=True).move_to([X0, ty - 0.5, 0], aligned_edge=LEFT)
            tl = txt(f"then {tpot:.1f} ms per token", 25, MEMORY).next_to(lab, RIGHT, buff=0.5)
            self.play(LaggedStart(*[FadeIn(c) for c in ticks], lag_ratio=0.6), FadeIn(lab), FadeIn(tl), run_time=1.2)
            self.wait(1.4)
        tail = VGroup(txt(f"TTFT is {cold / hit:.1f}× shorter. TPOT is the same: decode still reads the whole cache.",
                          27, INK, bold=True),
                      txt(f"Calculated: {LLAMA3_8B.name} on an H100, no queue, at best.", 24, INK2))
        tail.arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.4)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
