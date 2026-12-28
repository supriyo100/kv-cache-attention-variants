"""kv_transfer: one GPU reads the prompt, sends its cache over the network, another writes the answer.

Times come from inference_lab.disagg for K16's toy 7B: a 100,000-token prompt over InfiniBand NDR.
The time bar at the bottom is to scale.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, IEScene, at, cell, txt
from manim import LEFT, RIGHT, Arrow, FadeIn, GrowFromEdge, LaggedStart, VGroup, linear

from inference_lab.disagg import LINKS_GBS, prefill_time, transfer_time
from inference_lab.kv_math import H100_SXM, TOY_7B, kv_cache_bytes

M, PROMPT = TOY_7B, 100_000
LINK = LINKS_GBS["InfiniBand NDR 400G"]
READ, SEND = prefill_time(M, H100_SXM, PROMPT), transfer_time(M, PROMPT, LINK)
GB = kv_cache_bytes(M, PROMPT) / 1e9
X0, SPAN = -6.35, 12.7
UNIT = 10.6 / (READ + SEND)


class KvTransfer(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("One GPU reads, another one writes")), run_time=0.6)
        left = cell(4.4, 2.3, "#2e3740").move_to([-4.15, 0.95, 0])
        right = cell(4.4, 2.3, "#2e3740").move_to([4.15, 0.95, 0])
        heads = VGroup(txt("GPU 1: reads prompts", 25, COMPUTE, bold=True).move_to([-4.15, 2.4, 0]),
                       txt("GPU 2: writes answers", 25, MEMORY, bold=True).move_to([4.15, 2.4, 0]))
        wire = Arrow([-1.85, 0.95, 0], [1.85, 0.95, 0], buff=0, color=INK2, stroke_width=5)
        wl = txt(f"network, {LINK:g} GB/s", 24, INK2).move_to([0, 1.35, 0])
        self.play(FadeIn(left), FadeIn(right), FadeIn(heads), FadeIn(wire), FadeIn(wl), run_time=0.8)

        def grid(cx: float) -> VGroup:
            return VGroup(*[cell(0.42, 0.42, MEMORY).move_to([cx - 1.75 + 0.5 * c, 1.7 - 0.5 * r, 0])
                            for c in range(8) for r in range(4)])
        g1, g2 = grid(-4.15), grid(4.15)
        t_read = at(cell(UNIT * READ, 0.55, COMPUTE), X0, -1.35)
        lr = txt(f"read {PROMPT:,} tokens: {READ:.2f} s", 25).move_to(t_read)
        self.play(LaggedStart(*[FadeIn(c) for c in g1], lag_ratio=0.12), GrowFromEdge(t_read, LEFT, rate_func=linear), run_time=3.2)
        self.play(FadeIn(lr), run_time=0.4)
        self.wait(0.8)
        t_send = at(cell(UNIT * SEND, 0.55, SHARED), X0 + UNIT * READ, -1.35)
        copy = g1.copy()
        self.play(LaggedStart(*[c.animate.move_to(d) for c, d in zip(copy, g2, strict=True)], lag_ratio=0.03),
                  GrowFromEdge(t_send, LEFT), run_time=1.8)
        ls = txt(f"send {GB:.2f} GB: {1000 * SEND:.0f} ms", 25, SHARED, bold=True)
        ls.move_to([X0 + UNIT * (READ + SEND), -1.95, 0], aligned_edge=RIGHT)
        self.play(FadeIn(ls), run_time=0.4)
        self.wait(1.0)
        first = X0 + UNIT * (READ + SEND) + 0.15
        toks = VGroup(*[at(cell(0.14, 0.55, MEMORY), first + 0.24 * i, -1.35) for i in range(8)])
        again = VGroup(*[cell(0.42, 0.42, COMPUTE).move_to(c) for c in g1])
        self.play(LaggedStart(*[FadeIn(t) for t in toks], lag_ratio=0.6),
                  LaggedStart(*[FadeIn(c) for c in again], lag_ratio=0.12), run_time=2.6)
        self.wait(0.4)
        note = txt("GPU 1 is already on the next prompt, and the answer never pauses for it.", 26, INK, bold=True)
        note.move_to([0, -2.7, 0])
        note2 = txt(f"The price is the transfer: {100 * SEND / READ:.1f}% of the reading time here.", 25, INK2).move_to([0, -3.25, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.0)
        self.play(FadeIn(note2), run_time=0.5)
        self.close(3.2)
