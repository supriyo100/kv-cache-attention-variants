"""flash_tiles: write the whole score grid to slow memory, or work on one small tile at a time.

Traffic comes from inference_lab.flash (one head of 128 channels, 16,384 tokens, FP16, on-chip
room for 100,000 numbers), the last row of the table on the FlashAttention page.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, RULE, SHARED, WASTE, IEScene, at, cell, txt
from manim import FadeIn, FadeOut, LaggedStart, Square, VGroup

from inference_lab.flash import io_flash, io_naive

T, D, SRAM, BYTES = 16_384, 128, 100_000, 2
MIB = 2**20
NAIVE, FLASH = io_naive(T, D) * BYTES / MIB, io_flash(T, D, SRAM) * BYTES / MIB
GRID = T * T * BYTES / MIB
N, S = 8, 0.42
LX, RX, TOP = -5.9, 1.5, 1.35


def grid(x: float) -> VGroup:
    return VGroup(*[Square(S * 0.9, stroke_color=RULE, stroke_width=2, fill_color=RULE, fill_opacity=0.35)
                    .move_to([x + S * (c + 0.5), TOP - S * (r + 0.5), 0]) for r in range(N) for c in range(N)])


class FlashTiles(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("FlashAttention: same answer, one tile at a time")), run_time=0.6)
        hl = at(txt("Simple way: write every score", 26, WASTE, bold=True), LX, 2.2)
        hl2 = at(txt("to the GPU's main memory", 24, INK2), LX, 1.75)
        g1 = grid(LX)
        self.play(FadeIn(hl), FadeIn(hl2), FadeIn(g1), run_time=0.7)
        fill = VGroup(*[cell(S * 0.9, S * 0.9, WASTE).move_to(q) for q in g1])
        self.play(LaggedStart(*[FadeIn(c) for c in fill], lag_ratio=0.12), run_time=2.4)
        l1 = at(txt(f"grid kept in memory: {GRID:.0f} MiB", 25), LX, -2.35)
        self.play(FadeIn(l1), run_time=0.4)
        self.wait(1.2)

        hr = at(txt("Flash: score a tile, use it, drop it", 26, COMPUTE, bold=True), RX - 0.6, 2.2)
        hr2 = at(txt("inside the small on-chip memory", 24, INK2), RX - 0.6, 1.75)
        g2 = grid(RX - 0.6)
        run = VGroup(*[at(cell(0.75, S * 1.7, SHARED), RX - 0.6 + S * N + 0.3, TOP - S * (2 * r + 1)) for r in range(N // 2)])
        rl = at(txt("running", 23, SHARED), RX + S * N + 0.65, TOP - 0.42)
        rl2 = at(txt("answer", 23, SHARED), RX + S * N + 0.65, TOP - 0.78)
        self.play(FadeIn(hr), FadeIn(hr2), FadeIn(g2), run_time=0.7)
        tile = None
        for r in range(N // 2):
            for c in range(N // 2):
                pos = [RX - 0.6 + S * (2 * c + 1), TOP - S * (2 * r + 1), 0]
                if tile is None:
                    tile = cell(S * 1.9, S * 1.9, COMPUTE).move_to(pos)
                    self.play(FadeIn(tile), run_time=0.3)
                    self.wait(0.3)
                else:
                    self.play(tile.animate.move_to(pos), run_time=0.24)
            extra = [FadeIn(rl), FadeIn(rl2)] if r == 0 else []
            self.play(FadeIn(run[r]), *extra, run_time=0.3)
        l2 = at(txt("grid kept in memory: none", 25), RX - 0.6, -2.35)
        self.play(FadeOut(tile), FadeIn(l2), run_time=0.5)
        self.wait(1.0)
        note = txt(f"Bytes moved: {NAIVE:,.0f} MiB against {FLASH:,.0f} MiB, {NAIVE / FLASH:.0f}× less.", 28, INK, bold=True)
        note.move_to([0, -2.95, 0])
        note2 = txt(f"one head, {T:,} tokens, {D} channels, 16-bit numbers", 24, INK2).move_to([0, -3.45, 0])
        self.play(FadeIn(note), FadeIn(note2), run_time=0.5)
        self.close(3.2)
