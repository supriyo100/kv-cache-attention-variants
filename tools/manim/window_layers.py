"""window_layers: two more ways to shrink the cache: fewer layers that store, fewer tokens per layer.

Sizes come from inference_lab.kv_math for the Llama-3-8B shape at 32,768 tokens with a
4,096-token window (K07's worked example). The grid is a small picture: 8 layers, 16 columns
of tokens, with a window of 2 columns, which is the same one-eighth.
"""

from __future__ import annotations

from ie_style import INK, INK2, MEMORY, RULE, SHARED, IEScene, at, cell, txt
from manim import LEFT, FadeIn, FadeOut, GrowFromEdge, LaggedStart, VGroup

from inference_lab.kv_math import (
    LLAMA3_8B,
    kv_bytes_shared_layers,
    kv_bytes_windowed,
    kv_cache_bytes,
)

M, T, W, GIB = LLAMA3_8B, 32_768, 4_096, 2**30
FULL = kv_cache_bytes(M, T) / GIB
SHARE = kv_bytes_shared_layers(M, 2) * T / GIB
LOCAL = kv_bytes_windowed(M, T, W) / GIB
MIXED = kv_bytes_windowed(M, T, W, global_every=4) / GIB
LAYERS, COLS, WIN = 8, 16, 16 * W // T
STEP, X0, Y0 = 0.4, -5.2, 1.6
BX, BAR = 2.15, 4.0


class WindowLayers(IEScene):
    def grid(self) -> VGroup:
        return VGroup(*[VGroup(*[cell(0.33, 0.33, MEMORY).move_to([X0 + STEP * c, Y0 - STEP * r, 0]) for c in range(COLS)])
                        for r in range(LAYERS)])

    def bar(self, i: int, name: str, gib: float, color: str) -> None:
        y = 1.75 - 1.15 * i
        label = at(txt(name, 24), BX, y)
        b = at(cell(BAR * gib / FULL, 0.38, color), BX, y - 0.45)
        size = f"{gib:g} GiB" if gib >= 1 else f"{gib * 1024:g} MiB"
        val = txt(size, 24, INK, bold=True)
        val.move_to(b) if gib / FULL > 0.4 else val.next_to(b, buff=0.15)
        self.play(FadeIn(label), GrowFromEdge(b, LEFT), FadeIn(val), run_time=0.8)

    def construct(self) -> None:
        self.play(FadeIn(self.title("Two more ways to shrink the cache")), run_time=0.6)
        axis = VGroup(txt("each row is a layer", 24, INK2).move_to([X0 + STEP * 7.5, 2.15, 0]),
                      txt("tokens, oldest to newest →", 24, INK2).move_to([X0 + STEP * 7.5, Y0 - STEP * 8.1, 0]))
        g = self.grid()
        self.play(FadeIn(axis), LaggedStart(*[FadeIn(VGroup(*[g[r][c] for r in range(LAYERS)])) for c in range(COLS)],
                                            lag_ratio=0.12), run_time=1.8)
        self.bar(0, "every layer keeps everything", FULL, MEMORY)
        self.wait(0.8)

        cap = txt("1. Two layers share one cache", 28, SHARED, bold=True).move_to([X0 + STEP * 7.5, -2.35, 0])
        gone = VGroup(*[g[r] for r in range(1, LAYERS, 2)])
        self.play(FadeIn(cap), gone.animate.set_fill(opacity=0).set_stroke(RULE), run_time=1.0)
        self.bar(1, "layers share in pairs", SHARE, SHARED)
        self.wait(1.4)

        g2 = self.grid()
        cap2 = txt("2. Most layers keep only recent tokens", 28, SHARED, bold=True).move_to(cap)
        self.play(FadeOut(g), FadeIn(g2), FadeOut(cap), FadeIn(cap2), run_time=0.8)
        local = [r for r in range(LAYERS) if r % 4 != 3]
        self.play(LaggedStart(*[VGroup(*[g2[r][c] for r in local]).animate.set_fill(opacity=0).set_stroke(RULE)
                                for c in range(COLS - WIN)], lag_ratio=0.15), run_time=2.0)
        self.bar(2, "one full layer in four", MIXED, SHARED)
        self.wait(1.0)
        rest = VGroup(*[g2[r][c] for r in range(LAYERS) if r not in local for c in range(COLS - WIN)])
        self.play(rest.animate.set_fill(opacity=0).set_stroke(RULE), run_time=0.8)
        self.bar(3, "every layer windowed", LOCAL, SHARED)
        note = txt(f"{M.name} shape, one request of 32K tokens, window of 4K", 24, INK2)
        note.move_to([0, -3.2, 0])
        self.play(FadeIn(note), run_time=0.4)
        self.close(3.2)
