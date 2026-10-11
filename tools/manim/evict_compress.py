"""evict_compress: eviction drops whole tokens; quantization keeps every token and shrinks each entry.

Top: H2O (recent window + heavy hitters) on a 16-token toy. The attention comes from
inference_lab.eviction.attention_probs on seeded random keys and queries_toward(); which tokens
survive is decided by eviction.h2o. Bottom: the same 16 tokens at BF16, FP8 and 2-bit KIVI with
groups of 32; bytes per number from kv_math.DTYPE_BYTES and quant.bytes_per_elem, bytes per token
for the Llama-3-8B shape from kv_math.kv_bytes_per_token (the K13 table).
"""

from __future__ import annotations

import torch
from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, WASTE, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Brace,
    FadeIn,
    FadeOut,
    Group,
    GrowFromEdge,
    LaggedStart,
    Rectangle,
    ReplacementTransform,
    VGroup,
)

from inference_lab.eviction import attention_probs, h2o, queries_toward
from inference_lab.kv_math import DTYPE_BYTES, LLAMA3_8B, kv_bytes_per_token
from inference_lab.quant import bytes_per_elem

T, D, NQ, SEED = 16, 16, 8, 3  # toy context, head dim, observed queries, generator seed
BUDGET, RECENT = 8, 4
W, H, GAP, X0 = 0.62, 0.5, 0.08, -6.6
EVICT_Y, BAR_MAX = 0.7, 1.0
QUANT_Y = -1.55
FORMATS = [  # (label, bytes per number)
    ("BF16", DTYPE_BYTES["bf16"]),
    ("FP8", DTYPE_BYTES["fp8"]),
    ("2-bit KIVI, groups of 32", bytes_per_elem(2, 32)),
]


def toy_attention() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)
    k = torch.randn(T, D, generator=g)
    direction = torch.randn(D, generator=g)
    direction /= direction.norm()
    attn = attention_probs(queries_toward(direction, NQ, seed=SEED + 1), k)
    return attn.sum(dim=0), h2o(attn, BUDGET, RECENT)


def x_of(i: int, w: float = W) -> float:
    return X0 + i * (w + GAP) + w / 2


class EvictCompress(IEScene):
    def construct(self) -> None:
        acc, keep = toy_attention()
        keep = set(keep.tolist())
        recent = set(range(T - RECENT, T))
        heavy = keep - recent
        title = self.title(f"Two ways to shrink a {T}-token cache")
        self.play(FadeIn(title), run_time=0.6)

        # ---- eviction -----------------------------------------------------------------------
        h1 = txt("Evict (H2O): keep a recent window + heavy hitters", 26, INK, bold=True)
        h1.move_to([X0, 2.55, 0], aligned_edge=LEFT)
        toks = VGroup(*[cell(W, H, MEMORY).move_to([x_of(i), EVICT_Y, 0]) for i in range(T)])
        top = float(acc.max())
        bars = VGroup(*[Rectangle(width=W * 0.55, height=max(0.04, BAR_MAX * float(a) / top),
                                  stroke_width=0, fill_color=INK2, fill_opacity=0.8)
                        .move_to([x_of(i), EVICT_Y + H / 2 + 0.06, 0], aligned_edge=DOWN)
                        for i, a in enumerate(acc)])
        count = txt(f"{T} entries", 28, INK, mono=True).move_to([4.75, EVICT_Y, 0], aligned_edge=LEFT)
        self.play(FadeIn(h1), LaggedStart(*[FadeIn(c) for c in toks], lag_ratio=0.03), FadeIn(count),
                  run_time=0.9)
        bar_lab = txt("attention\nreceived", 22, INK2).move_to([4.75, EVICT_Y + 0.85, 0], aligned_edge=LEFT)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.04), FadeIn(bar_lab),
                  run_time=1.2)

        win = VGroup(*[toks[i] for i in sorted(recent)])
        brace = Brace(win, DOWN, buff=0.08, color=COMPUTE)
        wl = txt("recent", 22, COMPUTE).next_to(brace, DOWN, buff=0.06)
        self.play(*[toks[i].animate.set_stroke(COMPUTE).set_fill(COMPUTE, opacity=0.3) for i in recent],
                  FadeIn(brace), FadeIn(wl), run_time=0.8)
        hl = txt(f"top {len(heavy)} by attention", 22, SHARED).move_to([X0, EVICT_Y - 0.62, 0], aligned_edge=LEFT)
        self.play(*[toks[i].animate.set_stroke(SHARED).set_fill(SHARED, opacity=0.3) for i in heavy],
                  *[bars[i].animate.set_fill(SHARED) for i in heavy], FadeIn(hl), run_time=0.8)
        drop = [i for i in range(T) if i not in keep]
        self.play(*[toks[i].animate.set_stroke(WASTE).set_fill(WASTE, opacity=0.3) for i in drop],
                  *[bars[i].animate.set_fill(WASTE) for i in drop], run_time=0.6)
        kept = sorted(keep)
        count2 = txt(f"{len(kept)} entries", 28, INK, mono=True).move_to(count, aligned_edge=LEFT)
        self.play(*[FadeOut(VGroup(toks[i], bars[i]), shift=0.4 * DOWN) for i in drop],
                  FadeOut(brace), FadeOut(wl), FadeOut(hl), ReplacementTransform(count, count2), run_time=0.9)
        self.play(*[VGroup(toks[i], bars[i]).animate.shift((x_of(j) - x_of(i)) * RIGHT)
                    for j, i in enumerate(kept)], run_time=0.9)
        gone = txt(f"{len(drop)} tokens are gone for good", 22, WASTE).move_to(
            [x_of(len(kept)) - W / 2, EVICT_Y, 0], aligned_edge=LEFT)
        self.play(FadeIn(gone), run_time=0.5)
        self.wait(0.8)

        # ---- quantization ---------------------------------------------------------------------
        h2 = txt("Quantize: keep every token, store each number in fewer bytes", 26, INK, bold=True)
        h2.move_to([X0, QUANT_Y + 0.85, 0], aligned_edge=LEFT)
        base = FORMATS[0][1]
        per_tok = kv_bytes_per_token(LLAMA3_8B, "bf16")

        def row(bpe: float) -> VGroup:
            w = W * bpe / base
            return VGroup(*[cell(w, H, MEMORY).move_to([x_of(i, w), QUANT_Y, 0]) for i in range(T)])

        def label(name: str, bpe: float) -> VGroup:
            line = txt(f"{name}: {bpe:g} B per number, {per_tok * bpe / base:,.0f} B per token "
                       f"({LLAMA3_8B.name})", 22, INK2)
            return line.move_to([X0, QUANT_Y - 0.55, 0], aligned_edge=LEFT)

        def share(bpe: float) -> VGroup:
            g = VGroup(txt(f"{100 * bpe / base:.0f}%", 28, INK, mono=True), txt("of BF16", 22, INK2))
            return g.arrange(RIGHT, buff=0.2).move_to([4.75, QUANT_Y, 0], aligned_edge=LEFT)

        cells, lab, pct = row(base), label(*FORMATS[0]), share(base)
        self.play(FadeIn(h2), LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.03), FadeIn(lab),
                  FadeIn(pct), run_time=0.9)
        self.wait(0.6)
        for name, bpe in FORMATS[1:]:
            new_cells, new_lab, new_pct = row(bpe), label(name, bpe), share(bpe)
            self.play(ReplacementTransform(cells, new_cells), ReplacementTransform(lab, new_lab),
                      ReplacementTransform(pct, new_pct), run_time=1.1)
            cells, lab, pct = new_cells, new_lab, new_pct
            self.wait(0.9)

        tail = txt("Eviction loses what dropped tokens knew; quantization keeps them, slightly rounded.", 22, INK)
        tail.to_edge(DOWN, buff=0.3)
        self.play(FadeIn(tail, shift=0.1 * UP), run_time=0.6)
        self.wait(3.0)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)

