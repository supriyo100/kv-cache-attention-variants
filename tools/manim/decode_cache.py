"""decode_cache: decoding without a cache recomputes every K/V row each step; a cache adds one.

The toy of K01 (prompt P = 4, N = 6 new tokens). Both counters come from
inference_lab.kvcache.rows_without_cache / rows_with_cache, evaluated after every step.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, WASTE, IEScene, cell, txt
from manim import DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, Group, LaggedStart, VGroup

from inference_lab.kvcache import rows_with_cache, rows_without_cache

P, N = 4, 6  # K01's worked example
W, H, GAP = 0.5, 0.4, 0.07
TOP = 1.75


def row(n_new: int, n_old: int, x0: float, y: float) -> VGroup:
    """One decode step: n_old cells read from the cache (amber), n_new computed (teal)."""
    cells = [cell(W, H, MEMORY) for _ in range(n_old)] + [cell(W, H, COMPUTE) for _ in range(n_new)]
    g = VGroup(*cells).arrange(RIGHT, buff=GAP)
    g.move_to([x0, y, 0], aligned_edge=LEFT)
    return g


class DecodeCache(IEScene):
    def construct(self) -> None:
        title = self.title(f"Generate {N} tokens after a {P}-token prompt")
        lx, rx = -6.6, 0.95
        head_l = txt("No cache: recompute all", 28, INK, bold=True).move_to([lx, TOP + 0.75, 0], aligned_edge=LEFT)
        head_r = txt("KV cache: add one row", 28, INK, bold=True).move_to([rx, TOP + 0.75, 0], aligned_edge=LEFT)
        lab_l = txt("K/V rows computed", 26, INK2).move_to([lx, -1.85, 0], aligned_edge=LEFT)
        lab_r = txt("K/V rows computed", 26, INK2).move_to([rx, -1.85, 0], aligned_edge=LEFT)
        legend = VGroup(txt("■ computed this step", 26, COMPUTE), txt("■ read from the cache", 26, MEMORY))
        legend.arrange(RIGHT, buff=0.8).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(title), FadeIn(head_l), FadeIn(head_r), FadeIn(lab_l), FadeIn(lab_r), FadeIn(legend),
                  run_time=0.8)

        def counter(n: int, x: float) -> VGroup:
            return txt(f"{n:,}", 46, INK, mono=True, bold=True).move_to([x, -2.55, 0], aligned_edge=LEFT)

        cnt_l, cnt_r = counter(0, lx), counter(0, rx)
        self.add(cnt_l, cnt_r)
        rows_l, rows_r = [], []
        for i in range(1, N + 1):
            y = TOP - (i - 1) * (H + 0.13)
            seen = P + i - 1  # positions fed at step i without a cache
            left = row(seen, 0, lx, y)
            right = row(P if i == 1 else 1, 0 if i == 1 else seen - 1, rx, y)
            step = txt(str(i), 24, INK2, mono=True).move_to([(lx + 5.0 + rx) / 2 - 0.05, y, 0])
            new_l = counter(rows_without_cache(P, i), lx)
            new_r = counter(rows_with_cache(P, i), rx)
            self.play(
                *[m.animate.set_opacity(0.45) for m in rows_l + rows_r],
                FadeIn(step),
                LaggedStart(*[FadeIn(c, shift=0.15 * DOWN) for c in left], lag_ratio=0.08),
                LaggedStart(*[FadeIn(c, shift=0.15 * DOWN) for c in right], lag_ratio=0.08),
                FadeOut(cnt_l), FadeIn(new_l), FadeOut(cnt_r), FadeIn(new_r),
                run_time=1.1,
            )
            cnt_l, cnt_r = new_l, new_r
            rows_l.append(left)
            rows_r.append(right)
            self.wait(0.25)

        # Every left-hand cell except the newest in its row was already computed one step earlier.
        repeat = {id(c) for r in rows_l[1:] for c in r[:-1]}
        wasted = rows_without_cache(P, N) - rows_with_cache(P, N)
        note = txt(f"{wasted:,} of {rows_without_cache(P, N):,} rows are repeats", 28, WASTE, bold=True)
        note.next_to(cnt_l, RIGHT, buff=0.35).align_to(cnt_l, DOWN)
        tail = txt("Without a cache the work grows like T²; with one, like T.", 28, INK)
        tail.to_edge(DOWN, buff=0.35)
        self.play(
            *[c.animate.set_opacity(1).set_stroke(WASTE).set_fill(WASTE, opacity=0.35) if id(c) in repeat
              else c.animate.set_opacity(1) for r in rows_l + rows_r for c in r],
            FadeIn(note, shift=0.1 * UP),
            run_time=1.4,
        )
        self.play(FadeOut(legend), FadeIn(tail), run_time=0.6)
        self.wait(3.0)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
