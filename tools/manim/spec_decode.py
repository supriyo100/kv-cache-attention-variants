"""spec_decode: a small model drafts, the large model checks all drafts in one pass.

Acceptances are drawn with a fixed seed at rate ALPHA; the long-run averages come from
inference_lab.specdec.expected_tokens and speedup.
"""

from __future__ import annotations

import random

from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, WASTE, IEScene, cell, txt
from manim import DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, Group, GrowFromEdge, VGroup, linear

from inference_lab.specdec import expected_tokens, speedup

ALPHA, GAMMA, DRAFT, ROUNDS, SEED = 0.8, 4, 0.1, 4, 30  # DRAFT: one draft token, in target passes
X0, U = -6.35, 2.2  # units per target pass
TOP, BOT = 1.55, -1.35


def accepted(rng: random.Random) -> int:
    k = 0
    while k < GAMMA and rng.random() < ALPHA:
        k += 1
    return k


class SpecDecode(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("Speculative decoding: guess ahead, then check")), run_time=0.6)
        legend = VGroup(txt("■ large model pass", 24, COMPUTE), txt("■ small model drafts", 24, SHARED),
                        txt("■ token kept", 24, MEMORY), txt("■ rejected", 24, WASTE))
        legend.arrange(RIGHT, buff=0.5).move_to([X0, 2.7, 0], aligned_edge=LEFT)
        h1 = txt("One token per large pass", 27, INK, bold=True).move_to([X0, TOP + 0.6, 0], aligned_edge=LEFT)
        h2 = txt(f"Draft {GAMMA}, check them in one pass", 27, INK, bold=True).move_to([X0, BOT + 1.25, 0], aligned_edge=LEFT)
        self.play(FadeIn(legend), FadeIn(h1), FadeIn(h2), run_time=0.6)
        rng = random.Random(SEED)
        cost = 1 + GAMMA * DRAFT
        t = made = 0.0
        n_base = 0
        for _ in range(ROUNDS):
            anims, late = [], []
            while n_base + 1 <= t + cost + 1e-9:
                c = cell(U * 0.97, 0.36, COMPUTE).move_to([X0 + n_base * U, TOP, 0], aligned_edge=LEFT)
                k = cell(0.3, 0.36, MEMORY).move_to([X0 + (n_base + 1) * U - 0.2, TOP - 0.5, 0])
                anims.append(GrowFromEdge(c, LEFT))
                late.append(FadeIn(k, shift=0.1 * UP))
                n_base += 1
            d = cell(U * GAMMA * DRAFT, 0.36, SHARED).move_to([X0 + t * U, BOT + 0.65, 0], aligned_edge=LEFT)
            v = cell(U * 0.97, 0.36, COMPUTE).move_to([X0 + (t + GAMMA * DRAFT) * U, BOT + 0.65, 0], aligned_edge=LEFT)
            ok = accepted(rng)
            drafts = VGroup(*[cell(0.3, 0.36, SHARED) for _ in range(GAMMA)]).arrange(RIGHT, buff=0.08)
            drafts.move_to([X0 + t * U + 0.1, BOT + 0.1, 0], aligned_edge=LEFT)
            self.play(GrowFromEdge(d, LEFT), FadeIn(drafts), run_time=0.7)
            self.play(GrowFromEdge(v, LEFT), *anims, run_time=1.2, rate_func=linear)
            bonus = cell(0.3, 0.36, MEMORY).next_to(drafts, RIGHT, buff=0.08)
            self.play(*[c.animate.set_stroke(MEMORY if i < ok else WASTE).set_fill(MEMORY if i < ok else WASTE, opacity=0.35)
                        for i, c in enumerate(drafts)], FadeIn(bonus), *late, run_time=0.7)
            lab = txt(f"+{ok + 1}", 27, INK, mono=True, bold=True).next_to(drafts, DOWN, buff=0.15).align_to(drafts, LEFT)
            self.play(FadeIn(lab), run_time=0.3)
            self.wait(0.5)
            made += ok + 1
            t += cost
        sums = VGroup(txt(f"{n_base} tokens", 28, INK, mono=True, bold=True).move_to([6.6, TOP + 0.6, 0], aligned_edge=RIGHT),
                      txt(f"{made:.0f} tokens, same time", 28, INK, mono=True, bold=True).move_to([6.6, BOT + 1.25, 0], aligned_edge=RIGHT))
        self.play(FadeIn(sums), run_time=0.6)
        self.wait(1.2)
        e, s = expected_tokens(ALPHA, GAMMA), speedup(ALPHA, GAMMA, DRAFT)
        tail = VGroup(txt(f"On average {e:.2f} tokens per check, so TPOT falls about {s:.1f}×.", 27, INK, bold=True),
                      txt(f"If {ALPHA:.0%} of guesses are right and a draft token costs {DRAFT:.0%} of a large pass.", 24, INK2),
                      txt("The large model has the final say, so the output quality does not change.", 24, INK2))
        tail.arrange(DOWN, buff=0.12).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.4)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
