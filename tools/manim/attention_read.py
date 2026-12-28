"""attention_read: one word asks every earlier word a question and leaves with a weighted mix.

The queries, keys and values are K00's pencil example "Time flies fast"; the scores and weights
come from inference_lab.transformer_basics.attend.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, SHARED, IEScene, at, cell, txt
from manim import LEFT, UP, FadeIn, FadeOut, GrowFromEdge, LaggedStart, Line, VGroup

from inference_lab.transformer_basics import attend

WORDS = ("Time", "flies", "fast")
Q = [[2, 0, 0, 0], [0, 2, 0, 2], [2, 2, 0, 0]]
K = [[2, 0, 0, 0], [2, 2, 0, 0], [0, 2, 2, 0]]
V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
RAW = attend(Q, K, V, causal=False, scale=False)[0][2]
WEIGHT = attend(Q, K, V)[1][2]
XS = (-4.2, 0.0, 4.2)
LABEL_X = (-5.4, 0.55, 4.75)  # beside the lines, never on them
BAR = 12.0


class AttentionRead(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("Attention: “fast” reads the words so far")), run_time=0.6)
        words = VGroup(*[txt(w, 34, bold=True).move_to([x, 2.25, 0]) for w, x in zip(WORDS, XS, strict=True)])
        keys = VGroup(*[cell(1.5, 0.6, MEMORY).move_to([x - 0.8, 1.45, 0]) for x in XS])
        vals = VGroup(*[cell(1.5, 0.6, MEMORY).move_to([x + 0.8, 1.45, 0]) for x in XS])
        names = VGroup(*[txt(s, 24).move_to(c) for s, row in (("key", keys), ("value", vals)) for c in row])
        self.play(LaggedStart(*[FadeIn(w) for w in words], lag_ratio=0.3), run_time=0.9)
        self.play(FadeIn(keys), FadeIn(vals), FadeIn(names), run_time=0.7)
        self.wait(1.0)

        q = cell(6.3, 0.7, COMPUTE).move_to([0, -0.75, 0])
        ql = txt("query of “fast”: who matters to me?", 26).move_to(q)
        self.play(FadeIn(q), FadeIn(ql), run_time=0.6)
        self.wait(0.8)
        starts = (-2.0, -0.8, 1.2)
        wires = VGroup(*[Line([s, -0.4, 0], k.get_bottom(), color=COMPUTE, stroke_width=3)
                         for s, k in zip(starts, keys, strict=True)])
        marks = VGroup(*[txt(f"match {r:g}", 26, COMPUTE, bold=True).move_to([x, 0.65, 0])
                         for r, x in zip(RAW, LABEL_X, strict=True)])
        self.play(LaggedStart(*[FadeIn(VGroup(w, m)) for w, m in zip(wires, marks, strict=True)], lag_ratio=0.5),
                  run_time=1.6)
        self.wait(1.2)
        shares = VGroup(*[txt(f"weight {100 * w:.0f}%", 26, INK, bold=True).move_to(m)
                          for w, m in zip(WEIGHT, marks, strict=True)])
        self.play(FadeOut(marks), FadeIn(shares),
                  *[w.animate.set_stroke(width=2 + 14 * a) for w, a in zip(wires, WEIGHT, strict=True)], run_time=1.0)
        self.wait(1.2)

        head = at(txt("what “fast” takes away: a mix of the values", 26, INK2), -6.0, -1.65)
        x, parts, labels = -6.0, VGroup(), VGroup()
        for w, word in zip(WEIGHT, WORDS, strict=True):
            seg = at(cell(BAR * w, 0.62, SHARED), x, -2.25)
            parts.add(seg)
            labels.add(txt(word, 22).move_to(seg))
            x += BAR * w
        self.play(FadeIn(head), LaggedStart(*[GrowFromEdge(p, LEFT) for p in parts], lag_ratio=0.5), run_time=1.4)
        self.play(FadeIn(labels), run_time=0.4)
        self.wait(1.2)
        note = txt("The next word asks a new question. These keys and values stay as they are.", 26, MEMORY, bold=True)
        note.move_to([0, -3.15, 0])
        self.play(FadeIn(note, shift=0.1 * UP), *[c.animate.set_stroke(width=5) for c in (*keys, *vals)], run_time=0.8)
        self.close(3.2)
