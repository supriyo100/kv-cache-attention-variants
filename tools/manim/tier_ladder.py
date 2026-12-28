"""tier_ladder: bring a parked prefix back from each memory tier, or compute it again. Who wins?

Times come from inference_lab.tiers for K15's toy 7B: a 100,000-token prefix on an H100. The race
runs at half speed; the four bars keep their true proportions.
"""

from __future__ import annotations

from ie_style import COMPUTE, INK, INK2, MEMORY, WASTE, IEScene, at, cell, txt
from manim import RIGHT, FadeIn, ValueTracker, VGroup, always_redraw, linear

from inference_lab.kv_math import H100_SXM, TOY_7B, kv_cache_bytes
from inference_lab.tiers import TIERS, load_s_per_token, recompute_s_per_token

M, G, TOKENS = TOY_7B, H100_SXM, 100_000
NAMES = {"G2": "CPU memory", "G3": "local SSD", "G4": "network storage"}
AGAIN = TOKENS * recompute_s_per_token(M, G)
ROWS = [(NAMES[t.name], f"{t.gbs:g} GB/s", TOKENS * load_s_per_token(M, t.gbs)) for t in TIERS if t.name in NAMES]
SLOWEST = max(s for *_, s in ROWS)
X0, SPAN = -2.9, 7.4
SLOW = 2.0  # playback seconds per real second


def secs(s: float) -> str:
    return f"{1000 * s:.0f} ms" if s < 1 else f"{s:.2f} s"


class TierLadder(IEScene):
    def construct(self) -> None:
        self.play(FadeIn(self.title("Fetch the old cache, or compute it again?")), run_time=0.6)
        size = kv_cache_bytes(M, TOKENS) / 1e9
        sub = at(txt(f"a {TOKENS:,}-token prefix left the GPU: {size:.2f} GB of cache", 26, INK2), -6.35, 2.3)
        self.play(FadeIn(sub), run_time=0.5)
        lanes = [("compute again", "no transfer", AGAIN, COMPUTE), *[(n, r, s, MEMORY) for n, r, s in ROWS]]
        ys = [1.35 - 1.05 * i for i in range(len(lanes))]
        heads = VGroup()
        for (n, r, _, c), y in zip(lanes, ys, strict=True):
            heads.add(at(txt(n, 27, c, bold=True), -6.35, y + 0.16), at(txt(r, 22, INK2), -6.35, y - 0.24))
        tracks = VGroup(*[at(cell(SPAN * s / SLOWEST, 0.5, "#2e3740"), X0, y) for (*_, s, _), y in zip(lanes, ys, strict=True)])
        self.play(FadeIn(heads), FadeIn(tracks), run_time=0.8)
        self.wait(1.0)
        clock = ValueTracker(0.001)
        self.add(*[always_redraw(lambda s=s, c=c, y=y: at(
            cell(max(0.03, SPAN * min(clock.get_value(), s) / SLOWEST), 0.5, c), X0, y))
            for (*_, s, c), y in zip(lanes, ys, strict=True)])
        for _, _, s, c in sorted(lanes, key=lambda v: v[2]):
            y = ys[[v[2] for v in lanes].index(s)]
            self.play(clock.animate.set_value(s), run_time=max(0.15, SLOW * (s - clock.get_value())), rate_func=linear)
            good = s <= AGAIN
            lab = txt(secs(s), 27, INK if good else WASTE, bold=True)
            end = X0 + SPAN * s / SLOWEST
            at(lab, end + 0.2, y) if end < 3.6 else lab.move_to([end - 0.15, y, 0], aligned_edge=RIGHT)
            self.add(lab)
        self.wait(1.0)
        fast = [n for n, _, s in ROWS if s < AGAIN]
        note = txt(f"Fetching from {' or '.join(fast)} beats computing.", 27, INK, bold=True)
        note.move_to([0, -2.75, 0])
        note2 = txt("A smaller cache per token moves every fetch bar left.", 25, INK2).move_to([0, -3.3, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.0)
        self.play(FadeIn(note2), run_time=0.5)
        self.close(3.2)
