"""batching_slots: static against continuous batching, eight requests in four slots.

inference_lab.metrics.slot_schedule places the requests; utilization and length are computed from it.
"""

from __future__ import annotations

from ie_style import INK, INK2, MEMORY, SHARED, WASTE, IEScene, cell, txt
from manim import DOWN, LEFT, FadeIn, FadeOut, Group, ValueTracker, VGroup, always_redraw, linear

from inference_lab.metrics import makespan, slot_schedule, slot_utilization

OUTPUTS, SLOTS = [3, 10, 5, 12, 6, 4, 7, 5], 4
X0, W, H, PITCH = -6.35, 0.5, 0.42, 0.5


class BatchingSlots(IEScene):
    def construct(self) -> None:
        plans = [("Static: the next batch waits for the longest request", slot_schedule(OUTPUTS, SLOTS, False), 2.35),
                 ("Continuous: a free slot is refilled at once", slot_schedule(OUTPUTS, SLOTS, True), -0.75)]
        self.play(FadeIn(self.title(f"{len(OUTPUTS)} requests, {SLOTS} slots, one token per step")), run_time=0.6)
        now = ValueTracker(0.0)
        for head, plan, top in plans:
            self.play(FadeIn(txt(head, 26, INK, bold=True).move_to([X0, top, 0], aligned_edge=LEFT)), run_time=0.4)

            def draw(plan=plan, top=top):
                t, end, g = now.get_value(), makespan(plan), VGroup()
                for s in range(SLOTS):  # idle time first, requests on top
                    if (w := min(t, end) * W) > 0.02:
                        g.add(cell(w, H, WASTE).move_to([X0, top - 0.5 - s * PITCH, 0], aligned_edge=LEFT))
                for rid, s, a, b in plan:
                    if t > a + 0.05:
                        c = cell((min(t, b) - a) * W, H, MEMORY if rid < SLOTS else SHARED)
                        c.move_to([X0 + a * W, top - 0.5 - s * PITCH, 0], aligned_edge=LEFT)
                        g.add(c)
                        if t > a + 1:
                            g.add(txt("ABCDEFGH"[rid], 24, INK).move_to([X0 + a * W + 0.25, c.get_y(), 0]))
                return g

            self.add(always_redraw(draw))
        legend = VGroup(txt("■ first four", 24, MEMORY), txt("■ next four", 24, SHARED), txt("■ idle slot", 24, WASTE))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.0, 3.0, 0], aligned_edge=LEFT)
        self.play(FadeIn(legend), run_time=0.4)
        self.play(now.animate.set_value(max(makespan(p) for _, p, _ in plans)), run_time=9, rate_func=linear)
        for _, plan, top in plans:
            end = makespan(plan)
            e_start = next(a for rid, _, a, _ in plan if rid == SLOTS)
            g = VGroup(txt(f"{end} steps", 30, INK, mono=True, bold=True),
                       txt(f"{100 * slot_utilization(plan, SLOTS):.0f}% of slots busy", 24, INK2),
                       txt(f"{sum(OUTPUTS) / end:.2f} tokens per step", 24, INK2),
                       txt(f"E waits {e_start} steps", 24, INK2))
            g.arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([X0 + 19 * W + 0.3, top - 1.25, 0], aligned_edge=LEFT)
            self.play(FadeIn(g), run_time=0.6)
            self.wait(1.4)
        tail = txt("Same requests, same GPU: higher throughput, and a shorter wait for the first token.", 24, INK)
        tail.to_edge(DOWN, buff=0.25)
        self.play(FadeIn(tail), run_time=0.5)
        self.wait(3.2)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
