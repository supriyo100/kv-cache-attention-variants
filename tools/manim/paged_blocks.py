"""paged_blocks: block tables map each request's logical KV blocks to physical blocks in one pool.

Driven by inference_lab.paged.PagedKVCache: every table entry, ref count, free block and the
copy-on-write block on screen is read back from the allocator after each operation.
A finished request frees its blocks; a request with the same prompt shares blocks by ref count.
"""

from __future__ import annotations

from ie_style import INK, INK2, MEMORY, RULE, SHARED, WASTE, IEScene, cell, txt
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    FadeIn,
    FadeOut,
    FadeTransform,
    Group,
    LaggedStart,
    Square,
    VGroup,
)

from inference_lab.paged import PagedKVCache

NUM_BLOCKS, BLOCK = 12, 4
PROMPTS = {"A": 10, "B": 6, "C": 7}
COLS, BW, BH = 4, 1.38, 1.05
POOL_X, POOL_Y = 0.75, 1.45
ROW_Y = {"A": 1.45, "B": 0.35, "C": -0.75, "D": -1.85}
TAB_X, CW = -4.55, 0.62


def block_xy(b: int) -> list[float]:
    return [POOL_X + (b % COLS) * (BW + 0.12) + BW / 2, POOL_Y - (b // COLS) * (BH + 0.14), 0]


def block_state(cache: PagedKVCache, b: int) -> tuple:
    """What a physical block shows: owners, ref count, and how many of its slots hold tokens."""
    owners, used = [], 0
    for s in cache.seqs.values():
        for j, pb in enumerate(s.table):
            if pb == b:
                owners.append(s.seq_id)
                used = max(used, min(BLOCK, s.tokens - j * BLOCK))
    return tuple(owners), cache.alloc.refcount[b], used


def draw_block(b: int, state: tuple) -> VGroup:
    owners, ref, used = state
    color = RULE if ref == 0 else SHARED if ref > 1 else MEMORY
    box = cell(BW, BH, color).move_to(block_xy(b))
    num = txt(f"#{b}", 20, INK2, mono=True).move_to(box.get_corner(UP + LEFT) + [0.27, -0.2, 0])
    parts = [box, num]
    if ref:
        who = txt(" ".join(owners), 26, INK, bold=True).move_to(box.get_center() + [0, 0.04, 0])
        slots = VGroup(*[Square(0.2, stroke_color=color, stroke_width=2,
                                fill_color=color, fill_opacity=1 if k < used else 0)
                         for k in range(BLOCK)]).arrange(RIGHT, buff=0.08)
        slots.move_to(box.get_bottom() + [0, 0.22, 0])
        parts += [who, slots]
        if ref > 1:
            parts.append(txt(f"×{ref}", 24, SHARED, bold=True).move_to(box.get_corner(UP + RIGHT) + [-0.25, -0.2, 0]))
    return VGroup(*parts)


def draw_table(cache: PagedKVCache, sid: str) -> VGroup:
    s = cache.seqs[sid]
    y = ROW_Y[sid]
    name = txt(sid, 34, INK, bold=True).move_to([-6.6, y, 0], aligned_edge=LEFT)
    toks = txt(f"{s.tokens} tok", 22, INK2).move_to([-6.15, y - 0.02, 0], aligned_edge=LEFT)
    cells = VGroup()
    for j, pb in enumerate(s.table):
        c = cell(CW, 0.62, SHARED if cache.alloc.refcount[pb] > 1 else MEMORY)
        c.move_to([TAB_X + j * (CW + 0.08) + CW / 2, y, 0])
        cells.add(VGroup(c, txt(str(pb), 26, INK, mono=True).move_to(c)))
    return VGroup(name, toks, cells)


class PagedBlocks(IEScene):
    def construct(self) -> None:
        cache = PagedKVCache(NUM_BLOCKS, BLOCK)
        title = self.title(f"Paged KV: {NUM_BLOCKS} physical blocks of {BLOCK} tokens")
        h_tab = txt("Block tables (logical → physical)", 24, INK2).move_to([-6.6, 2.35, 0], aligned_edge=LEFT)
        h_pool = txt("Physical KV pool", 24, INK2).move_to([POOL_X, 2.35, 0], aligned_edge=LEFT)
        blocks = {b: draw_block(b, block_state(cache, b)) for b in range(NUM_BLOCKS)}
        tables: dict[str, VGroup] = {}
        caption = txt(" ", 26, INK)
        self.play(FadeIn(title), FadeIn(h_tab), FadeIn(h_pool),
                  LaggedStart(*[FadeIn(m) for m in blocks.values()], lag_ratio=0.04), run_time=1.2)

        def say(s: str, color: str = INK) -> list:
            nonlocal caption
            new = txt(s, 26, color).to_edge(DOWN, buff=0.4)
            self.remove(caption)
            caption = new
            return [FadeIn(new, run_time=0.4)]

        def sync(extra: list, arrows_for: str | None = None, run_time: float = 1.0, hold: float = 1.3) -> None:
            anims = list(extra)
            for b in range(NUM_BLOCKS):
                st = block_state(cache, b)
                if st != blocks[b].state:
                    new = draw_block(b, st)
                    new.state = st
                    anims.append(FadeTransform(blocks[b], new))
                    blocks[b] = new
            for sid in list(tables):
                if sid not in cache.seqs:
                    anims.append(FadeOut(tables.pop(sid), shift=0.2 * LEFT))
            for sid, s in cache.seqs.items():
                st = (s.tokens, tuple(s.table), tuple(cache.alloc.refcount[b] for b in s.table))
                if sid in tables and tables[sid].state == st:
                    continue
                t = draw_table(cache, sid)
                t.state = st
                anims.append(FadeTransform(tables[sid], t) if sid in tables else FadeIn(t, shift=0.2 * RIGHT))
                tables[sid] = t
            self.play(*anims, run_time=run_time)
            if arrows_for:
                t, s = tables[arrows_for], cache.seqs[arrows_for]
                arrows = [Arrow(c.get_right(), blocks[pb][0].get_left(), buff=0.06, stroke_width=3,
                                color=INK2, max_tip_length_to_length_ratio=0.06)
                          for c, pb in zip(t[2], s.table, strict=True)]
                self.play(LaggedStart(*[FadeIn(a) for a in arrows], lag_ratio=0.2), run_time=0.6)
                self.wait(hold)
                self.play(*[FadeOut(a) for a in arrows], run_time=0.3)
            else:
                self.wait(hold)

        for b in range(NUM_BLOCKS):
            blocks[b].state = block_state(cache, b)

        for sid, n in PROMPTS.items():
            cache.add(sid, n)
            s = cache.seqs[sid]
            sync(say(f"{sid} arrives with {n} tokens: {len(s.table)} blocks, wherever they are free"),
                 arrows_for=sid, run_time=0.8, hold=0.7)

        first = "A"
        freed = list(cache.seqs[first].table)
        cache.free(first)
        sync(say(f"{first} finishes: blocks {', '.join(map(str, freed))} return to the free list", INK2),
             hold=1.6)

        cache.fork("B", "D")
        shared = [b for b in cache.seqs["D"].table if cache.alloc.refcount[b] > 1]
        sync(say(f"D has B's prompt: it points at B's blocks, ref count {cache.alloc.refcount[shared[0]]}, "
                 "nothing copied", SHARED), arrows_for="D", hold=1.4)

        copies = cache.alloc.copies
        cache.append_token("D")
        assert cache.alloc.copies == copies + 1  # D's last block was shared and half full
        new_b = cache.seqs["D"].table[-1]
        cache.check_invariants()
        sync(say(f"D writes a token into the shared, half-full block: copy on write into #{new_b}", WASTE),
             arrows_for="D", hold=1.0)
        free = cache.alloc.num_free
        sync(say(f"{cache.used_blocks()} blocks in use, {free} free, "
                 f"{cache.internal_waste_slots()} empty slots: waste only in last blocks"), hold=3.0)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
