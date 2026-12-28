"""Render meta/linkedin/kv-cache.png (1080x1350), the image for the LinkedIn post.

    uv run python tools/linkedin_card.py

Every number comes from inference_lab.kv_math; the bars are to scale. Capacity is theoretical:
a datasheet 80 GB, less 10% workspace and 16 GB of weights (the budget used in module K03).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from inference_lab import kv_math as K

PAPER, INK, INK2, RULE = "#F5F6F3", "#1C232B", "#4A5561", "#C4CAC2"
MEMORY, MEMORY_BG, WASTE, WASTE_BG, GREY = "#B5790A", "#F2D999", "#B42B3E", "#F6DADE", "#DFE3DC"
OUT = Path(__file__).resolve().parents[1] / "meta" / "linkedin" / "kv-cache.png"

GPU_GB, RESERVE_GB, WEIGHTS_GB, CONTEXT = 80, 8, 16, 128 * 1024
MHA = replace(K.LLAMA3_8B, kv_heads=32, attention="mha")
ROWS = [
    ("Every head keeps its own copy", K.kv_bytes_per_token(MHA)),
    ("Four heads share one copy (GQA)", K.kv_bytes_per_token(K.LLAMA3_8B)),
    ("GQA, stored in 8 bits", K.kv_bytes_per_token(K.LLAMA3_8B, "fp8")),
]
WORDS = ["None", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"]


def main() -> None:
    plt.rcParams["font.family"] = ["Archivo", "Arial", "DejaVu Sans"]
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1080)
    ax.set_ylim(1350, 0)
    ax.axis("off")

    def text(x, y, s, size, color=INK, **kw):
        ax.text(x, y, s, fontsize=size, color=color, va=kw.pop("va", "baseline"), **kw)

    left, width = 70, 800
    px = width / GPU_GB
    text(left, 128, "How many long chats", 52, fontweight="bold")
    text(left, 200, "fit on one GPU?", 52, fontweight="bold")
    text(left, 262, "Same 8B model, same 80 GB GPU, 128K tokens per chat.", 23, INK2)
    text(left, 298, "Only the KV cache changes.", 23, INK2)

    y, h = 385, 92
    for label, per_token in ROWS:
        chat = per_token * CONTEXT / 1e9
        fit = int((GPU_GB - RESERVE_GB - WEIGHTS_GB) // chat)
        text(left, y - 18, label, 25, fontweight="bold")
        text(left + width, y - 18, f"{per_token * CONTEXT / 2**30:.0f} GiB per chat", 22, INK2, ha="right")
        ax.add_patch(Rectangle((left, y), width, h, fc="white", ec="none"))
        ax.add_patch(Rectangle((left, y), RESERVE_GB * px, h, fc=GREY, ec=PAPER, lw=2))
        ax.add_patch(Rectangle((left + RESERVE_GB * px, y), WEIGHTS_GB * px, h, fc=GREY, ec=PAPER, lw=2))
        text(left + RESERVE_GB * px + WEIGHTS_GB * px / 2, y + h / 2, "weights", 19, INK2, ha="center", va="center")
        text(left + RESERVE_GB * px / 2, y + h / 2, "other", 16, INK2, ha="center", va="center")
        x = left + (RESERVE_GB + WEIGHTS_GB) * px
        for _ in range(max(fit, 1)):
            over = fit == 0
            ax.add_patch(Rectangle((x, y), chat * px, h, fc=WASTE_BG if over else MEMORY_BG,
                                   ec=WASTE if over else MEMORY, lw=2.2, zorder=2))
            text(x + chat * px / 2, y + h / 2, "too big for the GPU" if over else "chat", 23 if over else 19,
                 WASTE if over else INK, ha="center", va="center", zorder=3)
            x += chat * px
        ax.add_patch(Rectangle((left, y), width, h, fc="none", ec=INK, lw=2.6, zorder=4))
        text(left, y + h + 40, f"{WORDS[fit]} fit" if fit else "None fit", 27, WASTE if not fit else INK, fontweight="bold")
        y += 210

    y = 1040
    ax.plot([left, 1010], [y - 22, y - 22], color=RULE, lw=1.5)
    text(left, y + 26, "Then make better use of the space", 27, fontweight="bold")
    for i, (big, small) in enumerate([
        ("3.6× more requests", "from handing out memory\nin small blocks*"),
        ("775 blocks, not 6,900", "when 50 users share one\n2,000-token prompt"),
        ("Offload idle chats", "if the link beats 8.1 GB/s;\nelse recompute"),
    ]):
        x = left + i * 322
        text(x, y + 80, big, 21, MEMORY, fontweight="bold")
        for j, line in enumerate(small.split("\n")):
            text(x, y + 114 + 29 * j, line, 18)

    text(left, 1236, "Calculated from model shapes and H100 datasheet figures, not benchmarked. Llama-3-8B shape;", 14, INK2)
    text(left, 1258, "16-bit weights. First bar: the same shape without head sharing. *500 tokens in, 200 out, 2,048 reserved.", 14, INK2)
    text(left, 1308, "supriyo100.github.io/kv-cache-attention-variants", 21, fontweight="bold")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=PAPER)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
