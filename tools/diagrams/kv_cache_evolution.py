"""Generate docs/assets/excalidraw/kv_cache_evolution.excalidraw: a dated timeline, 2019 -> 2026.

Swim lanes are the five directions of Xu, Khaira and Singh (arXiv 2603.20397) used on
docs/sota/index.md. Each box is one paper: name, year of its first arXiv version (read from the
arXiv id, YYMM), and what it does to the KV cache. Every id must be registered in
tools/references.py (checked below), so the drawing cites nothing the site does not.

Re-run after editing ENTRIES, then export the SVG:

    python tools/diagrams/kv_cache_evolution.py
    cd tools/excalidraw_export && node export.mjs kv_cache_evolution

Needs the excalidraw-diagrams skill's exlib.py (~/.claude/skills/excalidraw-diagrams/scripts).
The script owns every element with the id prefix "evo_" and replaces them on each run.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from inference_lab import kv_math as K

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "excalidraw" / "kv_cache_evolution.excalidraw"
_spec = importlib.util.spec_from_file_location(
    "exlib", Path.home() / ".claude" / "skills" / "excalidraw-diagrams" / "scripts" / "exlib.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)

MLA_ROW = K.DEEPSEEK_V3.mla_latent + K.DEEPSEEK_V3.mla_rope  # 576 numbers per token per layer

LANES = [  # (label, subtitle, fill, stroke)
    ("1 · Eviction and\nselection", "keeps fewer tokens;\na dropped token is gone", X.RED, X.REDS),
    ("2 · Compression", "fewer bytes per token;\nsome accuracy", X.ORA, X.INK),
    ("3 · Hybrid memory", "moves or shares the\ncache; exact results", X.BLUE, X.BLUES),
    ("4 · New attention", "changes the model;\nretraining", X.VIO, X.VIOS),
    ("5 · Combinations", "two or more of the\nabove at once", X.TEAL, X.INK),
]

# (lane index, arXiv id, name, what it does to the KV cache; <= 31 chars per line)
ENTRIES = [
    (0, "2306.14048", "H2O", "keep heavy hitters + recent"),
    (0, "2309.17453", "StreamingLLM", "attention sinks + window"),
    (0, "2404.14469", "SnapKV", "prompt-end window votes\nwhich tokens each head keeps"),
    (0, "2406.02069", "PyramidKV", "token budget shrinks\nwith depth"),
    (0, "2406.10774", "Quest", "load only the top-K pages\nper query (no eviction)"),
    (0, "2407.11550", "Ada-KV", "moves budget between heads"),
    (0, "2408.03675", "NACL", "proxy-token scores\n+ random sampling"),
    (0, "2502.14051", "RocketKV", "evict, then sparse\ntop-k at each decode step"),
    (0, "2503.12491", "CAKE", "layer budgets from each\nlayer's attention pattern"),
    (0, "2505.23416", "KVzip", "query-agnostic: score by\nreplaying the context"),
    (0, "2505.24133", "R-KV", "drop redundant tokens\nin reasoning traces"),
    (0, "2510.00636", "Expected Attention", "estimate future queries'\nattention in closed form"),
    (1, "2401.18079", "KVQuant", "keys quantized before RoPE,\nnon-uniform levels"),
    (1, "2402.02750", "KIVI", "2-bit: K per channel,\nV per token"),
    (1, "2405.14366", "MiniCache", "merge KV of adjacent\ndeep layers"),
    (1, "2407.21118", "Palu", "cache low-rank projections,\nrebuild K, V on the fly"),
    (1, "2502.04420", "KVTuner", "per-layer key/value\nprecision pair"),
    (1, "2503.18893", "xKV", "layers share one\nlow-rank subspace"),
    (1, "2504.19874", "TurboQuant", "random rotation, then one\nfixed scalar quantizer"),
    (1, "2506.18879", "CommVQ", "vector quantization with a\nRoPE-commuting codebook"),
    (2, "2309.06180", "PagedAttention", "fixed blocks + block table;\nshared prefix blocks"),
    (2, "2406.19707", "InfiniGen", "prefetch only the KV the\nnext layer needs from CPU"),
    (2, "2407.00079", "Mooncake", "cluster-wide KV pool in\nCPU DRAM and SSD"),
    (2, "2410.00428", "LayerKV", "allocate and offload\nlayer by layer"),
    (2, "2411.17089", "KVPR", "recompute part of the KV\nwhile the rest streams in"),
    (2, "2502.09921", "INF2", "attention runs on\ncomputational SSDs"),
    (2, "2507.07400", "KVFlow", "agent-aware eviction\n+ prefix prefetch"),
    (2, "2507.11507", "Oneiros", "move weights out of GPU\nmemory, not the KV"),
    (2, "2510.09665", "LMCache", "KV tier shared across\nengines and queries"),
    (2, "2511.14510", "CLO", "reuse GPU-resident KV\nwhen queries are similar"),
    (3, "1911.02150", "MQA", "one K/V head for all\nquery heads"),
    (3, "2006.16236", "Linear attention", "fixed-size state,\nno per-token KV"),
    (3, "2305.13245", "GQA", "g K/V heads: cache\n÷ (query heads / g)"),
    (3, "2405.04434", "MLA (DeepSeek-V2)", f"cache one latent:\n{MLA_ROW} numbers/token/layer"),
    (3, "2405.05254", "YOCO", "upper half reads ONE\nglobal KV cache"),
    (3, "2405.12981", "CLA", "adjacent layers share K/V:\nhalf the layers write"),
    (3, "2501.06425", "TPA", "K, V as low-rank tensor\nproducts, RoPE-compatible"),
    (3, "2502.07864", "TransMLA", "convert a GQA model\nto MLA"),
    (3, "2502.11089", "NSA", "trained-in sparsity: coarse\n+ selected fine tokens"),
    (3, "2502.14837", "MHA2MLA", "retrofit MHA to MLA:\npartial RoPE + SVD"),
    (3, "2506.04761", "Log-linear attention", "one state per Fenwick\nbucket: O(log T) memory"),
    (3, "2510.26692", "Kimi Linear", "3 KDA : 1 MLA layer:\n1 layer in 4 keeps KV"),
    (4, "2303.06865", "FlexGen", "GPU/CPU/disk placement\n+ 4-bit weights and KV"),
    (4, "2410.21465", "ShadowKV", "low-rank keys on GPU,\nvalues on CPU"),
    (4, "2503.16163", "SpeCache", "low-bit GPU copy ranks;\nfull cache on CPU"),
    (4, "2505.02922", "RetroInfer", "offloaded KV searched\nlike a vector index"),
    (4, "2505.19586", "TailorKV", "per layer: quantize hard\nor offload"),
]
SURVEY = "2603.20397"

COLS = [("2019", 1), ("2020", 1), ("2021–22", 0), ("2023", 1), ("2024", 2), ("2025", 2)]
X0, LABEL_W, BW, BH, GX, GY, PAD, EMPTY_W = 24, 290, 300, 80, 16, 14, 16, 130
FS = 15


def year(pid: str) -> int:
    return 2000 + int(pid[:2])


def col_of(y: int) -> int:
    return {2019: 0, 2020: 1, 2021: 2, 2022: 2, 2023: 3, 2024: 4, 2025: 5}[y]


def check_registered() -> None:
    registered = set(re.findall(r'\("(\d{4}\.\d{4,5})"', (ROOT / "tools" / "references.py")
                                .read_text(encoding="utf-8")))
    missing = [pid for _, pid, *_ in ENTRIES if pid not in registered]
    assert not missing and SURVEY in registered, f"not in tools/references.py: {missing}"
    assert len({pid for _, pid, *_ in ENTRIES}) == len(ENTRIES), "duplicate paper"


def main() -> None:
    check_registered()
    doc = X.Doc.open(str(OUT), prefix="evo_")
    cells: dict[tuple[int, int], list[tuple[str, str, str]]] = {}
    for lane, pid, name, effect in sorted(ENTRIES, key=lambda e: e[1]):
        label = f"{name} · {year(pid)}\n{effect}"
        assert max(len(s) for s in label.split("\n")) <= 31, label
        cells.setdefault((lane, col_of(year(pid))), []).append((pid, name, label))

    widths = [n * BW + (n - 1) * GX + 2 * PAD if n else EMPTY_W for _, n in COLS]
    col_x = [X0 + LABEL_W]
    for w in widths:
        col_x.append(col_x[-1] + w)
    rows = [max(-(-len(cells.get((lane, c), [])) // max(n, 1)) for c, (_, n) in enumerate(COLS))
            for lane in range(len(LANES))]

    doc.text(X0, 0, "How the KV cache was attacked, 2019 → 2026", 36, X.HAND)
    doc.text(X0, 56, "One box per paper: name · year of its first arXiv version · what it does to "
             "the KV cache. Lanes are the five directions of Xu, Khaira and Singh (2026),\n"
             "as on docs/sota. Only papers registered in tools/references.py. "
             "Colours: red = drops tokens, orange = fewer bytes, blue = moves/shares, "
             "violet = new model, teal = mixed.", 16, X.MONO, X.MUTED)
    y_head = 130
    for c, (name, _) in enumerate(COLS):
        tw, _ = X.measure(name, 24, X.HAND)
        doc.text((col_x[c] + col_x[c + 1] - tw) / 2, y_head, name, 24, X.HAND)
    tw, _ = X.measure("2026", 24, X.HAND)
    doc.text(col_x[-1] + PAD + (BW - tw) / 2, y_head, "2026", 24, X.HAND)

    y = y_head + 54
    top = y
    for lane, (title, sub, fill, stroke) in enumerate(LANES):
        h = rows[lane] * BH + (rows[lane] - 1) * GY + 2 * PAD
        doc.box(X0, y, col_x[-1] - X0, h, bg=X.PANEL, stroke=X.MUTED)
        doc.text(X0 + 12, y + 12, title, 26, X.HAND)
        doc.text(X0 + 14, y + 12 + 26 * 1.25 * (title.count("\n") + 1) + 8, sub, 14, X.MONO, X.MUTED)
        for c, (_, n) in enumerate(COLS):
            for i, (_, _, label) in enumerate(cells.get((lane, c), [])):
                bx = col_x[c] + PAD + (i % n) * (BW + GX)
                by = y + PAD + (i // n) * (BH + GY)
                doc.box(bx, by, BW, BH, label, bg=fill, stroke=stroke, fs=FS)
        y += h + 18
    bottom = y - 18

    for xv in col_x[1:-1]:  # year boundaries
        doc.arrow(xv, y_head - 6, [(0, 0), (0, bottom - y_head + 12)], color=X.MUTED, dashed=True,
                  line=True)
    doc.box(col_x[-1] + PAD, top, BW, bottom - top,
            f"Xu, Khaira, Singh\n· {year(SURVEY)} ·\n\nsurvey: KV cache\noptimization sorted\n"
            f"into these five\ndirections\n\narXiv {SURVEY}", bg=X.YEL, fs=17)

    n_by_year = {y_: sum(year(p) == y_ for _, p, *_ in ENTRIES) for y_ in range(2019, 2026)}
    assert all(lane == 3 for lane, p, *_ in ENTRIES if year(p) < 2023)
    doc.callout(X0, bottom + 40, col_x[-1] + PAD + BW - X0,
                "until 2023 the cache was attacked through the model (every box before 2023 is "
                "new attention: fewer K/V heads, a fixed-size state). 2023 opened the serving side: "
                "paging, eviction, offload.\n"
                f"Since 2024 all five directions run at once ({n_by_year[2024]} boxes in 2024, "
                f"{n_by_year[2025]} in 2025), and 2025 adds workload-aware methods (reasoning "
                "traces, agent workflows) and sparsity trained into the model.",
                kind="insight", fs=17)
    doc.save()


if __name__ == "__main__":
    main()
