"""The KV-cache numbers drawn in docs/assets/excalidraw/*.excalidraw match inference_lab.kv_math.

Each test computes a value with kv_math and checks that the drawing shows it, in the drawing's
own formatting. The drawings use decimal GB (1e9 B) and binary KiB / MiB / GiB.
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

import pytest

from inference_lab import kv_math as K

DRAWINGS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "excalidraw"
KiB, MiB, GiB = 2**10, 2**20, 2**30
A100_40G_BW = 1.555e12  # B/s, the A100 40 GB the drawings use (kv_math only has the 80 GB part)

# The drawings' "toy 7B": Llama-2-7B depth and heads, but d_h = 64 and GQA-8.
TOY = K.ModelShape("toy-7B", 32, 2048, 32, 8, 64, 7e9, attention="gqa")
DEEPSEEK_V2 = K.ModelShape("DeepSeek-V2", 60, 5120, 128, 128, 128, 236e9, active_params=21e9,
                           attention="mla", mla_latent=512, mla_rope=64)


@cache
def text(name: str) -> str:
    scene = json.loads((DRAWINGS / f"{name}.excalidraw").read_text(encoding="utf-8"))
    return "\n".join(e["text"] for e in scene["elements"]
                     if e["type"] == "text" and not e.get("isDeleted"))


def gb(b: float, nd: int = 2) -> str:
    return f"{b / 1e9:.{nd}f} GB"


def toy_variant(variant: str, groups: int | None = None) -> float:
    return K.kv_bytes_per_token_variant(TOY, variant, "fp16", groups)


@pytest.mark.parametrize("name", sorted(p.stem for p in DRAWINGS.glob("*.excalidraw")))
def test_every_drawing_has_text(name):
    assert text(name).strip()


def test_memory_worked_example():
    t = text("memory")
    per_tok = int(K.kv_bytes_per_token(TOY, "fp16"))
    assert per_tok == 65_536 and "65,536 B = 64 KiB" in t
    total = K.kv_cache_bytes(TOY, 100_000, "fp16")
    assert total == 6_553_600_000 and "6,553,600,000" in t
    assert f"≈ {gb(total)} ({total / GiB:.2f} GiB)" in t                  # 6.55 GB (6.10 GiB)
    assert f"B = 8 : {total * 8 / 1e9:.1f} GB" in t                       # 52.4 GB
    assert f"≈ {int(8e9 // per_tok):,} tokens TOTAL" in t                 # 122,070


def test_memory_variant_rows():
    t = text("memory")
    mha = toy_variant("mha")
    rows = {  # label -> (bytes/token, ratio to MHA)
        "MHA": (mha, None),
        "GQA": (toy_variant("gqa", 8), 4.0),
        "GQA-8 + FP8": (K.kv_bytes_per_token_variant(TOY, "gqa", "fp8", 8), 8.0),
        "MLA": (toy_variant("mla"), 14.2),
        "MQA": (toy_variant("mqa"), 32.0),
    }
    for per_tok, ratio in rows.values():
        total = per_tok * 100_000
        line = f"{per_tok / KiB:.0f} KiB/token · {total / 1e9:.2f} GB · B=8: {total * 8 / 1e9:.1f} GB"
        assert line in t, line
        if ratio:
            assert f"{mha / per_tok:.1f}× smaller than MHA" in t
            assert round(mha / per_tok, 1) == ratio
    v3 = int(K.kv_bytes_per_token(K.DEEPSEEK_V3))
    assert v3 == 70_272 and f"≈ {v3 / KiB:.1f} KiB/token" in t            # 68.6 KiB


def test_vram_budget_a100():
    t = text("vram_budget_a100")
    w = K.weight_bytes(TOY, "fp16")
    assert w == 14e9 and "7B x 2 B = 14 GB" in t
    kv = K.kv_cache_bytes(TOY, 100_000, "fp16")
    assert f"14 + 6.55 + (1.5 + 1.0 + 1.5) = {(w + kv) / 1e9 + 4:.2f} GB used" in t
    # section 3: weights + KV at 100K for each H_kv
    for label, h in (("MHA", 32), ("GQA-16", 16), ("GQA-8", 8), ("GQA-4", 4), ("MQA", 1)):
        total = w + toy_variant("gqa", h) * 100_000
        assert f"{total / 1e9:.2f} GB" in t, label
    # section 5: B_max = floor(pool / KV per sequence), pool = 40 - 14 - 4 = 22 GB
    pool = 22e9
    for tokens, shown, b_max in ((100_000, "22 / 6.55 = 3.36", 3), (8192, "22 / 0.5369 = 40.98", 40),
                                 (4096, "22 / 0.2684 = 81.96", 81)):
        per_seq = K.kv_cache_bytes(TOY, tokens, "fp16")
        assert math.floor(pool / per_seq) == b_max
        assert f"{pool / per_seq:.2f}" in shown and shown in t
    assert "100K -> 3 users, 4K -> 81 users." in t
    # TPOT floor: (weights + KV) / bandwidth
    assert f"= {(w + kv) / A100_40G_BW * 1e3:.1f} ms" in t                # 13.2 ms


def test_gqa():
    t = text("gqa")
    for label, h in (("MHA", 32), ("GQA-16", 16), ("GQA-8", 8), ("GQA-4", 4)):
        kv = toy_variant("gqa", h) * 100_000
        assert f"{label} {kv / 1e9:.3g} GB -> {kv / A100_40G_BW * 1e3:.1f} ms" in t, label
    mqa = toy_variant("mqa") * 100_000
    assert f"MQA {mqa / 1e9:.2f} GB -> {mqa / A100_40G_BW * 1e3:.2f} ms" in t
    mha8b = int(K.kv_bytes_per_token_variant(K.LLAMA3_8B, "mha"))
    gqa8b = int(K.kv_bytes_per_token(K.LLAMA3_8B))
    assert (mha8b, gqa8b) == (512 * KiB, 128 * KiB)
    assert f"Llama-3-8B {mha8b // KiB} -> {gqa8b // KiB} KiB/token" in t
    assert f"(8K: {mha8b * 8192 // GiB} -> {gqa8b * 8192 // GiB} GiB)" in t


def test_mla():
    t = text("mla")
    per_tok = int(K.kv_bytes_per_token(DEEPSEEK_V2))
    assert per_tok == 69_120 and f"576 × 60 × 2 = 69,120 B = {per_tok / KiB} KiB" in t
    assert f"× 1e5 = {per_tok * 1e5 / 1e9:.2f} GB" in t                   # 6.91 GB
    mha = int(K.kv_bytes_per_token_variant(DEEPSEEK_V2, "mha"))
    assert round(mha / per_tok) == 57 and f"{576 / 32_768:.2%}".replace("%", " %") in t


def test_comparison():
    t = text("comparison")
    l2 = int(K.kv_bytes_per_token(K.LLAMA2_7B))
    assert f"{l2 // KiB} KiB/tok\n8K = {l2 * 8192 // GiB} GiB" in t       # 512 KiB, 4 GiB
    mqa = int(K.kv_bytes_per_token_variant(K.LLAMA2_7B, "mqa"))
    assert f"{mqa // KiB} KiB/tok\n8K = {mqa * 8192 // MiB} MiB" in t     # 16 KiB, 128 MiB
    l3 = int(K.kv_bytes_per_token(K.LLAMA3_8B))
    assert f"2*32*8*128*2 B = {l3:,} B = {l3 // KiB} KiB" in t
    v2 = int(K.kv_bytes_per_token(DEEPSEEK_V2))
    assert f"576 * 2 B * 60 layers = {v2:,} B ({v2 / KiB} KiB)" in t
    # bandwidth table: B = 4 chats x 8K on an A100-40GB
    tokens = 4 * 8192
    for per_tok, binary, gb_shown, ms_shown in (
        (l2, "16 GiB", 17.2, 11.0),
        (K.kv_bytes_per_token_variant(K.LLAMA2_7B, "gqa", groups=8), "4 GiB", 4.29, 2.76),
        (mqa, "512 MiB", 0.54, 0.35),
        (K.kv_bytes_per_token_variant(K.LLAMA2_7B, "mla"), "1.125 GiB", 1.21, 0.78),
    ):
        b = per_tok * tokens
        num, unit = binary.split()
        assert b == float(num) * {"GiB": GiB, "MiB": MiB}[unit]
        nd_gb, nd_ms = (1 if gb_shown >= 10 else 2), (1 if ms_shown >= 10 else 2)
        assert round(b / 1e9, nd_gb) == gb_shown and f"{binary} = {gb_shown:.{nd_gb}f} GB" in t
        assert round(b / A100_40G_BW * 1e3, nd_ms) == ms_shown and f"~{ms_shown:.{nd_ms}f} ms" in t


def test_mqa_and_inference_problems_read_times():
    mha = toy_variant("mha") * 100_000
    ms = f"{mha / A100_40G_BW * 1e3:.1f} ms"
    assert ms == "16.9 ms"
    assert f"= {ms} per token" in text("mqa")
    assert f"MHA {ms}" in text("inference_problems")


def test_sota_numbers():
    t = text("sota")
    v3 = int(K.kv_bytes_per_token(K.DEEPSEEK_V3))
    assert f"576 * 2 B * 61 = {v3:,} B = {v3 / KiB:.1f} KiB/token" in t
    mha70 = int(K.kv_bytes_per_token_variant(K.LLAMA3_70B, "mha"))
    assert f"= {mha70:,} B = {mha70 / MiB} MiB / token" in t             # 2.5 MiB
    assert f"{v3 * 32_768 / GiB:.2f} GiB" in t                             # 2.15 GiB


def test_sota_map_gemma3_window():
    # Gemma 3 at 32k: 1/6 of layers global, 5/6 windowed at 1,024 (Llama-3-8B bytes/token)
    tokens = 32_768 / 6 + 5 * 1024 / 6
    mib = K.kv_bytes_per_token(K.LLAMA3_8B) * tokens / MiB
    assert round(mib, -1) == 790
    assert "~790 MiB instead of 4 GiB" in text("kv_cache_sota_map")


def test_evolution_timeline_mla_row():
    m = K.DEEPSEEK_V3
    assert f"{m.mla_latent + m.mla_rope} numbers/token/layer" in text("kv_cache_evolution")
