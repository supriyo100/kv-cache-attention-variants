"""Recompute the figures the home page's six-level story shows, and check its links and hand-offs."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from inference_lab import kv_math as K

ROOT = Path(__file__).resolve().parents[1]
HOME = (ROOT / "overrides/home.html").read_text(encoding="utf-8")
MODULES = json.loads((ROOT / "docs/assets/data/curriculum.json").read_text(encoding="utf-8"))["modules"]
MHA = replace(K.LLAMA3_8B, kv_heads=32, attention="mha")


def test_bars_match_the_kv_formula():
    shown = [int(k) for k in re.findall(r'"kib": (\d+)', HOME)]
    mha, gqa, fp8 = K.kv_bytes_per_token(MHA), K.kv_bytes_per_token(K.LLAMA3_8B), K.kv_bytes_per_token(K.LLAMA3_8B, "fp8")
    assert [k * 1024 for k in shown] == [mha, gqa, gqa, fp8, 0]


def test_quoted_numbers():
    n = p = 1000
    assert round((n * p + n * (n - 1) / 2) / (p + n - 1), -1) == 750 and "about 750 times" in HOME
    assert 128 * 1024 * K.kv_bytes_per_token(MHA) == 64 * 2**30 and "64 GiB" in HOME
    slots = int((0.9 * 80e9 - 16e9) // K.kv_bytes_per_token(K.LLAMA3_8B))
    paged, contiguous = slots // 16 // 44, slots // (500 + 2048)  # K09's worked example
    assert round(paged / contiguous, 1) == 3.6 and "3.6 times" in HOME


def test_home_lists_every_module_in_order():
    links = re.findall(r'\("(K\d\d)", "[^"]+", "([\w\-]+)"\)', HOME)
    assert links == [(m["id"], Path(m["page"]).stem) for m in MODULES if m["kind"] == "module"]


def test_every_module_hands_off_to_the_next():
    assert all(m.get("bridge") for m in MODULES[:-1])
    assert "bridge" not in MODULES[-1]
