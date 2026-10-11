"""Pins K15: when loading cached KV beats recomputing it, and the KVPR split."""

from __future__ import annotations

import json
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

from inference_lab import kv_math as K
from inference_lab import tiers as T


@pytest.mark.parametrize("model,gbs", [(K.LLAMA2_7B, 38.7), (K.LLAMA3_8B, 8.1),
                                       (K.LLAMA3_70B, 2.3), (K.DEEPSEEK_V3, 0.94)])
def test_crossover_bandwidth_on_h100(model, gbs):
    assert T.crossover_gbs(model, K.H100_SXM) == pytest.approx(gbs, rel=0.01)


def test_tier_decisions():
    g = {t.name: t for t in T.TIERS}
    assert T.load_beats_recompute(K.LLAMA3_8B, K.H100_SXM, g["G2"].gbs)        # DRAM over PCIe: load
    assert not T.load_beats_recompute(K.LLAMA3_8B, K.H100_SXM, g["G4"].gbs)    # network SSD: recompute
    assert T.load_beats_recompute(K.DEEPSEEK_V3, K.H100_SXM, g["G4"].gbs)      # MLA: even G4 loads


def test_tiers_are_ordered_fast_and_small_to_slow_and_big():
    assert [t.name for t in T.TIERS] == ["G1", "G2", "G3", "G4"]
    assert all(a.gbs > b.gbs and a.capacity_gb < b.capacity_gb for a, b in pairwise(T.TIERS))


def test_kvpr_split_balances_and_beats_both_extremes():
    m, gpu, n, gbs = K.LLAMA3_8B, K.H100_SXM, 32_768, 64.0
    r = T.kvpr_split(m, gpu, n, gbs)
    assert 0 < r < n
    a, b = T.recompute_s_per_token(m, gpu), T.load_s_per_token(m, gbs)
    assert abs(r * a - (n - r) * b) <= max(a, b)
    best = T.pipeline_s(m, gpu, n, gbs, r)
    assert best <= T.pipeline_s(m, gpu, n, gbs, 0) and best <= T.pipeline_s(m, gpu, n, gbs, n)


TOY7B = K.TOY_7B


def test_toy_100k_over_pcie_gen5():
    """K15's owner toy: 65,536 B/token x 100,000 tokens = 6.55 GB; 102 ms over G2 at 64 GB/s."""
    g2 = {t.name: t for t in T.TIERS}["G2"]
    assert K.kv_bytes_per_token(TOY7B, "fp16") == 65_536
    assert K.kv_cache_bytes(TOY7B, 100_000, "fp16") == 6_553_600_000
    assert g2.gbs == 64.0
    assert T.load_s_per_token(TOY7B, g2.gbs, "fp16") * 100_000 == pytest.approx(0.1024)
    assert round(T.recompute_s_per_token(TOY7B, K.H100_SXM) * 100_000, 2) == 1.42
    assert round(T.crossover_gbs(TOY7B, K.H100_SXM), 2) == 4.63
    assert [T.load_beats_recompute(TOY7B, K.H100_SXM, t.gbs) for t in T.TIERS] == [True, True, True, False]


def test_kvpr_numbers_on_the_page():
    m, gpu, n = K.LLAMA3_8B, K.H100_SXM, 32_768
    r = T.kvpr_split(m, gpu, n, 64.0)
    assert r == 3_682 and round(100 * r / n, 1) == 11.2
    assert round(T.pipeline_s(m, gpu, n, 64.0, r) * 1e3, 1) == 59.6
    assert round(T.pipeline_s(m, gpu, n, 64.0, 0) * 1e3, 1) == 67.1       # load everything
    assert round(T.pipeline_s(m, gpu, n, 64.0, n) * 1e3, 1) == 530.1      # recompute everything


ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
WIDGET_MODELS = {"toy7b": TOY7B, "llama2-7b": K.LLAMA2_7B, "llama3-8b": K.LLAMA3_8B,
                 "llama3-70b": K.LLAMA3_70B, "deepseek-v3": K.DEEPSEEK_V3}


def test_tier_widget_agrees_with_tiers_py():
    """The K15 widget (kv-core.js tierChoice, kvprSplit) gives the same numbers as this module.

    Node is required, not optional: this is the only Python <-> JS pin for the widget, and the
    node gate (node --test tests/js/*.cjs) needs Node anyway. A missing Node fails loudly."""
    if NODE is None:
        pytest.fail("node is not on PATH; it is required for the K15 widget agreement test")
    core = (ROOT / "docs/assets/javascripts/kv-core.js").as_posix()
    js = (f"const C = require({json.dumps(core)});"
          "const out = {models: C.TIER_MODELS, gbs: C.TIER_GBS, rows: []};"
          "for (const m of C.TIER_MODELS) for (const t of C.TIER_GBS) {"
          "  const r = C.tierChoice(m.bpt, m.active, 989, 32768, t.gbs);"
          "  const k = C.kvprSplit(r.recPerTok, r.loadPerTok, 32768);"
          "  out.rows.push({id: m.id, g: t.g, x: r.crossoverGbs, load: r.loadS, rec: r.recomputeS,"
          "                 win: r.winner, r: k.r, t: k.timeS}); }"
          "console.log(JSON.stringify(out));")
    res = subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    assert [(t["g"], t["gbs"]) for t in out["gbs"]] == [(t.name, t.gbs) for t in T.TIERS]
    for m in out["models"]:
        shape = WIDGET_MODELS[m["id"]]
        assert m["bpt"] == K.kv_bytes_per_token(shape) and m["active"] == shape.active
    tiers = {t.name: t for t in T.TIERS}
    for row in out["rows"]:
        m, gbs = WIDGET_MODELS[row["id"]], tiers[row["g"]].gbs
        assert row["x"] == pytest.approx(T.crossover_gbs(m, K.H100_SXM), rel=1e-12)
        assert row["load"] == pytest.approx(32_768 * T.load_s_per_token(m, gbs), rel=1e-12)
        assert row["rec"] == pytest.approx(32_768 * T.recompute_s_per_token(m, K.H100_SXM), rel=1e-12)
        assert (row["win"] == "load") == T.load_beats_recompute(m, K.H100_SXM, gbs)
        assert row["r"] == T.kvpr_split(m, K.H100_SXM, 32_768, gbs)
        assert row["t"] == pytest.approx(T.pipeline_s(m, K.H100_SXM, 32_768, gbs, row["r"]), rel=1e-12)
