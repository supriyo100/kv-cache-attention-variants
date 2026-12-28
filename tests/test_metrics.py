"""inference_lab.metrics, and the numbers the metrics page and its animations quote."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from inference_lab import metrics as X
from inference_lab import specdec
from inference_lab.kv_math import H100_SXM, LLAMA3_8B

PAGE = (Path(__file__).resolve().parents[1] / "docs/study/kv/metrics.md").read_text(encoding="utf-8")


def test_latency_definitions():
    m = X.latency(0, [160, 185, 210, 235, 330, 355, 380, 405])
    assert (m.ttft, m.tpot, m.e2e, max(m.itl)) == (160, 35, 405, 95)
    assert m.e2e == m.ttft + len(m.itl) * m.tpot
    assert X.latency(1.0, [3.0]).tpot == 0


def test_slot_schedules():
    outputs = [3, 10, 5, 12, 6, 4, 7, 5]
    for continuous, steps, busy, e_start in ((False, 19, 68, 12), (True, 16, 81, 3)):
        plan = X.slot_schedule(outputs, 4, continuous)
        assert X.makespan(plan) == steps and round(100 * X.slot_utilization(plan, 4)) == busy
        assert plan[4][2] == e_start
        assert [e - s for _, _, s, e in plan] == outputs
        for slot in range(4):  # nothing overlaps
            runs = sorted((s, e) for _, sl, s, e in plan if sl == slot)
            assert all(a[1] <= b[0] for a, b in pairwise(runs))
        assert f"{steps} steps with {busy} percent" in PAGE


def test_batch_tradeoff():
    pts = [X.decode_point(LLAMA3_8B, H100_SXM, b, 4096) for b in (1, 4, 16, 32, 64)]
    assert [p.tpot for p in pts] == sorted(p.tpot for p in pts)
    assert [p.tokens_per_s for p in pts] == sorted(p.tokens_per_s for p in pts)
    best = X.best_batch(pts, 0.010)
    assert best.batch == 32
    assert f"{1e3 * best.tpot:.1f} ms and {best.tokens_per_s:,.0f} tokens per second" in PAGE
    assert f"{(best.weight_bytes + best.kv_bytes) / 1e9:.1f} GB in all" in PAGE


def test_smaller_cache_lowers_tpot():
    pts = [X.decode_point(X.mha_shape(LLAMA3_8B), H100_SXM, 16, 4096), X.decode_point(LLAMA3_8B, H100_SXM, 16, 4096),
           X.decode_point(LLAMA3_8B, H100_SXM, 16, 4096, "fp8")]
    a, b, c = (f"{1e3 * p.tpot:.1f}" for p in pts)
    assert f"from {a} to {b} to {c} ms" in PAGE
    assert pts[0].weight_bytes + pts[0].kv_bytes < 0.9 * 80e9  # the MHA case fits on the GPU


def test_prefix_hit_and_chunked_prefill():
    cold, hit = (1e3 * X.prefill_s(LLAMA3_8B, H100_SXM, 2200, c) for c in (0, 2000))
    assert f"TTFT of {cold:.1f} ms" in PAGE and f"TTFT of {hit:.1f} ms" in PAGE
    (a1, b1, *_), (a2, b2, *_) = (X.long_prompt_arrives(p, 4096, 512) for p in ("continuous", "chunked"))
    assert f"freezes A for {1e3 * max(a1.itl):.0f} ms and gets its first token after {1e3 * b1.ttft:.0f} ms" in PAGE
    assert f"longest gap is {1e3 * max(a2.itl):.0f} ms and B's first token comes after {1e3 * b2.ttft:.0f} ms" in PAGE
    assert f"TPOT is {1e3 * a1.tpot:.1f} ms with the whole prompt at once and {1e3 * a2.tpot:.1f} ms" in PAGE


def test_speculation_average():
    assert specdec.expected_tokens(0.8, 4) == pytest.approx(3.3616)
    assert specdec.speedup(0.8, 4, 0.1) == pytest.approx(2.4, abs=0.01)
