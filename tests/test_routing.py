"""Pins K16: cache-aware routing beats round-robin on multi-turn chat."""

from __future__ import annotations

from itertools import pairwise

import pytest

from inference_lab import routing as R

TRACE = R.chat_trace(sessions=24, turns=6, system_prompt=512, turn_tokens=64, seed=0)


def test_trace_resends_history():
    s0 = [t for t in TRACE if t.session == 0]
    assert len(s0) == 6
    assert all(b.tokens[:len(a.tokens)] == a.tokens for a, b in pairwise(s0))


def test_affinity_beats_round_robin():
    rr = R.simulate(TRACE, replicas=4, capacity_tokens=8_000, policy="round_robin")
    aff = R.simulate(TRACE, replicas=4, capacity_tokens=8_000, policy="session_affinity")
    assert aff > rr


def test_one_replica_policies_agree():
    a = R.simulate(TRACE, 1, 8_000, "round_robin")
    b = R.simulate(TRACE, 1, 8_000, "session_affinity")
    assert a == b


def test_unbounded_cache_reaches_the_ceiling():
    big = sum(len(t.tokens) for t in TRACE)
    assert R.simulate(TRACE, 1, big, "round_robin") == pytest.approx(R.best_possible(TRACE))


def test_more_capacity_never_hurts_much():
    lo = R.simulate(TRACE, 1, 2_000, "round_robin")
    hi = R.simulate(TRACE, 1, 64_000, "round_robin")
    assert hi >= lo


def test_capacity_too_small_raises():
    with pytest.raises(ValueError, match="longest prompt"):
        R.simulate(TRACE, 1, 100, "round_robin")


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        R.simulate(TRACE, 2, 8_000, "random")
