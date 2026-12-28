"""Serving metrics (TTFT, ITL, TPOT, E2E, throughput, goodput) and how techniques move them.

Definitions, for a request that arrives at t0 and emits tokens at t1..tN:

    TTFT  = t1 - t0                      queue wait + prefill
    ITL_i = t_i - t_(i-1), i = 2..N      one gap between tokens
    TPOT  = (tN - t1) / (N - 1)          the mean gap
    E2E   = tN - t0 = TTFT + (N - 1) TPOT

Step times come from the roofline model in ``kv_math``, so every latency here is a *theoretical*
lower bound for the chosen model and GPU, not a measurement. The animations in tools/manim read
their numbers from this module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise

from . import kv_math, scheduler


@dataclass(frozen=True)
class Latency:
    ttft: float
    itl: tuple[float, ...]
    tpot: float
    e2e: float


def latency(arrival: float, token_times: list[float]) -> Latency:
    itl = tuple(b - a for a, b in pairwise(token_times))
    tpot = sum(itl) / len(itl) if itl else 0.0
    return Latency(token_times[0] - arrival, itl, tpot, token_times[-1] - arrival)


# --- static vs continuous batching, one token per running request per iteration ------------------
def slot_schedule(outputs: list[int], slots: int, continuous: bool) -> list[tuple[int, int, int, int]]:
    """(request, slot, start, end) in iterations, first come first served, all arriving at 0."""
    free_at = [0] * slots
    out = []
    for rid, n in enumerate(outputs):
        if not continuous and rid % slots == 0:
            free_at = [max(free_at)] * slots  # the next batch waits for the longest request
        s = rid % slots if not continuous else min(range(slots), key=lambda i: free_at[i])
        out.append((rid, s, free_at[s], free_at[s] + n))
        free_at[s] += n
    return out


def makespan(schedule: list[tuple[int, int, int, int]]) -> int:
    return max(end for *_, end in schedule)


def slot_utilization(schedule: list[tuple[int, int, int, int]], slots: int) -> float:
    return sum(e - s for _, _, s, e in schedule) / (slots * makespan(schedule))


# --- one decode step ------------------------------------------------------------------------------
@dataclass(frozen=True)
class DecodePoint:
    batch: int
    tpot: float  # seconds per step = per token for every sequence
    tokens_per_s: float  # all sequences together
    weight_bytes: float
    kv_bytes: float


def decode_point(m: kv_math.ModelShape, gpu: kv_math.GPU, batch: int, context: int,
                 kv_dtype: str = "bf16") -> DecodePoint:
    flops, bytes_ = kv_math.step_cost(m, batch, 1, context, kv_dtype=kv_dtype)
    t, _ = kv_math.roofline_time(flops, bytes_, gpu)
    w = kv_math.weight_bytes_active(m)
    return DecodePoint(batch, t, batch / t, w, bytes_ - w)


def best_batch(points: list[DecodePoint], tpot_target: float) -> DecodePoint:
    """The highest-throughput point whose TPOT still meets the target: the goodput optimum."""
    return max((p for p in points if p.tpot <= tpot_target), key=lambda p: p.tokens_per_s)


def mha_shape(m: kv_math.ModelShape) -> kv_math.ModelShape:
    """The same model with one K/V head per query head."""
    return replace(m, kv_heads=m.q_heads, attention="mha", name=f"{m.name} shape, MHA")


# --- prefill --------------------------------------------------------------------------------------
def prefill_s(m: kv_math.ModelShape, gpu: kv_math.GPU, prompt: int, cached: int = 0) -> float:
    """Prefill time when the first ``cached`` prompt tokens are already in the prefix cache."""
    new = prompt - cached
    flops, bytes_ = kv_math.step_cost(m, 1, new, cached + new // 2)
    return kv_math.roofline_time(flops, bytes_, gpu)[0]


# --- a long prompt arrives while another request decodes ------------------------------------------
def long_prompt_arrives(policy: str, prompt: int = 8192, budget: int = 512) -> tuple[Latency, Latency, list[float], float]:
    """Latency of a decoding request A and of B, whose long prompt arrives mid-decode; A's token
    times and B's arrival."""
    trace = [scheduler.Req(0, 0.0, 512, 60), scheduler.Req(1, 0.06, prompt, 8)]
    a, b = scheduler.simulate(trace, policy, token_budget=budget).requests
    return latency(a.arrival, a.token_times), latency(b.arrival, b.token_times), a.token_times, b.arrival
