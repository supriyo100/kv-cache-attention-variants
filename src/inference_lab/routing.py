"""Cache-aware routing on multi-turn chat (Part 1, K16).

Each replica keeps a RadixCache (LRU over a radix tree, inference_lab.prefix). Every chat turn
resends the whole history, so a replica that served the previous turn already holds most of the
prompt. ``session_affinity`` sends a session to the same replica every time (Kiely §5.3.3);
``round_robin`` spreads turns evenly and ignores the cache.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from inference_lab.prefix import RadixCache

POLICIES = ("round_robin", "session_affinity")


@dataclass(frozen=True)
class Turn:
    session: int
    tokens: tuple[int, ...]


def chat_trace(sessions: int, turns: int, system_prompt: int, turn_tokens: int, seed: int = 0) -> list[Turn]:
    """Interleaved chats sharing one system prompt. Turn i of a session resends the system
    prompt plus all of that session's earlier turns, then adds ``turn_tokens`` new tokens."""
    rng = random.Random(seed)
    system = tuple(range(system_prompt))
    fresh = iter(range(10**6, 10**9))                 # tokens no other session uses
    history = {s: system for s in range(sessions)}
    order = [s for s in range(sessions) for _ in range(turns)]
    rng.shuffle(order)
    out = []
    for s in order:
        history[s] = history[s] + tuple(next(fresh) for _ in range(turn_tokens))
        out.append(Turn(s, history[s]))
    return out


def simulate(trace: list[Turn], replicas: int, capacity_tokens: int, policy: str) -> float:
    """Fraction of prompt tokens served from a replica's prefix cache."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    longest = max(len(t.tokens) for t in trace)
    if capacity_tokens < longest:
        raise ValueError(f"capacity {capacity_tokens} is smaller than the longest prompt ({longest})")
    caches = [RadixCache(capacity_tokens) for _ in range(replicas)]
    hit = total = 0
    for i, turn in enumerate(trace):
        r = i % replicas if policy == "round_robin" else turn.session % replicas
        h, path = caches[r].insert(list(turn.tokens))
        caches[r].release(path)
        hit += h
        total += len(turn.tokens)
    return hit / total


def best_possible(trace: list[Turn]) -> float:
    """Hit rate with one infinite cache: every token not seen before must be computed once."""
    seen: set[tuple[int, ...]] = set()
    unique = 0
    for t in trace:
        for i in range(len(t.tokens)):
            p = t.tokens[: i + 1]
            if p not in seen:
                seen.add(p)
                unique += 1
    return 1 - unique / sum(len(t.tokens) for t in trace)
