"""Low-rank KV and cross-layer merging (Part 1, K14).

Palu and ShadowKV store keys as a rank-r factorization (t x r plus r x d instead of t x d).
ShadowKV reports that pre-RoPE keys are close to low rank and values are not. That claim is
the paper's; ``synthetic_lowrank`` only builds data with a known rank to show the mechanism.
MiniCache merges adjacent layers' per-token vectors by interpolating their directions (SLERP)
and keeping each layer's norm.
"""

from __future__ import annotations

import torch
from torch import Tensor


def lowrank(x: Tensor, rank: int) -> Tensor:
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vh[:rank]


def energy_kept(x: Tensor, rank: int) -> float:
    s2 = torch.linalg.svdvals(x) ** 2
    return float(s2[:rank].sum() / s2.sum())


def rank_for_energy(x: Tensor, frac: float) -> int:
    s2 = torch.linalg.svdvals(x) ** 2
    cum = torch.cumsum(s2, 0) / s2.sum()
    return int((cum < frac).sum()) + 1


def lowrank_bytes_ratio(t: int, d: int, rank: int) -> float:
    """Stored elements of a rank-r factorization relative to the dense t x d matrix."""
    return (t * rank + rank * d) / (t * d)


def slerp_merge(a: Tensor, b: Tensor, t: float = 0.5) -> tuple[Tensor, Tensor, Tensor]:
    """Merge two vectors into one unit direction plus two norms (restore with direction * norm)."""
    na, nb = a.norm(), b.norm()
    ua, ub = a / na, b / nb
    omega = torch.arccos(torch.clamp(ua @ ub, -1.0, 1.0))
    if omega < 1e-7:
        return ua, na, nb
    d = (torch.sin((1 - t) * omega) * ua + torch.sin(t * omega) * ub) / torch.sin(omega)
    return d / d.norm(), na, nb


def synthetic_lowrank(t: int, d: int, rank: int, noise: float = 0.01, seed: int = 0) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(t, rank, generator=g, dtype=torch.float64) @ torch.randn(
        rank, d, generator=g, dtype=torch.float64
    )
    return base + noise * torch.randn(t, d, generator=g, dtype=torch.float64)
