"""Pins K14: low-rank energy, the storage ratio, and a norm-preserving cross-layer merge."""

from __future__ import annotations

import itertools

import torch

from inference_lab import lowrank as LR


def test_full_rank_is_exact_and_eckart_young_holds():
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert torch.allclose(LR.lowrank(x, 32), x, atol=1e-10)
    s = torch.linalg.svdvals(x)
    err = (x - LR.lowrank(x, 8)).norm() ** 2
    assert torch.isclose(err, (s[8:] ** 2).sum())


def test_energy_is_monotone_and_finds_the_planted_rank():
    x = LR.synthetic_lowrank(t=256, d=64, rank=8, noise=0.01, seed=0)
    e = [LR.energy_kept(x, r) for r in range(1, 65)]
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(e))
    assert LR.rank_for_energy(x, 0.99) <= 8


def test_storage_ratio():
    assert LR.lowrank_bytes_ratio(4096, 128, 32) == (4096 * 32 + 32 * 128) / (4096 * 128)


def test_slerp_merge_preserves_norms_and_identity():
    a = torch.tensor([3.0, 4.0], dtype=torch.float64)
    d, na, nb = LR.slerp_merge(a, a)
    assert torch.allclose(d, a / 5) and na == 5 and nb == 5
    b = torch.tensor([0.0, 2.0], dtype=torch.float64)
    d, na, nb = LR.slerp_merge(a, b)
    assert torch.isclose(d.norm(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(d * na, d * 5) and nb == 2
