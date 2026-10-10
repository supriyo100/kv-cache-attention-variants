"""Pins the formulas behind the interactive MLA and RoPE widgets on docs/study/mla_by_hand.md.

The functions here mirror docs/assets/javascripts/widgets.js (mlaCost, the cache race rows, the
4 -> 2 toy, ropeRotate, ropeDecay); keep the two in sync.
"""

from __future__ import annotations

import math

import torch

NH, DH, DC, DR, L = 128, 128, 512, 64, 60       # DeepSeek-V2, Sec. 3.1.2
RIDGE = 989 / 3.35                              # H100 SXM, FLOP per byte


def mla_cost(path: str, rope: str) -> tuple[int, int]:
    """(bytes, FLOPs) per cached past token, per layer, per decode step, BF16."""
    r = DR if rope == "decoupled" else 0
    if path == "mha":
        return 2 * NH * DH * 2, 4 * NH * DH
    if path == "explicit":                      # rebuild k and v (2 matmuls d_c -> n_h d_h), then attend
        return (DC + r) * 2, 4 * NH * DH * DC + 4 * NH * DH + 2 * NH * r
    return (DC + r) * 2, 2 * NH * (DC + r) + 2 * NH * DC   # absorbed: score latents, sum latents


def test_meters():
    assert mla_cost("mha", "none") == (65_536, 65_536)
    assert mla_cost("explicit", "decoupled") == (1_152, 33_636_352)
    assert mla_cost("absorbed", "decoupled") == (1_152, 278_528)
    assert mla_cost("absorbed", "none") == (1_024, 262_144)
    b, f = mla_cost("absorbed", "decoupled")
    assert round(f / b, 1) == 241.8 and f / b < RIDGE          # "about 242", just under the ridge
    b, f = mla_cost("explicit", "decoupled")
    assert round(f / b) == 29_198 and f / b > 50 * RIDGE       # rebuilding overshoots
    assert round(RIDGE) == 295


def test_absorbed_flops_match_einsum_counts():
    """Count the absorbed decode work for T tokens with explicit shapes; the per-token slope is mla_cost."""
    t = 1000
    q_tilde = 2 * NH * DH * DC                  # W^UK_i^T q_i, once per step
    scores = 2 * NH * (DC + DR) * t             # [q~; q^R] . [c_j; k^R_j]
    mix = 2 * NH * DC * t                       # sum_j p_j c_j
    out = 2 * NH * DH * DC                      # W^UV_i c_bar, once per step
    per_token = (q_tilde + scores + mix + out - q_tilde - out) / t
    assert per_token == mla_cost("absorbed", "decoupled")[1]


def test_cache_race_rows_and_tape():
    rows = {"mha": 2 * 128 * 128 * L * 2, "gqa8": 2 * 8 * 128 * L * 2, "mqa": 2 * 128 * L * 2, "mla": (DC + DR) * L * 2}
    assert rows == {"mha": 3_932_160, "gqa8": 245_760, "mqa": 30_720, "mla": 69_120}
    fit = {k: 80_000_000_000 // v for k, v in rows.items()}
    assert fit == {"mha": 20_345, "gqa8": 325_520, "mqa": 2_604_166, "mla": 1_157_407}
    budget = 16 * 2 * NH * DH                   # tape: room for 16 MHA tokens per layer
    assert budget == 524_288 and budget // 512 == 1024 and budget // 576 == 910


def test_toy_null_space():
    wd = torch.tensor([[1.0, 0, 1, 1], [0, 1, 1, -1]])
    for v in ([1.0, 1, -1, 0], [1.0, -1, 0, -1]):
        assert torch.equal(wd @ torch.tensor(v), torch.zeros(2))   # c does not move
    wu = torch.tensor([[1.0, 0], [0, 1], [1, 1], [0, -1]])
    eig = torch.linalg.eigvals(wd @ wu).real.sort().values
    assert torch.allclose(eig, torch.tensor([2.0, 3.0]))           # W^U W^D never returns h unchanged


def rope_rotate(x: torch.Tensor, m: float, base: float = 10000.0) -> torch.Tensor:
    """RoFormer Eq. 34 on interleaved pairs (x1, x2), (x3, x4), ..."""
    d = x.shape[-1]
    theta = base ** (-2 * torch.arange(d // 2, dtype=torch.float64) / d)
    cos, sin = torch.cos(m * theta).repeat_interleave(2), torch.sin(m * theta).repeat_interleave(2)
    swapped = torch.stack([-x[1::2], x[0::2]], dim=-1).reshape(-1)  # [-x2, x1, -x4, x3, ...]
    return x * cos + swapped * sin


def rope_matrix(m: float, d: int, base: float = 10000.0) -> torch.Tensor:
    """RoFormer Eq. 15."""
    r = torch.zeros(d, d, dtype=torch.float64)
    for i in range(d // 2):
        a = m * base ** (-2 * i / d)
        r[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return r


def test_rope_eq34_equals_eq15_and_keeps_norm():
    x = torch.randn(16, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    for m in (0, 1, 7, 300):
        assert torch.allclose(rope_rotate(x, m), rope_matrix(m, 16) @ x)
        assert torch.isclose(rope_rotate(x, m).norm(), x.norm())


def test_rope_dial_score_depends_only_on_offset():
    q = torch.tensor([1, 0.2, 0.7, 0.5, 0.4, 0.9, 0.3, 1], dtype=torch.float64)
    k = torch.tensor([0.9, 0.4, 0.6, 0.6, 0.5, 0.8, 0.2, 1], dtype=torch.float64)

    def score(m, n):
        return rope_rotate(q, m) @ rope_rotate(k, n)

    assert torch.isclose(score(3, 7), score(8, 12)) and torch.isclose(score(3, 7), score(60, 64))
    assert not torch.isclose(score(3, 7), score(3, 9))
    assert torch.isclose(score(5, 5), q @ k)                       # offset 0: no RoPE effect


def test_rotate_half_is_the_same_rotation_on_a_permuted_layout():
    d, m = 8, 5
    x = torch.randn(d, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    theta = 10000 ** (-2 * torch.arange(d // 2, dtype=torch.float64) / d)
    cos, sin = torch.cos(m * theta).repeat(2), torch.sin(m * theta).repeat(2)
    half = torch.cat([-x[d // 2:], x[:d // 2]])                    # transformers' rotate_half
    hf = x * cos + half * sin
    perm = torch.stack([torch.arange(d // 2), torch.arange(d // 2) + d // 2], dim=-1).reshape(-1)
    assert torch.allclose(hf[perm], rope_rotate(x[perm], m))


def rope_decay(r: float, d: int) -> float:
    """Sec. 3.4.3: (1 / (d/2)) * sum_j |S_j|, S_j = sum_{k<j} e^{i r theta_k}."""
    theta = 10000 ** (-2 * torch.arange(d // 2, dtype=torch.float64) / d)
    s = torch.cumsum(torch.exp(1j * r * theta), dim=0)
    return float(s.abs().mean())


def test_long_term_decay_curve():
    assert rope_decay(0, 128) == 32.5                              # S_j = j at distance 0
    assert rope_decay(256, 128) < rope_decay(32, 128) < rope_decay(4, 128) < 32.5
