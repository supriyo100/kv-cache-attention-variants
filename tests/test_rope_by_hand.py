"""Pins docs/study/rope_by_hand.md: the two rotation rules, the 30°-per-position example, and the
multi-frequency block form (RoFormer, arXiv 2104.09864, Eqs. 14-16 and 34)."""

from __future__ import annotations

import math

import pytest
import torch

from inference_lab import kv_math as K


def R(deg: float) -> torch.Tensor:
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)


def block(m: int, d: int = 8, base: float = 10_000.0) -> torch.Tensor:
    """R_{Theta,m}: block-diagonal, theta_i = base^(-2(i-1)/d), i = 1..d/2 (angles in radians)."""
    out = torch.zeros(d, d, dtype=torch.float64)
    for i in range(d // 2):
        a = m * base ** (-2 * i / d)
        out[2 * i:2 * i + 2, 2 * i:2 * i + 2] = R(math.degrees(a))
    return out


def test_rule1_transpose_reverses():
    assert torch.allclose(R(37).T, R(-37))


def test_rule2_angles_add():
    assert torch.allclose(R(20) @ R(50), R(70))


def test_relative_rotation_for_m2_n5():
    assert torch.allclose(R(60).T @ R(150), R(90))            # 30 deg per position: R_m^T R_n = R_{n-m}


def test_worked_vectors_score_minus_one():
    q, k = torch.tensor([1.0, 0.0], dtype=torch.float64), torch.tensor([0.0, 1.0], dtype=torch.float64)
    q2, k5 = R(60) @ q, R(150) @ k
    assert torch.allclose(q2, torch.tensor([0.5, math.sqrt(3) / 2], dtype=torch.float64))
    assert torch.allclose(k5, torch.tensor([-0.5, -math.sqrt(3) / 2], dtype=torch.float64))
    assert round(math.sqrt(3) / 2, 3) == 0.866
    assert math.isclose(float(q2 @ k5), -1.0, abs_tol=1e-12)
    assert math.isclose(float(q @ R(90) @ k), -1.0, abs_tol=1e-12)


def test_same_gap_same_score():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)
    s = lambda m, n: float((block(m) @ q) @ (block(n) @ k))
    assert math.isclose(s(2, 5), s(10, 13), rel_tol=1e-12)


def test_frequency_schedule_and_properties():
    thetas = [10_000 ** (-2 * (i - 1) / 8) for i in range(1, 5)]
    assert [round(t, 6) for t in thetas] == [1.0, 0.1, 0.01, 0.001]
    B = block(7)
    assert torch.allclose(B.T @ B, torch.eye(8, dtype=torch.float64))
    assert math.isclose(float(torch.linalg.det(B)), 1.0, rel_tol=1e-12)
    assert torch.allclose(block(0), torch.eye(8, dtype=torch.float64))
    assert torch.allclose(block(3).T @ block(11), block(8))


def test_cached_keys_are_rotated_once():
    """A key cached as R_n k stays valid: any later query at m scores q^T R_{n-m} k."""
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)
    cached = block(4) @ k
    for m in (5, 9, 40):
        assert math.isclose(float((block(m) @ q) @ cached), float(q @ block(4 - m) @ k), rel_tol=1e-10)


# Addendum A · Fast and slow pairs: theta, 2 theta, 4 theta (30, 60, 120 degrees per token)
@pytest.mark.parametrize("rate,cosines,wavelength", [
    (30, [0.87, 0.50, 0.00, -1.00, 1.00], 12),
    (60, [0.50, -0.50, -1.00, 1.00, 1.00], 6),
    (120, [-0.50, -0.50, 1.00, 1.00, 1.00], 3),
])
def test_fast_and_slow_pairs_table(rate, cosines, wavelength):
    gaps = [1, 2, 3, 6, 12]
    assert [round(math.cos(math.radians(g * rate)), 2) for g in gaps] == cosines
    assert 360 / rate == wavelength


def test_pair_score_is_norms_times_cos_of_phase_plus_gap():
    """One 2-D pair: (R_m q)^T (R_n k) = |q||k| cos(phi + (n - m) * rate), phi = angle from q to k."""
    q, k = torch.tensor([2.0, 1.0], dtype=torch.float64), torch.tensor([-0.5, 1.5], dtype=torch.float64)
    phi = math.atan2(float(k[1]), float(k[0])) - math.atan2(float(q[1]), float(q[0]))
    for m, n in ((0, 1), (3, 5), (4, 16)):
        s = float((R(30 * m) @ q) @ (R(30 * n) @ k))
        assert math.isclose(s, float(q.norm() * k.norm()) * math.cos(phi + math.radians(30 * (n - m))),
                            abs_tol=1e-12)
    # With phi != 0 the sine part matters: gap +g and -g give different scores (periodic, not symmetric)
    s_plus = float(q @ R(30) @ k)
    s_minus = float(q @ R(-30) @ k)
    assert not math.isclose(s_plus, s_minus)
    # ...but the pattern repeats exactly after one wavelength (12 tokens at 30 deg/token)
    assert math.isclose(float(q @ R(30 * 1) @ k), float(q @ R(30 * 13) @ k), abs_tol=1e-12)


def test_real_schedule_fastest_and_slowest_pair():
    d = 128
    first = 10_000 ** (-2 * (1 - 1) / d)
    last = 10_000 ** (-2 * (d // 2 - 1) / d)
    assert first == 1.0 and round(2 * math.pi / first, 2) == 6.28
    assert f"{last:.2e}" == "1.15e-04"
    assert round(2 * math.pi / last) == 54_410 and f"{2 * math.pi / last:.1e}" == "5.4e+04"


# Addendum B · NoPE + RoPE
def test_nope_score_has_no_position_signal():
    g = torch.Generator().manual_seed(2)
    q, k = torch.randn(8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)
    I8 = torch.eye(8, dtype=torch.float64)

    def nope(m, n):                       # a NoPE layer rotates nothing: R = I at every position
        return float((I8 @ q) @ (I8 @ k))

    def rope(m, n):
        return float((block(m) @ q) @ (block(n) @ k))

    for s in (1, 7, 1000):
        assert nope(2 + s, 5 + s) == nope(2, 5)               # shift-invariant
    assert nope(2, 5) == nope(2, 40)                          # and blind to distance
    assert math.isclose(rope(2, 5), rope(9, 12), rel_tol=1e-12)    # RoPE: same gap, same score
    assert not math.isclose(rope(2, 5), rope(2, 40))                # RoPE: other gap, other score


# Addendum C · MLA + RoPE: decoupled key cached beside the latent
def test_mla_cache_is_latent_plus_decoupled_rope_key():
    m = K.DEEPSEEK_V3
    assert (m.mla_latent, m.mla_rope) == (512, 64)
    assert m.layers * (m.mla_latent + m.mla_rope) * 2 == 61 * 576 * 2 == 70_272
    assert K.kv_bytes_per_token(m) == 70_272                  # also pinned in test_kv_track_numbers
