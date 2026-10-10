"""Pins every number on docs/study/mla_by_hand.md ("Low-rank key-value joint compression, by hand").

Convention follows DeepSeek-V2 (arXiv 2405.04434, Eqs. 9-11): column vectors, weights on the left,
c = W^DKV h,  k^C = W^UK c,  v^C = W^UV c.
"""

from __future__ import annotations

import math

import torch

# toy weights from the page, written in the paper's (out x in) orientation
H = torch.tensor([1.0, 2.0, 3.0, 4.0])
W_DKV_A = torch.tensor([[0.1, 0.3, -2.0, 0.5],
                        [0.2, 0.1, 0.4, 0.1]])          # 2 x 4
W_DKV_B = torch.tensor([[1.0, 0.0, 1.0, 1.0],
                        [0.0, 1.0, 1.0, -1.0]])         # 2 x 4
W_U_B = torch.tensor([[1.0, 0.0],
                      [0.0, 1.0],
                      [1.0, 1.0],
                      [0.0, -1.0]])                     # 4 x 2


def test_compress_4_to_2_by_hand():
    c = W_DKV_A @ H
    assert torch.allclose(c, torch.tensor([-3.3, 2.0]))
    # if the hand-written -2 was meant as -0.2, the first latent becomes 2.1
    alt = W_DKV_A.clone()
    alt[0, 2] = -0.2
    assert torch.allclose(alt @ H, torch.tensor([2.1, 2.0]))


def test_decompress_is_not_exact_because_rank_is_two():
    c = W_DKV_B @ H
    assert torch.equal(c, torch.tensor([8.0, 1.0]))
    h_hat = W_U_B @ c
    assert torch.equal(h_hat, torch.tensor([8.0, 1.0, 9.0, -1.0]))
    assert not torch.equal(h_hat, H)
    assert torch.linalg.matrix_rank(W_U_B @ W_DKV_B) == 2  # 4 x 4 map, rank <= d_c


def test_one_latent_serves_keys_and_values_jointly():
    g = torch.Generator().manual_seed(0)
    d, d_c, n_h, d_h = 16, 2, 2, 3
    w_dkv = torch.randn(d_c, d, generator=g)
    w_uk = torch.randn(n_h * d_h, d_c, generator=g)
    w_uv = torch.randn(n_h * d_h, d_c, generator=g)
    h = torch.randn(d, generator=g)
    c = w_dkv @ h
    stacked = torch.cat([w_uk, w_uv])                   # [W^UK; W^UV]: (2 n_h d_h) x d_c
    kv = stacked @ c
    assert torch.allclose(kv[: n_h * d_h], w_uk @ c) and torch.allclose(kv[n_h * d_h:], w_uv @ c)
    # all 2 n_h d_h = 12 K/V numbers of a token lie in a d_c = 2 dimensional subspace
    assert torch.linalg.matrix_rank(stacked @ w_dkv) <= d_c


def test_absorption_matches_explicit_keys_and_values():
    g = torch.Generator().manual_seed(1)
    n_h, d_h, d_c, d, t = 4, 8, 6, 32, 10
    w_dkv = torch.randn(d_c, d, generator=g, dtype=torch.float64)
    w_uk = torch.randn(n_h * d_h, d_c, generator=g, dtype=torch.float64)
    w_uv = torch.randn(n_h * d_h, d_c, generator=g, dtype=torch.float64)
    w_o = torch.randn(d, n_h * d_h, generator=g, dtype=torch.float64)
    hs = torch.randn(t, d, generator=g, dtype=torch.float64)
    q = torch.randn(n_h, d_h, generator=g, dtype=torch.float64)
    c = hs @ w_dkv.T                                    # (t, d_c): the only thing cached

    # explicit: rebuild every key and value, then attend per head
    k = (c @ w_uk.T).view(t, n_h, d_h)
    v = (c @ w_uv.T).view(t, n_h, d_h)
    p = torch.softmax(torch.einsum("hd,thd->ht", q, k) / math.sqrt(d_h), dim=-1)
    u_explicit = w_o @ torch.einsum("ht,thd->hd", p, v).reshape(-1)

    # absorbed: q~_i = W^UK_i^T q_i scores latents; W^UV_i applied once to the attended latent
    uk = w_uk.view(n_h, d_h, d_c)
    uv = w_uv.view(n_h, d_h, d_c)
    q_tilde = torch.einsum("hdc,hd->hc", uk, q)         # (n_h, d_c)
    p2 = torch.softmax(q_tilde @ c.T / math.sqrt(d_h), dim=-1)
    c_bar = p2 @ c                                      # (n_h, d_c) attended latent per head
    u_absorbed = w_o @ torch.einsum("hdc,hc->hd", uv, c_bar).reshape(-1)

    assert torch.allclose(p, p2)
    assert torch.allclose(u_explicit, u_absorbed)


def _rope(n: int, d: int, base: float = 10000.0) -> torch.Tensor:
    """RoFormer Eq. 15: block-diagonal rotation R^d_{Theta,n} (float64)."""
    r = torch.zeros(d, d, dtype=torch.float64)
    for i in range(d // 2):
        a = n * base ** (-2 * i / d)
        r[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[math.cos(a), -math.sin(a)],
                                                           [math.sin(a), math.cos(a)]], dtype=torch.float64)
    return r


def test_rope_on_the_content_key_blocks_absorption():
    """RoPE on k^C puts R_{n-m} between W^UQ and W^UK (RoFormer Eq. 16), so no fixed absorbed matrix exists."""
    g = torch.Generator().manual_seed(2)
    d_h, d_c = 8, 4
    w_uq = torch.randn(d_h, d_c, generator=g, dtype=torch.float64)
    w_uk = torch.randn(d_h, d_c, generator=g, dtype=torch.float64)

    def bilinear(m: int, n: int) -> torch.Tensor:       # score = c_Q^T M c_KV with RoPE on both sides
        return (_rope(m, d_h) @ w_uq).T @ (_rope(n, d_h) @ w_uk)

    assert torch.allclose(bilinear(3, 7), bilinear(10, 14))          # depends only on n - m ...
    assert not torch.allclose(bilinear(3, 7), bilinear(3, 9))        # ... but differs per offset
    assert not torch.allclose(bilinear(3, 7), w_uq.T @ w_uk)         # so W^UQ^T W^UK alone is wrong


def test_deepseek_v2_cache_numbers():
    layers, n_h, d_h, d_c, d_r = 60, 128, 128, 512, 64               # Sec. 3.1.2
    assert d_c == 4 * d_h and d_r == d_h // 2                         # Table 1 caption
    mla = (d_c + d_r) * layers
    mha = 2 * n_h * d_h * layers
    assert mla == 34_560 and mha == 1_966_080
    assert round(100 * mla / mha, 2) == 1.76
    assert (d_c + d_r) / (2 * d_h) == 2.25                            # "GQA with only 2.25 groups"
    assert mla * 2 == 69_120                                          # BF16 bytes per token = 67.5 KiB
    joint_only, separate = d_c, 2 * d_c                               # one latent vs a K latent and a V latent
    assert (2 * n_h * d_h, separate, joint_only, d_c + d_r) == (32_768, 1_024, 512, 576)
