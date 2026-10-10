"""Linear attention as a recurrence, and the gated delta rule (Part 1, K08).

Softmax attention must keep every past key and value: the cache grows as t * (d_k + d_v).
With a feature map phi, attention becomes phi(q)^T S_t / phi(q)^T z_t with
S_t = sum_j phi(k_j) v_j^T and z_t = sum_j phi(k_j) (Katharopoulos et al., 2020), so a fixed
d_k x d_v state replaces the cache. Kimi Linear's KDA updates its state with a gated delta rule
(Xu et al. 2026, §3.4): S_t = (I - beta k k^T) Diag(alpha) S_{t-1} + beta k v^T, read as S^T q.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def phi(x: Tensor) -> Tensor:
    return F.elu(x) + 1


def linear_attention_parallel(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal linear attention for one head. q, k: (t, d_k); v: (t, d_v) -> (t, d_v)."""
    scores = (phi(q) @ phi(k).T).tril()
    return (scores @ v) / scores.sum(-1, keepdim=True)


def linear_attention_recurrent(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The same computation as a recurrence. Returns (outputs, final S, final z)."""
    S = torch.zeros(q.shape[1], v.shape[1], dtype=q.dtype)
    z = torch.zeros(q.shape[1], dtype=q.dtype)
    out = []
    for t in range(q.shape[0]):
        kt = phi(k[t])
        S = S + torch.outer(kt, v[t])
        z = z + kt
        qt = phi(q[t])
        out.append((qt @ S) / (qt @ z))
    return torch.stack(out), S, z


def state_elems(d_k: int, d_v: int) -> int:
    """Elements a linear-attention head stores, whatever the length: S plus the normalizer z."""
    return d_k * d_v + d_k


def cache_elems(t: int, d_k: int, d_v: int) -> int:
    """Elements a softmax-attention head caches after t tokens."""
    return t * (d_k + d_v)


def gated_delta_step(S: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: float) -> Tensor:
    """One KDA-style update. alpha: per-channel forget gate (d_k,), beta: write strength."""
    eye = torch.eye(k.shape[0], dtype=S.dtype)
    return (eye - beta * torch.outer(k, k)) @ (alpha[:, None] * S) + beta * torch.outer(k, v)
