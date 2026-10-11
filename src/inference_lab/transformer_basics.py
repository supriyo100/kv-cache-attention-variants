"""Attention and the transformer block in plain Python (Part 1, foundations page).

Small enough to check with a pencil: every number on docs/study/kv/00-attention-and-transformers.md
comes from these functions (tests/test_transformer_basics.py). The widget maths mirror is
kv-core.js ``attendRow``.
"""

from __future__ import annotations

import math

Matrix = list[list[float]]


def softmax(xs: list[float]) -> list[float]:
    """Max-subtracted softmax; ``-inf`` entries get weight 0."""
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    z = sum(e)
    return [x / z for x in e]


def attend(
    Q: Matrix, K: Matrix, V: Matrix, *, causal: bool = True, scale: bool = True
) -> tuple[Matrix, Matrix, Matrix]:
    """Single-head scaled dot-product attention.

    Returns (scores, weights, out). ``scores`` are q·k, divided by sqrt(d_k) when ``scale``;
    masked entries (key after query) are ``-inf``. Row i of ``weights`` sums to 1.
    """
    d_k = len(Q[0])
    s = 1 / math.sqrt(d_k) if scale else 1.0
    scores: Matrix = []
    for i, q in enumerate(Q):
        row = [s * sum(a * b for a, b in zip(q, k)) for k in K]
        if causal:
            row = [x if j <= i else -math.inf for j, x in enumerate(row)]
        scores.append(row)
    weights = [softmax(r) for r in scores]
    out = [[sum(w * v[c] for w, v in zip(wr, V)) for c in range(len(V[0]))] for wr in weights]
    return scores, weights, out


def attention_params(d: int, n_heads: int, n_kv_heads: int | None = None) -> int:
    """W_q, W_k, W_v, W_o without biases. GQA shrinks W_k and W_v by n_kv_heads / n_heads."""
    kv = n_heads if n_kv_heads is None else n_kv_heads
    d_h = d // n_heads
    return 2 * d * d + 2 * d * kv * d_h


def mlp_params(d: int, d_ff: int, gated: bool = False) -> int:
    """Two matrices (d → d_ff → d), or three for a gated MLP such as SwiGLU."""
    return (3 if gated else 2) * d * d_ff


def swiglu_dff(d: int, multiple: int = 256) -> int:
    """SwiGLU hidden size: 8d/3 (so three matrices cost what two 4d matrices cost), rounded up."""
    raw = 8 * d / 3
    return multiple * math.ceil(raw / multiple)


def layer_macs(d: int, T: int, causal: bool = False) -> dict[str, int]:
    """Multiply-adds in one layer for T tokens, MHA with a 4d two-matrix MLP.

    projections: Q, K, V, O, each T·d². mlp: 2·T·4d². attention: QKᵀ and AV, each T²·d
    (halved under a causal mask, counting only the pairs a query may see).
    """
    attn = 2 * T * T * d
    if causal:
        attn //= 2
    return {"projections": 4 * T * d * d, "mlp": 8 * T * d * d, "attention": attn}


def attention_crossover_T(d: int, causal: bool = False) -> int:
    """Smallest T at which QKᵀ + AV costs as much as all the projections plus the MLP."""
    return (12 if causal else 6) * d
