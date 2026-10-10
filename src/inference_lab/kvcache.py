"""A tiny GPT with a KV cache, written to be read (Part 1, K01-K02).

Two caches share one interface, ``update(layer, k, v) -> (K, V)``, ``advance(n)``, ``reset()``:

* ``ConcatCache`` grows with ``torch.cat`` every step: simple, but it reallocates every step;
* ``StaticCache`` preallocates ``max_len`` slots and writes at a position pointer, the way
  engines did before paged KV.

``generate`` decodes greedily. With a cache it runs prefill once on the prompt and then feeds one
token per step. ``TinyGPT.kv_rows`` counts key/value rows computed per layer, so the saving is
measured rather than claimed. Shapes follow the repo convention (batch, heads, seq, head_dim).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConcatCache:
    def __init__(self, layers: int) -> None:
        self.k: list[Tensor | None] = [None] * layers
        self.v: list[Tensor | None] = [None] * layers
        self.pos = 0

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """k, v: (batch, heads, new, d_h). Returns every cached key and value for ``layer``."""
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = torch.cat([self.k[layer], k], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v], dim=2)
        return self.k[layer], self.v[layer]

    def advance(self, n: int) -> None:
        self.pos += n

    def reset(self) -> None:
        self.k = [None] * len(self.k)
        self.v = [None] * len(self.v)
        self.pos = 0


class StaticCache:
    def __init__(self, layers: int, batch: int, heads: int, max_len: int, head_dim: int,
                 dtype: torch.dtype = torch.float32) -> None:
        self.k = torch.zeros(layers, batch, heads, max_len, head_dim, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.max_len = max_len
        self.pos = 0

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        end = self.pos + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"cache full: need {end} slots, max_len={self.max_len}")
        self.k[layer, :, :, self.pos:end] = k
        self.v[layer, :, :, self.pos:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, n: int) -> None:
        self.pos += n

    def reset(self) -> None:
        self.k.zero_()
        self.v.zero_()
        self.pos = 0


class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor, layer: int, cache: ConcatCache | StaticCache | None) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.h, self.dh).transpose(1, 2) for z in (q, k, v))
        if cache is not None:
            k, v = cache.update(layer, k, v)
        s = k.shape[2]
        # query i sits at absolute position s - t + i and may see keys 0 .. s - t + i
        mask = torch.ones(t, s, dtype=torch.bool, device=x.device).tril(diagonal=s - t)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, heads: int = 4, layers: int = 2,
                 max_len: int = 128, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.layers, self.heads, self.d_h = layers, heads, d // heads
        self.kv_rows = 0  # key/value rows computed per layer, summed over calls

    def forward(self, idx: Tensor, cache: ConcatCache | StaticCache | None = None) -> Tensor:
        t = idx.shape[1]
        start = cache.pos if cache is not None else 0
        x = self.tok(idx) + self.pos(torch.arange(start, start + t, device=idx.device))
        for i, blk in enumerate(self.blocks):
            x = blk(x, i, cache)
        self.kv_rows += t
        if cache is not None:
            cache.advance(t)
        return self.head(self.ln(x))


@torch.no_grad()
def generate(model: TinyGPT, idx: Tensor, new_tokens: int,
             cache: ConcatCache | StaticCache | None = None) -> Tensor:
    """Greedy decoding. ``cache=None`` recomputes the whole sequence at every step."""
    model.eval()
    if cache is None:
        for _ in range(new_tokens):
            nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
    logits = model(idx, cache)                      # prefill: every prompt token at once
    for i in range(new_tokens):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        if i < new_tokens - 1:                      # the last token is returned, never fed
            logits = model(nxt, cache)              # decode: one token, attends to the cache
    return idx


def rows_without_cache(prompt: int, new: int) -> int:
    """K/V rows per layer to generate ``new`` tokens with no cache: P + (P+1) + ... + (P+N-1)."""
    return new * prompt + new * (new - 1) // 2


def rows_with_cache(prompt: int, new: int) -> int:
    """K/V rows per layer with a cache: the prompt once, then one row per fed token."""
    return prompt + new - 1


if __name__ == "__main__":
    m = TinyGPT()
    p = torch.tensor([[1, 2, 3, 4]])
    a = generate(m, p, 6)
    r0 = m.kv_rows
    m.kv_rows = 0
    b = generate(m, p, 6, StaticCache(m.layers, 1, m.heads, 16, m.d_h))
    print("identical:", torch.equal(a, b), "| rows without cache:", r0, "| with cache:", m.kv_rows)
