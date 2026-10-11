"""Where KV can live, and when loading it beats recomputing it (Part 1, K15).

Tiers follow Kiely, Inference Engineering §5.3.2 (G1 GPU HBM, G2 CPU DRAM, G3 local SSD,
G4 networked storage). Bandwidths are representative order-of-magnitude figures, not
measurements: H100 HBM, PCIe Gen5 x16, one NVMe drive, and a remote store.

Recompute cost uses peak dense BF16 FLOPs (compute-bound prefill, linear layers only). Real
prefill reaches well under peak, so real crossovers are lower still: loading wins more often
than this model says.
"""

from __future__ import annotations

from dataclasses import dataclass

from inference_lab import kv_math as K


@dataclass(frozen=True)
class Tier:
    name: str
    medium: str
    gbs: float          # GB/s to the GPU
    capacity_gb: float  # typical per node


TIERS = (
    Tier("G1", "GPU HBM (H100)", 3350.0, 80.0),
    Tier("G2", "CPU DRAM over PCIe Gen5 x16", 64.0, 1_000.0),
    Tier("G3", "Local NVMe SSD", 7.0, 8_000.0),
    Tier("G4", "Networked storage", 2.0, 50_000.0),
)


def recompute_s_per_token(m: K.ModelShape, gpu: K.GPU) -> float:
    return K.linear_flops(m, 1) / (gpu.bf16_tflops * 1e12)


def load_s_per_token(m: K.ModelShape, gbs: float, dtype: str = "bf16") -> float:
    return K.kv_bytes_per_token(m, dtype) / (gbs * 1e9)


def crossover_gbs(m: K.ModelShape, gpu: K.GPU, dtype: str = "bf16") -> float:
    """Link bandwidth (GB/s) above which loading a cached token is faster than recomputing it."""
    return K.kv_bytes_per_token(m, dtype) / recompute_s_per_token(m, gpu) / 1e9


def load_beats_recompute(m: K.ModelShape, gpu: K.GPU, gbs: float) -> bool:
    return gbs > crossover_gbs(m, gpu)


def kvpr_split(m: K.ModelShape, gpu: K.GPU, tokens: int, gbs: float) -> int:
    """KVPR (simplified): recompute the first r tokens while the other tokens - r stream in;
    choose r so both finish together, r = T * b / (a + b)."""
    a, b = recompute_s_per_token(m, gpu), load_s_per_token(m, gbs)
    return round(tokens * b / (a + b))


def pipeline_s(m: K.ModelShape, gpu: K.GPU, tokens: int, gbs: float, r: int) -> float:
    return max(r * recompute_s_per_token(m, gpu), (tokens - r) * load_s_per_token(m, gbs))
