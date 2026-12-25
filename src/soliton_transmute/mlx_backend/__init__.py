"""Apple Silicon Metal / MLX Backend for Soliton-Transmute.

Implements the complete Apple Silicon specification from ``docs/apple_metal_optimizacion.md``:
- ``dekker_phase``: Exact IEEE-754 Dekker double-float (FP32x2) SO(2) phase arithmetic
  matching Metal 3.1 (zero FP64).
- ``hybrid_cache``: ``SolitonHybridCache`` with MLX affine ``uint32`` KV quantization
  (``g=64``), ``fwht_64``, exact absorbed PESQ-TransMLA decode (``inv_rms_k`` strictly on K),
  and Apple Silicon UMA memory/bandwidth ``tok/s`` estimator.
- ``exporter_mlx``: Pure-PyTorch Linux-compatible offline ``k_norm`` + Hadamard folding,
  ``mlx-lm`` affine ``uint32`` linear packer (2/3/4/6/8-bit + Bound-State SVD), and
  ``config.json`` + ``soliton_mlx_manifest.json`` exporter.
- ``metal_kernels``: Production MSL 3.1 kernels (``gdnet_soliton_dekker_fp64.metal`` and
  ``pesq_transmla_decode.metal``).
"""

from __future__ import annotations

import pathlib

from soliton_transmute.mlx_backend.dekker_phase import (
    INV_TWO_PI_F32,
    TWO_PI_HI,
    TWO_PI_LO,
    TWO_PI_REM,
    VELTKAMP_SPLIT_F32,
    dd_add,
    dd_mod_2pi,
    dd_mul,
    dd_sub,
    dekker_so2_phase_accumulate,
    dekker_so2_phase_step,
    quick_two_sum,
    two_prod_fma,
    two_sum,
    veltkamp_split,
)
from soliton_transmute.mlx_backend.exporter_mlx import (
    COMPACT_2BIT_SVD32_FFN_LAYERS,
    COMPACT_3BIT_FFN_LAYERS,
    VALID_APPLE_MLX_PROFILES,
    FoldedTransMLAWeights,
    build_mlx_config_dict,
    build_mlx_manifest_dict,
    compute_folded_transmla_kv,
    export_mlx_soliton_manifest,
    fold_transmla_knorm_and_hadamard,
    pack_mlx_affine_linear,
    unpack_mlx_affine_linear,
)
from soliton_transmute.mlx_backend.hybrid_cache import (
    APPLE_MLX_WEIGHT_PROFILES,
    APPLE_SILICON_SPECS,
    GDN_STATE_MEM_GB,
    GDN_STATE_TRAFFIC_GB,
    METAL_RUNTIME_SCRATCH_GB,
    VALID_AFFINE_BITS,
    AppleMLXWeightProfile,
    AppleSiliconProfileEstimate,
    AppleSiliconSpec,
    SolitonHybridCache,
    absorbed_decode_reference,
    affine_dequantize_uint32,
    affine_quantize_uint32,
    estimate_apple_silicon_profile,
    fwht_64,
    fwht_block,
)

METAL_KERNELS_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parent / "metal_kernels"
GDNET_DEKKER_METAL_PATH: pathlib.Path = METAL_KERNELS_DIR / "gdnet_soliton_dekker_fp64.metal"
PESQ_TRANSMLA_METAL_PATH: pathlib.Path = METAL_KERNELS_DIR / "pesq_transmla_decode.metal"

__all__ = [
    "APPLE_MLX_WEIGHT_PROFILES",
    "APPLE_SILICON_SPECS",
    "AppleMLXWeightProfile",
    "AppleSiliconProfileEstimate",
    "AppleSiliconSpec",
    "COMPACT_2BIT_SVD32_FFN_LAYERS",
    "COMPACT_3BIT_FFN_LAYERS",
    "FoldedTransMLAWeights",
    "GDNET_DEKKER_METAL_PATH",
    "GDN_STATE_MEM_GB",
    "GDN_STATE_TRAFFIC_GB",
    "INV_TWO_PI_F32",
    "METAL_KERNELS_DIR",
    "METAL_RUNTIME_SCRATCH_GB",
    "PESQ_TRANSMLA_METAL_PATH",
    "SolitonHybridCache",
    "TWO_PI_HI",
    "TWO_PI_LO",
    "TWO_PI_REM",
    "VALID_AFFINE_BITS",
    "VALID_APPLE_MLX_PROFILES",
    "VELTKAMP_SPLIT_F32",
    "absorbed_decode_reference",
    "affine_dequantize_uint32",
    "affine_quantize_uint32",
    "build_mlx_config_dict",
    "build_mlx_manifest_dict",
    "compute_folded_transmla_kv",
    "dd_add",
    "dd_mod_2pi",
    "dd_mul",
    "dd_sub",
    "dekker_so2_phase_accumulate",
    "dekker_so2_phase_step",
    "estimate_apple_silicon_profile",
    "export_mlx_soliton_manifest",
    "fold_transmla_knorm_and_hadamard",
    "fwht_64",
    "fwht_block",
    "pack_mlx_affine_linear",
    "quick_two_sum",
    "two_prod_fma",
    "two_sum",
    "unpack_mlx_affine_linear",
    "veltkamp_split",
]
