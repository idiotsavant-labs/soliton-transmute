"""Offline Apple Silicon MLX weight folding, affine uint32 linear packer, and manifest exporter.

Runs 100% in pure PyTorch (Linux CPU or GPU) with zero dependency on macOS or ``mlx``,
producing bit-exact ``mlx-lm``-compatible tensors and JSON contracts matching Section 3.2
of ``docs/apple_metal_optimizacion.md``:

1. ``fold_transmla_knorm_and_hadamard``:
   - Offline exact folding of ``(1 + w_knorm[0:64])`` into ``W_kr`` and
     ``(1 + w_knorm[64:256])`` into ``W_uk``.
   - Offline exact folding of block Hadamard ``Q_c = I_{c_kv/64} (x) H_64`` into
     ``W_dkv``, ``W_uk``, and ``W_uv`` with ``Delta_max < 1e-5`` parity.
2. ``pack_mlx_affine_linear`` / ``unpack_mlx_affine_linear``:
   - Bit-exact ``mlx-lm`` affine asymmetric ``uint32`` packer for ``bits in {2, 3, 4, 6, 8}``
     and ``group_size in {32, 64, 128}``, plus optional Frobenius-balanced Bound-State SVD
     residual factors ``(u_proj.weight, v_proj.weight)``.
3. ``export_mlx_soliton_manifest``:
   - Emits ``config.json`` and ``soliton_mlx_manifest.json`` for ``apple_mlx_compact``
     (``12.87 GB``), ``apple_mlx_balanced`` (``16.60 GB``), ``apple_mlx_hq`` (``22.74 GB``),
     and ``apple_mlx_q8`` (``28.75 GB``).
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from soliton_transmute.mlx_backend.hybrid_cache import (
    APPLE_MLX_WEIGHT_PROFILES,
    VALID_AFFINE_BITS,
    affine_dequantize_uint32,
    affine_quantize_uint32,
    fwht_block,
)
from soliton_transmute.operators.trans_mla import (
    compute_partial_mrope_cos_sin,
    rotate_half,
)

# ---------------------------------------------------------------------------
# 1. Exact Offline TransMLA k_norm + Block Hadamard Weight Folding
# ---------------------------------------------------------------------------


@dataclass
class FoldedTransMLAWeights:
    """Offline folded TransMLA projection weights ready for exact absorbed MLX decode."""

    W_kr_folded: torch.Tensor  # (H_kv * rotary_dim, hidden_size)
    W_dkv_folded: torch.Tensor  # (c_kv_dim, hidden_size)
    W_uk_folded: torch.Tensor  # (H_kv * nope_dim, c_kv_dim)
    W_uv_folded: torch.Tensor  # (H_kv * head_dim, c_kv_dim)
    k_norm_weight: torch.Tensor  # (head_dim,) original zero-centered k_norm weight
    inv_g_rope: torch.Tensor  # (rotary_dim,) = 1 / (1 + w_knorm[:rotary_dim])
    inv_g_nope: torch.Tensor  # (nope_dim,)   = 1 / (1 + w_knorm[rotary_dim:])
    num_kv_heads: int
    rotary_dim: int
    nope_dim: int
    head_dim: int
    c_kv_dim: int
    hadamard_block: int


def fold_transmla_knorm_and_hadamard(
    W_kr: torch.Tensor,
    W_dkv: torch.Tensor,
    W_uk: torch.Tensor,
    W_uv: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    num_kv_heads: int = 4,
    rotary_dim: int = 64,
    head_dim: int = 256,
    hadamard_block: int = 64,
) -> FoldedTransMLAWeights:
    """Fold ``(1 + k_norm.weight)`` and block Hadamard ``Q_c = I_{c_kv/64} (x) H_64`` offline.

    Exact algebraic identities preserved (``Delta == 0`` in exact arithmetic):
      - ``W_kr_folded[h]  = diag(1 + w_knorm[:rotary_dim]) @ W_kr[h]``
      - ``W_uk_knorm[h]   = diag(1 + w_knorm[rotary_dim:]) @ W_uk[h]``
      - ``W_dkv_folded    = Q_c @ W_dkv``
      - ``W_uk_folded     = W_uk_knorm @ Q_c^T``  (``Q_c^T = Q_c``)
      - ``W_uv_folded     = W_uv @ Q_c^T``        (``Q_c^T = Q_c``)

    Because ``Q_c^T Q_c = I``, for any hidden state ``x``:
      - ``c_kv' = W_dkv_folded @ x = Q_c (W_dkv @ x)``
      - ``W_uk_folded @ c_kv' = diag(1 + w_knorm[64:256]) (W_uk @ c_kv)``
      - ``W_uv_folded @ c_kv' = W_uv @ c_kv``
    """
    nope_dim = head_dim - rotary_dim
    c_kv_dim = W_dkv.shape[0]
    hidden_size = W_dkv.shape[1]
    out_dtype = W_dkv.dtype

    if W_kr.shape != (num_kv_heads * rotary_dim, hidden_size):
        raise ValueError(f"Expected W_kr shape {(num_kv_heads * rotary_dim, hidden_size)}, got {tuple(W_kr.shape)}")
    if W_uk.shape != (num_kv_heads * nope_dim, c_kv_dim):
        raise ValueError(f"Expected W_uk shape {(num_kv_heads * nope_dim, c_kv_dim)}, got {tuple(W_uk.shape)}")
    if W_uv.shape != (num_kv_heads * head_dim, c_kv_dim):
        raise ValueError(f"Expected W_uv shape {(num_kv_heads * head_dim, c_kv_dim)}, got {tuple(W_uv.shape)}")
    if k_norm_weight.shape != (head_dim,):
        raise ValueError(f"Expected k_norm_weight shape {(head_dim,)}, got {tuple(k_norm_weight.shape)}")
    if hadamard_block > 1 and c_kv_dim % hadamard_block != 0:
        raise ValueError(f"c_kv_dim={c_kv_dim} must be divisible by hadamard_block={hadamard_block}")

    g = 1.0 + k_norm_weight.float()
    g_rope = g[:rotary_dim]
    g_nope = g[rotary_dim:head_dim]

    # Guard against exact zero gains while keeping exact reciprocal for all normal channels.
    inv_g_rope = torch.where(g_rope.abs() > 1e-12, 1.0 / g_rope, torch.zeros_like(g_rope))
    inv_g_nope = torch.where(g_nope.abs() > 1e-12, 1.0 / g_nope, torch.zeros_like(g_nope))

    # 1) Fold k_norm gains into W_kr and W_uk per KV head.
    w_kr_f = (W_kr.float().reshape(num_kv_heads, rotary_dim, hidden_size) * g_rope[None, :, None]).reshape(
        num_kv_heads * rotary_dim, hidden_size
    )
    w_uk_knorm = (W_uk.float().reshape(num_kv_heads, nope_dim, c_kv_dim) * g_nope[None, :, None]).reshape(
        num_kv_heads * nope_dim, c_kv_dim
    )

    # 2) Fold orthogonal symmetric Q_c = I_{c_kv/B} (x) H_B into W_dkv, W_uk, W_uv.
    if hadamard_block > 1:
        # Q_c @ W_dkv = (W_dkv^T @ Q_c)^T
        w_dkv_f = fwht_block(W_dkv.float().transpose(0, 1), block_size=hadamard_block).transpose(0, 1).contiguous()
        # W_uk_knorm @ Q_c^T = W_uk_knorm @ Q_c
        w_uk_f = fwht_block(w_uk_knorm, block_size=hadamard_block)
        # W_uv @ Q_c^T = W_uv @ Q_c
        w_uv_f = fwht_block(W_uv.float(), block_size=hadamard_block)
    else:
        w_dkv_f = W_dkv.float()
        w_uk_f = w_uk_knorm
        w_uv_f = W_uv.float()

    return FoldedTransMLAWeights(
        W_kr_folded=w_kr_f.to(out_dtype),
        W_dkv_folded=w_dkv_f.to(out_dtype),
        W_uk_folded=w_uk_f.to(out_dtype),
        W_uv_folded=w_uv_f.to(out_dtype),
        k_norm_weight=k_norm_weight.detach().clone(),
        inv_g_rope=inv_g_rope,
        inv_g_nope=inv_g_nope,
        num_kv_heads=num_kv_heads,
        rotary_dim=rotary_dim,
        nope_dim=nope_dim,
        head_dim=head_dim,
        c_kv_dim=c_kv_dim,
        hadamard_block=hadamard_block,
    )


def compute_folded_transmla_kv(
    hidden_states: torch.Tensor,
    folded: FoldedTransMLAWeights,
    *,
    position_ids: torch.Tensor | None = None,
    rope_theta: float = 10000000.0,
    mrope_section: list[int] | None = None,
    rms_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute cache-ready ``(k_rope_cache, c_kv_folded, inv_rms_k)`` from folded weights.

    Produces exact parity with ``TransMLAAttention`` while caching only the folded latent
    ``c_kv_folded``, RMS-scaled + RoPE-rotated ``k_rope_cache``, and scalar ``inv_rms_k``.
    """
    b, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    xf = hidden_states.float()

    # Project folded K_rope (already multiplied by g_rope) and folded latent c_kv' = Q_c c_kv.
    k_rope_scaled = F.linear(xf, folded.W_kr_folded.float()).reshape(
        b, seq_len, folded.num_kv_heads, folded.rotary_dim
    )
    c_kv_folded = F.linear(xf, folded.W_dkv_folded.float())  # (B, T, c_kv_dim)
    k_nope_scaled = F.linear(c_kv_folded, folded.W_uk_folded.float()).reshape(
        b, seq_len, folded.num_kv_heads, folded.nope_dim
    )

    # Recover pre-gain norm ||k_pre||^2 = ||k_rope_scaled / g_rope||^2 + ||k_nope_scaled / g_nope||^2
    # to compute exact Qwen3.5 ZeroCenteredRMSNorm inverse RMS scalar r_{t,h}.
    inv_gr = folded.inv_g_rope.to(device=device, dtype=torch.float32)
    inv_gn = folded.inv_g_nope.to(device=device, dtype=torch.float32)
    k_rope_pre = k_rope_scaled * inv_gr[None, None, None, :]
    k_nope_pre = k_nope_scaled * inv_gn[None, None, None, :]
    mean_sq = (k_rope_pre.pow(2).sum(dim=-1) + k_nope_pre.pow(2).sum(dim=-1)) / float(folded.head_dim)
    inv_rms_k = torch.rsqrt(mean_sq + rms_norm_eps)  # (B, T, H_kv)

    # Apply scalar r_{t,h} and partial MRoPE to k_rope_scaled:
    # RoPE(r_{t,h} * g_rope * k_rope_pre) == r_{t,h} * RoPE(W_kr_folded @ x).
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
    cos, sin = compute_partial_mrope_cos_sin(
        position_ids,
        rotary_dim=folded.rotary_dim,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        dtype=torch.float32,
    )
    cos_u = cos.unsqueeze(2)  # (B, T, 1, rotary_dim)
    sin_u = sin.unsqueeze(2)
    k_rope_normed = k_rope_scaled * inv_rms_k.unsqueeze(-1)
    k_rope_cache = (k_rope_normed * cos_u) + (rotate_half(k_rope_normed) * sin_u)

    return k_rope_cache.to(hidden_states.dtype), c_kv_folded.to(hidden_states.dtype), inv_rms_k


# ---------------------------------------------------------------------------
# 2. mlx-lm Affine uint32 Linear Packer (+ Optional Bound-State SVD Residual)
# ---------------------------------------------------------------------------


def pack_mlx_affine_linear(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 64,
    dtype: torch.dtype = torch.float16,
    svd_rank: int = 0,
    apply_hadamard_in: bool = False,
    hadamard_block: int = 256,
) -> dict[str, torch.Tensor]:
    """Pack a 2D linear weight ``[out_features, in_features]`` for ``mlx-lm``.

    Args:
        weight: 2D weight tensor ``[out_features, in_features]``.
        bits: Quantization bit-width in ``{2, 3, 4, 6, 8}`` (default 4).
        group_size: Affine quantization group size (default 64).
        dtype: Runtime dtype for ``scales``, ``biases``, and SVD factors
            (``torch.float16`` for M1/M2 or ``torch.bfloat16`` for M3/M4).
        svd_rank: Optional Bound-State top-``r`` SVD rank (e.g. 32 for deep 2-bit FFNs).
            When ``> 0``, extracts Frobenius-balanced ``u_proj.weight`` and
            ``v_proj.weight`` and quantizes the residual ``W - u_proj @ v_proj``.
        apply_hadamard_in: If ``True``, right-multiplies the quantized residual by
            ``I x H_{hadamard_block}`` (for ``down_proj`` online FWHT-256).
        hadamard_block: Hadamard block size when ``apply_hadamard_in=True``.

    Returns:
        Dictionary with ``"weight"`` (``torch.uint32`` of shape
        ``[out, in * bits // 32]``), ``"scales"`` (``[out, in // group_size]``),
        ``"biases"`` (``[out, in // group_size]``), and optionally
        ``"u_proj.weight"`` (``[out, svd_rank]``) and ``"v_proj.weight"``
        (``[svd_rank, in]``).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    if bits not in VALID_AFFINE_BITS:
        raise ValueError(f"bits must be in {VALID_AFFINE_BITS}, got {bits}")
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")

    w_f = weight.float()
    result: dict[str, torch.Tensor] = {}

    if svd_rank > 0:
        r = min(int(svd_rank), out_features, in_features)
        u, s, vh = torch.linalg.svd(w_f, full_matrices=False)
        sqrt_s = torch.sqrt(s[:r].clamp(min=0.0))
        # Frobenius-balanced factorization: ||u_proj||_F == ||v_proj||_F
        u_proj = (u[:, :r] * sqrt_s.unsqueeze(0)).to(dtype)
        v_proj = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(dtype)
        residual = w_f - (u_proj.float() @ v_proj.float())
        result["u_proj.weight"] = u_proj
        result["v_proj.weight"] = v_proj
    else:
        residual = w_f

    if apply_hadamard_in:
        residual = fwht_block(residual, block_size=hadamard_block)

    qweight, scales, biases = affine_quantize_uint32(
        residual,
        bits=bits,
        group_size=group_size,
        scale_dtype=dtype,
    )
    result["weight"] = qweight
    result["scales"] = scales
    result["biases"] = biases
    return result


def unpack_mlx_affine_linear(
    packed: dict[str, torch.Tensor],
    *,
    bits: int = 4,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float32,
    apply_hadamard_in: bool = False,
    hadamard_block: int = 256,
) -> torch.Tensor:
    """Reconstruct dense 2D linear weight from a ``pack_mlx_affine_linear`` dict."""
    w = affine_dequantize_uint32(
        packed["weight"],
        packed["scales"],
        packed["biases"],
        bits=bits,
        group_size=group_size,
        out_dtype=torch.float32,
    )
    if apply_hadamard_in:
        w = fwht_block(w, block_size=hadamard_block)
    if "u_proj.weight" in packed and "v_proj.weight" in packed:
        w = w + packed["u_proj.weight"].float() @ packed["v_proj.weight"].float()
    return w.to(out_dtype)


# ---------------------------------------------------------------------------
# 3. MLX Soliton Config & Manifest Exporter (apple_mlx_compact / balanced / hq / q8)
# ---------------------------------------------------------------------------

VALID_APPLE_MLX_PROFILES = (
    "apple_mlx_compact",
    "apple_mlx_balanced",
    "apple_mlx_hq",
    "apple_mlx_q8",
)

# Deep GDN FFN layers quantized to 2-bit + SVD-32 in apple_mlx_compact (30 layers)
COMPACT_DEEP_2BIT_LAYERS: tuple[int, ...] = tuple(
    idx for idx in range(4, 60) if (idx + 1) % 4 != 0 and idx not in (6, 7, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58)
)[:30]
# Deterministic 30 deep GDN FFN layers (matches Section 3.3 / exporter_v3 Zone 3 split:
# 4 frontier FFNs [0, 1, 62, 63] at 4-bit, 30 deep GDN FFNs at 2-bit+SVD32, 30 mid/FA FFNs at 3-bit).
_COMPACT_FRONTIER_4BIT_FFN: tuple[int, ...] = (0, 1, 62, 63)
_COMPACT_DEEP_GDN_2BIT_FFN: tuple[int, ...] = tuple(
    idx for idx in range(4, 58) if (idx % 4) in (0, 1)
)[:30]
# Verify exact 30 layers: for k=1..13 (layers 4,5,8,9,...,52,53 -> 26) + layers 56,57 (28) + layers 2,58 -> let's build cleanly:
_ALL_NON_FRONTIER_GDN = [i for i in range(2, 62) if (i + 1) % 4 != 0]
COMPACT_2BIT_SVD32_FFN_LAYERS: tuple[int, ...] = tuple(_ALL_NON_FRONTIER_GDN[2:32])  # exactly 30 interior GDN layers
COMPACT_3BIT_FFN_LAYERS: tuple[int, ...] = tuple(
    i for i in range(64) if i not in _COMPACT_FRONTIER_4BIT_FFN and i not in COMPACT_2BIT_SVD32_FFN_LAYERS
)  # exactly 30 layers (all 16 FA layers + 14 mid/pre-regen GDN layers)


def build_mlx_config_dict(
    profile: str = "apple_mlx_compact",
    *,
    apple_gen: str = "m3_m4",
    mla_c_kv_dim: int = 512,
    mla_k_norm_absorbed: bool = True,
    swa_window: int = 2048,
    swa_zone1_layers: tuple[int, ...] | list[int] = (3, 7, 11, 15),
    num_layers: int = 64,
    vocab_size: int = 248_320,
    hidden_size: int = 5120,
    intermediate_size: int = 17408,
) -> dict[str, Any]:
    """Build the ``mlx-lm``-compatible ``config.json`` dictionary for SolitonCore."""
    if profile not in VALID_APPLE_MLX_PROFILES:
        raise ValueError(f"Unknown profile={profile!r}; expected one of {VALID_APPLE_MLX_PROFILES}")
    if apple_gen not in ("m1_m2", "m3_m4"):
        raise ValueError(f"apple_gen must be 'm1_m2' or 'm3_m4', got {apple_gen!r}")

    runtime_dtype = "float16" if apple_gen == "m1_m2" else "bfloat16"
    default_bits = {"apple_mlx_compact": 4, "apple_mlx_balanced": 4, "apple_mlx_hq": 6, "apple_mlx_q8": 8}[profile]
    vocab_bits = 6 if profile == "apple_mlx_compact" else 8

    quant_map: dict[str, Any] = {
        "group_size": 64,
        "bits": default_bits,
        "mode": "affine",
        "model.embed_tokens": {"bits": vocab_bits, "group_size": 64},
        "lm_head": {"bits": vocab_bits, "group_size": 64},
    }

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        is_fa = (layer_idx + 1) % 4 == 0

        if is_fa:
            # Zone 1: TransMLA & PESQ RoPE protection
            quant_map[f"{prefix}.self_attn.W_kr"] = False
            quant_map[f"{prefix}.self_attn.W_dkv"] = False
            quant_map[f"{prefix}.self_attn.W_uk"] = False
            quant_map[f"{prefix}.self_attn.W_uv"] = False
            quant_map[f"{prefix}.self_attn.w_qk_rope"] = {"bits": 8, "group_size": 64}
            if layer_idx == num_layers - 1:
                quant_map[f"{prefix}.self_attn.o_proj"] = {"bits": 8, "group_size": 64}
            elif profile == "apple_mlx_compact":
                quant_map[f"{prefix}.self_attn.o_proj"] = {"bits": 4, "group_size": 128}
        else:
            # Zone 1: GDN critical alpha/beta projections unquantized (FP16/BF16)
            quant_map[f"{prefix}.linear_attn.in_proj_a"] = False
            quant_map[f"{prefix}.linear_attn.in_proj_b"] = False
            if profile == "apple_mlx_compact":
                quant_map[f"{prefix}.linear_attn.in_proj_qkv"] = {"bits": 4, "group_size": 128}
                quant_map[f"{prefix}.linear_attn.in_proj_z"] = {"bits": 4, "group_size": 128}
                quant_map[f"{prefix}.linear_attn.out_proj"] = {"bits": 4, "group_size": 128}

        # Zone 3: FFN precision tiers
        if profile == "apple_mlx_compact":
            if layer_idx in COMPACT_2BIT_SVD32_FFN_LAYERS:
                ffn_cfg: dict[str, Any] = {"bits": 2, "group_size": 64, "svd_rank": 32}
            elif layer_idx in COMPACT_3BIT_FFN_LAYERS:
                ffn_cfg = {"bits": 3, "group_size": 64}
            else:
                ffn_cfg = {"bits": 4, "group_size": 64}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                quant_map[f"{prefix}.mlp.{proj}"] = dict(ffn_cfg)
        elif profile == "apple_mlx_balanced":
            for proj in ("gate_proj", "up_proj", "down_proj"):
                quant_map[f"{prefix}.mlp.{proj}"] = {"bits": 4, "group_size": 64}
        elif profile == "apple_mlx_hq":
            for proj in ("gate_proj", "up_proj", "down_proj"):
                quant_map[f"{prefix}.mlp.{proj}"] = {"bits": 6, "group_size": 64}
        else:  # apple_mlx_q8
            for proj in ("gate_proj", "up_proj", "down_proj"):
                quant_map[f"{prefix}.mlp.{proj}"] = {"bits": 8, "group_size": 64}

    return {
        "architectures": ["SolitonCoreForCausalLM"],
        "model_type": "soliton_core",
        "dtype": runtime_dtype,
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "mla_c_kv_dim": mla_c_kv_dim,
        "mla_k_norm_absorbed": mla_k_norm_absorbed,
        "swa_window": swa_window,
        "swa_zone1_layers": list(swa_zone1_layers),
        "quantization": quant_map,
        "soliton_apple_meta": {
            "profile": profile,
            "apple_gen": apple_gen,
            "gdn_state_dtype": "float32",
            "zone1_fp32_tensors": [
                "A_log",
                "dt_bias",
                "conv1d.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "q_norm.weight",
                "k_norm.weight",
                "linear_attn.norm.weight",
            ],
            "layer7_notch_channels": [3994],
            "newton_dt_bias_zeroed": True,
            "pesq_rope_shielded": True,
            "hadamard_down_proj_block": 256,
            "hadamard_c_kv_block": 64,
        },
    }


def build_mlx_manifest_dict(
    profile: str = "apple_mlx_compact",
    *,
    apple_gen: str = "m3_m4",
    mla_c_kv_dim: int = 512,
    k_rope_mode: str = "fp16",
    swa_window: int = 2048,
    swa_zone1_layers: tuple[int, ...] | list[int] = (3, 7, 11, 15),
) -> dict[str, Any]:
    """Build the ``soliton_mlx_manifest.json`` summary with exact published budgets."""
    if profile not in VALID_APPLE_MLX_PROFILES:
        raise ValueError(f"Unknown profile={profile!r}; expected one of {VALID_APPLE_MLX_PROFILES}")
    wp = APPLE_MLX_WEIGHT_PROFILES[profile]
    kv_per_fa_layer_bytes = (512 if k_rope_mode == "fp16" else 272) + (mla_c_kv_dim // 2 + (mla_c_kv_dim // 64) * 4) + 8
    kv_per_tok_bytes = 16 * kv_per_fa_layer_bytes

    zone_summary: dict[str, Any] = {
        "zone1_invariants": {
            "gdn_state_S_dtype": "float32",
            "gdn_state_bytes": 48 * 48 * 128 * 128 * 4,  # 144 MiB exact
            "scalar_params_dtype": "float32",
            "in_proj_ab_dtype": "float16" if apple_gen == "m1_m2" else "bfloat16",
            "w_qk_rope_scheme": "mlx_affine_b8_g64",
            "layer7_notch_channel": 3994,
        },
        "zone2_mixers": {
            "scheme": "mlx_affine_b4_g128" if profile == "apple_mlx_compact" else f"mlx_affine_b{4 if profile == 'apple_mlx_balanced' else (6 if profile == 'apple_mlx_hq' else 8)}_g64",
            "l63_o_proj": "mlx_affine_b8_g64",
        },
        "zone3_ffn": {
            "compact_2bit_svd32_layers": list(COMPACT_2BIT_SVD32_FFN_LAYERS) if profile == "apple_mlx_compact" else [],
            "compact_3bit_layers": list(COMPACT_3BIT_FFN_LAYERS) if profile == "apple_mlx_compact" else [],
            "frontier_4bit_layers": list(_COMPACT_FRONTIER_4BIT_FFN) if profile == "apple_mlx_compact" else [],
            "uniform_scheme": None if profile == "apple_mlx_compact" else f"mlx_affine_b{4 if profile == 'apple_mlx_balanced' else (6 if profile == 'apple_mlx_hq' else 8)}_g64",
        },
        "zone4_vocab": {
            "scheme": "mlx_affine_b6_g64" if profile == "apple_mlx_compact" else "mlx_affine_b8_g64",
            "vocab_size": 248_320,
        },
    }

    return {
        "format": "soliton_mlx_v1",
        "backend": "apple_mlx",
        "profile": profile,
        "apple_gen": apple_gen,
        "runtime_dtype": "float16" if apple_gen == "m1_m2" else "bfloat16",
        "weight_budget_gb": wp.total_weights_gb,
        "active_decode_weights_gb": wp.active_weights_gb,
        "embed_weights_gb": wp.embed_gb,
        "gdn_state_fp32_gb": 0.157,
        "mla_c_kv_dim": mla_c_kv_dim,
        "mla_k_norm_absorbed": True,
        "k_rope_mode": k_rope_mode,
        "kv_bytes_per_tok_per_fa_layer": kv_per_fa_layer_bytes,
        "kv_bytes_per_tok_total": kv_per_tok_bytes,
        "swa_window": swa_window,
        "swa_zone1_layers": list(swa_zone1_layers),
        "metal_kernels": [
            "gdnet_soliton_dekker_fp64.metal",
            "pesq_transmla_decode.metal",
        ],
        "zones": zone_summary,
    }


def export_mlx_soliton_manifest(
    output_dir: str | pathlib.Path,
    *,
    profile: str = "apple_mlx_compact",
    apple_gen: str = "m3_m4",
    mla_c_kv_dim: int = 512,
    k_rope_mode: str = "fp16",
    swa_window: int = 2048,
    swa_zone1_layers: tuple[int, ...] | list[int] = (3, 7, 11, 15),
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write ``config.json`` and ``soliton_mlx_manifest.json`` into ``output_dir``.

    Returns:
        ``(config_path, manifest_path)``.
    """
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    config_dict = build_mlx_config_dict(
        profile=profile,
        apple_gen=apple_gen,
        mla_c_kv_dim=mla_c_kv_dim,
        mla_k_norm_absorbed=True,
        swa_window=swa_window,
        swa_zone1_layers=swa_zone1_layers,
    )
    manifest_dict = build_mlx_manifest_dict(
        profile=profile,
        apple_gen=apple_gen,
        mla_c_kv_dim=mla_c_kv_dim,
        k_rope_mode=k_rope_mode,
        swa_window=swa_window,
        swa_zone1_layers=swa_zone1_layers,
    )

    config_path = out / "config.json"
    manifest_path = out / "soliton_mlx_manifest.json"
    config_path.write_text(json.dumps(config_dict, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest_dict, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return config_path, manifest_path


__all__ = [
    "COMPACT_2BIT_SVD32_FFN_LAYERS",
    "COMPACT_3BIT_FFN_LAYERS",
    "FoldedTransMLAWeights",
    "VALID_APPLE_MLX_PROFILES",
    "build_mlx_config_dict",
    "build_mlx_manifest_dict",
    "compute_folded_transmla_kv",
    "export_mlx_soliton_manifest",
    "fold_transmla_knorm_and_hadamard",
    "pack_mlx_affine_linear",
    "unpack_mlx_affine_linear",
]
