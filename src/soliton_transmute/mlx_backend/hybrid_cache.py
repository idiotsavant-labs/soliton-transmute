"""Apple Silicon UMA-optimal SolitonHybridCache, FWHT-64, affine uint32 KV quantizer,
exact absorbed PESQ-TransMLA decode reference, and hardware memory/bandwidth estimator.

Faithfully implements Sections 2.4, 3.2.A, 3.2.D, and 4.1-4.2 of
``docs/apple_metal_optimizacion.md``:

- Per-token, per-FA-layer TransMLA+PESQ KV layout (``num_kv_heads=4``, ``rotary_dim=64``,
  ``group_size=64``):
    * ``K_rope``: FP16 (``512 B``) or 8-bit affine ``g=64`` after ``FWHT-64`` (``272 B``)
    * ``c_kv``:   4-bit affine ``g=64`` (``288 B`` @ ``c_kv=512``, ``432 B`` @ ``c_kv=768``)
    * ``inv_rms_k`` (``r_knorm``): FP16 (``8 B``), applied **strictly to K**, NEVER to V!
  Exact totals @ ``c_kv=512``:
    * ``k_rope_mode="fp16"``: ``512 + 288 + 8 = 808 B/tok/layer`` (``12,928 B/tok`` x 16 FA)
    * ``k_rope_mode="q8"``:   ``272 + 288 + 8 = 568 B/tok/layer`` (`` 9,088 B/tok`` x 16 FA)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Exact Normalized Block Walsh-Hadamard Transform (FWHT-64 / FWHT-B)
# ---------------------------------------------------------------------------


def fwht_block(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Apply exact normalized orthogonal block Walsh-Hadamard transform ``I x H_B``.

    Args:
        x: Tensor of shape ``(..., D)`` where ``D % block_size == 0`` and
            ``block_size`` is a positive power of two.
        block_size: Hadamard block size (e.g. 64, 128, 256).

    Returns:
        Transformed tensor of identical shape and dtype as ``x``.
        Exact involution: ``fwht_block(fwht_block(x, B), B) == x``.
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of two, got {block_size}")
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dimension {x.shape[-1]} is not divisible by block_size={block_size}")
    if block_size == 1:
        return x.clone()

    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)

    h = 1
    while h < block_size:
        y = y.reshape(*y.shape[:-1], block_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
        h <<= 1

    y = y * (1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape).to(orig_dtype)


def fwht_64(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized block Walsh-Hadamard transform with ``block_size = 64``."""
    return fwht_block(x, block_size=64)


# ---------------------------------------------------------------------------
# 2. Apple MLX Bit-Exact Affine Asymmetric uint32 Quantization / Dequantization
# ---------------------------------------------------------------------------

VALID_AFFINE_BITS = (2, 3, 4, 6, 8)


def _pack_uint32_le(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integers ``q in [0, 2^bits - 1]`` into little-endian ``torch.uint32``.

    Performs bit-shifts in ``torch.int64`` (avoiding PyTorch CPU/CUDA ``uint32`` shift
    limitations and signed bit-31 overflow) and returns exact bit-preserving ``torch.uint32``.
    """
    lead = q.shape[:-1]
    d = q.shape[-1]
    q_i64 = q.to(torch.int64)

    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        if d % pack_factor != 0:
            raise ValueError(f"Dimension {d} must be divisible by {pack_factor} for {bits}-bit packing")
        q_blk = q_i64.reshape(*lead, d // pack_factor, pack_factor)
        packed = torch.zeros(lead + (d // pack_factor,), dtype=torch.int64, device=q.device)
        for k in range(pack_factor):
            packed = packed | (q_blk[..., k] << (k * bits))
        return packed.to(torch.int32).view(torch.uint32)

    if bits == 3:
        if d % 32 != 0:
            raise ValueError(f"Dimension {d} must be divisible by 32 for 3-bit MLX packing")
        q_blk = q_i64.reshape(*lead, d // 32, 32)
        w0 = torch.zeros(lead + (d // 32,), dtype=torch.int64, device=q.device)
        for k in range(10):
            w0 = w0 | (q_blk[..., k] << (3 * k))
        w0 = w0 | ((q_blk[..., 10] & 0x3) << 30)

        w1 = q_blk[..., 10] >> 2
        for k in range(10):
            w1 = w1 | (q_blk[..., 11 + k] << (1 + 3 * k))
        w1 = w1 | ((q_blk[..., 21] & 0x1) << 31)

        w2 = q_blk[..., 21] >> 1
        for k in range(10):
            w2 = w2 | (q_blk[..., 22 + k] << (2 + 3 * k))

        return torch.stack((w0, w1, w2), dim=-1).reshape(*lead, (d * 3) // 32).to(torch.int32).view(torch.uint32)

    if bits == 6:
        if d % 16 != 0:
            raise ValueError(f"Dimension {d} must be divisible by 16 for 6-bit MLX packing")
        q_blk = q_i64.reshape(*lead, d // 16, 16)
        w0 = torch.zeros(lead + (d // 16,), dtype=torch.int64, device=q.device)
        for k in range(5):
            w0 = w0 | (q_blk[..., k] << (6 * k))
        w0 = w0 | ((q_blk[..., 5] & 0x3) << 30)

        w1 = q_blk[..., 5] >> 2
        for k in range(4):
            w1 = w1 | (q_blk[..., 6 + k] << (4 + 6 * k))
        w1 = w1 | ((q_blk[..., 10] & 0xF) << 28)

        w2 = q_blk[..., 10] >> 4
        for k in range(5):
            w2 = w2 | (q_blk[..., 11 + k] << (2 + 6 * k))

        return torch.stack((w0, w1, w2), dim=-1).reshape(*lead, (d * 6) // 32).to(torch.int32).view(torch.uint32)

    raise ValueError(f"Unsupported bits={bits}; expected one of {VALID_AFFINE_BITS}")


def _unpack_uint32_le(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack little-endian ``torch.uint32`` tensor back into unsigned ``torch.int64`` in ``[0, 2^bits - 1]``."""
    if packed.dtype != torch.uint32:
        raise TypeError(f"Expected packed tensor with dtype torch.uint32, got {packed.dtype}")
    lead = packed.shape[:-1]
    w_dim = packed.shape[-1]
    mask = (1 << bits) - 1
    # Zero-extend 32-bit unsigned words into int64 so bit-31 shifts are strictly logical.
    u_i64 = packed.view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        elems = [(u_i64 >> (k * bits)) & mask for k in range(pack_factor)]
        return torch.stack(elems, dim=-1).reshape(*lead, w_dim * pack_factor)

    if bits == 3:
        if w_dim % 3 != 0:
            raise ValueError(f"Packed width {w_dim} must be divisible by 3 for 3-bit MLX unpacking")
        n_grp = w_dim // 3
        words = u_i64.reshape(*lead, n_grp, 3)
        w0, w1, w2 = words[..., 0], words[..., 1], words[..., 2]
        out: list[torch.Tensor] = []
        for k in range(10):
            out.append((w0 >> (3 * k)) & 0x7)
        out.append(((w0 >> 30) & 0x3) | ((w1 & 0x1) << 2))
        for k in range(10):
            out.append((w1 >> (1 + 3 * k)) & 0x7)
        out.append(((w1 >> 31) & 0x1) | ((w2 & 0x3) << 1))
        for k in range(10):
            out.append((w2 >> (2 + 3 * k)) & 0x7)
        return torch.stack(out, dim=-1).reshape(*lead, n_grp * 32)

    if bits == 6:
        if w_dim % 3 != 0:
            raise ValueError(f"Packed width {w_dim} must be divisible by 3 for 6-bit MLX unpacking")
        n_grp = w_dim // 3
        words = u_i64.reshape(*lead, n_grp, 3)
        w0, w1, w2 = words[..., 0], words[..., 1], words[..., 2]
        out = []
        for k in range(5):
            out.append((w0 >> (6 * k)) & 0x3F)
        out.append(((w0 >> 30) & 0x3) | ((w1 & 0xF) << 2))
        for k in range(4):
            out.append((w1 >> (4 + 6 * k)) & 0x3F)
        out.append(((w1 >> 28) & 0xF) | ((w2 & 0x3) << 4))
        for k in range(5):
            out.append((w2 >> (2 + 6 * k)) & 0x3F)
        return torch.stack(out, dim=-1).reshape(*lead, n_grp * 16)

    raise ValueError(f"Unsupported bits={bits}; expected one of {VALID_AFFINE_BITS}")


def affine_quantize_uint32(
    x: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.float16,
    mse_clip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MLX-compatible affine asymmetric quantization ``x_hat = scale * q + bias``.

    Quantizes along the last dimension in groups of ``group_size`` and packs unsigned
    codes ``q in {0, ..., 2^bits - 1}`` little-endian into ``torch.uint32``.

    Args:
        x: Input tensor of shape ``(..., D)`` with ``D % group_size == 0``.
        bits: Bit-width in ``{2, 3, 4, 6, 8}`` (default 4).
        group_size: Group size along last dimension (default 64).
        scale_dtype: Dtype of ``scales`` and ``biases`` (``float16`` or ``bfloat16``).
        mse_clip: If ``True``, searches symmetric min-max shrink ratios in
            ``[0.80, 1.00]`` per group to minimize L2 quantization MSE (default
            ``False``, bit-exact match to ``mlx.core.quantize``). Exact quantized
            grids naturally select ``ratio = 1.00`` with 0 MSE.

    Returns:
        ``(qweight_u32, scales, biases)`` where:
          - ``qweight_u32``: ``torch.uint32``, shape ``(..., D * bits // 32)``
          - ``scales``: ``scale_dtype``, shape ``(..., D // group_size)``
          - ``biases``: ``scale_dtype``, shape ``(..., D // group_size)``
    """
    if bits not in VALID_AFFINE_BITS:
        raise ValueError(f"bits must be in {VALID_AFFINE_BITS}, got {bits}")
    if group_size <= 0 or x.shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {x.shape[-1]} must be divisible by group_size={group_size}")

    lead = x.shape[:-1]
    d = x.shape[-1]
    n_groups = d // group_size
    qmax = float((1 << bits) - 1)
    use_clip = bool(mse_clip)

    xg = x.float().reshape(*lead, n_groups, group_size)
    w_min = xg.amin(dim=-1)
    w_max = xg.amax(dim=-1)

    if use_clip:
        center = 0.5 * (w_max + w_min)
        half_span = 0.5 * (w_max - w_min)
        best_scales = ((w_max - w_min) / qmax).to(scale_dtype)
        best_biases = w_min.to(scale_dtype)
        best_mse = torch.full_like(w_min, float("inf"))

        for ratio in (1.00, 0.95, 0.90, 0.85, 0.80):
            c_min = center - ratio * half_span
            c_max = center + ratio * half_span
            sc = ((c_max - c_min) / qmax).to(scale_dtype)
            bi = c_min.to(scale_dtype)
            sc_f = sc.float().unsqueeze(-1)
            bi_f = bi.float().unsqueeze(-1)
            safe_sc = torch.where(sc_f > 0.0, sc_f, torch.ones_like(sc_f))
            q_try = torch.where(
                sc_f > 0.0,
                torch.round((xg - bi_f) / safe_sc).clamp(0.0, qmax),
                torch.zeros_like(xg),
            )
            x_rec = q_try * sc_f + bi_f
            mse = (xg - x_rec).pow(2).mean(dim=-1)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_scales = torch.where(better, sc, best_scales)
            best_biases = torch.where(better, bi, best_biases)

        scales = best_scales
        biases = best_biases
    else:
        raw_scale = (w_max - w_min) / qmax
        # Round scales and biases to runtime dtype BEFORE computing integer codes so
        # dequantization uses the exact runtime parameters.
        scales = raw_scale.to(scale_dtype)
        biases = w_min.to(scale_dtype)

    scale_f = scales.float().unsqueeze(-1)
    bias_f = biases.float().unsqueeze(-1)
    safe_scale = torch.where(scale_f > 0.0, scale_f, torch.ones_like(scale_f))
    q_float = torch.where(
        scale_f > 0.0,
        torch.round((xg - bias_f) / safe_scale).clamp(0.0, qmax),
        torch.zeros_like(xg),
    )
    q_int = q_float.to(torch.int64).reshape(*lead, d)
    qweight = _pack_uint32_le(q_int, bits=bits)
    return qweight, scales, biases


def affine_dequantize_uint32(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize MLX-compatible affine ``uint32`` tensor back to floating point."""
    q_u32 = _unpack_uint32_le(qweight, bits=bits)
    lead = q_u32.shape[:-1]
    d = q_u32.shape[-1]
    if d % group_size != 0:
        raise ValueError(f"Unpacked dim {d} not divisible by group_size={group_size}")
    n_groups = d // group_size
    q_g = q_u32.to(torch.float32).reshape(*lead, n_groups, group_size)
    deq = q_g * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    return deq.reshape(*lead, d).to(out_dtype)


# ---------------------------------------------------------------------------
# 3. Exact Absorbed PESQ-TransMLA Decode Reference (inv_rms_k ONLY on K!)
# ---------------------------------------------------------------------------


def absorbed_decode_reference(
    q_rope: torch.Tensor,
    q_nope: torch.Tensor,
    k_rope_cache: torch.Tensor,
    c_kv_cache: torch.Tensor,
    inv_rms_k: torch.Tensor,
    W_uk_folded: torch.Tensor,
    W_uv_folded: torch.Tensor,
    *,
    head_dim: int = 256,
    k_rope_hadamard: bool = False,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact absorbed PESQ-TransMLA decode without materializing ``K_nope`` or ``V``.

    Computes exact Qwen3.5/3.8 attention logits by absorbing ``W_uk_folded`` into
    ``q_nope`` and scaling **ONLY** the latent K dot product by cached ``inv_rms_k``
    (``r_{t,h}``). The value path ``o_lat = sum_t p_{h,t} c_{kv,t}`` is NEVER scaled
    by ``inv_rms_k``, preserving exact parity with ``TransMLAAttention``.

    Args:
        q_rope: Query rotary slice ``(B, H_q, T_q, rotary_dim)``.
        q_nope: Query non-rotary slice ``(B, H_q, T_q, nope_dim)``.
        k_rope_cache: Cached rotated+RMS-scaled ``K_rope`` ``(B, T_k, H_kv, rotary_dim)``.
        c_kv_cache: Cached latent ``c_kv`` ``(B, T_k, c_kv_dim)`` (optionally Hadamard-rotated).
        inv_rms_k: Cached scalar ``r_{t,h}`` of shape ``(B, T_k, H_kv)``.
        W_uk_folded: Folded ``W_uk`` of shape ``(H_kv * nope_dim, c_kv_dim)`` or
            ``(H_kv, nope_dim, c_kv_dim)``.
        W_uv_folded: Folded ``W_uv`` of shape ``(H_kv * head_dim, c_kv_dim)`` or
            ``(H_kv, head_dim, c_kv_dim)``.
        head_dim: Full per-head dimension (default 256).
        k_rope_hadamard: If ``True``, ``k_rope_cache`` is stored in ``FWHT-64`` domain, so
            ``q_rope`` is rotated with ``fwht_64`` before the dot product.
        gate: Optional output gate ``(B, T_q, H_q * head_dim)`` or ``(B, H_q, T_q, head_dim)``.

    Returns:
        Attention output before ``o_proj`` of shape ``(B, T_q, H_q * head_dim)``.
    """
    b, h_q, t_q, rotary_dim = q_rope.shape
    nope_dim = q_nope.shape[-1]
    _, t_k, h_kv, _ = k_rope_cache.shape
    c_kv_dim = c_kv_cache.shape[-1]
    if h_q % h_kv != 0:
        raise ValueError(f"num_heads={h_q} must be divisible by num_kv_heads={h_kv}")
    n_rep = h_q // h_kv
    scaling = head_dim**-0.5

    w_uk = W_uk_folded.float().reshape(h_kv, nope_dim, c_kv_dim)
    w_uv = W_uv_folded.float().reshape(h_kv, head_dim, c_kv_dim)

    q_r = fwht_64(q_rope.float()) if k_rope_hadamard else q_rope.float()
    q_n = q_nope.float()

    # Absorb W_uk_folded into query: q_lat[b, h_kv, r, t_q, c] = q_n @ W_uk_folded[h_kv]
    q_n_g = q_n.reshape(b, h_kv, n_rep, t_q, nope_dim)
    q_lat = torch.einsum("bgrtd,gdc->bgrtc", q_n_g, w_uk)

    # 1) RoPE score term: <q_rope, k_rope_cache>
    q_r_g = q_r.reshape(b, h_kv, n_rep, t_q, rotary_dim)
    k_r = k_rope_cache.float().permute(0, 2, 1, 3)  # (B, H_kv, T_k, rotary_dim)
    scores_rope = torch.einsum("bgrtd,bgkd->bgrtk", q_r_g, k_r)

    # 2) Latent NoPE score term scaled STRICTLY by inv_rms_k: r_{t,h} * <q_lat, c_kv>
    c_kv_f = c_kv_cache.float()  # (B, T_k, c_kv_dim)
    scores_lat_raw = torch.einsum("bgrtc,bkc->bgrtk", q_lat, c_kv_f)
    r_k = inv_rms_k.float().permute(0, 2, 1)[:, :, None, None, :]  # (B, H_kv, 1, 1, T_k)
    scores = (scores_rope + r_k * scores_lat_raw) * scaling

    probs = torch.softmax(scores, dim=-1)  # (B, H_kv, n_rep, T_q, T_k)

    # 3) Latent value aggregation: NEVER apply inv_rms_k to V!
    o_lat = torch.einsum("bgrtk,bkc->bgrtc", probs, c_kv_f)

    # 4) Single post-SDPA projection by W_uv_folded
    o_heads = torch.einsum("bgrtc,gdc->bgrtd", o_lat, w_uv)  # (B, H_kv, n_rep, T_q, head_dim)
    o = o_heads.reshape(b, h_q, t_q, head_dim).transpose(1, 2).contiguous().reshape(b, t_q, h_q * head_dim)

    if gate is not None:
        gate_flat = gate.reshape(b, t_q, h_q * head_dim) if gate.shape != o.shape else gate
        o = o * torch.sigmoid(gate_flat.float())
    return o.to(q_rope.dtype)


# ---------------------------------------------------------------------------
# 4. SolitonHybridCache (Apple Silicon UMA KV + GDN FP32 Recurrent State)
# ---------------------------------------------------------------------------


@dataclass
class _FALayerSlot:
    """Stored tensors for a single Full-Attention TransMLA+PESQ layer."""

    k_rope_fp16: torch.Tensor | None = None
    k_rope_q: torch.Tensor | None = None
    k_rope_scales: torch.Tensor | None = None
    k_rope_biases: torch.Tensor | None = None

    c_kv_fp: torch.Tensor | None = None
    c_kv_q: torch.Tensor | None = None
    c_kv_scales: torch.Tensor | None = None
    c_kv_biases: torch.Tensor | None = None

    inv_rms_k: torch.Tensor | None = None
    seq_len: int = 0


@dataclass
class _GDNLayerSlot:
    """Stored FP32 recurrent state for a single Solitonic-GDN layer."""

    state_fp32: torch.Tensor  # (B, H_v, d_k, d_v) strictly float32
    conv_state: torch.Tensor  # (B, C_qkv, conv_kernel - 1)
    phase_hi: torch.Tensor  # (B, H_v, d_k // 2) strictly float32
    phase_lo: torch.Tensor  # (B, H_v, d_k // 2) strictly float32


class SolitonHybridCache:
    """Apple Silicon UMA-optimal hybrid cache for SolitonCore (GDN FP32 + TransMLA PESQ).

    For Full-Attention layers, stores:
      - ``K_rope``: FP16 (``512 B/tok/layer``) or 8-bit affine ``g=64`` after ``FWHT-64``
        (``272 B/tok/layer``).
      - ``c_kv``: 4-bit affine ``g=64`` (``288 B`` @ ``c_kv=512``, ``432 B`` @ ``c_kv=768``),
        or unquantized FP32/FP16 when ``c_kv_bits=None`` for exact parity testing.
      - ``inv_rms_k`` (``r_knorm``): FP16 (``8 B/tok/layer``), applied strictly to K, NEVER V.

    For GDN layers, maintains strictly FP32 recurrent state ``S`` (``144 MiB`` across 48
    layers for Qwen3.8-27B) plus Dekker double-float ``(phase_hi, phase_lo)``.
    """

    def __init__(
        self,
        *,
        num_layers: int = 64,
        full_attention_layers: tuple[int, ...] | list[int] | None = None,
        num_kv_heads: int = 4,
        rotary_dim: int = 64,
        head_dim: int = 256,
        c_kv_dim: int = 512,
        k_rope_mode: str = "fp16",
        c_kv_bits: int | None = 4,
        group_size: int = 64,
        apply_hadamard_k_rope: bool | None = None,
        swa_zone1_layers: tuple[int, ...] | list[int] = (3, 7, 11, 15),
        swa_window: int | None = 2048,
        scale_dtype: torch.dtype = torch.float16,
    ) -> None:
        if k_rope_mode not in ("fp16", "q8", "fp32"):
            raise ValueError(f"k_rope_mode must be 'fp16', 'q8', or 'fp32', got {k_rope_mode!r}")
        if c_kv_bits is not None and c_kv_bits not in VALID_AFFINE_BITS:
            raise ValueError(f"c_kv_bits must be None or in {VALID_AFFINE_BITS}, got {c_kv_bits}")
        if c_kv_dim % group_size != 0:
            raise ValueError(f"c_kv_dim={c_kv_dim} must be divisible by group_size={group_size}")
        if rotary_dim % 64 != 0:
            raise ValueError(f"rotary_dim={rotary_dim} must be divisible by 64 for FWHT-64")

        self.num_layers = num_layers
        if full_attention_layers is None:
            self.full_attention_layers = tuple(i for i in range(num_layers) if (i + 1) % 4 == 0)
        else:
            self.full_attention_layers = tuple(full_attention_layers)
        self.fa_layer_set = frozenset(self.full_attention_layers)

        self.num_kv_heads = num_kv_heads
        self.rotary_dim = rotary_dim
        self.head_dim = head_dim
        self.c_kv_dim = c_kv_dim
        self.k_rope_mode = k_rope_mode
        self.c_kv_bits = c_kv_bits
        self.group_size = group_size
        self.apply_hadamard_k_rope = (k_rope_mode == "q8") if apply_hadamard_k_rope is None else apply_hadamard_k_rope
        self.swa_zone1_layers = frozenset(swa_zone1_layers)
        self.swa_window = swa_window
        self.scale_dtype = scale_dtype

        self._fa_slots: dict[int, _FALayerSlot] = {idx: _FALayerSlot() for idx in self.full_attention_layers}
        self._gdn_slots: dict[int, _GDNLayerSlot] = {}

    def init_gdn_state(
        self,
        layer_idx: int,
        *,
        batch_size: int = 1,
        num_v_heads: int = 48,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        conv_channels: int = 10240,
        conv_kernel: int = 4,
        device: torch.device | str = "cpu",
    ) -> _GDNLayerSlot:
        """Allocate strictly FP32 GDN recurrent state + Dekker phase pair for a layer."""
        slot = _GDNLayerSlot(
            state_fp32=torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=device),
            conv_state=torch.zeros((batch_size, conv_channels, conv_kernel - 1), dtype=torch.float32, device=device),
            phase_hi=torch.zeros((batch_size, num_v_heads, head_k_dim // 2), dtype=torch.float32, device=device),
            phase_lo=torch.zeros((batch_size, num_v_heads, head_k_dim // 2), dtype=torch.float32, device=device),
        )
        self._gdn_slots[layer_idx] = slot
        return slot

    def get_gdn_state(self, layer_idx: int) -> _GDNLayerSlot:
        return self._gdn_slots[layer_idx]

    @staticmethod
    def _cat_and_trim(prev: torch.Tensor | None, new: torch.Tensor, window: int | None) -> torch.Tensor:
        out = new if prev is None else torch.cat((prev, new), dim=1)
        if window is not None and out.shape[1] > window:
            out = out[:, -window:].contiguous()
        return out

    def update_fa(
        self,
        layer_idx: int,
        k_rope: torch.Tensor,
        c_kv: torch.Tensor,
        inv_rms_k: torch.Tensor,
    ) -> None:
        """Append prefill or decode tokens to a Full-Attention TransMLA+PESQ layer cache.

        Args:
            layer_idx: Full-attention layer index.
            k_rope: RMS-scaled & RoPE-rotated ``K_rope`` of shape ``(B, T_new, H_kv, rotary_dim)``.
            c_kv: Latent KV ``(B, T_new, c_kv_dim)`` (already Hadamard-rotated if weights folded).
            inv_rms_k: Scalar ``r_{t,h}`` of shape ``(B, T_new, H_kv)``.
        """
        if layer_idx not in self._fa_slots:
            self._fa_slots[layer_idx] = _FALayerSlot()
        slot = self._fa_slots[layer_idx]
        window = self.swa_window if (layer_idx in self.swa_zone1_layers and self.swa_window is not None) else None

        # 1) K_rope storage (optional FWHT-64 + FP16 or 8-bit affine g=64)
        kr_in = fwht_64(k_rope) if self.apply_hadamard_k_rope else k_rope
        if self.k_rope_mode == "q8":
            kr_q, kr_s, kr_b = affine_quantize_uint32(
                kr_in, bits=8, group_size=self.group_size, scale_dtype=self.scale_dtype
            )
            slot.k_rope_q = self._cat_and_trim(slot.k_rope_q, kr_q, window)
            slot.k_rope_scales = self._cat_and_trim(slot.k_rope_scales, kr_s, window)
            slot.k_rope_biases = self._cat_and_trim(slot.k_rope_biases, kr_b, window)
        elif self.k_rope_mode == "fp16":
            slot.k_rope_fp16 = self._cat_and_trim(slot.k_rope_fp16, kr_in.to(torch.float16), window)
        else:
            slot.k_rope_fp16 = self._cat_and_trim(slot.k_rope_fp16, kr_in.to(torch.float32), window)

        # 2) c_kv storage (4-bit affine g=64 or unquantized)
        if self.c_kv_bits is not None:
            ck_q, ck_s, ck_b = affine_quantize_uint32(
                c_kv, bits=self.c_kv_bits, group_size=self.group_size, scale_dtype=self.scale_dtype
            )
            slot.c_kv_q = self._cat_and_trim(slot.c_kv_q, ck_q, window)
            slot.c_kv_scales = self._cat_and_trim(slot.c_kv_scales, ck_s, window)
            slot.c_kv_biases = self._cat_and_trim(slot.c_kv_biases, ck_b, window)
        else:
            slot.c_kv_fp = self._cat_and_trim(slot.c_kv_fp, c_kv.float(), window)

        # 3) inv_rms_k storage (FP16 = 8 B/tok/layer, or FP32 in unquantized exact mode)
        inv_dtype = torch.float32 if (self.k_rope_mode == "fp32" and self.c_kv_bits is None) else torch.float16
        slot.inv_rms_k = self._cat_and_trim(slot.inv_rms_k, inv_rms_k.to(inv_dtype), window)
        slot.seq_len = int(slot.inv_rms_k.shape[1])

    def get_fa_tensors(
        self,
        layer_idx: int,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return dequantized ``(k_rope, c_kv, inv_rms_k)`` for a Full-Attention layer."""
        slot = self._fa_slots[layer_idx]
        if slot.inv_rms_k is None:
            raise ValueError(f"Full-attention cache for layer {layer_idx} is empty")

        if self.k_rope_mode == "q8":
            assert slot.k_rope_q is not None and slot.k_rope_scales is not None and slot.k_rope_biases is not None
            k_rope = affine_dequantize_uint32(
                slot.k_rope_q,
                slot.k_rope_scales,
                slot.k_rope_biases,
                bits=8,
                group_size=self.group_size,
                out_dtype=out_dtype,
            )
        else:
            assert slot.k_rope_fp16 is not None
            k_rope = slot.k_rope_fp16.to(out_dtype)

        if self.c_kv_bits is not None:
            assert slot.c_kv_q is not None and slot.c_kv_scales is not None and slot.c_kv_biases is not None
            c_kv = affine_dequantize_uint32(
                slot.c_kv_q,
                slot.c_kv_scales,
                slot.c_kv_biases,
                bits=self.c_kv_bits,
                group_size=self.group_size,
                out_dtype=out_dtype,
            )
        else:
            assert slot.c_kv_fp is not None
            c_kv = slot.c_kv_fp.to(out_dtype)

        inv_rms_k = slot.inv_rms_k.to(out_dtype)
        return k_rope, c_kv, inv_rms_k

    def absorbed_decode(
        self,
        layer_idx: int,
        q_rope: torch.Tensor,
        q_nope: torch.Tensor,
        W_uk_folded: torch.Tensor,
        W_uv_folded: torch.Tensor,
        *,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run exact absorbed PESQ-TransMLA decode directly against this layer's cache."""
        k_rope, c_kv, inv_rms_k = self.get_fa_tensors(layer_idx, out_dtype=torch.float32)
        return absorbed_decode_reference(
            q_rope=q_rope,
            q_nope=q_nope,
            k_rope_cache=k_rope,
            c_kv_cache=c_kv,
            inv_rms_k=inv_rms_k,
            W_uk_folded=W_uk_folded,
            W_uv_folded=W_uv_folded,
            head_dim=self.head_dim,
            k_rope_hadamard=self.apply_hadamard_k_rope,
            gate=gate,
        )

    def bytes_per_token_per_fa_layer(self) -> int:
        """Exact byte budget per token per Full-Attention layer (batch=1)."""
        scale_b = 2 if self.scale_dtype in (torch.float16, torch.bfloat16) else 4
        rope_elems = self.num_kv_heads * self.rotary_dim
        if self.k_rope_mode == "fp16":
            k_rope_bytes = rope_elems * 2
        elif self.k_rope_mode == "q8":
            k_rope_bytes = rope_elems * 1 + (rope_elems // self.group_size) * 2 * scale_b
        else:
            k_rope_bytes = rope_elems * 4

        if self.c_kv_bits is not None:
            c_kv_bytes = (self.c_kv_dim * self.c_kv_bits) // 8 + (self.c_kv_dim // self.group_size) * 2 * scale_b
        else:
            c_kv_bytes = self.c_kv_dim * 4

        inv_rms_bytes = self.num_kv_heads * (4 if (self.k_rope_mode == "fp32" and self.c_kv_bits is None) else 2)
        return int(k_rope_bytes + c_kv_bytes + inv_rms_bytes)

    def actual_fa_cache_bytes(self, layer_idx: int) -> int:
        """Measure actual allocated tensor bytes in a Full-Attention layer slot."""
        slot = self._fa_slots[layer_idx]
        total = 0
        for tensor in (
            slot.k_rope_fp16,
            slot.k_rope_q,
            slot.k_rope_scales,
            slot.k_rope_biases,
            slot.c_kv_fp,
            slot.c_kv_q,
            slot.c_kv_scales,
            slot.c_kv_biases,
            slot.inv_rms_k,
        ):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def layer_seq_len(self, layer_idx: int) -> int:
        return self._fa_slots[layer_idx].seq_len


# ---------------------------------------------------------------------------
# 5. Apple Silicon UMA Memory & Decode Bandwidth Estimator (Section 4.1-4.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AppleSiliconSpec:
    name: str
    ram_gb: int
    bw_gbs: float
    eta_low: float
    eta_high: float
    apple_gen: str  # "m1_m2" | "m3_m4"
    is_ultra: bool = False


@dataclass(frozen=True)
class AppleMLXWeightProfile:
    name: str
    total_weights_gb: float
    active_weights_gb: float
    embed_gb: float
    description: str


APPLE_SILICON_SPECS: dict[str, AppleSiliconSpec] = {
    "m3_pro_18gb": AppleSiliconSpec("MBP M3 Pro 18 GB", 18, 150.0, 0.75, 0.85, "m3_m4"),
    "m4_pro_24gb": AppleSiliconSpec("MBP M4 Pro 24 GB", 24, 273.0, 0.75, 0.85, "m3_m4"),
    "m4_pro_48gb": AppleSiliconSpec("MBP M4 Pro 48 GB", 48, 273.0, 0.75, 0.85, "m3_m4"),
    "m3_max_36gb": AppleSiliconSpec("MBP M3 Max 36 GB", 36, 300.0, 0.75, 0.85, "m3_m4"),
    "m4_max_36gb": AppleSiliconSpec("MBP M4 Max 36 GB", 36, 410.0, 0.75, 0.85, "m3_m4"),
    "m2_m3_max_64gb": AppleSiliconSpec("MBP/Studio M2/M3 Max 64 GB", 64, 400.0, 0.75, 0.85, "m1_m2"),
    "m4_max_48gb": AppleSiliconSpec("MBP/Studio M4 Max 48 GB", 48, 546.0, 0.75, 0.85, "m3_m4"),
    "m4_max_64gb": AppleSiliconSpec("MBP/Studio M4 Max 64 GB", 64, 546.0, 0.75, 0.85, "m3_m4"),
    "m4_max_128gb": AppleSiliconSpec("MBP/Studio M4 Max 128 GB", 128, 546.0, 0.75, 0.85, "m3_m4"),
    "m2_ultra_128gb": AppleSiliconSpec("Mac Studio M2 Ultra 128 GB", 128, 800.0, 0.72, 0.80, "m1_m2", True),
    "m2_ultra_192gb": AppleSiliconSpec("Mac Studio M2 Ultra 192 GB", 192, 800.0, 0.72, 0.80, "m1_m2", True),
    "m3_ultra_256gb": AppleSiliconSpec("Mac Studio M3 Ultra 256 GB", 256, 819.0, 0.72, 0.80, "m3_m4", True),
    "m3_ultra_512gb": AppleSiliconSpec("Mac Studio M3 Ultra 512 GB", 512, 819.0, 0.72, 0.80, "m3_m4", True),
}

APPLE_MLX_WEIGHT_PROFILES: dict[str, AppleMLXWeightProfile] = {
    "apple_mlx_compact": AppleMLXWeightProfile(
        name="apple_mlx_compact",
        total_weights_gb=12.87,
        active_weights_gb=11.84,
        embed_gb=1.03,
        description="Z1 FP32/FP16/8b-g64, Z2 4b-g128 + L63 8b-g64, Z3 4x4b + 30x3b + 30x2b+SVD32, Z4 6b-g64",
    ),
    "apple_mlx_balanced": AppleMLXWeightProfile(
        name="apple_mlx_balanced",
        total_weights_gb=16.60,
        active_weights_gb=15.25,
        embed_gb=1.35,
        description="Z1 protected, Z2/Z3 4b-g64 + L63 8b-g64, Z4 8b-g64",
    ),
    "apple_mlx_hq": AppleMLXWeightProfile(
        name="apple_mlx_hq",
        total_weights_gb=22.74,
        active_weights_gb=21.39,
        embed_gb=1.35,
        description="Z1 FP32/FP16, Z2/Z3 6b-g64, Z4 8b-g64",
    ),
    "apple_mlx_q8": AppleMLXWeightProfile(
        name="apple_mlx_q8",
        total_weights_gb=28.75,
        active_weights_gb=27.40,
        embed_gb=1.35,
        description="Z1 FP32/FP16, Z2/Z3/Z4 8b-g64 (near-lossless vs BF16)",
    ),
}

GDN_STATE_MEM_GB: float = 0.157  # 144.0 MiB S_fp32 + 5.9 MiB conv1d ring
GDN_STATE_TRAFFIC_GB: float = 0.302  # 1 read + 1 write per token in 1-pass fused Metal kernel
METAL_RUNTIME_SCRATCH_GB: float = 0.90


@dataclass(frozen=True)
class AppleSiliconProfileEstimate:
    hardware: str
    quant_profile: str
    context_len: int
    k_rope_mode: str
    c_kv_dim: int
    swa_enabled: bool
    bytes_per_tok_per_fa_layer: int
    kv_bytes_per_tok_full: int
    weights_gb: float
    gdn_state_gb: float
    runtime_scratch_gb: float
    kv_mem_gb: float
    total_mem_gb: float
    wired_limit_default_gb: float
    wired_limit_sysctl_gb: float
    fits_default_wired: bool
    fits_sysctl_wired: bool
    traffic_per_tok_gb: float
    tok_s_low: float
    tok_s_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware,
            "quant_profile": self.quant_profile,
            "context_len": self.context_len,
            "k_rope_mode": self.k_rope_mode,
            "c_kv_dim": self.c_kv_dim,
            "swa_enabled": self.swa_enabled,
            "bytes_per_tok_per_fa_layer": self.bytes_per_tok_per_fa_layer,
            "kv_bytes_per_tok_full": self.kv_bytes_per_tok_full,
            "weights_gb": round(self.weights_gb, 3),
            "gdn_state_gb": round(self.gdn_state_gb, 3),
            "runtime_scratch_gb": round(self.runtime_scratch_gb, 3),
            "kv_mem_gb": round(self.kv_mem_gb, 3),
            "total_mem_gb": round(self.total_mem_gb, 3),
            "wired_limit_default_gb": round(self.wired_limit_default_gb, 2),
            "wired_limit_sysctl_gb": round(self.wired_limit_sysctl_gb, 2),
            "fits_default_wired": self.fits_default_wired,
            "fits_sysctl_wired": self.fits_sysctl_wired,
            "traffic_per_tok_gb": round(self.traffic_per_tok_gb, 3),
            "tok_s_low": round(self.tok_s_low, 2),
            "tok_s_high": round(self.tok_s_high, 2),
        }


def estimate_apple_silicon_profile(
    hardware: str,
    quant_profile: str = "apple_mlx_balanced",
    *,
    context_len: int = 32_768,
    k_rope_mode: str = "fp16",
    c_kv_dim: int = 512,
    num_fa_layers: int = 16,
    swa_enabled: bool = False,
    num_swa_layers: int = 4,
    swa_window: int = 2048,
) -> AppleSiliconProfileEstimate:
    """Estimate UMA memory footprint, wired-limit fit, and decode ``tok/s`` on Apple Silicon.

    Matches Section 4.1-4.2 of ``docs/apple_metal_optimizacion.md`` for Qwen3.8-27B (``B=1``).
    """
    if hardware not in APPLE_SILICON_SPECS:
        raise ValueError(f"Unknown hardware={hardware!r}; valid: {sorted(APPLE_SILICON_SPECS)}")
    if quant_profile not in APPLE_MLX_WEIGHT_PROFILES:
        raise ValueError(f"Unknown quant_profile={quant_profile!r}; valid: {sorted(APPLE_MLX_WEIGHT_PROFILES)}")

    hw = APPLE_SILICON_SPECS[hardware]
    wp = APPLE_MLX_WEIGHT_PROFILES[quant_profile]

    # Exact byte/token/layer from SolitonHybridCache formula.
    tmp_cache = SolitonHybridCache(
        num_layers=64,
        c_kv_dim=c_kv_dim,
        k_rope_mode=k_rope_mode,
        c_kv_bits=4,
        group_size=64,
    )
    b_per_fa_layer = tmp_cache.bytes_per_token_per_fa_layer()
    kv_bytes_full = num_fa_layers * b_per_fa_layer

    if swa_enabled and num_swa_layers > 0:
        global_layers = num_fa_layers - num_swa_layers
        kv_total_bytes = (
            global_layers * context_len + num_swa_layers * min(context_len, swa_window)
        ) * b_per_fa_layer
    else:
        kv_total_bytes = kv_bytes_full * context_len

    kv_mem_gb = kv_total_bytes / 1e9
    total_mem_gb = wp.total_weights_gb + GDN_STATE_MEM_GB + METAL_RUNTIME_SCRATCH_GB + kv_mem_gb

    wired_def = 0.75 * hw.ram_gb
    wired_sys = 0.85 * hw.ram_gb

    traffic_per_tok_gb = wp.active_weights_gb + GDN_STATE_TRAFFIC_GB + kv_mem_gb
    tok_s_low = (hw.eta_low * hw.bw_gbs) / traffic_per_tok_gb
    tok_s_high = (hw.eta_high * hw.bw_gbs) / traffic_per_tok_gb

    return AppleSiliconProfileEstimate(
        hardware=hardware,
        quant_profile=quant_profile,
        context_len=context_len,
        k_rope_mode=k_rope_mode,
        c_kv_dim=c_kv_dim,
        swa_enabled=swa_enabled,
        bytes_per_tok_per_fa_layer=b_per_fa_layer,
        kv_bytes_per_tok_full=kv_bytes_full,
        weights_gb=wp.total_weights_gb,
        gdn_state_gb=GDN_STATE_MEM_GB,
        runtime_scratch_gb=METAL_RUNTIME_SCRATCH_GB,
        kv_mem_gb=kv_mem_gb,
        total_mem_gb=total_mem_gb,
        wired_limit_default_gb=wired_def,
        wired_limit_sysctl_gb=wired_sys,
        fits_default_wired=total_mem_gb <= wired_def,
        fits_sysctl_wired=total_mem_gb <= wired_sys,
        traffic_per_tok_gb=traffic_per_tok_gb,
        tok_s_low=tok_s_low,
        tok_s_high=tok_s_high,
    )


__all__ = [
    "APPLE_MLX_WEIGHT_PROFILES",
    "APPLE_SILICON_SPECS",
    "AppleMLXWeightProfile",
    "AppleSiliconProfileEstimate",
    "AppleSiliconSpec",
    "GDN_STATE_MEM_GB",
    "GDN_STATE_TRAFFIC_GB",
    "METAL_RUNTIME_SCRATCH_GB",
    "SolitonHybridCache",
    "VALID_AFFINE_BITS",
    "absorbed_decode_reference",
    "affine_dequantize_uint32",
    "affine_quantize_uint32",
    "estimate_apple_silicon_profile",
    "fwht_64",
    "fwht_block",
]
