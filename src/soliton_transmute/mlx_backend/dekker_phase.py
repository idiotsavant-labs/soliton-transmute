"""Exact IEEE-754 Dekker double-float (FP32x2) SO(2) phase arithmetic for Metal / MLX.

Metal Shading Language (MSL) has no hardware FP64 (``double``) type on Apple Silicon GPUs.
To preserve the Solitonic-GDN ``SO(2)^{d_k/2}`` zero-drift guarantee (< 1e-11 rad error
over 1,000,000+ tokens) without FP64, each phase angle is stored as an unevaluated pair
``(hi, lo)`` of IEEE-754 binary32 floats (48 bits of effective significand) and reduced
modulo ``2*pi`` using the exact 3-float decomposition:

    TWO_PI_HI  =  6.2831854820251465f       (0x40c90fdb)
    TWO_PI_LO  = -1.7484555314695172e-7f    (0xb43bbd2e)
    TWO_PI_REM = -7.105427357601002e-15f    (0xa8000000, exact -2^-47)

where ``float64(TWO_PI_HI) + float64(TWO_PI_LO) + float64(TWO_PI_REM) == 2.0 * math.pi``
with 0 ULP error against IEEE-754 binary64.

All operations accept either ``numpy.ndarray`` (``np.float32``) or ``torch.Tensor``
(``torch.float32``) and execute strictly in pure FP32 arithmetic.
"""

from __future__ import annotations

import math
from typing import TypeVar, overload

import numpy as np
import torch

ArrayLikeF32 = TypeVar("ArrayLikeF32", np.ndarray, torch.Tensor)
DoubleFloat = tuple[ArrayLikeF32, ArrayLikeF32]

# Exact IEEE-754 binary32 decomposition of 2*pi matching docs/apple_metal_optimizacion.md.
# Sum in FP64 equals 2.0 * math.pi to 0.0 ULP.
TWO_PI_HI: float = float(np.float32(2.0 * math.pi))  # 6.2831854820251465
TWO_PI_LO: float = float(np.float32(2.0 * math.pi - TWO_PI_HI))  # -1.7484555314695172e-7
TWO_PI_REM: float = float(np.float32(2.0 * math.pi - TWO_PI_HI - TWO_PI_LO))  # -7.105427357601002e-15
INV_TWO_PI_F32: float = float(np.float32(1.0 / (2.0 * math.pi)))

# Veltkamp split constant for IEEE-754 binary32 (p = 24, ceil(p/2) = 12 -> 2^12 + 1 = 4097).
VELTKAMP_SPLIT_F32: float = 4097.0


def _is_torch(x: np.ndarray | torch.Tensor) -> bool:
    return isinstance(x, torch.Tensor)


def _as_f32(x: np.ndarray | torch.Tensor | float, ref: np.ndarray | torch.Tensor | None = None):
    if ref is not None and _is_torch(ref):
        if isinstance(x, torch.Tensor):
            return x.to(device=ref.device, dtype=torch.float32)
        return torch.tensor(x, device=ref.device, dtype=torch.float32)
    if isinstance(x, torch.Tensor):
        return x.to(dtype=torch.float32)
    return np.asarray(x, dtype=np.float32)


def _scalar_f32(val: float, ref: np.ndarray | torch.Tensor):
    if _is_torch(ref):
        return torch.tensor(val, device=ref.device, dtype=torch.float32)
    return np.float32(val)


def _floor_f32(x: ArrayLikeF32) -> ArrayLikeF32:
    if _is_torch(x):
        return torch.floor(x)  # type: ignore[return-value]
    return np.floor(x, dtype=np.float32)  # type: ignore[return-value]


def _where_f32(cond, a: ArrayLikeF32, b: ArrayLikeF32) -> ArrayLikeF32:
    if _is_torch(a):
        return torch.where(cond, a, b)  # type: ignore[return-value]
    return np.where(cond, a, b).astype(np.float32, copy=False)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 1. Error-Free Transformations (Pure IEEE-754 FP32)
# ---------------------------------------------------------------------------


def two_sum(a: ArrayLikeF32, b: ArrayLikeF32) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Knuth's error-free 6-flop transformation ``a + b = s + e`` in pure FP32.

    Exact without magnitude ordering assumptions (``|a| >= |b|`` not required).
    """
    af = _as_f32(a)
    bf = _as_f32(b, ref=af)
    s = af + bf
    v = s - af
    e = (af - (s - v)) + (bf - v)
    return s, e


def quick_two_sum(a: ArrayLikeF32, b: ArrayLikeF32) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Dekker's 3-flop error-free transformation ``a + b = s + e`` assuming ``|a| >= |b|``."""
    af = _as_f32(a)
    bf = _as_f32(b, ref=af)
    s = af + bf
    e = bf - (s - af)
    return s, e


def veltkamp_split(a: ArrayLikeF32) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Veltkamp split of binary32 ``a`` into exact 12-bit parts ``a = a_hi + a_lo``."""
    af = _as_f32(a)
    split = _scalar_f32(VELTKAMP_SPLIT_F32, af)
    c = split * af
    a_hi = c - (c - af)
    a_lo = af - a_hi
    return a_hi, a_lo


def two_prod_fma(a: ArrayLikeF32, b: ArrayLikeF32) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Error-free product ``a * b = p + e`` in pure FP32 via Veltkamp split (FMA-exact).

    Produces the bit-exact IEEE-754 binary32 rounding error ``e = fma(a, b, -p)`` on
    every CPU (NumPy and PyTorch) without requiring a Python-level FMA intrinsic,
    matching Metal's single-instruction ``fma(a, b, -p)`` to 0 ULP.
    """
    af = _as_f32(a)
    bf = _as_f32(b, ref=af)
    p = af * bf
    a_hi, a_lo = veltkamp_split(af)
    b_hi, b_lo = veltkamp_split(bf)
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


# ---------------------------------------------------------------------------
# 2. Double-Float Arithmetic: dd_add, dd_sub, dd_mul, dd_mod_2pi
# ---------------------------------------------------------------------------


def dd_add(
    a: tuple[ArrayLikeF32, ArrayLikeF32],
    b: tuple[ArrayLikeF32, ArrayLikeF32],
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Accurate IEEE-754 double-float addition ``a + b`` (Bailey/Priest, 48-bit precision)."""
    a_hi, a_lo = _as_f32(a[0]), _as_f32(a[1])
    b_hi, b_lo = _as_f32(b[0], ref=a_hi), _as_f32(b[1], ref=a_hi)
    s1, s2 = two_sum(a_hi, b_hi)
    t1, t2 = two_sum(a_lo, b_lo)
    c = s2 + t1
    v_hi, v_lo = quick_two_sum(s1, c)
    w = t2 + v_lo
    return quick_two_sum(v_hi, w)


def dd_sub(
    a: tuple[ArrayLikeF32, ArrayLikeF32],
    b: tuple[ArrayLikeF32, ArrayLikeF32],
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Accurate IEEE-754 double-float subtraction ``a - b``."""
    a_hi, a_lo = _as_f32(a[0]), _as_f32(a[1])
    b_hi, b_lo = _as_f32(b[0], ref=a_hi), _as_f32(b[1], ref=a_hi)
    return dd_add((a_hi, a_lo), (-b_hi, -b_lo))


def dd_mul(
    a: tuple[ArrayLikeF32, ArrayLikeF32],
    b: tuple[ArrayLikeF32, ArrayLikeF32],
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Accurate IEEE-754 double-float multiplication ``a * b`` using ``two_prod_fma``."""
    a_hi, a_lo = _as_f32(a[0]), _as_f32(a[1])
    b_hi, b_lo = _as_f32(b[0], ref=a_hi), _as_f32(b[1], ref=a_hi)
    p_hi, p_lo = two_prod_fma(a_hi, b_hi)
    p_lo = p_lo + (a_hi * b_lo + a_lo * b_hi)
    return quick_two_sum(p_hi, p_lo)


def dd_mod_2pi(
    x: tuple[ArrayLikeF32, ArrayLikeF32],
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Exact double-float reduction ``x mod 2*pi`` into ``[0, 2*pi)`` in pure FP32.

    Uses ``TWO_PI_HI``, ``TWO_PI_LO``, and ``TWO_PI_REM`` so the subtracted multiple
    ``k * 2*pi`` has 0 ULP constant error against IEEE-754 FP64 ``2*pi``, preventing
    systematic wrap drift over 1,000,000+ steps.
    """
    x_hi, x_lo = _as_f32(x[0]), _as_f32(x[1])
    tp_hi = _scalar_f32(TWO_PI_HI, x_hi)
    tp_lo = _scalar_f32(TWO_PI_LO, x_hi)
    tp_rem = _scalar_f32(TWO_PI_REM, x_hi)
    inv_tp = _scalar_f32(INV_TWO_PI_F32, x_hi)
    zero = _scalar_f32(0.0, x_hi)

    # Integer wrap quotient k = floor(x_hi / (2*pi)) in FP32.
    k = _floor_f32(x_hi * inv_tp)

    # Subtract k * (TWO_PI_HI + TWO_PI_LO + TWO_PI_REM) in double-float.
    p_hi, p_lo = two_prod_fma(k, tp_hi)
    q_hi, q_lo = two_prod_fma(k, tp_lo)
    r_hi, r_lo = dd_sub((x_hi, x_lo), (p_hi, p_lo))
    r_hi, r_lo = dd_sub((r_hi, r_lo), (q_hi, q_lo))
    r_hi, r_lo = dd_sub((r_hi, r_lo), (k * tp_rem, zero))

    # Boundary normalization into [0, 2*pi) (at most 1 correction in each direction).
    neg = (r_hi < zero) | ((r_hi == zero) & (r_lo < zero))
    r_plus_hi, r_plus_lo = dd_add((r_hi, r_lo), (tp_hi, tp_lo))
    r_plus_hi, r_plus_lo = dd_add((r_plus_hi, r_plus_lo), (tp_rem, zero))
    r_hi = _where_f32(neg, r_plus_hi, r_hi)
    r_lo = _where_f32(neg, r_plus_lo, r_lo)

    ge_2pi = (r_hi > tp_hi) | ((r_hi == tp_hi) & (r_lo >= tp_lo))
    r_minus_hi, r_minus_lo = dd_sub((r_hi, r_lo), (tp_hi, tp_lo))
    r_minus_hi, r_minus_lo = dd_sub((r_minus_hi, r_minus_lo), (tp_rem, zero))
    r_hi = _where_f32(ge_2pi, r_minus_hi, r_hi)
    r_lo = _where_f32(ge_2pi, r_minus_lo, r_lo)

    # Guard against negative -0.0 or microscopic undershoot after upper wrap.
    neg2 = (r_hi < zero) | ((r_hi == zero) & (r_lo < zero))
    r_hi = _where_f32(neg2, zero, r_hi)
    r_lo = _where_f32(neg2, zero, r_lo)
    return r_hi, r_lo


# ---------------------------------------------------------------------------
# 3. Single-Step & Vectorized SO(2) Phase Accumulators
# ---------------------------------------------------------------------------


def dekker_so2_phase_step(
    phase_hi: ArrayLikeF32,
    phase_lo: ArrayLikeF32,
    dtheta_f32: ArrayLikeF32,
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Single-token decode SO(2) phase update ``(phase + dtheta) mod 2*pi`` in FP32x2.

    Mirrors ``gdnet_soliton_dekker_fp64.metal`` 1:1.
    """
    p_hi = _as_f32(phase_hi)
    p_lo = _as_f32(phase_lo, ref=p_hi)
    dt = _as_f32(dtheta_f32, ref=p_hi)
    zero = _scalar_f32(0.0, p_hi)
    s_hi, s_lo = dd_add((p_hi, p_lo), (dt, zero))
    return dd_mod_2pi((s_hi, s_lo))


def _hillis_steele_dd_scan(
    hi: ArrayLikeF32,
    lo: ArrayLikeF32,
    *,
    wrap_each_step: bool = False,
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Vectorized inclusive parallel prefix sum in double-float along the last axis.

    Requires ``O(log2(L))`` vectorized passes (e.g. 10 passes for ``L = 1024``).
    """
    length = hi.shape[-1]
    if length <= 1:
        return dd_mod_2pi((hi, lo)) if wrap_each_step else (hi, lo)

    is_t = _is_torch(hi)
    cur_hi = hi.clone() if is_t else hi.copy()
    cur_lo = lo.clone() if is_t else lo.copy()
    offset = 1
    while offset < length:
        if is_t:
            add_hi, add_lo = dd_add(
                (cur_hi[..., offset:], cur_lo[..., offset:]),
                (cur_hi[..., :-offset], cur_lo[..., :-offset]),
            )
            if wrap_each_step:
                add_hi, add_lo = dd_mod_2pi((add_hi, add_lo))
            cur_hi = torch.cat((cur_hi[..., :offset], add_hi), dim=-1)
            cur_lo = torch.cat((cur_lo[..., :offset], add_lo), dim=-1)
        else:
            add_hi, add_lo = dd_add(
                (cur_hi[..., offset:], cur_lo[..., offset:]),
                (cur_hi[..., :-offset], cur_lo[..., :-offset]),
            )
            if wrap_each_step:
                add_hi, add_lo = dd_mod_2pi((add_hi, add_lo))
            nxt_hi = cur_hi.copy()
            nxt_lo = cur_lo.copy()
            nxt_hi[..., offset:] = add_hi
            nxt_lo[..., offset:] = add_lo
            cur_hi, cur_lo = nxt_hi, nxt_lo
        offset <<= 1
    return cur_hi, cur_lo


@overload
def dekker_so2_phase_accumulate(
    dtheta_f32: np.ndarray,
    *,
    init_phase: tuple[np.ndarray, np.ndarray] | None = None,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def dekker_so2_phase_accumulate(
    dtheta_f32: torch.Tensor,
    *,
    init_phase: tuple[torch.Tensor, torch.Tensor] | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def dekker_so2_phase_accumulate(
    dtheta_f32: ArrayLikeF32,
    *,
    init_phase: tuple[ArrayLikeF32, ArrayLikeF32] | None = None,
    chunk_size: int = 1024,
) -> tuple[ArrayLikeF32, ArrayLikeF32]:
    """Vectorized chunked parallel prefix-sum SO(2) phase accumulator in pure FP32.

    Accumulates ``dtheta_f32`` along the last axis ``T`` with exact ``mod 2*pi`` wrapping
    using Dekker double-float arithmetic. Runs in ``O(log2(chunk_size) + log2(T/chunk_size))``
    vectorized passes (~20 passes for ``T = 1,000,000``) while maintaining ``< 1e-11`` rad
    drift against FP64 over 1,000,000 tokens.

    Args:
        dtheta_f32: FP32 phase increments of shape ``(..., T)``.
        init_phase: Optional initial ``(hi, lo)`` of shape ``(...,)`` in FP32.
        chunk_size: Parallel tile size along ``T`` (default 1024).

    Returns:
        ``(phase_hi, phase_lo)`` of shape ``(..., T)`` in FP32 wrapped to ``[0, 2*pi)``.
    """
    dt = _as_f32(dtheta_f32)
    is_t = _is_torch(dt)
    orig_shape = dt.shape
    seq_len = orig_shape[-1]
    lead_shape = orig_shape[:-1]

    if seq_len == 0:
        if is_t:
            empty = torch.empty_like(dt, dtype=torch.float32)
            return empty, empty.clone()
        empty_np = np.empty_like(dt, dtype=np.float32)
        return empty_np, empty_np.copy()

    c = max(1, min(int(chunk_size), seq_len))
    n_chunks = (seq_len + c - 1) // c
    padded_len = n_chunks * c
    pad = padded_len - seq_len

    if pad > 0:
        if is_t:
            zeros_pad = torch.zeros(lead_shape + (pad,), device=dt.device, dtype=torch.float32)
            dt_pad = torch.cat((dt, zeros_pad), dim=-1)
        else:
            zeros_pad = np.zeros(lead_shape + (pad,), dtype=np.float32)
            dt_pad = np.concatenate((dt, zeros_pad), axis=-1)
    else:
        dt_pad = dt

    # Reshape to (..., n_chunks, c) and run intra-chunk double-float scan.
    dt_chunks = dt_pad.reshape(lead_shape + (n_chunks, c))
    lo_zeros = torch.zeros_like(dt_chunks) if is_t else np.zeros_like(dt_chunks, dtype=np.float32)
    intra_hi, intra_lo = _hillis_steele_dd_scan(dt_chunks, lo_zeros, wrap_each_step=False)

    # Extract per-chunk totals, wrap mod 2*pi, and scan across chunks.
    chunk_tot_hi = intra_hi[..., -1]
    chunk_tot_lo = intra_lo[..., -1]
    chunk_tot_hi, chunk_tot_lo = dd_mod_2pi((chunk_tot_hi, chunk_tot_lo))

    if n_chunks > 1:
        inter_hi, inter_lo = _hillis_steele_dd_scan(chunk_tot_hi, chunk_tot_lo, wrap_each_step=True)
        # Exclusive chunk offsets: [0, inter[0], ..., inter[n_chunks-2]]
        if is_t:
            z0 = torch.zeros(lead_shape + (1,), device=dt.device, dtype=torch.float32)
            off_hi = torch.cat((z0, inter_hi[..., :-1]), dim=-1)
            off_lo = torch.cat((z0, inter_lo[..., :-1]), dim=-1)
        else:
            z0 = np.zeros(lead_shape + (1,), dtype=np.float32)
            off_hi = np.concatenate((z0, inter_hi[..., :-1]), axis=-1)
            off_lo = np.concatenate((z0, inter_lo[..., :-1]), axis=-1)
    else:
        if is_t:
            off_hi = torch.zeros(lead_shape + (1,), device=dt.device, dtype=torch.float32)
            off_lo = torch.zeros_like(off_hi)
        else:
            off_hi = np.zeros(lead_shape + (1,), dtype=np.float32)
            off_lo = np.zeros_like(off_hi)

    if init_phase is not None:
        i_hi = _as_f32(init_phase[0], ref=dt)[..., None]
        i_lo = _as_f32(init_phase[1], ref=dt)[..., None]
        off_hi, off_lo = dd_add((off_hi, off_lo), (i_hi, i_lo))
        off_hi, off_lo = dd_mod_2pi((off_hi, off_lo))

    # Broadcast chunk offsets into every token in the chunk and wrap mod 2*pi.
    tot_hi, tot_lo = dd_add((intra_hi, intra_lo), (off_hi[..., None], off_lo[..., None]))
    tot_hi, tot_lo = dd_mod_2pi((tot_hi, tot_lo))

    out_hi = tot_hi.reshape(lead_shape + (padded_len,))[..., :seq_len]
    out_lo = tot_lo.reshape(lead_shape + (padded_len,))[..., :seq_len]
    if is_t:
        return out_hi.contiguous(), out_lo.contiguous()
    return np.ascontiguousarray(out_hi, dtype=np.float32), np.ascontiguousarray(out_lo, dtype=np.float32)


__all__ = [
    "INV_TWO_PI_F32",
    "TWO_PI_HI",
    "TWO_PI_LO",
    "TWO_PI_REM",
    "VELTKAMP_SPLIT_F32",
    "dd_add",
    "dd_mod_2pi",
    "dd_mul",
    "dd_sub",
    "dekker_so2_phase_accumulate",
    "dekker_so2_phase_step",
    "quick_two_sum",
    "two_prod_fma",
    "two_sum",
    "veltkamp_split",
]
