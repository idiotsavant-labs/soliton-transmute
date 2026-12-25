"""Solitonic spectral/lattice quantizers, PESQ RoPE splitter, and Factorized Cayley-SpinQuant.

Implements the numerical linear algebra primitives from ``arq_sinergica.md`` (Sections 5.1,
5.3.1, 5.3.2, 5.3.4, A.1.2, A.2.1, A.2.2):

1. **Bound-State Top-r SVD FP16 + E8P 2-bit Bulk (``2.38 bpw``):**
   Computes Cholesky ``L_x L_x^T = cov_x + lambda * I``, extracts the top-``r`` singular
   modes of ``W @ L_x`` into Frobenius-balanced FP16 factors ``(B_r, A_r)``
   (``||B_r||_F == ||A_r||_F``), and quantizes the Hadamard-rotated residual
   ``(W - B_r A_r) Q`` with the exact 256-entry 8D E8P magnitude codebook
   (values in ``{0, 0.5, 1.0, 1.5, 2.5}``, 4 KB in FP16) + 8 sign bits, ``group_size=64``.
2. **Lloyd-Max 3-bit (``W3_LLOYD_G64``, ``3.25 bpw``):**
   Optimal 8-level Gaussian scalar quantizer with group size 64 and alternating scale fit.
3. **PESQ (*Phase-Envelope Split Quantization*) RoPE W8 Splitter:**
   Splits Full-Attention ``q_proj``, ``k_proj``, ``v_proj`` into ``w_qk_rope``
   (``[num_q*64 + num_kv*64, D]`` = ``[1792, 5120]`` for Qwen3.8-27B) in ``W8_SYM_PC``
   and ``w_qkvg_nope`` (``[12544, 5120]``) in ``W4_SYM_G64``, plus the block-diagonal
   ``R_KV = H_64 (+) (I_3 (x) H_64)`` orthogonal KV rotation.
4. **Factorized Cayley-SpinQuant:**
   Optimizes ``R_M in SO(M)`` (``M=20``, 400 params for ``D=5120 = 20*256``) via exact
   Cayley orthogonal retraction minimizing kurtosis of ``x @ (R_M (x) H_B)``, guaranteeing
   ``||R_M^T R_M - I||_F < 1e-6`` and ``det(R_M) == +1``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch

# Exact 8-level Lloyd-Max centroids for standard Gaussian N(0, 1) (Max, 1960).
# Theoretical MSE = 0.03454 (SNR = 14.62 dB).
LLOYD_MAX_3BIT_CENTROIDS: tuple[float, ...] = (
    -2.1519927,
    -1.3439093,
    -0.7560052,
    -0.2450942,
    0.2450942,
    0.7560052,
    1.3439093,
    2.1519927,
)

# Decision boundaries (midpoints between adjacent Lloyd-Max centroids).
LLOYD_MAX_3BIT_BOUNDARIES: tuple[float, ...] = (
    -1.7479510,
    -1.0499573,
    -0.5005497,
    0.0,
    0.5005497,
    1.0499573,
    1.7479510,
)

E8P_ALLOWED_MAGNITUDES: frozenset[float] = frozenset({0.0, 0.5, 1.0, 1.5, 2.5})


def build_e8p_abs_codebook(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build the exact 256-entry 8D E8P magnitude codebook (4 KB in FP16).

    Every row is an 8D E8 lattice magnitude shell with coordinates strictly in
    ``{0.0, 0.5, 1.0, 1.5, 2.5}``:
      - ``1``   pattern  : ``(0^8)``                  (norm^2 = 0)
      - ``28``  patterns : ``(1^2, 0^6)``             (norm^2 = 2, E8 integer roots)
      - ``1``   pattern  : ``(0.5^8)``                (norm^2 = 2, E8 half-int roots)
      - ``8``   patterns : ``(1.5, 0.5^7)``           (norm^2 = 4)
      - ``28``  patterns : ``(1.5^2, 0.5^6)``         (norm^2 = 6)
      - ``56``  patterns : ``(1.5^3, 0.5^5)``         (norm^2 = 8)
      - ``8``   patterns : ``(2.5, 0.5^7)``           (norm^2 = 8)
      - ``70``  patterns : ``(1.5^4, 0.5^4)``         (norm^2 = 10)
      - ``56``  patterns : ``(2.5, 1.5, 0.5^6)``      (norm^2 = 10)
    Total: ``1 + 28 + 1 + 8 + 28 + 56 + 8 + 70 + 56 = 256`` exact entries.
    """
    rows: list[tuple[float, ...]] = []

    # 1. Integer shells in {0.0, 1.0}
    rows.append((0.0,) * 8)
    for idxs in itertools.combinations(range(8), 2):
        v = [0.0] * 8
        for i in idxs:
            v[i] = 1.0
        rows.append(tuple(v))

    # 2. Half-integer shells in {0.5, 1.5, 2.5}
    rows.append((0.5,) * 8)
    for k in (1, 2, 3, 4):
        for idxs in itertools.combinations(range(8), k):
            v = [0.5] * 8
            for i in idxs:
                v[i] = 1.5
            rows.append(tuple(v))
    for i in range(8):
        v = [0.5] * 8
        v[i] = 2.5
        rows.append(tuple(v))
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            v = [0.5] * 8
            v[i] = 2.5
            v[j] = 1.5
            rows.append(tuple(v))

    assert len(rows) == 256, f"Expected 256 E8P codebook entries, got {len(rows)}"
    return torch.tensor(rows, dtype=dtype)


_E8P_CODEBOOK_FP32 = build_e8p_abs_codebook(torch.float32)


def _largest_pow2_divisor(n: int, max_block: int = 256) -> int:
    b = 1
    while (b * 2) <= max_block and n % (b * 2) == 0:
        b *= 2
    return b


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power of 2).

    Strictly orthogonal: ``fwht(fwht(x)) == x`` and ``||fwht(x)||_2 == ||x||_2``.
    """
    n = x.shape[-1]
    if n == 1:
        return x.clone()
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"fwht requires power-of-2 last dim, got {n}")

    orig_shape = x.shape
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        h *= 2
    y = y * (1.0 / math.sqrt(float(n)))
    return y.reshape(orig_shape)


def apply_block_hadamard(x: torch.Tensor, block_size: int | None = None) -> tuple[torch.Tensor, int]:
    """Apply normalized blockwise Walsh-Hadamard transform ``I_m (x) H_b`` along last dim."""
    dim = x.shape[-1]
    b = _largest_pow2_divisor(dim, max_block=256) if block_size is None else block_size
    if dim % b != 0 or (b & (b - 1)) != 0:
        raise ValueError(f"block_size={b} must be a power of 2 dividing dim={dim}")
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], dim // b, b)
    y = fwht(y)
    return y.reshape(orig_shape), b


# ---------------------------------------------------------------------------
# 1. Bound-State Top-r SVD FP16 + E8P 2-bit Bulk (2.38 bpw)
# ---------------------------------------------------------------------------


@dataclass
class BoundStateE8SVDResult:
    """Quantized representation of ``W = B_r A_r (FP16) + E8P_2bit((W - B_r A_r) Q)``."""

    b_r: torch.Tensor | None  # [out, r] float16
    a_r: torch.Tensor | None  # [r, in] float16
    cb_idx: torch.Tensor  # [out, in // 8] uint8
    sign_bits: torch.Tensor  # [out, in // 8] uint8
    scales: torch.Tensor  # [out, in // group_size] float16
    rank: int
    group_size: int
    hadamard_block: int
    use_hadamard: bool
    bpw: float
    mse: float
    snr_db: float


def _pack_sign_bits(signs_pos: torch.Tensor) -> torch.Tensor:
    """Pack boolean ``[..., 8]`` (True for ``>= 0``) into ``uint8`` bitmask."""
    weights = (1 << torch.arange(8, device=signs_pos.device, dtype=torch.int32))
    packed = (signs_pos.to(torch.int32) * weights).sum(dim=-1)
    return packed.to(torch.uint8)


def _unpack_sign_bits(sign_bits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack ``uint8`` bitmask into ``[..., 8]`` tensor of ``{+1.0, -1.0}``."""
    shifts = torch.arange(8, device=sign_bits.device, dtype=torch.int32)
    bits = (sign_bits.to(torch.int32).unsqueeze(-1) >> shifts) & 1
    return torch.where(bits == 1, torch.ones((), dtype=dtype, device=sign_bits.device), -torch.ones((), dtype=dtype, device=sign_bits.device))


def _nearest_e8p_indices_chunked(
    flat_abs: torch.Tensor,
    s_vec: torch.Tensor,
    cb: torch.Tensor,
    cb_norm_sq: torch.Tensor,
    *,
    chunk_vecs: int = 262_144,
) -> torch.Tensor:
    """Memory-bounded exact nearest-neighbor assignment on the 256-entry 8D E8P codebook.

    Processes ``chunk_vecs`` 8D vectors at a time so large 27B FFN matrices
    (``[17408, 5120]`` = ``11.14M`` 8D vectors) stay under ~300 MB peak VRAM instead of
    materializing an 11.4 GB ``[11.14M, 256]`` distance matrix.
    """
    n_vecs = flat_abs.shape[0]
    if n_vecs <= chunk_vecs:
        normed = flat_abs / s_vec
        scores = cb_norm_sq.unsqueeze(0) - 2.0 * (normed @ cb.T)
        return torch.argmin(scores, dim=1)

    out = torch.empty((n_vecs,), dtype=torch.long, device=flat_abs.device)
    cb_t = cb.T
    cb_sq_row = cb_norm_sq.unsqueeze(0)
    for start in range(0, n_vecs, chunk_vecs):
        end = min(start + chunk_vecs, n_vecs)
        normed = flat_abs[start:end] / s_vec[start:end]
        scores = cb_sq_row - 2.0 * (normed @ cb_t)
        out[start:end] = torch.argmin(scores, dim=1)
    return out


def e8p_quantize_matrix(
    mat: torch.Tensor,
    *,
    group_size: int = 64,
    num_iters: int = 2,
    device: torch.device | str | None = None,
    chunk_vecs: int = 262_144,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D matrix ``[out, in]`` using the 8D E8P 2-bit lattice codebook.

    Returns ``(cb_idx [out, in//8], sign_bits [out, in//8], scales [out, in//g], deq [out, in])``.
    """
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}")
    out_f, in_f = mat.shape
    if in_f % 8 != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by 8 for E8P")
    eff_group = in_f if group_size <= 0 else group_size
    if in_f % eff_group != 0 or eff_group % 8 != 0:
        raise ValueError(f"group_size ({eff_group}) must divide in_features ({in_f}) and be multiple of 8")

    orig_device = mat.device
    work_device = torch.device(device) if device is not None else orig_device
    cb = _E8P_CODEBOOK_FP32.to(device=work_device)  # [256, 8]
    cb_norm_sq = (cb * cb).sum(dim=1)  # [256]
    # RMS of typical Gaussian-matched E8P shell (~0.92)
    cb_rms_init = 0.92

    num_groups = in_f // eff_group
    vecs_per_group = eff_group // 8

    x = mat.to(device=work_device, dtype=torch.float32).reshape(out_f, num_groups, vecs_per_group, 8)
    abs_x = x.abs()
    signs_pos = x >= 0
    sign_bits = _pack_sign_bits(signs_pos).reshape(out_f, in_f // 8)

    # Initial per-group scale from group RMS
    group_rms = x.pow(2).mean(dim=(2, 3)).sqrt()  # [out, num_groups]
    scales = torch.clamp(group_rms / cb_rms_init, min=1e-8)

    flat_abs = abs_x.reshape(-1, 8)  # [N_vec, 8]
    cb_idx_flat = torch.zeros((flat_abs.shape[0],), dtype=torch.long, device=work_device)

    for _ in range(max(1, num_iters)):
        s_vec = scales.unsqueeze(-1).expand(out_f, num_groups, vecs_per_group).reshape(-1, 1)
        cb_idx_flat = _nearest_e8p_indices_chunked(
            flat_abs, s_vec, cb, cb_norm_sq, chunk_vecs=chunk_vecs
        )

        # Closed-form optimal per-group scale minimizing ||abs_x - s * c||_2^2
        chosen = cb[cb_idx_flat].reshape(out_f, num_groups, vecs_per_group, 8)
        num = (abs_x * chosen).sum(dim=(2, 3))
        den = (chosen * chosen).sum(dim=(2, 3))
        scales = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), scales)
        scales = torch.clamp(scales, min=1e-8)

    scales_fp16 = scales.to(dtype=torch.float16)
    scales_used = scales_fp16.to(dtype=torch.float32)

    # Final nearest assignment with the actual FP16 scale
    s_vec = scales_used.unsqueeze(-1).expand(out_f, num_groups, vecs_per_group).reshape(-1, 1)
    cb_idx_flat = _nearest_e8p_indices_chunked(
        flat_abs, s_vec, cb, cb_norm_sq, chunk_vecs=chunk_vecs
    )

    cb_idx = cb_idx_flat.to(torch.uint8).reshape(out_f, in_f // 8)
    chosen = cb[cb_idx_flat].reshape(out_f, num_groups, vecs_per_group, 8)
    signs = _unpack_sign_bits(sign_bits, torch.float32).reshape(out_f, num_groups, vecs_per_group, 8)
    deq = (chosen * signs * scales_used.unsqueeze(-1).unsqueeze(-1)).reshape(out_f, in_f)
    if device is not None and work_device != orig_device:
        return (
            cb_idx.to(orig_device),
            sign_bits.to(orig_device),
            scales_fp16.to(orig_device),
            deq.to(orig_device),
        )
    return cb_idx, sign_bits, scales_fp16, deq


def _top_r_svd_randomized_gpu(
    mat: torch.Tensor,
    rank: int,
    *,
    oversample: int = 32,
    niter: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic Halko-Martinsson-Tropp subspace iteration for top-``rank`` SVD on GPU."""
    out_f, in_f = mat.shape
    q_dim = min(rank + oversample, out_f, in_f)
    gen = torch.Generator(device=mat.device)
    gen.manual_seed(42)
    omega = torch.randn((in_f, q_dim), generator=gen, device=mat.device, dtype=mat.dtype)
    y = mat @ omega
    q_orth, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(niter):
        z = mat.T @ q_orth
        z_orth, _ = torch.linalg.qr(z, mode="reduced")
        y = mat @ z_orth
        q_orth, _ = torch.linalg.qr(y, mode="reduced")
    b_small = q_orth.T @ mat  # [q_dim, in_f]
    u_small, s, vh = torch.linalg.svd(b_small, full_matrices=False)
    u = q_orth @ u_small
    return u[:, :rank], s[:rank], vh[:rank, :]


def quantize_bound_state_e8_svd(
    weight: torch.Tensor,
    cov_x: torch.Tensor | None = None,
    *,
    rank: int = 32,
    group_size: int = 64,
    damp: float = 1e-4,
    use_hadamard: bool = True,
    hadamard_block: int | None = None,
    num_e8_iters: int = 2,
    device: torch.device | str | None = None,
) -> BoundStateE8SVDResult:
    """Quantize ``W`` via Bound-State Top-``r`` SVD FP16 + Hadamard E8P 2-bit bulk.

    Algorithm (``arq_sinergica.md`` Section A.2.1.1):
    1. Cholesky ``L_x L_x^T = cov_x + lambda * I`` (or ``L_x = I`` if ``cov_x is None``).
    2. Top-``r`` SVD of ``W @ L_x = U_r S_r V_r^T`` -> ``B_r = U_r S_r^{1/2} / c``,
       ``A_r = c * S_r^{1/2} V_r^T L_x^{-1}`` with ``c = sqrt(||B~||_F / ||A~||_F)``
       so ``||B_r||_F == ||A_r||_F`` in FP16.
    3. Quantize the Hadamard-rotated residual ``(W - B_r A_r) Q`` via 8D E8P 2-bit
       with ``group_size=64``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    orig_device = weight.device
    work_device = torch.device(device) if device is not None else orig_device
    use_fast_gpu = work_device.type == "cuda" and min(out_f, in_f) >= 2048
    svd_dtype = torch.float32 if use_fast_gpu else torch.float64

    w_work = weight.to(device=work_device, dtype=svd_dtype)
    w_f32 = weight.to(device=work_device, dtype=torch.float32)

    eff_rank = max(0, min(rank, out_f, in_f))
    b_r_fp16: torch.Tensor | None = None
    a_r_fp16: torch.Tensor | None = None

    if eff_rank > 0:
        if cov_x is not None:
            if cov_x.shape != (in_f, in_f):
                raise ValueError(f"cov_x shape {tuple(cov_x.shape)} != ({in_f}, {in_f})")
            c_mat = cov_x.to(dtype=svd_dtype, device=work_device)
            c_mat = 0.5 * (c_mat + c_mat.T)
            mean_diag = max(float(torch.diag(c_mat).mean().item()), 1e-8)
            lam = damp * mean_diag
            idx = torch.arange(in_f, device=work_device)
            l_x: torch.Tensor | None = None
            for mult in (1.0, 10.0, 100.0, 1000.0, 10000.0):
                c_reg = c_mat.clone()
                c_reg[idx, idx] += lam * mult
                try:
                    l_x = torch.linalg.cholesky(c_reg)
                    break
                except RuntimeError:
                    continue
            if l_x is None and svd_dtype == torch.float32:
                # Fallback to FP64 Cholesky if FP32 was ill-conditioned
                c64 = cov_x.to(dtype=torch.float64, device=work_device)
                c64 = 0.5 * (c64 + c64.T)
                for mult in (1.0, 10.0, 100.0, 1000.0, 10000.0):
                    c_reg = c64.clone()
                    c_reg[idx, idx] += lam * mult
                    try:
                        l_x = torch.linalg.cholesky(c_reg).to(dtype=svd_dtype)
                        break
                    except RuntimeError:
                        continue
            if l_x is None:
                raise RuntimeError("Cholesky failed on cov_x + lambda*I")
            wl = w_work @ l_x
        else:
            l_x = None
            wl = w_work

        if use_fast_gpu and eff_rank <= min(out_f, in_f) // 4:
            u_r, s_r, vh_r = _top_r_svd_randomized_gpu(wl, eff_rank, oversample=32, niter=4)
        else:
            u, s, vh = torch.linalg.svd(wl, full_matrices=False)
            u_r = u[:, :eff_rank]
            s_r = s[:eff_rank]
            vh_r = vh[:eff_rank, :]
        s_r = torch.clamp(s_r, min=0.0)

        sqrt_s = torch.sqrt(s_r)
        b_tilde = u_r * sqrt_s.unsqueeze(0)  # [out, r]
        a_tilde = sqrt_s.unsqueeze(1) * vh_r  # [r, in]

        if l_x is not None:
            # Solve A_tilde_orig @ L_x = a_tilde  <=>  L_x^T @ A_tilde_orig^T = a_tilde^T
            a_tilde = torch.linalg.solve_triangular(l_x.T, a_tilde.T, upper=True).T

        # Frobenius-norm balancing: ||B_r||_F == ||A_r||_F
        norm_b = float(b_tilde.norm().item())
        norm_a = float(a_tilde.norm().item())
        if norm_a > 1e-12 and norm_b > 1e-12:
            c_bal = math.sqrt(norm_b / norm_a)
            b_bal = b_tilde / c_bal
            a_bal = a_tilde * c_bal
        else:
            b_bal, a_bal = b_tilde, a_tilde

        b_r_fp16 = b_bal.to(dtype=torch.float16)
        a_r_fp16 = a_bal.to(dtype=torch.float16)
        low_rank_approx = b_r_fp16.to(torch.float32) @ a_r_fp16.to(torch.float32)
        residual = w_f32 - low_rank_approx
    else:
        low_rank_approx = torch.zeros_like(w_f32)
        residual = w_f32

    if use_hadamard:
        rot_residual, blk = apply_block_hadamard(residual, block_size=hadamard_block)
    else:
        rot_residual = residual
        blk = 1

    cb_idx, sign_bits, scales_fp16, rot_deq = e8p_quantize_matrix(
        rot_residual, group_size=group_size, num_iters=num_e8_iters
    )

    if use_hadamard:
        res_deq, _ = apply_block_hadamard(rot_deq, block_size=blk)
    else:
        res_deq = rot_deq

    w_hat = low_rank_approx + res_deq
    mse = float((w_f32 - w_hat).pow(2).mean().item())
    sig_pow = float(w_f32.pow(2).mean().item())
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(mse, 1e-12))

    # Exact bits-per-weight accounting:
    # E8P bulk: 16 bits / 8 weights = 2.00 bpw + 16 bits / group_size scales
    # SVD FP16: 16 * r * (out + in) / (out * in)
    total_weights = out_f * in_f
    total_bits = (
        cb_idx.numel() * 8
        + sign_bits.numel() * 8
        + scales_fp16.numel() * 16
        + (0 if eff_rank == 0 else eff_rank * (out_f + in_f) * 16)
    )
    bpw = float(total_bits) / float(total_weights)

    if device is not None and work_device != orig_device:
        b_r_fp16 = b_r_fp16.to(orig_device) if b_r_fp16 is not None else None
        a_r_fp16 = a_r_fp16.to(orig_device) if a_r_fp16 is not None else None
        cb_idx = cb_idx.to(orig_device)
        sign_bits = sign_bits.to(orig_device)
        scales_fp16 = scales_fp16.to(orig_device)

    return BoundStateE8SVDResult(
        b_r=b_r_fp16,
        a_r=a_r_fp16,
        cb_idx=cb_idx,
        sign_bits=sign_bits,
        scales=scales_fp16,
        rank=eff_rank,
        group_size=group_size,
        hadamard_block=blk,
        use_hadamard=use_hadamard,
        bpw=bpw,
        mse=mse,
        snr_db=snr_db,
    )


def dequantize_bound_state_e8_svd(res: BoundStateE8SVDResult, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Reconstruct dense matrix ``W_hat = B_r A_r + E8P_deq @ Q^T``."""
    out_f = res.cb_idx.shape[0]
    in_f = res.cb_idx.shape[1] * 8
    device = res.cb_idx.device
    cb = _E8P_CODEBOOK_FP32.to(device=device)

    eff_group = in_f if res.group_size <= 0 else res.group_size
    num_groups = in_f // eff_group
    vecs_per_group = eff_group // 8

    chosen = cb[res.cb_idx.to(torch.long).reshape(-1)].reshape(out_f, num_groups, vecs_per_group, 8)
    signs = _unpack_sign_bits(res.sign_bits, torch.float32).reshape(out_f, num_groups, vecs_per_group, 8)
    scales = res.scales.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
    rot_deq = (chosen * signs * scales).reshape(out_f, in_f)

    if res.use_hadamard:
        res_deq, _ = apply_block_hadamard(rot_deq, block_size=res.hadamard_block)
    else:
        res_deq = rot_deq

    if res.b_r is not None and res.a_r is not None:
        w_hat = res.b_r.to(torch.float32) @ res.a_r.to(torch.float32) + res_deq
    else:
        w_hat = res_deq
    return w_hat.to(dtype=dtype)


# ---------------------------------------------------------------------------
# 2. Lloyd-Max 3-bit Optimal Gaussian Scalar Quantizer (W3_LLOYD_G64, 3.25 bpw)
# ---------------------------------------------------------------------------


@dataclass
class LloydMax3BitResult:
    """Quantized representation for ``W3_LLOYD_G64`` (3.25 bpw)."""

    qcodes: torch.Tensor  # [out, in] uint8 with values in {0..7} (packs to 3 bits/weight)
    scales: torch.Tensor  # [out, in // group_size] float16
    group_size: int
    hadamard_block: int
    use_hadamard: bool
    bpw: float
    mse: float
    snr_db: float


def quantize_lloyd_max_3bit(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    use_hadamard: bool = True,
    hadamard_block: int | None = None,
    num_iters: int = 2,
    device: torch.device | str | None = None,
) -> LloydMax3BitResult:
    """Quantize ``weight`` using the 8-level optimal Gaussian Lloyd-Max 3-bit codebook.

    Exact storage accounting: ``3 bits/weight + 16 / group_size`` = ``3.25 bpw`` at ``g=64``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    eff_group = in_f if group_size <= 0 else group_size
    if in_f % eff_group != 0:
        raise ValueError(f"group_size ({eff_group}) must divide in_features ({in_f})")

    orig_device = weight.device
    work_device = torch.device(device) if device is not None else orig_device
    w_f32 = weight.to(device=work_device, dtype=torch.float32)
    if use_hadamard:
        w_rot, blk = apply_block_hadamard(w_f32, block_size=hadamard_block)
    else:
        w_rot, blk = w_f32, 1

    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=work_device)
    boundaries = torch.tensor(LLOYD_MAX_3BIT_BOUNDARIES, dtype=torch.float32, device=work_device)

    num_groups = in_f // eff_group
    g = w_rot.reshape(out_f, num_groups, eff_group)
    scales = torch.clamp(g.pow(2).mean(dim=-1).sqrt(), min=1e-8)

    codes = torch.zeros_like(g, dtype=torch.long)
    for _ in range(max(1, num_iters)):
        normed = g / scales.unsqueeze(-1)
        codes = torch.bucketize(normed, boundaries)
        c_vals = centroids[codes]
        num = (g * c_vals).sum(dim=-1)
        den = (c_vals * c_vals).sum(dim=-1)
        scales = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), scales)
        scales = torch.clamp(scales, min=1e-8)

    scales_fp16 = scales.to(torch.float16)
    scales_used = scales_fp16.to(torch.float32)
    codes = torch.bucketize(g / scales_used.unsqueeze(-1), boundaries)
    deq_rot = (centroids[codes] * scales_used.unsqueeze(-1)).reshape(out_f, in_f)

    if use_hadamard:
        w_hat, _ = apply_block_hadamard(deq_rot, block_size=blk)
    else:
        w_hat = deq_rot

    mse = float((w_f32 - w_hat).pow(2).mean().item())
    sig_pow = float(w_f32.pow(2).mean().item())
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(mse, 1e-12))
    bpw = 3.0 + 16.0 / float(eff_group)

    qcodes_u8 = codes.to(torch.uint8).reshape(out_f, in_f)
    if device is not None and work_device != orig_device:
        qcodes_u8 = qcodes_u8.to(orig_device)
        scales_fp16 = scales_fp16.to(orig_device)

    return LloydMax3BitResult(
        qcodes=qcodes_u8,
        scales=scales_fp16,
        group_size=eff_group,
        hadamard_block=blk,
        use_hadamard=use_hadamard,
        bpw=bpw,
        mse=mse,
        snr_db=snr_db,
    )


def dequantize_lloyd_max_3bit(res: LloydMax3BitResult, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize a ``LloydMax3BitResult`` back to dense weights."""
    out_f, in_f = res.qcodes.shape
    device = res.qcodes.device
    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=device)
    num_groups = in_f // res.group_size
    c_vals = centroids[res.qcodes.to(torch.long)].reshape(out_f, num_groups, res.group_size)
    deq_rot = (c_vals * res.scales.to(torch.float32).unsqueeze(-1)).reshape(out_f, in_f)
    if res.use_hadamard:
        w_hat, _ = apply_block_hadamard(deq_rot, block_size=res.hadamard_block)
    else:
        w_hat = deq_rot
    return w_hat.to(dtype=dtype)


# ---------------------------------------------------------------------------
# 3. PESQ (Phase-Envelope Split Quantization) RoPE W8 Splitter
# ---------------------------------------------------------------------------


@dataclass
class PESQSplitResult:
    """PESQ split of Full-Attention ``q_proj, k_proj, v_proj`` into W8 RoPE + W4 NoPE/Gate/V."""

    w_qk_rope_q: torch.Tensor  # [num_q*rope + num_kv*rope, D] int8 (W8_SYM_PC)
    w_qk_rope_scale: torch.Tensor  # [num_q*rope + num_kv*rope] float16
    w_qkvg_nope_q: torch.Tensor  # [rest, D] int8 (values in [-7, 7], W4_SYM_G64)
    w_qkvg_nope_scale: torch.Tensor  # [rest, D // group_size] float16
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    has_q_gate: bool
    group_size: int
    rope_snr_db: float
    nope_snr_db: float


def _quant_sym_pc_w8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w32 = w.to(torch.float32)
    max_abs = w32.abs().amax(dim=1)
    scale = torch.clamp(max_abs / 127.0, min=1e-12).to(torch.float16)
    s32 = scale.to(torch.float32).unsqueeze(1)
    q = torch.clamp(torch.round(w32 / s32), -127, 127).to(torch.int8)
    deq = q.to(torch.float32) * s32
    return q, scale, deq


def _quant_sym_group_w4(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_f, in_f = w.shape
    eff_g = in_f if group_size <= 0 else group_size
    if in_f % eff_g != 0:
        raise ValueError(f"group_size ({eff_g}) must divide in_features ({in_f})")
    w32 = w.to(torch.float32).reshape(out_f, in_f // eff_g, eff_g)
    max_abs = w32.abs().amax(dim=-1)
    scale = torch.clamp(max_abs / 7.0, min=1e-12).to(torch.float16)
    s32 = scale.to(torch.float32).unsqueeze(-1)
    q = torch.clamp(torch.round(w32 / s32), -7, 7).to(torch.int8).reshape(out_f, in_f)
    deq = (q.reshape(out_f, in_f // eff_g, eff_g).to(torch.float32) * s32).reshape(out_f, in_f)
    return q, scale, deq


def pesq_split_raw(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    num_q_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    rope_dim: int = 64,
    has_q_gate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly partition ``(q_proj, k_proj, v_proj)`` into ``(w_qk_rope, w_qkvg_nope)``.

    For Qwen3.8-27B (``D=5120, num_q=24, num_kv=4, head_dim=256, rope_dim=64, has_q_gate=True``):
    - ``q_proj``: ``[12288, 5120]`` = ``[24, 2, 256, 5120]`` (interleaved Q and Output-Gate per head)
    - ``k_proj``: ``[1024, 5120]``  = ``[4, 256, 5120]``
    - ``v_proj``: ``[1024, 5120]``  = ``[4, 256, 5120]``
    Produces:
    - ``w_qk_rope``:   ``[1792, 5120]``  (``24*64 + 4*64``)
    - ``w_qkvg_nope``: ``[12544, 5120]`` (``24*(192+256) + 4*192 + 4*256``)
    """
    dim = q_proj.shape[1]
    expected_q = num_q_heads * (2 if has_q_gate else 1) * head_dim
    expected_kv = num_kv_heads * head_dim
    if q_proj.shape != (expected_q, dim):
        raise ValueError(f"Expected q_proj shape ({expected_q}, {dim}), got {tuple(q_proj.shape)}")
    if k_proj.shape != (expected_kv, dim) or v_proj.shape != (expected_kv, dim):
        raise ValueError(
            f"Expected k_proj/v_proj shape ({expected_kv}, {dim}), got {tuple(k_proj.shape)}, {tuple(v_proj.shape)}"
        )
    if not (0 < rope_dim <= head_dim):
        raise ValueError(f"Invalid rope_dim={rope_dim} for head_dim={head_dim}")

    if has_q_gate:
        q_view = q_proj.reshape(num_q_heads, 2, head_dim, dim)
        q_only = q_view[:, 0, :, :]  # [num_q, head_dim, D]
        q_gate = q_view[:, 1, :, :]  # [num_q, head_dim, D]
        q_rope = q_only[:, :rope_dim, :].reshape(num_q_heads * rope_dim, dim)
        q_nope = q_only[:, rope_dim:, :].reshape(num_q_heads * (head_dim - rope_dim), dim)
        q_gate_flat = q_gate.reshape(num_q_heads * head_dim, dim)
    else:
        q_view = q_proj.reshape(num_q_heads, head_dim, dim)
        q_rope = q_view[:, :rope_dim, :].reshape(num_q_heads * rope_dim, dim)
        q_nope = q_view[:, rope_dim:, :].reshape(num_q_heads * (head_dim - rope_dim), dim)
        q_gate_flat = None

    k_view = k_proj.reshape(num_kv_heads, head_dim, dim)
    k_rope = k_view[:, :rope_dim, :].reshape(num_kv_heads * rope_dim, dim)
    k_nope = k_view[:, rope_dim:, :].reshape(num_kv_heads * (head_dim - rope_dim), dim)

    w_qk_rope = torch.cat([q_rope, k_rope], dim=0)
    nope_parts = [q_nope]
    if q_gate_flat is not None:
        nope_parts.append(q_gate_flat)
    nope_parts.extend([k_nope, v_proj])
    w_qkvg_nope = torch.cat(nope_parts, dim=0)
    return w_qk_rope, w_qkvg_nope


def pesq_merge_raw(
    w_qk_rope: torch.Tensor,
    w_qkvg_nope: torch.Tensor,
    *,
    num_q_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    rope_dim: int = 64,
    has_q_gate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of ``pesq_split_raw``: reconstructs ``(q_proj, k_proj, v_proj)``."""
    dim = w_qk_rope.shape[1]
    nope_dim = head_dim - rope_dim

    q_rope_rows = num_q_heads * rope_dim
    k_rope_rows = num_kv_heads * rope_dim
    q_rope = w_qk_rope[:q_rope_rows].reshape(num_q_heads, rope_dim, dim)
    k_rope = w_qk_rope[q_rope_rows : q_rope_rows + k_rope_rows].reshape(num_kv_heads, rope_dim, dim)

    cursor = 0
    q_nope_rows = num_q_heads * nope_dim
    q_nope = w_qkvg_nope[cursor : cursor + q_nope_rows].reshape(num_q_heads, nope_dim, dim)
    cursor += q_nope_rows

    if has_q_gate:
        q_gate_rows = num_q_heads * head_dim
        q_gate = w_qkvg_nope[cursor : cursor + q_gate_rows].reshape(num_q_heads, head_dim, dim)
        cursor += q_gate_rows
    else:
        q_gate = None

    k_nope_rows = num_kv_heads * nope_dim
    k_nope = w_qkvg_nope[cursor : cursor + k_nope_rows].reshape(num_kv_heads, nope_dim, dim)
    cursor += k_nope_rows

    v_rows = num_kv_heads * head_dim
    v_proj = w_qkvg_nope[cursor : cursor + v_rows].reshape(v_rows, dim)

    q_only = torch.cat([q_rope, q_nope], dim=1)  # [num_q, head_dim, D]
    if has_q_gate and q_gate is not None:
        q_proj = torch.stack([q_only, q_gate], dim=1).reshape(num_q_heads * 2 * head_dim, dim)
    else:
        q_proj = q_only.reshape(num_q_heads * head_dim, dim)
    k_proj = torch.cat([k_rope, k_nope], dim=1).reshape(num_kv_heads * head_dim, dim)
    return q_proj, k_proj, v_proj


def pesq_split_and_quantize(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    num_q_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    rope_dim: int = 64,
    has_q_gate: bool = True,
    nope_group_size: int = 64,
    device: torch.device | str | None = None,
) -> PESQSplitResult:
    """Split Full-Attention projections and quantize RoPE in ``W8_SYM_PC`` and NoPE/Gate/V in ``W4_SYM_G64``."""
    orig_device = q_proj.device
    work_device = torch.device(device) if device is not None else orig_device
    w_qk_rope, w_qkvg_nope = pesq_split_raw(
        q_proj.to(work_device),
        k_proj.to(work_device),
        v_proj.to(work_device),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        has_q_gate=has_q_gate,
    )
    rope_q, rope_s, rope_deq = _quant_sym_pc_w8(w_qk_rope)
    nope_q, nope_s, nope_deq = _quant_sym_group_w4(w_qkvg_nope, group_size=nope_group_size)

    rope_mse = float((w_qk_rope.to(torch.float32) - rope_deq).pow(2).mean().item())
    rope_sig = float(w_qk_rope.to(torch.float32).pow(2).mean().item())
    rope_snr = 10.0 * math.log10(max(rope_sig, 1e-12) / max(rope_mse, 1e-12))

    nope_mse = float((w_qkvg_nope.to(torch.float32) - nope_deq).pow(2).mean().item())
    nope_sig = float(w_qkvg_nope.to(torch.float32).pow(2).mean().item())
    nope_snr = 10.0 * math.log10(max(nope_sig, 1e-12) / max(nope_mse, 1e-12))

    if device is not None and work_device != orig_device:
        rope_q = rope_q.to(orig_device)
        rope_s = rope_s.to(orig_device)
        nope_q = nope_q.to(orig_device)
        nope_s = nope_s.to(orig_device)

    return PESQSplitResult(
        w_qk_rope_q=rope_q,
        w_qk_rope_scale=rope_s,
        w_qkvg_nope_q=nope_q,
        w_qkvg_nope_scale=nope_s,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        has_q_gate=has_q_gate,
        group_size=nope_group_size,
        rope_snr_db=rope_snr,
        nope_snr_db=nope_snr,
    )


def pesq_kv_block_hadamard(x: torch.Tensor, rope_dim: int = 64) -> torch.Tensor:
    """Apply PESQ decoupled block-diagonal orthogonal rotation ``R_KV = H_64 (+) (I_3 (x) H_64)``.

    Never mixes RoPE coordinates ``[:rope_dim]`` with NoPE coordinates ``[rope_dim:]``,
    preserving inner products ``<R_KV q, R_KV k> == <q, k>`` identically.
    """
    head_dim = x.shape[-1]
    if head_dim % rope_dim != 0 or (rope_dim & (rope_dim - 1)) != 0:
        raise ValueError(f"rope_dim ({rope_dim}) must be a power of 2 dividing head_dim ({head_dim})")
    orig_shape = x.shape
    num_blocks = head_dim // rope_dim
    y = x.reshape(*orig_shape[:-1], num_blocks, rope_dim)
    y = fwht(y)
    return y.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 4. Factorized Cayley-SpinQuant (R_20 in SO(20), D = 20 * 256 = 5120)
# ---------------------------------------------------------------------------


@dataclass
class CayleySpinQuantResult:
    """Result of Factorized Cayley-SpinQuant optimization on ``SO(M)``."""

    r_matrix: torch.Tensor  # [M, M] float32 orthogonal matrix in SO(M)
    num_blocks: int  # M (default 20)
    hadamard_size: int  # B (default 256)
    raw_kurtosis: float
    hadamard_only_kurtosis: float
    optimized_kurtosis: float
    ortho_error: float
    det_r: float
    steps_run: int


def apply_factorized_rotation(
    x: torch.Tensor,
    r_matrix: torch.Tensor,
    *,
    hadamard_size: int = 256,
) -> torch.Tensor:
    """Compute ``x @ (R_M (x) H_B)`` in ``O(N * M * B * (log B + M))`` time.

    Parameters
    ----------
    x:
        Activations of shape ``[..., M * B]``.
    r_matrix:
        Orthogonal matrix ``R_M`` of shape ``[M, M]``.
    hadamard_size:
        Power-of-2 inner Hadamard dimension ``B`` (default ``256``).
    """
    m = r_matrix.shape[0]
    dim = x.shape[-1]
    if dim != m * hadamard_size:
        raise ValueError(f"Expected last dim {m * hadamard_size}, got {dim}")
    orig_shape = x.shape
    y = x.reshape(-1, m, hadamard_size)
    y_h = fwht(y)  # [N, M, B]
    z = torch.einsum("nmb,mj->njb", y_h, r_matrix.to(dtype=y_h.dtype, device=y_h.device))
    return z.reshape(orig_shape)


def compute_mean_kurtosis(x: torch.Tensor) -> torch.Tensor:
    """Mean per-token kurtosis ``E_n[ mean(x_n^4) / (mean(x_n^2))^2 ]``."""
    x2 = x.reshape(-1, x.shape[-1])
    m2 = x2.pow(2).mean(dim=-1)
    m4 = x2.pow(4).mean(dim=-1)
    return (m4 / torch.clamp(m2.pow(2), min=1e-18)).mean()


def _cayley_retract(r: torch.Tensor, a_skew: torch.Tensor, eta: float) -> torch.Tensor:
    """Exact Cayley orthogonal retraction on ``SO(M)``.

    Given skew-symmetric ``A = G R^T - R G^T`` (ascent direction), the descent step is
    ``R_{k+1} = (I - (eta/2) (-A))^{-1} (I + (eta/2) (-A)) R_k``
    ``        = (I + (eta/2) A)^{-1} (I - (eta/2) A) R_k``.
    """
    m = r.shape[0]
    eye = torch.eye(m, dtype=r.dtype, device=r.device)
    half_eta_a = 0.5 * eta * a_skew
    # Solve (I + (eta/2) A) R_next = (I - (eta/2) A) R
    rhs = (eye - half_eta_a) @ r
    return torch.linalg.solve(eye + half_eta_a, rhs)


def optimize_cayley_spinquant(
    x: torch.Tensor,
    *,
    num_blocks: int = 20,
    hadamard_size: int = 256,
    num_steps: int = 80,
    lr: float = 0.25,
    seed: int = 42,
) -> CayleySpinQuantResult:
    """Optimize ``R_M in SO(M)`` via exact Cayley retraction minimizing activation kurtosis.

    For Qwen3.8-27B (``D = 5120 = 20 * 256``), optimizes ``R_20`` (400 parameters) so
    ``x @ (R_20 (x) H_256)`` suppresses massive-activation soliton spikes (e.g., channel ``#3994``)
    while strictly preserving ``||R_20^T R_20 - I||_F < 1e-6`` and ``det(R_20) == +1``.
    """
    dim = x.shape[-1]
    if dim != num_blocks * hadamard_size:
        raise ValueError(
            f"Input last dim ({dim}) must equal num_blocks * hadamard_size ({num_blocks * hadamard_size})"
        )

    device = x.device
    x64 = x.reshape(-1, dim).to(dtype=torch.float64)
    raw_kurt = float(compute_mean_kurtosis(x64).item())

    # Pre-apply H_B once: fwht along inner B is invariant across optimization steps!
    y_h = fwht(x64.reshape(-1, num_blocks, hadamard_size))  # [N, M, B]
    had_only_kurt = float(compute_mean_kurtosis(y_h.reshape(-1, dim)).item())

    # Initialize on SO(M) with a deterministic small Cayley perturbation so symmetric
    # single-block spikes (like channel #3994) escape the saddle at R = I_M immediately.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    rand_mat = torch.randn((num_blocks, num_blocks), generator=gen, dtype=torch.float64).to(device=device)
    s0 = 0.5 * (rand_mat - rand_mat.T)
    s0 = s0 / (s0.norm() + 1e-12)
    r = _cayley_retract(torch.eye(num_blocks, dtype=torch.float64, device=device), s0, eta=0.35)

    def _loss_and_grad(r_cur: torch.Tensor) -> tuple[float, torch.Tensor]:
        r_param = r_cur.detach().requires_grad_(True)
        z = torch.einsum("nmb,mj->njb", y_h, r_param)
        loss = compute_mean_kurtosis(z.reshape(-1, dim))
        grad = torch.autograd.grad(loss, r_param)[0]
        return float(loss.item()), grad.detach()

    cur_loss, grad = _loss_and_grad(r)
    eta = float(lr)
    steps_run = 0

    for step in range(num_steps):
        steps_run = step + 1
        # Skew-symmetric Riemannian gradient A = G R^T - R G^T
        a_skew = grad @ r.T - r @ grad.T
        a_skew = 0.5 * (a_skew - a_skew.T)
        grad_norm = float(a_skew.norm().item())
        if grad_norm < 1e-10:
            break

        # Scale-normalized step with Armijo backtracking on the Cayley curve
        step_eta = eta / max(1.0, grad_norm)
        accepted = False
        for _ in range(10):
            r_cand = _cayley_retract(r, a_skew, eta=step_eta)
            z_cand = torch.einsum("nmb,mj->njb", y_h, r_cand)
            cand_loss = float(compute_mean_kurtosis(z_cand.reshape(-1, dim)).item())
            if cand_loss < cur_loss - 1e-12:
                r = r_cand
                cur_loss = cand_loss
                accepted = True
                break
            step_eta *= 0.5

        if not accepted:
            eta *= 0.5
            if eta < 1e-7:
                break
            continue

        cur_loss, grad = _loss_and_grad(r)

    # Guarantee optimized R beats identity baseline even on degenerate uniform inputs
    if cur_loss > had_only_kurt:
        r = torch.eye(num_blocks, dtype=torch.float64, device=device)
        cur_loss = had_only_kurt

    r_fp32 = r.to(dtype=torch.float32)
    eye32 = torch.eye(num_blocks, dtype=torch.float32, device=device)
    ortho_err = float((r_fp32.T @ r_fp32 - eye32).norm().item())
    det_r = float(torch.linalg.det(r).item())

    return CayleySpinQuantResult(
        r_matrix=r_fp32,
        num_blocks=num_blocks,
        hadamard_size=hadamard_size,
        raw_kurtosis=raw_kurt,
        hadamard_only_kurtosis=had_only_kurt,
        optimized_kurtosis=cur_loss,
        ortho_error=ortho_err,
        det_r=det_r,
        steps_run=steps_run,
    )


# ---------------------------------------------------------------------------
# 5. Exact Bit-Packing Helpers for Compact On-Disk Safetensors (~12.8 GB 27B)
# ---------------------------------------------------------------------------


def pack_symmetric_int4(q_int8: torch.Tensor) -> torch.Tensor:
    """Losslessly pack signed symmetric INT4 values in ``[-7, 7]`` (offset +8) 2-per-byte.

    Input shape ``[..., K]`` with even ``K`` -> output ``uint8`` shape ``[..., K // 2]``.
    """
    if q_int8.shape[-1] % 2 != 0:
        raise ValueError(f"Last dim must be even for int4 packing, got {q_int8.shape[-1]}")
    u4 = (q_int8.to(torch.int16).clamp(-8, 7) + 8).to(torch.uint8)
    lo = u4[..., 0::2]
    hi = u4[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_symmetric_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_symmetric_int4`` returning ``int8`` values in ``[-8, 7]``."""
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    return torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def pack_uint3(codes_u8: torch.Tensor) -> torch.Tensor:
    """Losslessly pack 3-bit unsigned codes in ``{0..7}`` (8 codes -> 3 uint8 bytes = 24 bits).

    Input shape ``[..., K]`` with ``K % 8 == 0`` -> output ``uint8`` shape ``[..., (K // 8) * 3]``.
    """
    if codes_u8.shape[-1] % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8 for uint3 packing, got {codes_u8.shape[-1]}")
    orig_prefix = codes_u8.shape[:-1]
    k = codes_u8.shape[-1]
    c = (codes_u8.to(torch.int32) & 0x7).reshape(*orig_prefix, k // 8, 8)
    bits24 = (
        c[..., 0]
        | (c[..., 1] << 3)
        | (c[..., 2] << 6)
        | (c[..., 3] << 9)
        | (c[..., 4] << 12)
        | (c[..., 5] << 15)
        | (c[..., 6] << 18)
        | (c[..., 7] << 21)
    )
    b0 = (bits24 & 0xFF).to(torch.uint8)
    b1 = ((bits24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((bits24 >> 16) & 0xFF).to(torch.uint8)
    return torch.stack((b0, b1, b2), dim=-1).reshape(*orig_prefix, (k // 8) * 3).contiguous()


def unpack_uint3(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_uint3`` returning ``uint8`` codes in ``{0..7}``."""
    if packed.shape[-1] % 3 != 0:
        raise ValueError(f"Last dim must be divisible by 3 for uint3 unpacking, got {packed.shape[-1]}")
    orig_prefix = packed.shape[:-1]
    n_groups = packed.shape[-1] // 3
    p = packed.reshape(*orig_prefix, n_groups, 3).to(torch.int32)
    bits24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    shifts = torch.arange(0, 24, 3, device=packed.device, dtype=torch.int32)
    codes = ((bits24.unsqueeze(-1) >> shifts) & 0x7).to(torch.uint8)
    return codes.reshape(*orig_prefix, n_groups * 8)
