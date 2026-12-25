"""High-Fidelity Streaming Transmuter v2: QuaRot Hadamard + Real Hessian GPTQ + TransMLA Σ_x.

Implements three production-grade numerical linear algebra primitives for streaming
1-layer-at-a-time 27B quantization and latent KV compression:

1. **Streaming QuaRot Hadamard Incoherence Rotation (``apply_quarot_layer_rotation``):**
   Builds a strictly orthogonal deterministic transform ``Q_res = diag(s) @ (C_M (x) H_B)``
   where ``H_B`` is the normalized Walsh-Hadamard transform on the largest power-of-2 block
   divisor ``B`` of ``D`` (e.g. ``B=256`` for ``D=5120``; ``B=D`` when ``D`` is a power of 2),
   ``C_M`` is the exact orthogonal DCT-II matrix across the ``M = D // B`` blocks, and ``s``
   is an optional deterministic Rademacher sign vector in ``{+1, -1}^D``.
   Folds RMSNorm weights + ``Q_res`` into input projections (``(W_in * g) @ Q_res``) and
   inverse-folds ``Q_res^T`` into output projections (``Q_res^T @ W_out``), achieving exact
   algebraic forward invariance (``Delta < 1e-5`` in FP32) while crushing spiky activation
   outliers and kurtosis.

2. **True Hessian-Guided GPTQ (``gptq_hessian_quantize``):**
   Computes ``H = (2 / N) * X^T X + damp * mean(diag(H)) * I`` with adaptive damping
   escalation on Cholesky failure, supports ``act_order=True`` (diagonal-descending column
   permutation + inverse unpermutation), and performs exact blocked Cholesky ``H^{-1}`` error
   compensation over ``block_size=128``. Cleanly dispatches:
   - ``W4_SYM_G64`` (and arbitrary ``W{b}_SYM_G{g}`` / ``W8_SYM_PC``)
   - ``W3_LLOYD_G64`` (8-level optimal Gaussian Lloyd-Max via ``e8_svd.py``)
   - ``W2_E8_SVD32_G64`` / ``W2_E8_G64`` (Activation-aware Top-r SVD FP16 bound state +
     exact block-8D Hessian-guided E8P 2-bit lattice GPTQ via ``e8_svd.py``).

3. **Long-Context Activation Covariance Accumulator (``TransMLACovarianceAccumulator``):**
   Streams FP64 ``Sigma_x = sum x^T x`` across long-context calibration batches and computes
   Cholesky-whitened joint SVD of ``[W_{k,nope}; W_v] -> (W_dkv, W_uk, W_uv)`` for
   ``c_kv = 768 / 512`` with exact spectral energy retention telemetry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from soliton_transmute.quant_v3.e8_svd import (
    LLOYD_MAX_3BIT_BOUNDARIES,
    LLOYD_MAX_3BIT_CENTROIDS,
    _E8P_CODEBOOK_FP32,
    _nearest_e8p_indices_chunked,
    _pack_sign_bits,
    _unpack_sign_bits,
    fwht,
    pack_symmetric_int4,
    pack_uint3,
)


# ---------------------------------------------------------------------------
# 1. Streaming QuaRot Hadamard Incoherence Rotation
# ---------------------------------------------------------------------------


def _largest_pow2_divisor_full(n: int, max_block: int | None = None) -> int:
    """Return the largest power-of-2 dividing ``n`` (optionally capped at ``max_block``)."""
    if n <= 0:
        raise ValueError(f"Dimension must be positive, got {n}")
    b = n & -n  # exact largest power-of-2 divisor
    if max_block is not None:
        if max_block <= 0 or (max_block & (max_block - 1)) != 0:
            raise ValueError(f"max_block must be a positive power of 2, got {max_block}")
        while b > max_block:
            b //= 2
    return b


def _build_orthogonal_dct2(m: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Build the exact orthonormal ``M x M`` DCT-II matrix (``C^T C == I_M``)."""
    if m == 1:
        return torch.ones((1, 1), dtype=dtype)
    k = torch.arange(m, dtype=dtype).unsqueeze(1)  # [M, 1]
    n = torch.arange(m, dtype=dtype).unsqueeze(0)  # [1, M]
    c = torch.cos(math.pi * (n + 0.5) * k / float(m))
    c[0, :] *= math.sqrt(1.0 / float(m))
    c[1:, :] *= math.sqrt(2.0 / float(m))
    return c


@dataclass
class QuaRotTransform:
    """Deterministic orthogonal QuaRot transform ``Q_res = diag(signs) @ (Q_M (x) H_B)``.

    Row-vector convention:
    - Rotated residual activation: ``x_rot = x @ Q_res`` (``apply_right(x)``)
    - Unrotated residual activation: ``x = x_rot @ Q_res^T`` (``apply_right_transpose(x_rot)``)
    - Folded input projection: ``W_in_rot = (W_in * eff_g) @ Q_res`` (``apply_right(W_in * eff_g)``)
    - Inverse-folded output projection: ``W_out_rot = Q_res^T @ W_out`` (``apply_left_transpose(W_out)``)
    """

    dim: int
    block_size: int
    num_blocks: int
    block_mixer: torch.Tensor  # [M, M] float64 orthogonal matrix
    signs: torch.Tensor | None  # [D] float64 in {+1, -1} or None
    seed: int = 42
    mix_blocks: bool = True

    def _mixer_on(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.block_mixer.to(device=device, dtype=dtype)

    def _signs_on(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.signs is None:
            return None
        return self.signs.to(device=device, dtype=dtype)

    def apply_right(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``x @ Q_res`` along the last dimension ``D``."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {x.shape[-1]}")
        orig_shape = x.shape
        work_dtype = torch.float64 if (x.device.type == "cpu" or x.dtype == torch.float64) else torch.float32
        y = x.to(dtype=work_dtype)
        s = self._signs_on(y.device, work_dtype)
        if s is not None:
            y = y * s
        y = y.reshape(-1, self.num_blocks, self.block_size)
        y = fwht(y)
        if self.num_blocks > 1 and self.mix_blocks:
            qm = self._mixer_on(y.device, work_dtype)
            # (X @ (Q_M (x) H_B))_{j, b} = sum_m (X H_B)_{m, b} Q_M[m, j]
            y = torch.einsum("nmb,mj->njb", y, qm)
        return y.reshape(orig_shape).to(dtype=x.dtype)

    def apply_right_transpose(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``x @ Q_res^T`` along the last dimension ``D`` (exact inverse of ``apply_right``)."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {x.shape[-1]}")
        orig_shape = x.shape
        work_dtype = torch.float64 if (x.device.type == "cpu" or x.dtype == torch.float64) else torch.float32
        y = x.to(dtype=work_dtype).reshape(-1, self.num_blocks, self.block_size)
        if self.num_blocks > 1 and self.mix_blocks:
            qm = self._mixer_on(y.device, work_dtype)
            # Multiply on the right by Q_M^T: sum_j y_{n, j, b} Q_M[m, j]
            y = torch.einsum("njb,mj->nmb", y, qm)
        y = fwht(y)
        y = y.reshape(orig_shape)
        s = self._signs_on(y.device, work_dtype)
        if s is not None:
            y = y * s
        return y.to(dtype=x.dtype)

    def apply_left_transpose(self, w: torch.Tensor) -> torch.Tensor:
        """Compute ``Q_res^T @ W`` for a 2D output projection ``W`` of shape ``[D, K]``."""
        if w.ndim != 2 or w.shape[0] != self.dim:
            raise ValueError(f"Expected 2D matrix with rows={self.dim}, got {tuple(w.shape)}")
        # Q_res^T @ W = (W^T @ Q_res)^T
        return self.apply_right(w.T).T.contiguous()

    def apply_left(self, w: torch.Tensor) -> torch.Tensor:
        """Compute ``Q_res @ W`` for a 2D matrix ``W`` of shape ``[D, K]``."""
        if w.ndim != 2 or w.shape[0] != self.dim:
            raise ValueError(f"Expected 2D matrix with rows={self.dim}, got {tuple(w.shape)}")
        # Q_res @ W = (W^T @ Q_res^T)^T
        return self.apply_right_transpose(w.T).T.contiguous()

    def orthogonality_error(self) -> float:
        """Exact Frobenius orthogonality error ``||Q_M^T Q_M - I_M||_F`` (H_B is algebraically exact)."""
        eye = torch.eye(self.num_blocks, dtype=torch.float64)
        err_m = float((self.block_mixer.T @ self.block_mixer - eye).norm().item())
        return err_m


def build_quarot_transform(
    dim: int,
    *,
    block_size: int | None = None,
    mix_blocks: bool = True,
    randomize_signs: bool = True,
    seed: int = 42,
) -> QuaRotTransform:
    """Construct a deterministic orthogonal ``QuaRotTransform`` for residual width ``dim``."""
    b = _largest_pow2_divisor_full(dim) if block_size is None else int(block_size)
    if b <= 0 or (b & (b - 1)) != 0 or dim % b != 0:
        raise ValueError(f"block_size ({b}) must be a power of 2 dividing dim ({dim})")
    m = dim // b
    mixer = _build_orthogonal_dct2(m, dtype=torch.float64) if mix_blocks else torch.eye(m, dtype=torch.float64)

    signs: torch.Tensor | None = None
    if randomize_signs:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64)
        signs = torch.where(bits == 1, torch.ones(dim, dtype=torch.float64), -torch.ones(dim, dtype=torch.float64))

    return QuaRotTransform(
        dim=dim,
        block_size=b,
        num_blocks=m,
        block_mixer=mixer,
        signs=signs,
        seed=int(seed),
        mix_blocks=mix_blocks,
    )


@dataclass
class OutlierMetrics:
    """Activation incoherence and outlier diagnostics."""

    max_abs: float
    rms: float
    max_to_rms: float
    kurtosis: float


def measure_outlier_metrics(x: torch.Tensor) -> OutlierMetrics:
    """Measure peak-to-RMS ratio and mean per-token kurtosis of activation tensor ``x``."""
    x64 = x.reshape(-1, x.shape[-1]).to(dtype=torch.float64)
    max_abs = float(x64.abs().max().item())
    rms = float(x64.pow(2).mean().sqrt().item())
    m2 = x64.pow(2).mean(dim=-1)
    m4 = x64.pow(4).mean(dim=-1)
    kurt = float((m4 / torch.clamp(m2.pow(2), min=1e-18)).mean().item())
    return OutlierMetrics(
        max_abs=max_abs,
        rms=rms,
        max_to_rms=max_abs / max(rms, 1e-12),
        kurtosis=kurt,
    )


@dataclass
class QuaRotLayerRotationResult:
    """Rotated layer sub-block weights with exact algebraic forward invariance."""

    norm_weight_rot: torch.Tensor
    in_projs_rot: dict[str, torch.Tensor]
    out_projs_rot: dict[str, torch.Tensor]
    out_biases_rot: dict[str, torch.Tensor]
    transform: QuaRotTransform
    is_plus_one_offset: bool
    ortho_error: float


def apply_quarot_layer_rotation(
    norm_weight: torch.Tensor,
    in_projs: dict[str, torch.Tensor],
    out_projs: dict[str, torch.Tensor],
    *,
    out_biases: dict[str, torch.Tensor] | None = None,
    transform: QuaRotTransform | None = None,
    is_plus_one_offset: bool = False,
    block_size: int | None = None,
    mix_blocks: bool = True,
    randomize_signs: bool = True,
    seed: int = 42,
) -> QuaRotLayerRotationResult:
    """Fold RMSNorm weights + QuaRot ``Q_res`` into input projections and ``Q_res^T`` into outputs.

    Exact algebraic identity for residual stream ``h' = h @ Q_res``:
      - ``eff_g = (1 + norm_weight)`` if ``is_plus_one_offset`` else ``norm_weight``
      - ``W_in_rot = (W_in * eff_g[None, :]) @ Q_res``
      - ``norm_weight_rot = 0`` (if ``is_plus_one_offset``) else ``1``
      - ``W_out_rot = Q_res^T @ W_out``
      - ``b_out_rot = b_out @ Q_res`` (if provided)

    All fold algebra is computed in FP64 before casting back to each tensor's original dtype,
    preserving FP32 forward-pass invariance to ``Delta < 1e-5``.
    """
    if norm_weight.ndim != 1:
        raise ValueError(f"Expected 1D norm_weight, got {tuple(norm_weight.shape)}")
    dim = int(norm_weight.shape[0])
    tf = transform or build_quarot_transform(
        dim,
        block_size=block_size,
        mix_blocks=mix_blocks,
        randomize_signs=randomize_signs,
        seed=seed,
    )
    if tf.dim != dim:
        raise ValueError(f"Transform dim {tf.dim} != norm_weight dim {dim}")

    eff_g = (
        1.0 + norm_weight.to(dtype=torch.float64)
        if is_plus_one_offset
        else norm_weight.to(dtype=torch.float64)
    )

    in_projs_rot: dict[str, torch.Tensor] = {}
    for name, w in in_projs.items():
        if w.ndim != 2 or w.shape[1] != dim:
            raise ValueError(f"in_proj '{name}' must have shape [out, {dim}], got {tuple(w.shape)}")
        w64 = w.to(dtype=torch.float64) * eff_g.to(device=w.device).unsqueeze(0)
        w_rot = tf.apply_right(w64).to(dtype=w.dtype).contiguous()
        in_projs_rot[name] = w_rot

    out_projs_rot: dict[str, torch.Tensor] = {}
    for name, w in out_projs.items():
        if w.ndim != 2 or w.shape[0] != dim:
            raise ValueError(f"out_proj '{name}' must have shape [{dim}, in], got {tuple(w.shape)}")
        w64 = w.to(dtype=torch.float64)
        w_rot = tf.apply_left_transpose(w64).to(dtype=w.dtype).contiguous()
        out_projs_rot[name] = w_rot

    out_biases_rot: dict[str, torch.Tensor] = {}
    for name, b in (out_biases or {}).items():
        if b.ndim != 1 or b.shape[0] != dim:
            raise ValueError(f"out_bias '{name}' must have shape [{dim}], got {tuple(b.shape)}")
        b64 = b.to(dtype=torch.float64)
        out_biases_rot[name] = tf.apply_right(b64).to(dtype=b.dtype).contiguous()

    if is_plus_one_offset:
        norm_weight_rot = torch.zeros_like(norm_weight)
    else:
        norm_weight_rot = torch.ones_like(norm_weight)

    return QuaRotLayerRotationResult(
        norm_weight_rot=norm_weight_rot,
        in_projs_rot=in_projs_rot,
        out_projs_rot=out_projs_rot,
        out_biases_rot=out_biases_rot,
        transform=tf,
        is_plus_one_offset=is_plus_one_offset,
        ortho_error=tf.orthogonality_error(),
    )


# ---------------------------------------------------------------------------
# 2. True Hessian-Guided GPTQ (W4_SYM_G64, W3_LLOYD_G64, W2_E8_SVD32_G64)
# ---------------------------------------------------------------------------


@dataclass
class GPTQQuantResult:
    """Unified quantization output of ``gptq_hessian_quantize`` across all v3 schemes."""

    scheme: str
    weight_deq: torch.Tensor  # [out, in] reconstructed dense weight
    tensors: dict[str, torch.Tensor]  # exportable quantized payload tensors
    group_size: int
    block_size: int
    act_order: bool
    used_damp: float
    hessian_loss: float
    rel_frob_error: float
    snr_db: float
    bpw: float
    extra: dict[str, Any] = field(default_factory=dict)


def compute_gptq_hessian(
    activations: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Compute exact GPTQ Hessian ``H = (2 / N) * X^T X`` in FP64 (chunked for memory safety)."""
    if activations.ndim == 3:
        x_2d = activations.reshape(-1, activations.shape[-1])
    elif activations.ndim == 2:
        x_2d = activations
    else:
        raise ValueError(f"Expected activations of shape [N, D] or [B, T, D], got {tuple(activations.shape)}")

    n_tokens, dim = x_2d.shape
    if n_tokens == 0:
        raise ValueError("Cannot compute GPTQ Hessian from 0 tokens")

    work_dev = torch.device(device) if device is not None else x_2d.device
    acc_dtype = torch.float32 if (work_dev.type == "cuda" and dim >= 8192) else torch.float64
    h = torch.zeros((dim, dim), dtype=acc_dtype, device=work_dev)
    for start in range(0, n_tokens, chunk_rows):
        end = min(start + chunk_rows, n_tokens)
        xc = x_2d[start:end].to(device=work_dev, dtype=acc_dtype)
        h.add_(xc.T @ xc)
    h.mul_(2.0 / float(n_tokens))
    h = 0.5 * (h + h.T)
    return h


def _damped_cholesky_inverse_upper(
    h: torch.Tensor,
    damp: float,
) -> tuple[torch.Tensor, float]:
    """Compute upper Cholesky factor ``U`` of ``(H + lam * I)^{-1}`` with adaptive escalation."""
    dim = h.shape[0]
    device = h.device
    mean_diag = float(torch.diag(h).mean().item())
    base_damp = max(float(damp) * max(mean_diag, 1e-12), 1e-8)
    idx = torch.arange(dim, device=device)

    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0, 10000.0, 1e5):
        lam = base_damp * mult
        h_damped = h.clone()
        h_damped[idx, idx] += lam
        try:
            chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(chol)
            # Symmetrize inverse before taking upper Cholesky
            h_inv = 0.5 * (h_inv + h_inv.T)
            h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
            return h_inv_upper, lam
        except RuntimeError:
            continue
    raise RuntimeError(f"Adaptive Cholesky escalation failed for Hessian of shape {tuple(h.shape)}")


def _fit_lloyd_max_3bit_scales(
    w_orig: torch.Tensor,
    group_size: int,
    centroids: torch.Tensor,
    boundaries: torch.Tensor,
    num_iters: int = 2,
) -> torch.Tensor:
    """Alternating optimal FP16 per-group scales for 8-level Gaussian Lloyd-Max 3-bit."""
    out_f, in_f = w_orig.shape
    num_groups = (in_f + group_size - 1) // group_size
    scales = torch.zeros((out_f, num_groups), dtype=torch.float32, device=w_orig.device)
    for g_idx in range(num_groups):
        c0 = g_idx * group_size
        c1 = min(c0 + group_size, in_f)
        g = w_orig[:, c0:c1].to(torch.float32)
        s = torch.clamp(g.pow(2).mean(dim=-1).sqrt(), min=1e-8)
        for _ in range(max(1, num_iters)):
            codes = torch.bucketize(g / s.unsqueeze(-1), boundaries)
            c_vals = centroids[codes]
            num = (g * c_vals).sum(dim=-1)
            den = (c_vals * c_vals).sum(dim=-1)
            s = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), s)
            s = torch.clamp(s, min=1e-8)
        scales[:, g_idx] = s.to(torch.float16).to(torch.float32)
    return scales


def _parse_scheme(scheme: str, group_size: int | None, svd_rank: int | None) -> tuple[str, int, int, int]:
    """Return ``(family, bits, eff_group_size, eff_svd_rank)``."""
    s = scheme.strip().upper()
    if s == "W8_SYM_PC":
        return ("SYM", 8, 0 if group_size is None else group_size, 0)
    if s.startswith("W") and "_SYM_G" in s:
        bits = int(s.split("_SYM_G")[0][1:])
        gs = int(s.split("_SYM_G")[1]) if group_size is None else group_size
        return ("SYM", bits, gs, 0)
    if s.startswith("W3_LLOYD"):
        gs = int(s.split("_G")[1]) if ("_G" in s and group_size is None) else (64 if group_size is None else group_size)
        return ("LLOYD3", 3, gs, 0)
    if s.startswith("W2_E8"):
        rank = 0
        if "SVD" in s:
            rank = int(s.split("SVD")[1].split("_")[0])
        if svd_rank is not None:
            rank = int(svd_rank)
        gs = int(s.split("_G")[1]) if ("_G" in s and group_size is None) else (64 if group_size is None else group_size)
        return ("E8_SVD", 2, gs, rank)
    raise ValueError(f"Unsupported GPTQ scheme: '{scheme}'")


def _gptq_block8_e8_svd(
    w_orig: torch.Tensor,
    h_orig: torch.Tensor,
    *,
    scheme: str,
    group_size: int,
    svd_rank: int,
    block_size: int,
    damp: float,
    act_order: bool,
    out_dtype: torch.dtype,
    orig_device: torch.device,
) -> GPTQQuantResult:
    """Activation-aware Top-r SVD FP16 + exact Block-8D Hessian-Guided E8P 2-bit GPTQ."""
    out_f, in_f = w_orig.shape
    work_dev = w_orig.device
    if in_f % 8 != 0:
        raise ValueError(f"E8P GPTQ requires in_features ({in_f}) divisible by 8")
    eff_group = in_f if group_size <= 0 else min(group_size, in_f)
    if in_f % eff_group != 0 or eff_group % 8 != 0:
        raise ValueError(f"group_size ({eff_group}) must divide in_features ({in_f}) and be multiple of 8")

    # 1. Bound-State Activation-Aware Top-r SVD FP16
    eff_rank = max(0, min(svd_rank, out_f, in_f))
    b_r_fp16: torch.Tensor | None = None
    a_r_fp16: torch.Tensor | None = None

    h64 = 0.5 * (h_orig.to(torch.float64) + h_orig.to(torch.float64).T)
    if eff_rank > 0:
        mean_diag = max(float(torch.diag(h64).mean().item()), 1e-8)
        lam_svd = max(damp * mean_diag, 1e-8)
        idx = torch.arange(in_f, device=work_dev)
        l_x: torch.Tensor | None = None
        for mult in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5):
            h_reg = h64.clone()
            h_reg[idx, idx] += lam_svd * mult
            try:
                l_x = torch.linalg.cholesky(h_reg)
                break
            except RuntimeError:
                continue
        if l_x is None:
            raise RuntimeError("Cholesky failed during E8+SVD bound-state extraction")

        wl = w_orig.to(torch.float64) @ l_x
        u, s_vals, vh = torch.linalg.svd(wl, full_matrices=False)
        u_r = u[:, :eff_rank]
        s_r = torch.clamp(s_vals[:eff_rank], min=0.0)
        vh_r = vh[:eff_rank, :]
        sqrt_s = torch.sqrt(s_r)
        b_tilde = u_r * sqrt_s.unsqueeze(0)
        a_tilde = sqrt_s.unsqueeze(1) * vh_r
        a_tilde = torch.linalg.solve_triangular(l_x.T, a_tilde.T, upper=True).T

        norm_b = float(b_tilde.norm().item())
        norm_a = float(a_tilde.norm().item())
        if norm_a > 1e-12 and norm_b > 1e-12:
            c_bal = math.sqrt(norm_b / norm_a)
            b_tilde = b_tilde / c_bal
            a_tilde = a_tilde * c_bal

        b_r_fp16 = b_tilde.to(torch.float16)
        a_r_fp16 = a_tilde.to(torch.float16)
        low_rank = b_r_fp16.to(torch.float64) @ a_r_fp16.to(torch.float64)
        residual_orig = w_orig.to(torch.float64) - low_rank
    else:
        low_rank = torch.zeros((out_f, in_f), dtype=torch.float64, device=work_dev)
        residual_orig = w_orig.to(torch.float64).clone()

    # 2. Precompute FP16 per-group scales on residual in original column order
    cb32 = _E8P_CODEBOOK_FP32.to(device=work_dev, dtype=torch.float32)
    cb_norm_sq = (cb32 * cb32).sum(dim=1)
    num_groups = in_f // eff_group
    vecs_per_group = eff_group // 8

    res_grp = residual_orig.to(torch.float32).reshape(out_f, num_groups, vecs_per_group, 8)
    abs_res = res_grp.abs()
    scales_g = torch.clamp(res_grp.pow(2).mean(dim=(2, 3)).sqrt() / 0.92, min=1e-8)
    flat_abs = abs_res.reshape(-1, 8)
    for _ in range(2):
        s_vec = scales_g.unsqueeze(-1).expand(out_f, num_groups, vecs_per_group).reshape(-1, 1)
        idx_flat = _nearest_e8p_indices_chunked(flat_abs, s_vec, cb32, cb_norm_sq)
        chosen = cb32[idx_flat].reshape(out_f, num_groups, vecs_per_group, 8)
        num = (abs_res * chosen).sum(dim=(2, 3))
        den = (chosen * chosen).sum(dim=(2, 3))
        scales_g = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), scales_g)
        scales_g = torch.clamp(scales_g, min=1e-8)
    scales_fp16 = scales_g.to(torch.float16)
    scales_f64 = scales_fp16.to(torch.float64)

    # 3. Block-8D ordering (act_order at 8-column lattice block granularity)
    num_8blocks = in_f // 8
    h_work = h64.clone()
    r_work = residual_orig.clone()

    diag_h = torch.diag(h_work)
    dead = diag_h <= 1e-15
    if dead.any():
        h_work[dead, :] = 0.0
        h_work[:, dead] = 0.0
        h_work[dead, dead] = 1.0
        r_work[:, dead] = 0.0

    if act_order:
        block_diag = torch.diag(h_work).reshape(num_8blocks, 8).mean(dim=1)
        block_perm = torch.argsort(block_diag, descending=True)
        col_perm = (block_perm.unsqueeze(1) * 8 + torch.arange(8, device=work_dev).unsqueeze(0)).reshape(-1)
        block_invperm = torch.argsort(block_perm)
        col_invperm = torch.argsort(col_perm)
        r_work = r_work[:, col_perm]
        h_work = h_work[col_perm][:, col_perm]
    else:
        block_perm = torch.arange(num_8blocks, device=work_dev)
        block_invperm = block_perm
        col_invperm = torch.arange(in_f, device=work_dev)

    h_inv_upper, used_damp = _damped_cholesky_inverse_upper(h_work, damp=damp)

    # Align macro-block size to multiple of 8
    macro_block = max(8, (block_size // 8) * 8)
    r_deq_perm = torch.zeros_like(r_work)
    cb_idx_perm = torch.zeros((out_f, num_8blocks), dtype=torch.uint8, device=work_dev)
    sign_perm = torch.zeros((out_f, num_8blocks), dtype=torch.uint8, device=work_dev)
    block_perm_list = block_perm.cpu().tolist()

    for i1 in range(0, in_f, macro_block):
        i2 = min(i1 + macro_block, in_f)
        count = i2 - i1
        w1 = r_work[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        u1 = h_inv_upper[i1:i2, i1:i2]

        for local_c in range(0, count, 8):
            b_perm_idx = (i1 + local_c) // 8
            orig_b = block_perm_list[b_perm_idx]
            g_idx = (orig_b * 8) // eff_group

            w_blk = w1[:, local_c : local_c + 8]  # [out, 8] fp64
            s_col = scales_f64[:, g_idx].unsqueeze(1)  # [out, 1]

            signs_pos = w_blk >= 0
            s_bits = _pack_sign_bits(signs_pos)
            signs_pm1 = _unpack_sign_bits(s_bits, torch.float64)

            abs_blk_f32 = w_blk.abs().to(torch.float32)
            idx_blk = _nearest_e8p_indices_chunked(
                abs_blk_f32, s_col.to(torch.float32), cb32, cb_norm_sq
            )
            chosen_f64 = cb32[idx_blk].to(torch.float64)
            q_blk = chosen_f64 * signs_pm1 * s_col

            q1[:, local_c : local_c + 8] = q_blk
            cb_idx_perm[:, b_perm_idx] = idx_blk.to(torch.uint8)
            sign_perm[:, b_perm_idx] = s_bits

            # Exact 8x8 block Schur-complement OBS update:
            # Err_b = (W_b - Q_b) @ U_bb^{-1}  <=>  U_bb^T @ Err_b^T = (W_b - Q_b)^T
            u_bb = u1[local_c : local_c + 8, local_c : local_c + 8]
            diff_blk = w_blk - q_blk  # [out, 8]
            err_blk = torch.linalg.solve_triangular(u_bb.T, diff_blk.T, upper=False).T
            err1[:, local_c : local_c + 8] = err_blk
            if local_c + 8 < count:
                w1[:, local_c + 8 :] -= err_blk @ u1[local_c : local_c + 8, local_c + 8 :]

        r_deq_perm[:, i1:i2] = q1
        if i2 < in_f:
            r_work[:, i2:] -= err1 @ h_inv_upper[i1:i2, i2:]

    res_deq = r_deq_perm[:, col_invperm]
    cb_idx = cb_idx_perm[:, block_invperm]
    sign_bits = sign_perm[:, block_invperm]

    w_deq64 = low_rank + res_deq
    diff = w_orig.to(torch.float64) - w_deq64
    hessian_loss = float(torch.sum((diff @ h64) * diff).item())
    mse = float(diff.pow(2).mean().item())
    sig_pow = float(w_orig.to(torch.float64).pow(2).mean().item())
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(mse, 1e-12))
    rel_frob = float((diff.norm() / (w_orig.to(torch.float64).norm() + 1e-12)).item())

    total_bits = (
        cb_idx.numel() * 8
        + sign_bits.numel() * 8
        + scales_fp16.numel() * 16
        + (0 if eff_rank == 0 else eff_rank * (out_f + in_f) * 16)
    )
    bpw = float(total_bits) / float(out_f * in_f)

    payload: dict[str, torch.Tensor] = {
        "e8_idx": cb_idx.to(orig_device).contiguous(),
        "e8_sign": sign_bits.to(orig_device).contiguous(),
        "scales": scales_fp16.to(orig_device).contiguous(),
    }
    if b_r_fp16 is not None and a_r_fp16 is not None:
        payload["svd_b"] = b_r_fp16.to(orig_device).contiguous()
        payload["svd_a"] = a_r_fp16.to(orig_device).contiguous()

    return GPTQQuantResult(
        scheme=scheme,
        weight_deq=w_deq64.to(device=orig_device, dtype=out_dtype),
        tensors=payload,
        group_size=eff_group,
        block_size=macro_block,
        act_order=act_order,
        used_damp=used_damp,
        hessian_loss=hessian_loss,
        rel_frob_error=rel_frob,
        snr_db=snr_db,
        bpw=bpw,
        extra={"svd_rank": eff_rank},
    )


def gptq_hessian_quantize(
    weight: torch.Tensor,
    activations: torch.Tensor | None = None,
    *,
    hessian: torch.Tensor | None = None,
    scheme: str = "W4_SYM_G64",
    group_size: int | None = None,
    block_size: int = 128,
    damp: float = 0.01,
    act_order: bool = True,
    svd_rank: int | None = None,
    pack_weights: bool = False,
    device: torch.device | str | None = None,
) -> GPTQQuantResult:
    """True Hessian-guided blocked Cholesky GPTQ quantizer.

    Computes ``H = (2 / N) * X^T X + damp * mean(diag(H)) * I`` with adaptive damping
    escalation if Cholesky fails, optional ``act_order=True`` column permutation, and
    exact blocked ``H^{-1}`` error compensation over ``block_size=128``.

    Supported schemes:
    - ``W4_SYM_G64``, ``W4_SYM_G32``, ``W4_SYM_G128``, ``W6_SYM_G64``, ``W8_SYM_PC``
    - ``W3_LLOYD_G64`` (optimal 8-level Gaussian Lloyd-Max 3-bit)
    - ``W2_E8_SVD32_G64``, ``W2_E8_SVD16_G64``, ``W2_E8_G64`` (Bound-State SVD + Block-8D E8P)
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
    out_features, in_features = weight.shape

    orig_device = weight.device
    work_device = torch.device(device) if device is not None else orig_device

    if hessian is None:
        if activations is None:
            raise ValueError("Either activations or hessian must be provided to gptq_hessian_quantize")
        h_orig = compute_gptq_hessian(activations, device=work_device)
    else:
        if hessian.shape != (in_features, in_features):
            raise ValueError(
                f"Hessian shape {tuple(hessian.shape)} does not match in_features={in_features}"
            )
        h_orig = hessian.to(device=work_device)
        h_orig = 0.5 * (h_orig + h_orig.T)

    family, bits, parsed_gs, parsed_rank = _parse_scheme(scheme, group_size, svd_rank)

    if family == "E8_SVD":
        return _gptq_block8_e8_svd(
            weight.to(device=work_device),
            h_orig,
            scheme=scheme,
            group_size=parsed_gs,
            svd_rank=parsed_rank,
            block_size=block_size,
            damp=damp,
            act_order=act_order,
            out_dtype=weight.dtype,
            orig_device=orig_device,
        )

    use_fp32_loop = work_device.type == "cuda" and in_features >= 2048
    loop_dtype = torch.float32 if use_fp32_loop else torch.float64
    chol_dtype = torch.float32 if (work_device.type == "cuda" and in_features > 8192) else torch.float64

    w_orig = weight.to(device=work_device, dtype=loop_dtype)
    w = w_orig.clone()
    h = h_orig.to(device=work_device, dtype=chol_dtype).clone()

    # Neutralize dead columns cleanly
    dead = torch.diag(h) <= 1e-15
    if dead.any():
        h[dead, :] = 0.0
        h[:, dead] = 0.0
        h[dead, dead] = 1.0
        w[:, dead] = 0.0

    # act_order permutation
    if act_order:
        perm = torch.argsort(torch.diag(h), descending=True)
        w = w[:, perm]
        h = h[perm][:, perm]
        invperm = torch.argsort(perm)
    else:
        perm = torch.arange(in_features, device=work_device)
        invperm = perm

    h_inv_upper_chol, used_damp = _damped_cholesky_inverse_upper(h, damp=damp)
    h_inv_upper = h_inv_upper_chol.to(dtype=loop_dtype)

    eff_group = in_features if parsed_gs <= 0 else min(parsed_gs, in_features)
    num_groups = (in_features + eff_group - 1) // eff_group

    centroids_32 = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=work_device)
    boundaries_32 = torch.tensor(LLOYD_MAX_3BIT_BOUNDARIES, dtype=torch.float32, device=work_device)
    centroids_loop = centroids_32.to(dtype=loop_dtype)
    boundaries_loop = boundaries_32.to(dtype=loop_dtype)

    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax

    scales_orig = torch.zeros((out_features, num_groups), dtype=torch.float32, device=work_device)
    if family == "SYM":
        if act_order:
            for g_idx in range(num_groups):
                c0 = g_idx * eff_group
                c1 = min(c0 + eff_group, in_features)
                max_abs = w_orig[:, c0:c1].abs().amax(dim=1)
                scales_orig[:, g_idx] = torch.clamp(max_abs / float(qmax), min=1e-12).to(torch.float16).to(torch.float32)
    else:  # LLOYD3
        if act_order:
            scales_orig = _fit_lloyd_max_3bit_scales(
                w_orig, eff_group, centroids_32, boundaries_32, num_iters=2
            )

    w_deq_perm = torch.zeros_like(w)
    code_dtype = torch.int8 if family == "SYM" else torch.uint8
    q_perm = torch.zeros((out_features, in_features), dtype=code_dtype, device=work_device)

    g_idx_list = (perm // eff_group).cpu().tolist()

    for i1 in range(0, in_features, block_size):
        i2 = min(i1 + block_size, in_features)
        count = i2 - i1

        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        q_code1 = torch.zeros((out_features, count), dtype=code_dtype, device=work_device)
        err1 = torch.zeros_like(w1)
        u1 = h_inv_upper[i1:i2, i1:i2]

        for i in range(count):
            col_perm = i1 + i
            g_idx = g_idx_list[col_perm]

            if (not act_order) and (col_perm % eff_group == 0):
                g_end = min(col_perm + eff_group, in_features)
                if family == "SYM":
                    max_abs = w[:, col_perm:g_end].abs().amax(dim=1)
                    scales_orig[:, g_idx] = (
                        torch.clamp(max_abs / float(qmax), min=1e-12).to(torch.float16).to(torch.float32)
                    )
                else:
                    g_slice = w[:, col_perm:g_end].to(torch.float32)
                    s_fit = torch.clamp(g_slice.pow(2).mean(dim=-1).sqrt(), min=1e-8)
                    for _ in range(2):
                        c_idx = torch.bucketize(g_slice / s_fit.unsqueeze(-1), boundaries_32)
                        c_v = centroids_32[c_idx]
                        num = (g_slice * c_v).sum(dim=-1)
                        den = (c_v * c_v).sum(dim=-1)
                        s_fit = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), s_fit)
                        s_fit = torch.clamp(s_fit, min=1e-8)
                    scales_orig[:, g_idx] = s_fit.to(torch.float16).to(torch.float32)

            s_col = scales_orig[:, g_idx].to(dtype=loop_dtype)
            w_col = w1[:, i]
            d = u1[i, i]

            if family == "SYM":
                q_int = torch.clamp(torch.round(w_col / s_col), qmin, qmax)
                q_val = q_int * s_col
                q_code1[:, i] = q_int.to(torch.int8)
            else:
                codes = torch.bucketize(w_col / s_col, boundaries_loop)
                q_val = centroids_loop[codes] * s_col
                q_code1[:, i] = codes.to(torch.uint8)

            q1[:, i] = q_val
            err = (w_col - q_val) / d
            if i + 1 < count:
                w1[:, i + 1 :] -= err.unsqueeze(1) * u1[i, i + 1 :].unsqueeze(0)
            err1[:, i] = err

        w_deq_perm[:, i1:i2] = q1
        q_perm[:, i1:i2] = q_code1
        if i2 < in_features:
            w[:, i2:] -= err1 @ h_inv_upper[i1:i2, i2:]

    weight_deq_loop = w_deq_perm[:, invperm]
    q_orig = q_perm[:, invperm]
    scales_fp16 = scales_orig.to(torch.float16)

    diff = w_orig - weight_deq_loop
    h_eval = h_orig.to(dtype=loop_dtype, device=work_device)
    hessian_loss = float(torch.sum((diff @ h_eval) * diff).item())
    mse = float(diff.pow(2).mean().item())
    sig_pow = float(w_orig.pow(2).mean().item())
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(mse, 1e-12))
    rel_frob = float((diff.norm() / (w_orig.norm() + 1e-12)).item())

    bpw = float(bits) + (16.0 / float(eff_group))
    payload: dict[str, torch.Tensor] = {}
    if family == "SYM":
        if pack_weights and bits == 4 and in_features % 2 == 0:
            payload["qweight_packed"] = pack_symmetric_int4(q_orig).to(orig_device).contiguous()
        else:
            payload["qweight"] = q_orig.to(orig_device).contiguous()
        payload["scales"] = scales_fp16.to(orig_device).contiguous()
    else:
        if pack_weights and in_features % 8 == 0:
            payload["qcodes_packed"] = pack_uint3(q_orig).to(orig_device).contiguous()
        else:
            payload["qcodes"] = q_orig.to(orig_device).contiguous()
        payload["scales"] = scales_fp16.to(orig_device).contiguous()

    return GPTQQuantResult(
        scheme=scheme,
        weight_deq=weight_deq_loop.to(device=orig_device, dtype=weight.dtype),
        tensors=payload,
        group_size=eff_group,
        block_size=block_size,
        act_order=act_order,
        used_damp=used_damp,
        hessian_loss=hessian_loss,
        rel_frob_error=rel_frob,
        snr_db=snr_db,
        bpw=bpw,
    )


def rtn_quantize_reference(
    weight: torch.Tensor,
    *,
    scheme: str = "W4_SYM_G64",
    group_size: int | None = None,
) -> torch.Tensor:
    """Naive Round-To-Nearest (RTN) reference quantizer for apples-to-apples GPTQ comparison."""
    out_f, in_f = weight.shape
    family, bits, parsed_gs, _ = _parse_scheme(scheme, group_size, 0)
    eff_group = in_f if parsed_gs <= 0 else min(parsed_gs, in_f)
    w32 = weight.to(torch.float32)

    if family == "SYM":
        qmax = (1 << (bits - 1)) - 1
        num_groups = (in_f + eff_group - 1) // eff_group
        out = torch.zeros_like(w32)
        for g_idx in range(num_groups):
            c0 = g_idx * eff_group
            c1 = min(c0 + eff_group, in_f)
            g = w32[:, c0:c1]
            s = torch.clamp(g.abs().amax(dim=1, keepdim=True) / float(qmax), min=1e-12).to(torch.float16).to(torch.float32)
            out[:, c0:c1] = torch.clamp(torch.round(g / s), -qmax, qmax) * s
        return out.to(dtype=weight.dtype)

    if family == "LLOYD3":
        centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=weight.device)
        boundaries = torch.tensor(LLOYD_MAX_3BIT_BOUNDARIES, dtype=torch.float32, device=weight.device)
        scales = _fit_lloyd_max_3bit_scales(w32, eff_group, centroids, boundaries, num_iters=2)
        num_groups = (in_f + eff_group - 1) // eff_group
        out = torch.zeros_like(w32)
        for g_idx in range(num_groups):
            c0 = g_idx * eff_group
            c1 = min(c0 + eff_group, in_f)
            s = scales[:, g_idx].unsqueeze(1)
            codes = torch.bucketize(w32[:, c0:c1] / s, boundaries)
            out[:, c0:c1] = centroids[codes] * s
        return out.to(dtype=weight.dtype)

    raise ValueError(f"rtn_quantize_reference supports SYM and LLOYD3, got '{scheme}'")


# ---------------------------------------------------------------------------
# 3. Long-Context Activation Covariance Accumulator (TransMLA Sigma_x)
# ---------------------------------------------------------------------------


@dataclass
class TransMLAJointSVDResult:
    """Joint activation-aware SVD decomposition of ``[W_{k,nope}; W_v] -> (W_dkv, W_uk, W_uv)``."""

    w_dkv: torch.Tensor  # [c_kv, hidden_size]
    w_uk: torch.Tensor  # [d_k_nope, c_kv]
    w_uv: torch.Tensor  # [d_v, c_kv]
    c_kv: int
    num_tokens_accumulated: int
    used_damp: float
    energy_retention: float  # sum_{i<c_kv} s_i^2 / sum_i s_i^2 in [0, 1]
    weighted_mse: float
    weighted_rel_error: float
    condition_number: float
    top_singular_values: list[float]


class TransMLACovarianceAccumulator:
    """Streaming FP64 activation covariance accumulator ``Sigma_x = sum x^T x`` for TransMLA.

    Designed for long-context calibration (e.g. 4k-128k tokens streamed in chunks) without
    ever holding all activations in RAM/VRAM simultaneously.
    """

    def __init__(self, hidden_size: int, *, device: torch.device | str = "cpu") -> None:
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        self.hidden_size = int(hidden_size)
        self.device = torch.device(device)
        self._sum_xtx = torch.zeros((self.hidden_size, self.hidden_size), dtype=torch.float64, device=self.device)
        self.num_tokens: int = 0
        self.num_batches: int = 0

    def reset(self) -> None:
        self._sum_xtx.zero_()
        self.num_tokens = 0
        self.num_batches = 0

    @torch.no_grad()
    def update(
        self,
        x: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        chunk_rows: int = 4096,
    ) -> None:
        """Stream a batch of activations ``[T, D]`` or ``[B, T, D]`` into FP64 ``Sigma_x``."""
        if x.ndim == 3:
            x_2d = x.reshape(-1, x.shape[-1])
        elif x.ndim == 2:
            x_2d = x
        else:
            raise ValueError(f"Expected 2D or 3D activation tensor, got {tuple(x.shape)}")
        if x_2d.shape[1] != self.hidden_size:
            raise ValueError(f"Activation dim {x_2d.shape[1]} != hidden_size {self.hidden_size}")

        n_tok = x_2d.shape[0]
        if n_tok == 0:
            return

        w_flat: torch.Tensor | None = None
        if weights is not None:
            w_flat = weights.reshape(-1).to(device=self.device, dtype=torch.float64)
            if w_flat.shape[0] != n_tok:
                raise ValueError(f"weights length {w_flat.shape[0]} != n_tokens {n_tok}")
            w_flat = torch.clamp(w_flat, min=0.0)

        for start in range(0, n_tok, chunk_rows):
            end = min(start + chunk_rows, n_tok)
            xc = x_2d[start:end].to(device=self.device, dtype=torch.float64)
            if w_flat is not None:
                xc = xc * torch.sqrt(w_flat[start:end]).unsqueeze(1)
            self._sum_xtx.add_(xc.T @ xc)

        self.num_tokens += int(n_tok)
        self.num_batches += 1

    def merge(self, other: "TransMLACovarianceAccumulator") -> None:
        """Merge another accumulator's statistics in-place."""
        if other.hidden_size != self.hidden_size:
            raise ValueError(f"hidden_size mismatch: {other.hidden_size} != {self.hidden_size}")
        self._sum_xtx.add_(other._sum_xtx.to(device=self.device, dtype=torch.float64))
        self.num_tokens += other.num_tokens
        self.num_batches += other.num_batches

    def covariance(self, *, normalize: bool = True) -> torch.Tensor:
        """Return symmetric FP64 covariance matrix ``Sigma_x``."""
        if self.num_tokens == 0:
            raise ValueError("TransMLACovarianceAccumulator has 0 accumulated tokens")
        cov = 0.5 * (self._sum_xtx + self._sum_xtx.T)
        if normalize:
            cov = cov / float(self.num_tokens)
        return cov

    def cholesky_factor(self, *, damp: float = 1e-4) -> tuple[torch.Tensor, float]:
        """Compute lower-triangular FP64 Cholesky ``L_x`` of ``Sigma_x + lam * I``."""
        cov = self.covariance(normalize=True)
        mean_diag = max(float(torch.diag(cov).mean().item()), 1e-12)
        base_lam = max(float(damp) * mean_diag, 1e-10)
        idx = torch.arange(self.hidden_size, device=self.device)
        for mult in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6):
            lam = base_lam * mult
            c_reg = cov.clone()
            c_reg[idx, idx] += lam
            try:
                return torch.linalg.cholesky(c_reg), lam
            except RuntimeError:
                continue
        raise RuntimeError("Failed to compute FP64 Cholesky factor of Sigma_x")

    @torch.no_grad()
    def compute_joint_svd(
        self,
        w_k_nope: torch.Tensor,
        w_v: torch.Tensor,
        *,
        c_kv: int = 768,
        damp: float = 1e-4,
        balance_factors: bool = True,
        out_dtype: torch.dtype | None = None,
    ) -> TransMLAJointSVDResult:
        """Compute Cholesky-whitened joint SVD of ``[W_{k,nope}; W_v] -> (W_dkv, W_uk, W_uv)``.

        Minimizes ``tr((W_joint - W_hat_joint) Sigma_x (W_joint - W_hat_joint)^T)`` exactly
        for target latent dimension ``c_kv`` (e.g. ``768`` or ``512``).
        """
        if w_k_nope.ndim != 2 or w_v.ndim != 2:
            raise ValueError("w_k_nope and w_v must be 2D matrices")
        if w_k_nope.shape[1] != self.hidden_size or w_v.shape[1] != self.hidden_size:
            raise ValueError(
                f"Expected in_features={self.hidden_size}, got {w_k_nope.shape[1]} and {w_v.shape[1]}"
            )
        if c_kv <= 0:
            raise ValueError(f"c_kv must be positive, got {c_kv}")

        orig_device = w_k_nope.device
        target_dtype = out_dtype or w_k_nope.dtype
        d_k_nope = w_k_nope.shape[0]

        cov = self.covariance(normalize=True)
        l_x, used_damp = self.cholesky_factor(damp=damp)

        w_joint = torch.cat(
            [
                w_k_nope.to(device=self.device, dtype=torch.float64),
                w_v.to(device=self.device, dtype=torch.float64),
            ],
            dim=0,
        )  # [d_k_nope + d_v, D]

        w_whitened = w_joint @ l_x
        u, s, vh = torch.linalg.svd(w_whitened, full_matrices=False)
        eff_ckv = min(int(c_kv), int(s.shape[0]))

        s_sq = s.pow(2)
        total_energy = float(s_sq.sum().item())
        retained_energy = float(s_sq[:eff_ckv].sum().item())
        energy_retention = retained_energy / max(total_energy, 1e-18)
        cond_num = float((s[0] / torch.clamp(s[-1], min=1e-18)).item()) if s.numel() > 0 else 1.0

        u_r = u[:, :eff_ckv]
        s_r = torch.clamp(s[:eff_ckv], min=0.0)
        vh_r = vh[:eff_ckv, :]

        if balance_factors:
            sqrt_s = torch.sqrt(s_r)
            u_part = u_r * sqrt_s.unsqueeze(0)  # [d_k_nope + d_v, c_kv]
            rhs = sqrt_s.unsqueeze(1) * vh_r  # [c_kv, D]
        else:
            u_part = u_r * s_r.unsqueeze(0)
            rhs = vh_r

        # Solve W_dkv @ L_x = rhs  <=>  L_x^T @ W_dkv^T = rhs^T
        w_dkv64 = torch.linalg.solve_triangular(l_x.T, rhs.T, upper=True).T

        if balance_factors:
            norm_u = float(u_part.norm().item())
            norm_d = float(w_dkv64.norm().item())
            if norm_u > 1e-12 and norm_d > 1e-12:
                c_bal = math.sqrt(norm_u / norm_d)
                u_part = u_part / c_bal
                w_dkv64 = w_dkv64 * c_bal

        w_uk64 = u_part[:d_k_nope, :]
        w_uv64 = u_part[d_k_nope:, :]

        # Exact activation-weighted reconstruction telemetry
        w_hat64 = u_part @ w_dkv64
        diff = w_joint - w_hat64
        weighted_err_sq = float(torch.sum((diff @ cov) * diff).item())
        weighted_sig_sq = float(torch.sum((w_joint @ cov) * w_joint).item())
        weighted_mse = weighted_err_sq / float(w_joint.shape[0])
        weighted_rel_error = math.sqrt(max(weighted_err_sq, 0.0) / max(weighted_sig_sq, 1e-18))

        return TransMLAJointSVDResult(
            w_dkv=w_dkv64.to(device=orig_device, dtype=target_dtype).contiguous(),
            w_uk=w_uk64.to(device=orig_device, dtype=target_dtype).contiguous(),
            w_uv=w_uv64.to(device=orig_device, dtype=target_dtype).contiguous(),
            c_kv=eff_ckv,
            num_tokens_accumulated=self.num_tokens,
            used_damp=used_damp,
            energy_retention=energy_retention,
            weighted_mse=weighted_mse,
            weighted_rel_error=weighted_rel_error,
            condition_number=cond_num,
            top_singular_values=[float(v) for v in s[: min(16, s.numel())].tolist()],
        )

    @torch.no_grad()
    def compute_from_full_kv(
        self,
        w_k_full: torch.Tensor,
        w_v: torch.Tensor,
        *,
        num_kv_heads: int = 4,
        head_dim: int = 256,
        rope_dim: int = 64,
        c_kv: int = 768,
        damp: float = 1e-4,
        balance_factors: bool = True,
    ) -> tuple[torch.Tensor, TransMLAJointSVDResult]:
        """PESQ-shielded helper: slices ``W_{k,rope}`` untouched and runs joint SVD on ``[W_{k,nope}; W_v]``."""
        expected_k = num_kv_heads * head_dim
        if w_k_full.shape != (expected_k, self.hidden_size):
            raise ValueError(
                f"Expected w_k_full shape ({expected_k}, {self.hidden_size}), got {tuple(w_k_full.shape)}"
            )
        k_view = w_k_full.reshape(num_kv_heads, head_dim, self.hidden_size)
        w_k_rope = k_view[:, :rope_dim, :].reshape(num_kv_heads * rope_dim, self.hidden_size).contiguous()
        w_k_nope = k_view[:, rope_dim:, :].reshape(num_kv_heads * (head_dim - rope_dim), self.hidden_size)
        svd_res = self.compute_joint_svd(
            w_k_nope,
            w_v,
            c_kv=c_kv,
            damp=damp,
            balance_factors=balance_factors,
        )
        return w_k_rope, svd_res
