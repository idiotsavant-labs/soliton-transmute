"""Lyapunov Residence-Time Weighted RA-GPTQ and FP32 ``dt_bias`` Drift Zeroing.

Implements the exact mathematical primitives from ``arq_sinergica.md`` (Sections 5.3.3,
17.1.2, 17.2.2, 17.2.3, A.2.1.3, A.2.2.1):

1. **O(T * H_v) Reverse-Cumulative Lyapunov Weights:**
   .. math::
       \\omega_t = \\frac{1}{H_v} \\sum_{h=1}^{H_v} \\beta_{t,h}^2
       \\sum_{\\tau=t}^{T-1} \\left(\\prod_{s=t+1}^{\\tau} \\alpha_{s,h}^2\\right) \\|q_{\\tau,h}\\|_2^2

   Evaluated via exact backward recurrence
   ``R[t] = ||q[t]||^2 + alpha[t+1]^2 * R[t+1]`` in ``O(T * H_v)`` time.

2. **RA-GPTQ with Explicit Layer-7 Pre-Weight ``H_n`` Rule:**
   Builds ``H_lyap = sum_t omega_t x_t x_t^T`` and quantizes via damped Cholesky GPTQ.
   On Layer 7 (or any layer with exact ``g[c] == 0`` RMSNorm notch channels such as
   channel ``#3994``), computes the Hessian on the pre-weight normalized activation ``n``
   and isolates notch channels so Cholesky never produces NaNs and massive-activation
   energy never leaks into rotated MLPs.

3. **3-Step Scalar Newton ``dt_bias`` FP32 Drift Zeroing:**
   Per V-head Newton solver finding ``delta_dt_bias`` such that
   ``E[g_quant(dt_bias + delta) - g_bf16] == 0`` within ``< 1e-6``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass
class RAGPTQResult:
    """Output of Lyapunov-weighted RA-GPTQ quantization."""

    qweight: torch.Tensor
    scales: torch.Tensor
    weight_deq: torch.Tensor
    hessian_loss: float
    rel_frob_error: float
    bits: int
    group_size: int
    notch_channels: tuple[int, ...]


@dataclass
class DtBiasCalibrationResult:
    """Output of 3-step scalar Newton FP32 ``dt_bias`` drift zeroing."""

    dt_bias_new: torch.Tensor
    delta_dt_bias: torch.Tensor
    initial_mean_drift: torch.Tensor
    final_mean_drift: torch.Tensor
    max_abs_drift: float
    num_steps: int


def _prepare_q_energy(q: torch.Tensor, h_v: int) -> torch.Tensor:
    """Compute ``||q_{tau, h}||_2^2`` aligned to ``[T, H_v]`` in float64.

    Accepts ``q`` of shape:
    - ``[T, H_v, d_k]`` (one query vector per V-head),
    - ``[T, H_k, d_k]`` with ``H_v % H_k == 0`` (GDN 16 K-heads -> 48 V-heads broadcast),
    - ``[T, H_v]`` (precomputed squared norms ``||q||^2``).
    """
    q64 = q.to(dtype=torch.float64)
    if q64.ndim == 3:
        q_norm_sq = (q64 * q64).sum(dim=-1)  # [T, H_q]
    elif q64.ndim == 2:
        q_norm_sq = q64
    else:
        raise ValueError(f"Expected q with 2 or 3 dims, got shape {tuple(q.shape)}")

    h_q = q_norm_sq.shape[1]
    if h_q == h_v:
        return q_norm_sq
    if h_v % h_q == 0:
        repeat = h_v // h_q
        return q_norm_sq.repeat_interleave(repeat, dim=1)
    raise ValueError(f"Cannot align q heads ({h_q}) to H_v ({h_v})")


def compute_lyapunov_weights(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    q: torch.Tensor,
    *,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute exact Lyapunov residence-time weights ``omega_t`` in ``O(T * H_v)`` time.

    Parameters
    ----------
    alpha:
        Decay tensor ``alpha_{t, h}`` of shape ``[T, H_v]`` (typically in ``(0, 1]``).
    beta:
        Update rate tensor ``beta_{t, h}`` of shape ``[T, H_v]``.
    q:
        Query tensor of shape ``[T, H_v, d_k]`` or ``[T, H_k, d_k]`` (with ``H_v % H_k == 0``)
        or precomputed squared norms ``[T, H_v]``.
    normalize:
        If True, divide ``omega`` by its mean so ``mean(omega) == 1.0``.
    dtype:
        Output floating-point dtype.

    Returns
    -------
    torch.Tensor
        Weight vector ``omega`` of shape ``[T]``.
    """
    if alpha.ndim != 2 or beta.ndim != 2:
        raise ValueError(
            f"alpha and beta must be 2D [T, H_v], got {tuple(alpha.shape)} and {tuple(beta.shape)}"
        )
    if alpha.shape != beta.shape:
        raise ValueError(f"Shape mismatch: alpha {tuple(alpha.shape)} vs beta {tuple(beta.shape)}")

    t_len, h_v = alpha.shape
    if t_len == 0:
        return torch.empty((0,), dtype=dtype, device=alpha.device)

    alpha_sq = alpha.to(dtype=torch.float64).pow(2)
    beta_sq = beta.to(dtype=torch.float64).pow(2)
    q_energy = _prepare_q_energy(q, h_v)
    if q_energy.shape[0] != t_len:
        raise ValueError(f"Sequence length mismatch: q has T={q_energy.shape[0]}, expected {t_len}")

    # Exact reverse-cumulative recurrence:
    # R[T-1] = E[T-1]
    # R[t]   = E[t] + alpha[t+1]^2 * R[t+1]
    rev_acc = torch.empty((t_len, h_v), dtype=torch.float64, device=alpha.device)
    running = q_energy[-1]
    rev_acc[-1] = running
    for t in range(t_len - 2, -1, -1):
        running = q_energy[t] + alpha_sq[t + 1] * running
        rev_acc[t] = running

    omega = (beta_sq * rev_acc).mean(dim=1)  # (1 / H_v) * sum_h beta_{t,h}^2 * R_{t,h}
    if normalize:
        mean_val = omega.mean()
        if mean_val > 0:
            omega = omega / mean_val
    return omega.to(dtype=dtype)


def compute_lyapunov_weights_naive(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    q: torch.Tensor,
    *,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference ``O(T^2 * H_v)`` implementation of ``omega_t`` for parity verification."""
    t_len, h_v = alpha.shape
    alpha_sq = alpha.to(dtype=torch.float64).pow(2)
    beta_sq = beta.to(dtype=torch.float64).pow(2)
    q_energy = _prepare_q_energy(q, h_v)

    omega = torch.zeros((t_len,), dtype=torch.float64, device=alpha.device)
    for t in range(t_len):
        prod = torch.ones((h_v,), dtype=torch.float64, device=alpha.device)
        acc = q_energy[t].clone()
        for tau in range(t + 1, t_len):
            prod = prod * alpha_sq[tau]
            acc = acc + prod * q_energy[tau]
        omega[t] = (beta_sq[t] * acc).mean()

    if normalize:
        mean_val = omega.mean()
        if mean_val > 0:
            omega = omega / mean_val
    return omega.to(dtype=dtype)


def detect_notch_channels(
    rmsnorm_weight: torch.Tensor | None,
    *,
    is_plus_one_offset: bool = False,
    notch_tol: float = 1e-12,
) -> list[int]:
    """Identify exact zero / notch channels in an RMSNorm weight vector.

    Parameters
    ----------
    rmsnorm_weight:
        Effective RMSNorm scale vector ``g`` (or raw ``gamma`` if ``is_plus_one_offset=True``
        so effective scale is ``1 + gamma``).
    is_plus_one_offset:
        Set True for Qwen3.8 ``RMSNorm_{+1}`` raw parameters ``gamma`` where ``g = 1 + gamma``.
    notch_tol:
        Absolute threshold below which a channel is classified as an exact notch (``g[c] == 0``).
    """
    if rmsnorm_weight is None:
        return []
    eff_g = (1.0 + rmsnorm_weight.to(torch.float64)) if is_plus_one_offset else rmsnorm_weight.to(torch.float64)
    mask = eff_g.abs() <= notch_tol
    return torch.nonzero(mask, as_tuple=False).flatten().tolist()


def build_lyapunov_hessian(
    x: torch.Tensor,
    omega: torch.Tensor | None = None,
    *,
    layer_idx: int | None = None,
    rmsnorm_weight: torch.Tensor | None = None,
    pre_weight_n: torch.Tensor | None = None,
    is_plus_one_offset: bool = False,
    notch_tol: float = 1e-12,
    normalize_omega: bool = True,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Build ``H_lyap = sum_t omega_t x_t x_t^T`` with explicit Layer-7 ``H_n`` notch protection.

    In Layer 7 (``L7.post_attention_layernorm``), channel ``#3994`` has exact ``g[c] == 0``.
    Measuring the Hessian after absorbing ``g`` leaves a zero row/column (causing singular
    Cholesky / NaNs) and folding ``g`` across a global rotation ``Q_res`` leaks massive-activation
    energy into rotated MLPs. When ``layer_idx == 7`` or notch channels are detected:
    - If ``pre_weight_n`` (the unit-normalized activation before scaling by ``g``) is supplied,
      we compute ``H_n = sum_t omega_t n_t n_t^T`` directly on ``n`` and record the notch mask.
    - If only ``x`` (post-weight) and ``rmsnorm_weight`` are supplied, we recover ``n`` on
      non-notch channels, zero out cross-terms on notch channels (preventing leakage), and set
      a well-conditioned diagonal on notch indices so Cholesky is guaranteed finite.
    """
    orig_device = x.device
    work_device = torch.device(device) if device is not None else orig_device
    if x.ndim == 3:
        x_2d = x.reshape(-1, x.shape[-1]).to(device=work_device)
    elif x.ndim == 2:
        x_2d = x.to(device=work_device)
    else:
        raise ValueError(f"Expected x of shape [T, D] or [B, T, D], got {tuple(x.shape)}")

    t_len, dim = x_2d.shape
    notch_channels = detect_notch_channels(
        rmsnorm_weight, is_plus_one_offset=is_plus_one_offset, notch_tol=notch_tol
    )
    use_h_n_rule = (layer_idx == 7) or (len(notch_channels) > 0) or (pre_weight_n is not None)
    use_fp32_cuda = work_device.type == "cuda" and dim >= 8192
    acc_dtype = torch.float32 if use_fp32_cuda else torch.float64

    if omega is None:
        w = torch.ones((t_len,), dtype=acc_dtype, device=work_device)
    else:
        w = omega.reshape(-1).to(dtype=acc_dtype, device=work_device)
        if w.shape[0] != t_len:
            raise ValueError(f"omega length {w.shape[0]} != T {t_len}")
        w = torch.clamp(w, min=0.0)
        if normalize_omega and w.sum() > 0:
            w = w * (t_len / w.sum())

    if use_h_n_rule and pre_weight_n is not None:
        n_2d = pre_weight_n.reshape(-1, dim).to(dtype=acc_dtype, device=work_device)
        if n_2d.shape[0] != t_len:
            raise ValueError(f"pre_weight_n length {n_2d.shape[0]} != T {t_len}")
        act = n_2d
        mode = "pre_weight_H_n"
    elif use_h_n_rule and rmsnorm_weight is not None and len(notch_channels) > 0:
        # Reconstruct pre-weight n safely on non-notch channels; isolate notch channels
        eff_g = (
            1.0 + rmsnorm_weight.to(dtype=acc_dtype, device=work_device)
            if is_plus_one_offset
            else rmsnorm_weight.to(dtype=acc_dtype, device=work_device)
        )
        safe_g = torch.where(eff_g.abs() <= notch_tol, torch.ones_like(eff_g), eff_g)
        act = x_2d.to(dtype=acc_dtype) / safe_g.unsqueeze(0)
        act[:, notch_channels] = 0.0
        mode = "reconstructed_H_n_isolated"
    else:
        act = x_2d.to(dtype=acc_dtype)
        mode = "standard_H_lyap"

    weighted_act = act * torch.sqrt(w).unsqueeze(1)
    h_mat = weighted_act.T @ weighted_act  # [D, D]
    # Symmetrize explicitly against floating-point drift
    h_mat = 0.5 * (h_mat + h_mat.T)

    # Isolate notch channels so massive-activation energy cannot couple across columns
    if notch_channels:
        diag_vals = torch.diag(h_mat)
        non_notch_mask = torch.ones((dim,), dtype=torch.bool, device=h_mat.device)
        non_notch_mask[notch_channels] = False
        ref_diag = (
            diag_vals[non_notch_mask].mean()
            if non_notch_mask.any()
            else torch.tensor(1.0, dtype=acc_dtype, device=h_mat.device)
        )
        ref_diag = torch.clamp(ref_diag, min=1e-6)
        ref_val = float(ref_diag.item())
        for c in notch_channels:
            h_mat[c, :] = 0.0
            h_mat[:, c] = 0.0
            # Keep strictly positive well-conditioned diagonal equal to ref_diag
            # so a massive-activation notch spike never inflates mean_diag Cholesky damping
            h_mat[c, c] = ref_val

    meta: dict[str, object] = {
        "mode": mode,
        "layer_idx": layer_idx,
        "used_h_n_rule": use_h_n_rule,
        "notch_channels": notch_channels,
        "omega_sum": float(w.sum().item()),
        "trace": float(torch.trace(h_mat).item()),
    }
    if device is not None and work_device != orig_device:
        h_mat = h_mat.to(orig_device)
    return h_mat, meta


def _symmetric_quantize_group(
    w_group: torch.Tensor,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-row quantization of a weight group ``[out, g]``."""
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    max_abs = w_group.abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(max_abs / float(qmax), min=1e-12)
    q = torch.clamp(torch.round(w_group / scale), qmin, qmax)
    w_deq = q * scale
    return q, scale.squeeze(1), w_deq


def ra_gptq_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 64,
    block_size: int = 128,
    damp_percent: float = 0.01,
    actorder: bool = True,
    notch_channels: Sequence[int] | None = None,
    device: torch.device | str | None = None,
) -> RAGPTQResult:
    """Damped Cholesky RA-GPTQ quantization using a Lyapunov-weighted Hessian.

    Parameters
    ----------
    weight:
        Weight matrix ``[out_features, in_features]``.
    hessian:
        Symmetric positive semi-definite Hessian ``[in_features, in_features]``.
    bits:
        Bit-width (e.g., 4, 6, 8).
    group_size:
        Quantization group size along ``in_features`` (``<= 0`` for per-channel).
    block_size:
        Blocked GPTQ column update size.
    damp_percent:
        Diagonal damping fraction of mean Hessian diagonal.
    actorder:
        Order columns by descending Hessian diagonal for optimal error diffusion.
    notch_channels:
        Optional list of exact ``g[c] == 0`` notch channels (e.g., Layer 7 channel ``#3994``).
        Notch columns are decoupled in the Hessian so zero/massive-activation channels
        never inject NaNs or leak quantization error into rotated MLP columns.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if hessian.shape != (in_features, in_features):
        raise ValueError(
            f"Hessian shape {tuple(hessian.shape)} does not match in_features={in_features}"
        )

    orig_device = weight.device
    work_device = torch.device(device) if device is not None else orig_device
    # On CUDA with large 27B layers (in_features >= 2048), run blocked GPTQ in FP32
    # for 30-50x GPU speedup (consumer RTX FP64 is 1/64 rate), keeping CPU/small layers in FP64.
    use_fp32_loop = work_device.type == "cuda" and in_features >= 2048
    loop_dtype = torch.float32 if use_fp32_loop else torch.float64
    chol_dtype = torch.float32 if (work_device.type == "cuda" and in_features > 8192) else torch.float64

    w_orig = weight.to(device=work_device, dtype=loop_dtype)
    w = w_orig.clone()
    h = hessian.to(dtype=chol_dtype, device=work_device).clone()
    h = 0.5 * (h + h.T)

    notch_tuple = tuple(sorted({int(c) for c in (notch_channels or []) if 0 <= int(c) < in_features}))

    # Enforce strict notch decoupling in H so error diffusion never mixes notch energy
    if notch_tuple:
        diag_h = torch.diag(h)
        non_notch = torch.ones((in_features,), dtype=torch.bool, device=work_device)
        non_notch[list(notch_tuple)] = False
        ref_d = (
            diag_h[non_notch].mean()
            if non_notch.any()
            else torch.tensor(1.0, dtype=chol_dtype, device=work_device)
        )
        ref_d = torch.clamp(ref_d, min=1e-6)
        ref_d_val = float(ref_d.item())
        for c in notch_tuple:
            h[c, :] = 0.0
            h[:, c] = 0.0
            h[c, c] = ref_d_val

    # Handle dead columns cleanly
    diag = torch.diag(h)
    dead = diag <= 1e-15
    if dead.any():
        h[dead, :] = 0.0
        h[:, dead] = 0.0
        h[dead, dead] = 1.0
        w[:, dead] = 0.0

    # Column ordering (actorder)
    if actorder:
        perm = torch.argsort(torch.diag(h), descending=True)
        w = w[:, perm]
        h = h[perm][:, perm]
        invperm = torch.argsort(perm)
    else:
        perm = torch.arange(in_features, device=work_device)
        invperm = perm

    # Damped Cholesky inverse of H with automatic damping escalation if ill-conditioned
    mean_diag = float(torch.diag(h).mean().item())
    base_damp = max(damp_percent * mean_diag, 1e-8)
    idx = torch.arange(in_features, device=work_device)
    h_inv_chol: torch.Tensor | None = None
    for scale_mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0):
        h_damped = h.clone()
        h_damped[idx, idx] += base_damp * scale_mult
        try:
            chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(chol)
            # Upper Cholesky factor of H^{-1} used by GPTQ
            h_inv_chol = torch.linalg.cholesky(h_inv, upper=True).to(dtype=loop_dtype)
            break
        except RuntimeError:
            continue
    if h_inv_chol is None:
        raise RuntimeError("Failed to compute Cholesky factorization of damped Hessian")

    eff_group = in_features if group_size <= 0 else min(group_size, in_features)
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax

    # Precompute per-group scales in original column order if actorder=True,
    # or update per group on the fly when actorder=False
    w_deq_perm = torch.zeros_like(w)
    q_perm = torch.zeros((out_features, in_features), dtype=torch.int8, device=work_device)

    num_groups = (in_features + eff_group - 1) // eff_group
    scales_orig = torch.zeros((out_features, num_groups), dtype=torch.float32, device=work_device)
    if actorder:
        for g_idx in range(num_groups):
            c0 = g_idx * eff_group
            c1 = min(c0 + eff_group, in_features)
            max_abs = w_orig[:, c0:c1].abs().amax(dim=1)
            scales_orig[:, g_idx] = torch.clamp(max_abs / float(qmax), min=1e-12).to(torch.float32)

    # Pre-transfer group index lookup once to avoid per-column GPU->CPU .item() syncs!
    g_idx_list = (perm // eff_group).cpu().tolist()

    for i1 in range(0, in_features, block_size):
        i2 = min(i1 + block_size, in_features)
        count = i2 - i1

        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        q_int1 = torch.zeros((out_features, count), dtype=torch.int8, device=work_device)
        err1 = torch.zeros_like(w1)
        hinv1 = h_inv_chol[i1:i2, i1:i2]

        for i in range(count):
            col_perm = i1 + i
            g_idx = g_idx_list[col_perm]

            if (not actorder) and (col_perm % eff_group == 0):
                g_end = min(col_perm + eff_group, in_features)
                max_abs = w[:, col_perm:g_end].abs().amax(dim=1)
                scales_orig[:, g_idx] = torch.clamp(max_abs / float(qmax), min=1e-12).to(torch.float32)

            s_col = scales_orig[:, g_idx].to(dtype=loop_dtype)
            w_col = w1[:, i]
            d = hinv1[i, i]
            q_int = torch.clamp(torch.round(w_col / s_col), qmin, qmax)
            q_val = q_int * s_col

            q1[:, i] = q_val
            q_int1[:, i] = q_int.to(torch.int8)
            err = (w_col - q_val) / d
            w1[:, i:] -= err.unsqueeze(1) * hinv1[i, i:].unsqueeze(0)
            err1[:, i] = err

        w_deq_perm[:, i1:i2] = q1
        q_perm[:, i1:i2] = q_int1
        if i2 < in_features:
            w[:, i2:] -= err1 @ h_inv_chol[i1:i2, i2:]

    weight_deq = w_deq_perm[:, invperm].to(dtype=weight.dtype)
    qweight = q_perm[:, invperm]

    # Compute exact Hessian-weighted reconstruction loss tr((W - W_hat) H (W - W_hat)^T)
    diff = w_orig - weight_deq.to(dtype=loop_dtype)
    h_orig = hessian.to(dtype=loop_dtype, device=work_device)
    hessian_loss = float(torch.sum((diff @ h_orig) * diff).item())
    rel_frob = float((diff.norm() / (w_orig.norm() + 1e-12)).item())

    if device is not None and work_device != orig_device:
        qweight = qweight.to(orig_device)
        scales_orig = scales_orig.to(orig_device)
        weight_deq = weight_deq.to(orig_device)

    return RAGPTQResult(
        qweight=qweight,
        scales=scales_orig,
        weight_deq=weight_deq,
        hessian_loss=hessian_loss,
        rel_frob_error=rel_frob,
        bits=bits,
        group_size=eff_group,
        notch_channels=notch_tuple,
    )


def zero_dt_bias_drift(
    a_quant: torch.Tensor,
    g_bf16: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_steps: int = 3,
    mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> DtBiasCalibrationResult:
    """3-step scalar Newton FP32 ``dt_bias`` drift zeroing per GDN V-head.

    Solves for ``delta_dt_bias`` per head ``h`` such that:
    .. math::
        \\mathbb{E}_t\\big[g_t^{\\mathrm{quant}}(b_h + \\Delta b_h) - g_t^{\\mathrm{BF16}}\\big] = 0

    where ``g_t(b) = -exp(A_log_h) * softplus(a_quant_{t,h} + b)``.
    Because ``dg/db = -exp(A_log_h) * sigmoid(a_quant_{t,h} + b) < 0`` strictly everywhere,
    scalar Newton converges quadratically within 3 iterations to ``< 1e-8`` (well below ``1e-6``).

    Parameters
    ----------
    a_quant:
        Quantized pre-activations ``in_proj_a(x)`` of shape ``[T, H_v]`` or ``[B, T, H_v]``.
    g_bf16:
        Reference BF16/FP32 log-decays of matching shape ``[T, H_v]`` or ``[B, T, H_v]``.
    a_log:
        FP32 ``A_log`` parameter of shape ``[H_v]``.
    dt_bias:
        Initial FP32 ``dt_bias`` parameter of shape ``[H_v]``.
    num_steps:
        Number of Newton iterations (default ``3`` per spec).
    mask:
        Optional boolean/float mask of shape ``[T]`` or ``[B, T]`` selecting tokens
        (e.g. ``t in [4k, 32k]``).
    device:
        Optional compute device override.
    """
    if a_quant.shape != g_bf16.shape:
        raise ValueError(f"Shape mismatch: a_quant {tuple(a_quant.shape)} vs g_bf16 {tuple(g_bf16.shape)}")

    orig_device = dt_bias.device
    work_device = torch.device(device) if device is not None else a_quant.device
    h_v = a_quant.shape[-1]
    a_q = a_quant.reshape(-1, h_v).to(dtype=torch.float64, device=work_device)
    g_ref = g_bf16.reshape(-1, h_v).to(dtype=torch.float64, device=work_device)
    if mask is not None:
        m = mask.reshape(-1).to(dtype=torch.bool, device=work_device)
        a_q = a_q[m]
        g_ref = g_ref[m]

    exp_a = torch.exp(a_log.to(dtype=torch.float64, device=work_device))  # [H_v]
    b0 = dt_bias.to(dtype=torch.float64, device=work_device)
    target_mean_g = g_ref.mean(dim=0)  # [H_v]

    def _mean_g_and_deriv(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = a_q + b.unsqueeze(0)  # [N, H_v]
        mean_g = -exp_a * F.softplus(u).mean(dim=0)
        deriv = -exp_a * torch.sigmoid(u).mean(dim=0)
        return mean_g, deriv

    init_g, _ = _mean_g_and_deriv(b0)
    initial_drift = init_g - target_mean_g

    b = b0.clone()
    for _ in range(num_steps):
        mean_g, deriv = _mean_g_and_deriv(b)
        residual = mean_g - target_mean_g
        # deriv is strictly negative; guard extreme underflow
        safe_deriv = torch.where(deriv.abs() < 1e-12, torch.full_like(deriv, -1e-12), deriv)
        step = residual / safe_deriv
        b = b - step

    final_g, _ = _mean_g_and_deriv(b)
    final_drift = final_g - target_mean_g
    delta = b - b0

    out_dev = orig_device if (device is not None and work_device != orig_device) else work_device
    return DtBiasCalibrationResult(
        dt_bias_new=b.to(dtype=torch.float32, device=out_dev),
        delta_dt_bias=delta.to(dtype=torch.float32, device=out_dev),
        initial_mean_drift=initial_drift.to(dtype=torch.float32, device=out_dev),
        final_mean_drift=final_drift.to(dtype=torch.float32, device=out_dev),
        max_abs_drift=float(final_drift.abs().max().item()),
        num_steps=num_steps,
    )
