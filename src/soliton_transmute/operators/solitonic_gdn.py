"""Solitonic Gated DeltaNet (Solitonic-GDN) operators and layer transmutation.

Implements all six Soliton-Core upgrades on top of Qwen3.5/Qwen3.8 GatedDeltaNet:
  1. SO(2)^{d_k/2} data-dependent gauge rotation with zero-init (exact identity at
     step 0) and FP64 ``mod 2*pi`` chunk-boundary wrapping (BT=64) to eliminate FP32
     ULP phase drift over 1M+ tokens.
  2. Householder-Cayley ``beta_t = 2 * sigmoid(-softplus(ln 2 - b_t) + delta_b_t)``
     in ``(0, 2)`` with exact step-0 calibration (``delta_b_t = 0 => beta_t == sigmoid(b_t)``).
  3. Inverse-free causal relative WY BBP anisotropic decay (rank ``r=8``, never
     computing ``D_c^{-t}``) combined with the Split-Subspace Ginzburg-Landau spectral
     filter exclusively on ``S_perp / max(sigma_r, sigma_bbp, eps)`` in ``[0, 1]``
     (``(gamma, kappa, mu) = (0.08, 0.36, 0.28)``, ``f'(sigma) >= 0.60 > 0``,
     anti-zombie guard ``alpha_chunk > 0.30``).
  4. Darboux-Split discrete memory (``M=24`` slots, differentiable soft slot
     addressing, EMA recency ``rho_u=0.999``, Modern Hopfield readout, initialized with
     ``lambda_sol = 0.0`` for exact step-0 parity).
  5. Optional ``H_k: H -> HV`` key-head decoupling (exact row replication in
     ``in_proj_qkv`` and ``conv1d.weight``, ``Delta = 0`` at step 0, 0 extra state bytes).
  6. Optional activation-aware SVD compression of ``in_proj_z`` (``W_z L_x -> B_z A_z``
     + intensity gate) and exact internal Walsh-Hadamard state conjugation
     ``S_tilde = H_V @ S @ H_K.T``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

TWO_PI: float = 2.0 * math.pi
LN_2: float = math.log(2.0)


# ---------------------------------------------------------------------------
# 1. Exact Qwen3.5 GDN Primitives (L2-norm, Causal Conv1d, RMSNormGated)
# ---------------------------------------------------------------------------


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """FLA-aligned L2 normalization used by Qwen3.5 GatedDeltaNet."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def causal_depthwise_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str = "silu",
) -> torch.Tensor:
    """Causal depthwise 1D convolution matching Qwen3.5 GatedDeltaNet.

    Args:
        x: Tensor of shape ``(B, C, T)``.
        weight: Tensor of shape ``(C, 1, K)`` or ``(C, K)``.
        activation: Activation name (``"silu"`` or ``None``).
    """
    if weight.ndim == 2:
        w = weight.unsqueeze(1)
    else:
        w = weight
    channels = x.shape[1]
    seq_len = x.shape[2]
    kernel_size = w.shape[-1]
    out = F.conv1d(
        x.to(w.dtype),
        weight=w,
        bias=None,
        padding=kernel_size - 1,
        groups=channels,
    )[:, :, :seq_len]
    if activation == "silu":
        out = F.silu(out)
    return out.to(x.dtype)


class RMSNormGated(nn.Module):
    """Exact Qwen3.5 GatedDeltaNet RMSNormGated (standard weight, NOT zero-centered)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        x = self.weight * x.to(input_dtype)
        x = x * F.silu(gate.float())
        return x.to(input_dtype)


# ---------------------------------------------------------------------------
# 2. SO(2)^{d_k/2} Gauge Rotation with FP64 mod 2*pi Chunk-Boundary Wrapping
# ---------------------------------------------------------------------------


def so2_chunk_phase_wrap_fp64(
    delta_theta_chunk: torch.Tensor,
    boundary_phase_fp64: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate per-token phase increments in FP64 with exact ``mod 2*pi`` wrapping.

    Args:
        delta_theta_chunk: Phase increments of shape ``(..., chunk_len, n_planes)``.
        boundary_phase_fp64: Previous chunk boundary phase in ``[0, 2*pi)`` of shape
            ``(..., n_planes)`` in ``torch.float64``. If ``None``, starts at zero.

    Returns:
        ``(theta_chunk_fp64, next_boundary_phase_fp64)``, both wrapped to ``[0, 2*pi)``.
    """
    d_fp64 = delta_theta_chunk.to(torch.float64)
    if boundary_phase_fp64 is None:
        base = torch.zeros(
            d_fp64.shape[:-2] + (d_fp64.shape[-1],),
            dtype=torch.float64,
            device=d_fp64.device,
        )
    else:
        base = boundary_phase_fp64.to(dtype=torch.float64, device=d_fp64.device)
    intra = torch.cumsum(d_fp64, dim=-2)
    theta = torch.remainder(base.unsqueeze(-2) + intra, TWO_PI)
    next_boundary = theta[..., -1, :].contiguous()
    return theta, next_boundary


def accumulate_so2_phase_fp64(
    delta_theta: torch.Tensor,
    chunk_size: int = 64,
    init_phase_fp64: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-boundary FP64 ``mod 2*pi`` phase accumulator over a full sequence.

    Args:
        delta_theta: Shape ``(B, H, T, d_k // 2)``.
        chunk_size: Boundary wrap interval ``BT`` (default 64).
        init_phase_fp64: Optional initial phase ``(B, H, d_k // 2)`` in FP64.

    Returns:
        ``(theta_fp64, final_phase_fp64)`` where ``theta_fp64`` has shape
        ``(B, H, T, d_k // 2)`` in ``[0, 2*pi)``.
    """
    b, h, seq_len, n_planes = delta_theta.shape
    boundary = (
        torch.zeros((b, h, n_planes), dtype=torch.float64, device=delta_theta.device)
        if init_phase_fp64 is None
        else torch.remainder(init_phase_fp64.to(torch.float64), TWO_PI)
    )
    chunks_out: list[torch.Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        theta_c, boundary = so2_chunk_phase_wrap_fp64(delta_theta[:, :, start:end, :], boundary)
        chunks_out.append(theta_c)
    if not chunks_out:
        return torch.empty_like(delta_theta, dtype=torch.float64), boundary
    return torch.cat(chunks_out, dim=2), boundary


def apply_so2_rotation(x: torch.Tensor, theta_fp64: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal ``SO(2)^{d_k/2}`` rotation ``R(theta)`` to ``x``.

    Args:
        x: Tensor of shape ``(..., d_k)`` with even ``d_k``.
        theta_fp64: Angles of shape ``(..., d_k // 2)`` (computed in FP64).

    Returns:
        Rotated tensor of same shape and dtype as ``x``.
    """
    cos = torch.cos(theta_fp64).to(dtype=x.dtype)
    sin = torch.sin(theta_fp64).to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).reshape(x.shape)


# ---------------------------------------------------------------------------
# 3. Householder-Cayley beta in (0, 2) with Exact Step-0 Calibration
# ---------------------------------------------------------------------------


def householder_cayley_beta(
    b_orig: torch.Tensor,
    delta_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Householder-Cayley step size ``beta in (0, 2)`` with exact step-0 parity.

    Uses the exact identity:
        ``2 * sigmoid(-softplus(ln(2) - b)) == sigmoid(b)`` for all ``b in R``.
    When ``delta_b == 0`` (initialized to exact zeros), this reproduces the original
    Qwen3.5 ``beta = sigmoid(b)`` in ``(0, 1)`` identically, while allowing ``delta_b > 0``
    during healing to smoothly unlock ``beta in (1, 2)`` (negative eigenvalues / full
    Householder reflections ``I - beta * k k^T``).
    """
    b_f = b_orig.float()
    b_prime = -F.softplus(LN_2 - b_f)
    if delta_b is not None:
        b_prime = b_prime + delta_b.float()
    return 2.0 * torch.sigmoid(b_prime)


# ---------------------------------------------------------------------------
# 4. Split-Subspace Ginzburg-Landau Filter (Exact on S_perp in [0, 1])
# ---------------------------------------------------------------------------


def gl_spectral_map(
    sigma: torch.Tensor,
    gamma: float = 0.08,
    kappa: float = 0.36,
    mu: float = 0.28,
) -> torch.Tensor:
    """Cubic-quintic Ginzburg-Landau spectral map ``f(s) = (1 - g)s + k s^3 - m s^5``.

    For ``(gamma, kappa, mu) = (0.08, 0.36, 0.28)``:
      - ``f(0) = 0``, ``f(1) = 1.0`` (continuous at split boundary ``sigma_r``).
      - ``f'(s) = (1 - g) + 3 k s^2 - 5 m s^4 >= 0.60 > 0`` on ``[0, 1]``.
      - Damps sub-threshold noise ``s < sqrt(2/7)`` and stabilizes coherent modes in
        ``(sqrt(2/7), 1)`` toward 1 without overshoot.
    """
    s2 = sigma * sigma
    return sigma * ((1.0 - gamma) + s2 * (kappa - mu * s2))


def gl_spectral_derivative(
    sigma: torch.Tensor,
    gamma: float = 0.08,
    kappa: float = 0.36,
    mu: float = 0.28,
) -> torch.Tensor:
    """Exact derivative ``f'(s) = (1 - gamma) + 3*kappa*s^2 - 5*mu*s^4``."""
    s2 = sigma * sigma
    return (1.0 - gamma) + 3.0 * kappa * s2 - 5.0 * mu * (s2 * s2)


def split_subspace_ginzburg_landau_filter(
    state: torch.Tensor,
    *,
    rank_r: int = 8,
    gamma: float = 0.08,
    kappa: float = 0.36,
    mu: float = 0.28,
    sigma_bbp: float = 1e-3,
    alpha_chunk: torch.Tensor | None = None,
    alpha_floor: float = 0.30,
    eps: float = 1e-6,
    strength: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Split-Subspace Ginzburg-Landau filtering exclusively on ``S_perp``.

    Decomposes ``S = Y_c @ W_c.T + S_perp`` where ``Y_c @ W_c.T = U_r U_r^T S`` is the
    exact rank-``r`` truncated SVD (preserved 100% untouched). Uses stop-grad SVD basis
    extraction ``U_r`` so backward through low-rank chunks never hits degenerate-SV NaNs.
    Normalizes ``S_perp`` by ``scale = max(sigma_r, sigma_bbp, eps)`` so all singular
    values of ``A = S_perp / scale`` lie in ``[0, 1]``, then applies the matrix polynomial
    ``f(A) = (1 - gamma) A + kappa A (A^T A) - mu A (A^T A)^2`` via two GEMMs.

    Anti-zombie guard: heads/chunks with ``alpha_chunk <= alpha_floor`` (default 0.30)
    bypass the filter completely so rapidly decaying states are never resurrected.

    Args:
        state: Recurrent state tensor of shape ``(..., d_k, d_v)``.
        rank_r: Signal subspace rank ``r`` (default 8).
        gamma, kappa, mu: GL coefficients ``(0.08, 0.36, 0.28)``.
        sigma_bbp: Bulk edge floor ``sigma_bbp``.
        alpha_chunk: Optional chunk retention factor ``exp(G_chunk)`` of shape ``(...)``.
        alpha_floor: Anti-zombie threshold (default 0.30).
        eps: Numerical floor.
        strength: Convex blend in ``[0, 1]`` (float or differentiable scalar Tensor).

    Returns:
        ``(S_filtered, U_r)`` where ``U_r`` has shape ``(..., d_k, rank_r)`` (top-``r``
        left singular vectors for BBP anisotropic decay).
    """
    orig_dtype = state.dtype
    s_f = state.float()
    d_k, d_v = s_f.shape[-2], s_f.shape[-1]
    r_eff = min(rank_r, d_k, d_v)

    # Stop-grad SVD basis extraction prevents degenerate singular-value NaN in backward
    with torch.no_grad():
        u, sigma, _ = torch.linalg.svd(s_f.detach(), full_matrices=False)
        u_r = u[..., :, :r_eff]
        sigma_r = sigma[..., r_eff - 1]

    if isinstance(strength, torch.Tensor):
        if (not strength.requires_grad) and float(strength.item()) <= 0.0:
            return state, u_r
    elif strength <= 0.0:
        return state, u_r

    # Exact top-r subspace P_r S = U_r (U_r^T S) == Y_c @ W_c^T (untouched in forward, smooth in backward)
    s_top = torch.matmul(u_r, torch.matmul(u_r.transpose(-1, -2), s_f))
    s_perp = s_f - s_top

    # Normalization scale: max(sigma_r, sigma_bbp, eps) => all sv(A) in [0, 1]
    floor_val = max(float(sigma_bbp), float(eps))
    scale = torch.clamp(sigma_r, min=floor_val).unsqueeze(-1).unsqueeze(-1)
    a = s_perp / scale

    # Exact matrix polynomial evaluation: f(A) = (1-g)A + k A(A^T A) - m A(A^T A)^2
    gram = torch.matmul(a.transpose(-1, -2), a)
    ag = torch.matmul(a, gram)
    ag2 = torch.matmul(ag, gram)
    a_filt = (1.0 - gamma) * a + kappa * ag - mu * ag2
    s_perp_filt = a_filt * scale

    s_cand = s_top + s_perp_filt
    if isinstance(strength, torch.Tensor):
        s_cand = s_f + strength.float() * (s_cand - s_f)
    elif strength < 1.0:
        s_cand = s_f + strength * (s_cand - s_f)

    # Anti-zombie guard: only apply where alpha_chunk > alpha_floor
    if alpha_chunk is not None:
        active = (alpha_chunk.float() > alpha_floor).unsqueeze(-1).unsqueeze(-1)
        s_out = torch.where(active, s_cand, s_f)
    else:
        s_out = s_cand

    return s_out.to(orig_dtype), u_r


# ---------------------------------------------------------------------------
# 5. Inverse-Free Causal Relative WY BBP Anisotropic Decay (r=8)
# ---------------------------------------------------------------------------


def _apply_bbp_decay_to_vec(
    vec: torch.Tensor,
    g_bulk: torch.Tensor,
    q_r: torch.Tensor | None,
    g_sig: torch.Tensor | None,
) -> torch.Tensor:
    """Apply ``D = exp(g_bulk)(I - Q_r Q_r^T) + Q_r diag(exp(g_sig)) Q_r^T`` to ``vec``.

    Args:
        vec: Shape ``(B, H, ..., d_k)``.
        g_bulk: Shape ``(B, H, ...)`` with values ``<= 0``.
        q_r: Optional orthonormal basis ``(B, H, d_k, r)``.
        g_sig: Optional signal log-decay ``(B, H, ..., r)`` with values ``<= 0``.
    """
    e_bulk = torch.exp(g_bulk).unsqueeze(-1)
    if q_r is None or g_sig is None:
        return vec * e_bulk
    # Project onto Q_r: vec_proj = vec @ Q_r -> (B, H, ..., r)
    vec_proj = torch.einsum("bh...d,bhdr->bh...r", vec, q_r)
    e_sig = torch.exp(g_sig)
    diff = (e_sig - e_bulk) * vec_proj
    return vec * e_bulk + torch.einsum("bh...r,bhdr->bh...d", diff, q_r)


def _apply_bbp_decay_to_state(
    state: torch.Tensor,
    g_bulk: torch.Tensor,
    q_r: torch.Tensor | None,
    g_sig: torch.Tensor | None,
) -> torch.Tensor:
    """Apply ``D @ state`` where ``state`` has shape ``(B, H, d_k, d_v)``."""
    e_bulk = torch.exp(g_bulk)[..., None, None]
    if q_r is None or g_sig is None:
        return state * e_bulk
    # Q_r^T @ S -> (B, H, r, d_v)
    proj = torch.matmul(q_r.transpose(-1, -2), state)
    e_sig = torch.exp(g_sig).unsqueeze(-1)  # (B, H, r, 1)
    diff = (e_sig - e_bulk) * proj
    return state * e_bulk + torch.matmul(q_r, diff)


def recurrent_bbp_gdn_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_bulk: torch.Tensor,
    beta: torch.Tensor,
    *,
    q_r: torch.Tensor | None = None,
    g_sig: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token reference for BBP anisotropic Gated Delta Rule.

    Expects ``q, k`` ALREADY L2-normalized and ``q`` ALREADY scaled by ``d_k^{-1/2}``.
    Shapes:
      - ``q, k``: ``(B, H, T, d_k)``
      - ``v``: ``(B, H, T, d_v)``
      - ``g_bulk, beta``: ``(B, H, T)``
      - ``q_r``: optional ``(B, H, d_k, r)`` orthonormal basis
      - ``g_sig``: optional ``(B, H, T, r)`` signal-subspace log-decay ``<= 0``
    """
    b, h, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    state = (
        torch.zeros((b, h, d_k, d_v), dtype=torch.float32, device=k.device)
        if initial_state is None
        else initial_state.float().clone()
    )
    out = torch.zeros((b, h, seq_len, d_v), dtype=torch.float32, device=k.device)

    qf, kf, vf = q.float(), k.float(), v.float()
    gb = g_bulk.float()
    bf = beta.float()
    qr_f = q_r.float() if q_r is not None else None
    gs_f = g_sig.float() if g_sig is not None else None

    for t in range(seq_len):
        state = _apply_bbp_decay_to_state(
            state,
            gb[:, :, t],
            qr_f,
            gs_f[:, :, t, :] if gs_f is not None else None,
        )
        k_t = kf[:, :, t, :]  # (B, H, d_k)
        v_t = vf[:, :, t, :]  # (B, H, d_v)
        q_t = qf[:, :, t, :]  # (B, H, d_k)
        beta_t = bf[:, :, t].unsqueeze(-1)
        kv_mem = torch.einsum("bhkv,bhk->bhv", state, k_t)
        u_t = beta_t * (v_t - kv_mem)
        state = state + torch.einsum("bhk,bhv->bhkv", k_t, u_t)
        out[:, :, t, :] = torch.einsum("bhkv,bhk->bhv", state, q_t)

    return out, state


def inverse_free_bbp_wy_chunk_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_bulk: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    q_r: torch.Tensor | None = None,
    g_sig: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    apply_gl: bool = False,
    gl_rank_r: int = 8,
    gl_gamma: float = 0.08,
    gl_kappa: float = 0.36,
    gl_mu: float = 0.28,
    gl_sigma_bbp: float = 1e-3,
    gl_alpha_floor: float = 0.30,
    gl_strength: float | torch.Tensor = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse-free causal relative WY chunked Gated Delta Rule with BBP anisotropic decay.

    NEVER computes ``D_c^{-t}`` (no positive exponentials, immune to overflow even when
    ``g_bulk = -100``). Every decay factor is strictly causal relative ``exp(G_i - G_j)``
    with ``G_i - G_j <= 0`` for ``i >= j``, so all exponentials lie in ``(0, 1]``.

    Args:
        q, k: L2-normalized queries (already scaled by ``d_k^{-1/2}``) and keys,
            shape ``(B, H, T, d_k)``.
        v: Values, shape ``(B, H, T, d_v)``.
        g_bulk: Scalar log-decay ``<= 0``, shape ``(B, H, T)``.
        beta: Householder-Cayley step size in ``(0, 2)``, shape ``(B, H, T)``.
        chunk_size: Chunk length ``BT`` (default 64).
        q_r: Optional fixed orthonormal BBP basis ``(B, H, d_k, r)``; if ``None`` and
            ``g_sig`` is provided, dynamically extracted from the top-``r`` left singular
            vectors of the inter-chunk state ``S``.
        g_sig: Optional rank-``r`` signal log-decay ``<= 0``, shape ``(B, H, T, r)``.
        initial_state: Optional initial state ``(B, H, d_k, d_v)``.
        apply_gl: Whether to apply the Split-Subspace GL filter at chunk boundaries.
        gl_*: GL filter hyperparameters and anti-zombie threshold.

    Returns:
        ``(output, final_state)`` with shapes ``(B, H, T, d_v)`` and ``(B, H, d_k, d_v)``.
    """
    b, h, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    device = k.device

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gb = g_bulk.float()
    bf = beta.float()
    gs = g_sig.float() if g_sig is not None else None
    fixed_qr = q_r.float() if q_r is not None else None

    state = (
        torch.zeros((b, h, d_k, d_v), dtype=torch.float32, device=device)
        if initial_state is None
        else initial_state.float().clone()
    )
    outputs: list[torch.Tensor] = []

    current_qr = fixed_qr

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        clen = end - start

        qc = qf[:, :, start:end, :]  # (B, H, C, d_k)
        kc = kf[:, :, start:end, :]  # (B, H, C, d_k)
        vc = vf[:, :, start:end, :]  # (B, H, C, d_v)
        gbc = gb[:, :, start:end]  # (B, H, C)
        bc = bf[:, :, start:end]  # (B, H, C)
        gsc = gs[:, :, start:end, :] if gs is not None else None

        # Cumulative log-decay within chunk (all <= 0)
        cum_gb = torch.cumsum(gbc, dim=-1)  # (B, H, C)
        rel_gb = cum_gb.unsqueeze(-1) - cum_gb.unsqueeze(-2)  # (B, H, C, C)
        triu_mask = torch.ones((clen, clen), dtype=torch.bool, device=device).triu(1)
        tril_strict = torch.ones((clen, clen), dtype=torch.bool, device=device).triu(0)
        exp_rel_gb = torch.exp(rel_gb.masked_fill(triu_mask, float("-inf")))

        use_aniso = (gsc is not None) and (current_qr is not None)
        if use_aniso:
            cum_gs = torch.cumsum(gsc, dim=-2)  # (B, H, C, r)
            # Project q, k onto rank-r basis Q_r: (B, H, C, r)
            q_proj = torch.einsum("bhcd,bhdr->bhcr", qc, current_qr)
            k_proj = torch.einsum("bhcd,bhdr->bhcr", kc, current_qr)
            # Relative causal decay on signal modes: (B, H, C, C, r), strictly <= 0 on tril
            rel_gs = cum_gs.unsqueeze(-2) - cum_gs.unsqueeze(-3)
            exp_rel_gs = torch.exp(rel_gs.masked_fill(triu_mask.unsqueeze(-1), float("-inf")))

            # Bulk inner products minus projected inner products
            kk_full = torch.matmul(kc, kc.transpose(-1, -2))
            kk_proj = torch.matmul(k_proj, k_proj.transpose(-1, -2))
            kk_sig = torch.einsum("bhijr,bhir,bhjr->bhij", exp_rel_gs, k_proj, k_proj)
            kk_decayed = exp_rel_gb * (kk_full - kk_proj) + kk_sig

            qk_full = torch.matmul(qc, kc.transpose(-1, -2))
            qk_proj = torch.matmul(q_proj, k_proj.transpose(-1, -2))
            qk_sig = torch.einsum("bhijr,bhir,bhjr->bhij", exp_rel_gs, q_proj, k_proj)
            intra_attn = exp_rel_gb * (qk_full - qk_proj) + qk_sig

            # Causal decayed keys/queries for inter-chunk interaction (NO inverse!)
            k_beta = kc * bc.unsqueeze(-1)
            k_beta_dec = _apply_bbp_decay_to_vec(k_beta, cum_gb, current_qr, cum_gs)
            q_dec = _apply_bbp_decay_to_vec(qc, cum_gb, current_qr, cum_gs)

            # Relative decay from position j to end of chunk (C - 1)
            end_rel_gb = cum_gb[:, :, -1:] - cum_gb  # (B, H, C) <= 0
            end_rel_gs = cum_gs[:, :, -1:, :] - cum_gs  # (B, H, C, r) <= 0
            k_to_end = _apply_bbp_decay_to_vec(kc, end_rel_gb, current_qr, end_rel_gs)
        else:
            kk_decayed = torch.matmul(kc, kc.transpose(-1, -2)) * exp_rel_gb
            intra_attn = torch.matmul(qc, kc.transpose(-1, -2)) * exp_rel_gb
            k_beta = kc * bc.unsqueeze(-1)
            k_beta_dec = k_beta * torch.exp(cum_gb).unsqueeze(-1)
            q_dec = qc * torch.exp(cum_gb).unsqueeze(-1)
            end_rel_gb = cum_gb[:, :, -1:] - cum_gb
            k_to_end = kc * torch.exp(end_rel_gb).unsqueeze(-1)

        # Unit lower-triangular WY system: (I + L) U = V_beta - W_dec @ S_prev
        # where L_{ij} = beta_i * <k_i, D_{i:j} k_j> for i > j, 0 for i <= j
        l_mat = (bc.unsqueeze(-1) * kk_decayed).masked_fill(tril_strict, 0.0)
        eye = torch.eye(clen, dtype=torch.float32, device=device)
        ut_sys = eye + l_mat

        v_beta = vc * bc.unsqueeze(-1)
        # Solve both RHS in a single batched triangular solve
        rhs = torch.cat([v_beta, k_beta_dec], dim=-1)
        sol = torch.linalg.solve_triangular(ut_sys, rhs, upper=False, unitriangular=True)
        u_new = sol[..., :d_v]
        w_wy = sol[..., d_v:]

        # Exact innovation U = u_new - w_wy @ S_prev
        u_chunk = u_new - torch.matmul(w_wy, state)

        # Output: o_chunk = q_dec @ S_prev + intra_attn @ u_chunk
        o_chunk = torch.matmul(q_dec, state) + torch.matmul(intra_attn, u_chunk)
        outputs.append(o_chunk)

        # End-of-chunk state update (100% inverse-free)
        if use_aniso:
            state_dec = _apply_bbp_decay_to_state(
                state,
                cum_gb[:, :, -1],
                current_qr,
                cum_gs[:, :, -1, :],
            )
        else:
            state_dec = state * torch.exp(cum_gb[:, :, -1])[..., None, None]

        state = state_dec + torch.matmul(k_to_end.transpose(-1, -2), u_chunk)

        # Optional Split-Subspace GL filter + dynamic Q_r refresh at chunk boundary
        gl_is_live = apply_gl and (
            (isinstance(gl_strength, torch.Tensor) and (gl_strength.requires_grad or float(gl_strength.item()) > 0.0))
            or (not isinstance(gl_strength, torch.Tensor) and gl_strength > 0.0)
        )
        if gl_is_live:
            alpha_chunk = torch.exp(cum_gb[:, :, -1])
            state, u_r_new = split_subspace_ginzburg_landau_filter(
                state,
                rank_r=gl_rank_r,
                gamma=gl_gamma,
                kappa=gl_kappa,
                mu=gl_mu,
                sigma_bbp=gl_sigma_bbp,
                alpha_chunk=alpha_chunk,
                alpha_floor=gl_alpha_floor,
                strength=gl_strength,
            )
            if fixed_qr is None and gs is not None:
                current_qr = u_r_new
        elif fixed_qr is None and gs is not None:
            # Extract top-r left singular vectors (stop-grad basis to avoid degenerate-SV NaN)
            with torch.no_grad():
                u_svd, _, _ = torch.linalg.svd(state.detach(), full_matrices=False)
                current_qr = u_svd[..., :, : min(gl_rank_r, d_k, d_v)]

    out = torch.cat(outputs, dim=2) if outputs else torch.empty((b, h, 0, d_v), device=device)
    return out, state


# ---------------------------------------------------------------------------
# 6. Darboux-Split Discrete Slot Memory (M=24, Modern Hopfield Readout)
# ---------------------------------------------------------------------------


class DarbouxSplitMemory(nn.Module):
    """Darboux-Split discrete memory bank with differentiable soft addressing.

    Maintains ``M=24`` discrete key-value slots per value head with EMA recency usage
    tracking (``rho_u = 0.999``) and Modern Hopfield associative readout. Initialized
    with ``lambda_sol = 0.0`` so step-0 output delta is identically zero.
    """

    def __init__(
        self,
        hidden_size: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        num_slots: int = 24,
        ema_rho: float = 0.999,
    ) -> None:
        super().__init__()
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.num_slots = num_slots
        self.ema_rho = ema_rho

        self.salience_proj = nn.Linear(hidden_size, num_v_heads, bias=True)
        nn.init.zeros_(self.salience_proj.weight)
        nn.init.constant_(self.salience_proj.bias, -2.0)

        # Exact step-0 parity: lambda_sol = 0.0
        self.lambda_sol = nn.Parameter(torch.zeros(num_v_heads))
        self.log_hopfield_beta = nn.Parameter(torch.zeros(num_v_heads))
        self.write_temp = nn.Parameter(torch.ones(1))
        self.usage_penalty = nn.Parameter(torch.tensor(2.0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        *,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Run Darboux-Split slot updates and Modern Hopfield readout.

        Args:
            hidden_states: ``(B, T, D)``
            q, k: L2-normalized ``(B, H_v, T, d_k)``
            v: ``(B, H_v, T, d_v)``
            slot_state: Optional ``(K_sol, V_sol, usage)`` of shapes
                ``(B, H_v, M, d_k)``, ``(B, H_v, M, d_v)``, ``(B, H_v, M)``.
        """
        b, h, seq_len, d_k = k.shape
        d_v = v.shape[-1]
        device = k.device

        if slot_state is None:
            k_sol = torch.zeros((b, h, self.num_slots, d_k), dtype=torch.float32, device=device)
            v_sol = torch.zeros((b, h, self.num_slots, d_v), dtype=torch.float32, device=device)
            usage = torch.zeros((b, h, self.num_slots), dtype=torch.float32, device=device)
        else:
            k_sol, v_sol, usage = (s.float() for s in slot_state)

        # Fast-path at step 0 when lambda_sol is identically 0 and no grads needed
        if (not self.training) and torch.all(self.lambda_sol == 0) and not torch.is_grad_enabled():
            zeros_out = torch.zeros((b, h, seq_len, d_v), dtype=v.dtype, device=device)
            return zeros_out, (k_sol, v_sol, usage)

        salience = torch.sigmoid(self.salience_proj(hidden_states).float()).transpose(1, 2)  # (B, H, T)
        qf, kf, vf = q.float(), k.float(), v.float()
        beta_h = (d_k**-0.5) * torch.exp(self.log_hopfield_beta.float()).view(1, h, 1, 1)
        tau_w = torch.clamp(self.write_temp.float().abs(), min=0.05)
        eta_u = self.usage_penalty.float()

        # Chunk-level soft slot writes (BT=64) + token-level Modern Hopfield readout
        out_chunks: list[torch.Tensor] = []
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            clen = end - start
            qc = qf[:, :, start:end, :]  # (B, H, C, d_k)
            kc = kf[:, :, start:end, :]
            vc = vf[:, :, start:end, :]
            wc = salience[:, :, start:end]  # (B, H, C)

            # Modern Hopfield readout against current discrete slots: (B, H, C, M)
            sim_read = torch.matmul(qc, k_sol.transpose(-1, -2)) * beta_h
            # Mask completely empty slots via usage weight if usage == 0
            attn = torch.softmax(sim_read, dim=-1)
            o_c = torch.matmul(attn, v_sol)  # (B, H, C, d_v)
            out_chunks.append(o_c)

            # Aggregate chunk summary key/value weighted by salience for soft slot write
            w_sum = wc.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (B, H, 1)
            w_norm = wc / w_sum  # (B, H, C)
            k_bar = torch.einsum("bhc,bhcd->bhd", w_norm, kc)
            k_bar = l2norm(k_bar, dim=-1)
            v_bar = torch.einsum("bhc,bhcd->bhd", w_norm, vc)
            w_eff = torch.clamp(wc.mean(dim=-1, keepdim=True), 0.0, 1.0)  # (B, H, 1)

            # Differentiable soft slot addressing: key similarity - usage recency penalty
            write_logits = (
                torch.einsum("bhd,bhmd->bhm", k_bar, k_sol) / tau_w - eta_u * usage
            )
            p_slot = torch.softmax(write_logits, dim=-1)  # (B, H, M)
            alpha_w = (w_eff * p_slot).unsqueeze(-1)  # (B, H, M, 1)

            k_sol = (1.0 - alpha_w) * k_sol + alpha_w * k_bar.unsqueeze(-2)
            v_sol = (1.0 - alpha_w) * v_sol + alpha_w * v_bar.unsqueeze(-2)

            # EMA recency decay over clen tokens: rho^clen
            rho_chunk = self.ema_rho**clen
            usage = rho_chunk * usage + (1.0 - rho_chunk) * (w_eff * p_slot)

        out = torch.cat(out_chunks, dim=2) if out_chunks else torch.zeros_like(vf)
        lam = self.lambda_sol.float().view(1, h, 1, 1)
        return (out * lam).to(v.dtype), (k_sol, v_sol, usage)


# ---------------------------------------------------------------------------
# 7. Exact Internal Walsh-Hadamard State Conjugation Helper
# ---------------------------------------------------------------------------


def hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct orthonormal Walsh-Hadamard matrix ``H`` of size ``(n, n)`` (``H^T H = I``)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {n}")
    h = torch.ones((1, 1), dtype=torch.float64, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(n))
    return h.to(dtype=dtype)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power-of-2)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT last dim must be a power of 2, got {n}")
    orig_shape = x.shape
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        h *= 2
    return (y / math.sqrt(float(n))).reshape(orig_shape)


def conjugate_state_hadamard(state: torch.Tensor, layout: str = "vk") -> torch.Tensor:
    """Compute exact internal Hadamard state conjugation.

    - ``layout="vk"`` (``state`` shape ``(..., d_v, d_k)``): ``S_tilde = H_V @ S @ H_K.T``.
    - ``layout="kv"`` (``state`` shape ``(..., d_k, d_v)``): ``S_tilde = H_K @ S @ H_V.T``.

    Since Walsh-Hadamard matrices are symmetric orthogonal (``H = H^T = H^{-1}``),
    this operator is an exact involution: ``conjugate_state_hadamard(S_tilde) == S``.
    """
    if layout not in ("vk", "kv"):
        raise ValueError(f"layout must be 'vk' or 'kv', got {layout}")
    # Apply FWHT on last dim (right-multiply by H^T) then on second-to-last dim (left-multiply by H)
    s_right = fwht(state)
    s_both = fwht(s_right.transpose(-1, -2)).transpose(-1, -2)
    return s_both


# ---------------------------------------------------------------------------
# 8. Activation-Aware SVD of in_proj_z and H_k -> H_V Decoupling
# ---------------------------------------------------------------------------


def damped_cholesky_fp64(cov_x: torch.Tensor, ridge_scale: float = 1e-4) -> torch.Tensor:
    """Compute numerically stable lower-triangular Cholesky factor ``L L^T = cov_x + lam I``."""
    cov = cov_x.to(torch.float64)
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    d = cov.shape[0]
    diag_mean = torch.diagonal(cov).mean().item()
    base_lam = max(abs(diag_mean) * ridge_scale, 1e-6)
    eye = torch.eye(d, dtype=torch.float64, device=cov.device)
    for mult in (1.0, 10.0, 100.0, 1000.0, 1e5):
        try:
            return torch.linalg.cholesky(cov + (base_lam * mult) * eye)
        except RuntimeError:
            continue
    # Ultimate spectral-shift fallback
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals, min=base_lam)
    cov_pd = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
    return torch.linalg.cholesky(cov_pd + base_lam * eye)


def activation_aware_svd_linear(
    weight: torch.Tensor,
    cov_x: torch.Tensor | None,
    rank: int,
    ridge_scale: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """Compute Activation-Aware SVD ``W ~ B @ A`` minimizing ``E[||(W - BA)x||^2]``.

    Factorizes ``W L_x = U S V^T`` where ``L_x L_x^T = cov_x + lam I``, setting:
      - ``B = U[:, :r] * sqrt(S[:r])``  (shape ``(out_dim, r)``)
      - ``A = sqrt(S[:r])[:, None] * (V[:, :r]^T L_x^{-1})``  (shape ``(r, in_dim)``)
    solved cleanly via triangular solve (never inverting ``L_x`` explicitly).

    Returns:
        ``(B, A, retained_energy, singular_values)``
    """
    orig_dtype = weight.dtype
    w64 = weight.to(torch.float64)
    out_dim, in_dim = w64.shape
    r_eff = min(int(rank), out_dim, in_dim)

    if cov_x is None:
        u, s, vh = torch.linalg.svd(w64, full_matrices=False)
        s2 = s * s
        retained = float((s2[:r_eff].sum() / s2.sum().clamp_min(1e-30)).item())
        sqrt_s = torch.sqrt(s[:r_eff].clamp_min(0.0))
        b_mat = u[:, :r_eff] * sqrt_s.unsqueeze(0)
        a_mat = sqrt_s.unsqueeze(1) * vh[:r_eff, :]
        return b_mat.to(orig_dtype), a_mat.to(orig_dtype), retained, s.to(torch.float32)

    lx = damped_cholesky_fp64(cov_x.to(w64.device), ridge_scale=ridge_scale)
    wl = w64 @ lx
    u, s, vh = torch.linalg.svd(wl, full_matrices=False)
    s2 = s * s
    retained = float((s2[:r_eff].sum() / s2.sum().clamp_min(1e-30)).item())
    sqrt_s = torch.sqrt(s[:r_eff].clamp_min(0.0))

    b_mat = u[:, :r_eff] * sqrt_s.unsqueeze(0)
    # Solve L_x^T X = V[:, :r] * sqrt(S[:r])  =>  X^T = sqrt(S[:r]) V^T L_x^{-1}
    rhs = vh[:r_eff, :].transpose(0, 1) * sqrt_s.unsqueeze(0)  # (in_dim, r)
    a_t = torch.linalg.solve_triangular(lx.transpose(0, 1), rhs, upper=True)
    a_mat = a_t.transpose(0, 1)
    return b_mat.to(orig_dtype), a_mat.to(orig_dtype), retained, s.to(torch.float32)


def decouple_key_heads_weights(
    in_proj_qkv_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decouple ``H_k -> H_V`` by exact row replication in ``in_proj_qkv`` and ``conv1d``.

    Gives ``H_V / H_k`` (e.g. 3x on 27B: 16 -> 48) key capacity with 0 extra state bytes
    and exact ``Delta = 0`` output parity at step 0.
    """
    if num_k_heads == num_v_heads:
        return in_proj_qkv_weight.clone(), conv1d_weight.clone()
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")

    rep = num_v_heads // num_k_heads
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    hidden_size = in_proj_qkv_weight.shape[1]

    w_q, w_k, w_v = torch.split(in_proj_qkv_weight, [key_dim, key_dim, value_dim], dim=0)
    w_q_rep = w_q.view(num_k_heads, head_k_dim, hidden_size).repeat_interleave(rep, dim=0).reshape(-1, hidden_size)
    w_k_rep = w_k.view(num_k_heads, head_k_dim, hidden_size).repeat_interleave(rep, dim=0).reshape(-1, hidden_size)
    w_qkv_new = torch.cat([w_q_rep, w_k_rep, w_v], dim=0).contiguous()

    # conv1d_weight: (2*key_dim + value_dim, 1, K)
    c_shape_tail = conv1d_weight.shape[1:]
    c_q, c_k, c_v = torch.split(conv1d_weight, [key_dim, key_dim, value_dim], dim=0)
    c_q_rep = c_q.view(num_k_heads, head_k_dim, *c_shape_tail).repeat_interleave(rep, dim=0).reshape(-1, *c_shape_tail)
    c_k_rep = c_k.view(num_k_heads, head_k_dim, *c_shape_tail).repeat_interleave(rep, dim=0).reshape(-1, *c_shape_tail)
    conv_new = torch.cat([c_q_rep, c_k_rep, c_v], dim=0).contiguous()
    return w_qkv_new, conv_new


# ---------------------------------------------------------------------------
# 9. SolitonicGDNLayer Module & Transmutation Entrypoint
# ---------------------------------------------------------------------------


class SolitonicGDNLayer(nn.Module):
    """Complete Soliton-Core Gated DeltaNet layer drop-in for Qwen3.5/Qwen3.8."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        so2_rank: int = 16,
        chunk_size: int = 64,
        bbp_rank: int = 8,
        gl_gamma: float = 0.08,
        gl_kappa: float = 0.36,
        gl_mu: float = 0.28,
        gl_alpha_floor: float = 0.30,
        gl_strength_init: float = 0.0,
        darboux_slots: int = 24,
        darboux_ema: float = 0.999,
        z_svd_rank: int | None = None,
        use_hadamard_state: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size
        self.bbp_rank = bbp_rank
        self.gl_gamma = gl_gamma
        self.gl_kappa = gl_kappa
        self.gl_mu = gl_mu
        self.gl_alpha_floor = gl_alpha_floor
        self.z_svd_rank = z_svd_rank
        self.use_hadamard_state = use_hadamard_state

        # Base Qwen3.5 GDN projections
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.norm = RMSNormGated(head_v_dim, eps=rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        # Output gate z: either exact full in_proj_z or ASVD B_z @ A_z + intensity gate
        if z_svd_rank is not None:
            self.in_proj_z = None
            self.z_A = nn.Linear(hidden_size, z_svd_rank, bias=False)
            self.z_B = nn.Linear(z_svd_rank, self.value_dim, bias=False)
            self.z_intensity = nn.Linear(hidden_size, num_v_heads, bias=True)
            nn.init.zeros_(self.z_intensity.weight)
            nn.init.zeros_(self.z_intensity.bias)
        else:
            self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.z_A = None
            self.z_B = None
            self.z_intensity = None

        # 1. SO(2)^{d_k/2} gauge rotation adapter (B_theta = 0 -> exact identity at step 0)
        self.n_so2_planes = head_k_dim // 2
        self.so2_A = nn.Linear(hidden_size, so2_rank, bias=False)
        nn.init.normal_(self.so2_A.weight, mean=0.0, std=0.02)
        self.so2_B = nn.Linear(so2_rank, num_v_heads * self.n_so2_planes, bias=False)
        nn.init.zeros_(self.so2_B.weight)

        # 2. Householder-Cayley beta residual (0 -> exact step-0 sigmoid(b) parity)
        self.in_proj_b_delta = nn.Linear(hidden_size, num_v_heads, bias=True)
        nn.init.zeros_(self.in_proj_b_delta.weight)
        nn.init.zeros_(self.in_proj_b_delta.bias)

        # 3. BBP anisotropic rank-r decay delta & GL filter blend
        # g_sig = g_bulk + softplus(bbp_delta_g) clamped <= 0; zero-init => isotropic step 0
        self.bbp_delta_g = nn.Parameter(torch.zeros(num_v_heads, bbp_rank))
        self.gl_strength_logit = nn.Parameter(
            torch.tensor(-10.0 if gl_strength_init <= 0.0 else math.log(gl_strength_init / max(1e-6, 1.0 - gl_strength_init)))
        )
        self.register_buffer("_gl_enabled_step0", torch.tensor(gl_strength_init > 0.0, dtype=torch.bool))

        # 4. Darboux-Split discrete memory (lambda_sol = 0 -> exact step-0 parity)
        self.darboux = DarbouxSplitMemory(
            hidden_size=hidden_size,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            num_slots=darboux_slots,
            ema_rho=darboux_ema,
        )

    def _compute_z(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, seq_len, _ = hidden_states.shape
        if self.in_proj_z is not None:
            return self.in_proj_z(hidden_states).reshape(b, seq_len, self.num_v_heads, self.head_v_dim)
        assert self.z_A is not None and self.z_B is not None and self.z_intensity is not None
        z_low = self.z_B(self.z_A(hidden_states)).reshape(b, seq_len, self.num_v_heads, self.head_v_dim)
        intensity = 1.0 + self.z_intensity(hidden_states).unsqueeze(-1)
        return z_low * intensity.to(z_low.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        init_phase_fp64: torch.Tensor | None = None,
        slot_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        b, seq_len, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # (B, C, T)
        mixed_qkv = causal_depthwise_conv1d(mixed_qkv, self.conv1d.weight, activation="silu")
        mixed_qkv = mixed_qkv.transpose(1, 2)  # (B, T, C)

        q_raw, k_raw, v_raw = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q_raw.reshape(b, seq_len, self.num_k_heads, self.head_k_dim)
        k = k_raw.reshape(b, seq_len, self.num_k_heads, self.head_k_dim)
        v = v_raw.reshape(b, seq_len, self.num_v_heads, self.head_v_dim)

        if self.num_k_heads != self.num_v_heads:
            rep = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        # Transpose to (B, H_v, T, d) and L2-normalize in FP32 (matching Qwen3.5)
        q_h = l2norm(q.transpose(1, 2).float(), dim=-1, eps=1e-6)
        k_h = l2norm(k.transpose(1, 2).float(), dim=-1, eps=1e-6)
        v_h = v.transpose(1, 2).float()

        # 1. SO(2)^{d_k/2} data-dependent gauge rotation with FP64 chunk-boundary wrap
        d_theta = self.so2_B(self.so2_A(hidden_states)).reshape(b, seq_len, self.num_v_heads, self.n_so2_planes)
        d_theta = d_theta.transpose(1, 2)  # (B, H_v, T, d_k // 2)
        if (torch.is_grad_enabled() and d_theta.requires_grad) or torch.any(d_theta != 0) or init_phase_fp64 is not None:
            theta_fp64, final_phase_fp64 = accumulate_so2_phase_fp64(
                d_theta,
                chunk_size=self.chunk_size,
                init_phase_fp64=init_phase_fp64,
            )
            q_h = apply_so2_rotation(q_h, theta_fp64)
            k_h = apply_so2_rotation(k_h, theta_fp64)
        else:
            final_phase_fp64 = None

        # Optional internal Hadamard conjugation on Q, K, V and State
        if self.use_hadamard_state:
            q_h = fwht(q_h)
            k_h = fwht(k_h)
            v_h = fwht(v_h)
            if initial_state is not None:
                initial_state = conjugate_state_hadamard(initial_state, layout="kv")

        # Scale query by d_k^{-1/2} (exact Qwen3.5 convention)
        q_scaled = q_h * (self.head_k_dim**-0.5)

        # 2. Householder-Cayley beta in (0, 2) with exact step-0 calibration
        b_orig = self.in_proj_b(hidden_states).transpose(1, 2)  # (B, H_v, T)
        delta_b = self.in_proj_b_delta(hidden_states).transpose(1, 2)
        beta = householder_cayley_beta(b_orig, delta_b)

        # Bulk log-decay g_bulk <= 0 (exact Qwen3.5 convention)
        a_proj = self.in_proj_a(hidden_states).float()
        g_bulk = (-self.A_log.float().exp() * F.softplus(a_proj + self.dt_bias.float())).transpose(1, 2)

        # 3. BBP anisotropic decay (zero-init bbp_delta_g => exact isotropic at step 0)
        use_bbp_aniso = bool((torch.is_grad_enabled() and self.bbp_delta_g.requires_grad) or torch.any(self.bbp_delta_g != 0))
        if use_bbp_aniso:
            # Signal decay is slower (closer to 0) than bulk decay, strictly <= 0
            boost = F.softplus(self.bbp_delta_g.float()) - F.softplus(torch.zeros_like(self.bbp_delta_g.float()))
            g_sig = torch.clamp(g_bulk.unsqueeze(-1) + boost.view(1, self.num_v_heads, 1, self.bbp_rank), max=0.0)
        else:
            g_sig = None

        gl_enabled = bool(self._gl_enabled_step0.item())
        if gl_enabled or (self.gl_strength_logit.requires_grad and self.gl_strength_logit.item() > -9.9):
            gl_strength: float | torch.Tensor = torch.sigmoid(self.gl_strength_logit.float())
            apply_gl = True
        else:
            gl_strength = 0.0
            apply_gl = False

        core_out, final_state = inverse_free_bbp_wy_chunk_rule(
            q_scaled,
            k_h,
            v_h,
            g_bulk,
            beta,
            chunk_size=self.chunk_size,
            g_sig=g_sig,
            initial_state=initial_state,
            apply_gl=apply_gl,
            gl_rank_r=self.bbp_rank,
            gl_gamma=self.gl_gamma,
            gl_kappa=self.gl_kappa,
            gl_mu=self.gl_mu,
            gl_alpha_floor=self.gl_alpha_floor,
            gl_strength=gl_strength,
        )

        # Undo internal Hadamard on output & state if enabled
        if self.use_hadamard_state:
            core_out = fwht(core_out)
            final_state = conjugate_state_hadamard(final_state, layout="kv")

        # 4. Darboux-Split additive readout (lambda_sol = 0 => exact step-0 parity)
        sol_out, next_slots = self.darboux(
            hidden_states,
            q_h,
            k_h,
            v_h,
            slot_state=slot_state,
            chunk_size=self.chunk_size,
        )
        core_out = (core_out + sol_out.float()).transpose(1, 2).to(orig_dtype)  # (B, T, H_v, d_v)

        # Gated RMSNorm + out_proj (exact Qwen3.5)
        z = self._compute_z(hidden_states)
        normed = self.norm(
            core_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(b, seq_len, self.value_dim)
        out = self.out_proj(normed)

        if return_state:
            return out, {
                "recurrent_state": final_state,
                "phase_fp64": final_phase_fp64,
                "slot_state": next_slots,
            }
        return out


def qwen_gdn_reference_forward(
    layer_weights: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    rms_norm_eps: float = 1e-6,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact reference forward pass of an unmodified Qwen3.5 GatedDeltaNet layer."""
    b, seq_len, _ = hidden_states.shape
    orig_dtype = hidden_states.dtype
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim

    w_qkv = layer_weights["in_proj_qkv.weight"]
    w_z = layer_weights["in_proj_z.weight"]
    w_b = layer_weights["in_proj_b.weight"]
    w_a = layer_weights["in_proj_a.weight"]
    w_conv = layer_weights["conv1d.weight"]
    a_log = layer_weights["A_log"]
    dt_bias = layer_weights["dt_bias"]
    norm_w = layer_weights["norm.weight"]
    w_out = layer_weights["out_proj.weight"]

    mixed_qkv = F.linear(hidden_states, w_qkv).transpose(1, 2)
    mixed_qkv = causal_depthwise_conv1d(mixed_qkv, w_conv, activation="silu").transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)

    q = q_raw.reshape(b, seq_len, num_k_heads, head_k_dim)
    k = k_raw.reshape(b, seq_len, num_k_heads, head_k_dim)
    v = v_raw.reshape(b, seq_len, num_v_heads, head_v_dim)
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    q_h = l2norm(q.transpose(1, 2).float(), dim=-1, eps=1e-6) * (head_k_dim**-0.5)
    k_h = l2norm(k.transpose(1, 2).float(), dim=-1, eps=1e-6)
    v_h = v.transpose(1, 2).float()

    beta = torch.sigmoid(F.linear(hidden_states, w_b).float()).transpose(1, 2)
    a_proj = F.linear(hidden_states, w_a).float()
    g = (-a_log.float().exp() * F.softplus(a_proj + dt_bias.float())).transpose(1, 2)

    core_out, _ = inverse_free_bbp_wy_chunk_rule(q_h, k_h, v_h, g, beta, chunk_size=chunk_size)
    core_out = core_out.transpose(1, 2).to(orig_dtype)

    z = F.linear(hidden_states, w_z).reshape(b, seq_len, num_v_heads, head_v_dim)
    # Exact Qwen3_5RMSNormGated
    x_f = core_out.reshape(-1, head_v_dim).float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
    x_norm = norm_w * x_norm.to(orig_dtype)
    x_gated = (x_norm * F.silu(z.reshape(-1, head_v_dim).float())).to(orig_dtype)
    return F.linear(x_gated.reshape(b, seq_len, value_dim), w_out)


def transmute_gdn_layer(
    layer_weights: dict[str, torch.Tensor],
    cov_x: torch.Tensor | None,
    recipe: Any,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int = 4,
    rms_norm_eps: float = 1e-6,
) -> tuple[SolitonicGDNLayer, dict[str, Any]]:
    """Transmute Qwen3.5/Qwen3.8 GatedDeltaNet weights into a ``SolitonicGDNLayer``.

    Args:
        layer_weights: Dict with keys ``in_proj_qkv.weight``, ``in_proj_z.weight``,
            ``in_proj_b.weight``, ``in_proj_a.weight``, ``conv1d.weight``, ``A_log``,
            ``dt_bias``, ``norm.weight``, ``out_proj.weight``.
        cov_x: Input activation covariance ``(D, D)`` (used if ``recipe.gdn_z_svd_rank``
            is set).
        recipe: ``TransmuteRecipe`` instance.

    Returns:
        ``(layer, metrics)`` where ``layer`` is initialized with exact step-0 parity
        (unless optional ``in_proj_z`` ASVD compression is enabled).
    """
    w_qkv = layer_weights["in_proj_qkv.weight"]
    w_conv = layer_weights["conv1d.weight"]
    hidden_size = w_qkv.shape[1]
    device = w_qkv.device
    dtype = w_qkv.dtype

    decouple = bool(getattr(recipe, "gdn_decouple_key_heads", True))
    if decouple and num_k_heads != num_v_heads:
        w_qkv_new, w_conv_new = decouple_key_heads_weights(
            w_qkv,
            w_conv,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
        )
        eff_k_heads = num_v_heads
    else:
        w_qkv_new = w_qkv.clone()
        w_conv_new = w_conv.clone()
        eff_k_heads = num_k_heads

    z_rank = getattr(recipe, "gdn_z_svd_rank", None)
    layer = SolitonicGDNLayer(
        hidden_size=hidden_size,
        num_k_heads=eff_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=conv_kernel_size,
        rms_norm_eps=rms_norm_eps,
        so2_rank=int(getattr(recipe, "gdn_so2_rank", 16)),
        chunk_size=int(getattr(recipe, "gdn_chunk_size", 64)),
        bbp_rank=int(getattr(recipe, "gdn_bbp_rank", 8)),
        gl_gamma=float(getattr(recipe, "gdn_gl_gamma", 0.08)),
        gl_kappa=float(getattr(recipe, "gdn_gl_kappa", 0.36)),
        gl_mu=float(getattr(recipe, "gdn_gl_mu", 0.28)),
        gl_alpha_floor=float(getattr(recipe, "gdn_gl_alpha_floor", 0.30)),
        gl_strength_init=float(getattr(recipe, "gdn_gl_strength_init", 0.0)),
        darboux_slots=int(getattr(recipe, "gdn_darboux_slots", 24)),
        darboux_ema=float(getattr(recipe, "gdn_darboux_ema", 0.999)),
        z_svd_rank=z_rank,
        use_hadamard_state=bool(getattr(recipe, "gdn_use_hadamard_state", False)),
    ).to(device=device, dtype=dtype)

    metrics: dict[str, Any] = {
        "decoupled_k_heads": f"{num_k_heads}->{eff_k_heads}",
        "z_svd_rank": z_rank,
        "z_retained_energy": 1.0,
    }

    with torch.no_grad():
        layer.in_proj_qkv.weight.copy_(w_qkv_new)
        layer.conv1d.weight.copy_(w_conv_new)
        layer.in_proj_b.weight.copy_(layer_weights["in_proj_b.weight"])
        layer.in_proj_a.weight.copy_(layer_weights["in_proj_a.weight"])
        layer.dt_bias.copy_(layer_weights["dt_bias"].to(layer.dt_bias.dtype))
        layer.A_log.copy_(layer_weights["A_log"].to(layer.A_log.dtype))
        layer.norm.weight.copy_(layer_weights["norm.weight"].to(layer.norm.weight.dtype))
        layer.out_proj.weight.copy_(layer_weights["out_proj.weight"])

        w_z = layer_weights["in_proj_z.weight"]
        if z_rank is not None:
            b_z, a_z, ret_e, _ = activation_aware_svd_linear(
                w_z,
                cov_x,
                rank=z_rank,
                ridge_scale=float(getattr(recipe, "mla_ridge_scale", 1e-4)),
            )
            assert layer.z_B is not None and layer.z_A is not None
            layer.z_B.weight.copy_(b_z.to(dtype))
            layer.z_A.weight.copy_(a_z.to(dtype))
            metrics["z_retained_energy"] = ret_e
        else:
            assert layer.in_proj_z is not None
            layer.in_proj_z.weight.copy_(w_z)

    return layer, metrics
