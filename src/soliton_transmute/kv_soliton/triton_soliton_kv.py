"""Triton GPU Kernels (with Exact CPU/PyTorch Fallbacks) for Solitonic KV-Cache Systems.

Provides fused Triton ``@triton.jit`` kernels and mathematically identical FP32/FP64
PyTorch reference fallbacks for:

1. **System #3 — ``triton_darboux_lse_fuse``:**
   Evaluates the deterministic bounded positive feature map on ``S^{d_phi - 1}``:
       ``psi(q) = elu(FWHT(pad(q_nope)) / sqrt(d_nope)) + 1``
       ``phi(q) = psi(q) / (||psi(q)||_2 + eps)``
   computes the continuous radiation bath readout ``v_rad = (M_rad @ phi) / (z_rad @ phi + eps)``
   and 2nd-order cumulant log-partition:
       ``lse_rad = log(n_rad) + <q_nope, mu_k> / sqrt(d_h) + clamp(0.5 * var_s, 0, max_var_term)``
   (supporting both scalar ``sigma_k2 [H_kv]`` matching
   ``(sigma_k2 / (2 * d_h)) * (||q_nope||^2 + 0.5 * ||q_rope||^2)`` and diagonal
   ``sigma_k2 [H_kv, d_nope]`` matching ``SolitonDarbouxCondenser``), and fuses
   ``(o_exact, lse_exact)`` with ``(v_rad, lse_rad)`` in exact FP32 log-sum-exp space.

2. **System #4 — ``triton_wy_resonance_score``:**
   Computes the zero-norm-singularity-immune symmetric triangular innovation
       ``Delta_hat = ||delta||_2 / (||v||_2 + ||v - delta||_2 + eps) in [0, 1]``
   directly from WY chunk innovations ``delta = u_chunk / max(beta, beta_min)``,
   evaluates ``clamp(beta / beta_norm, 0, 1) * Delta_hat`` (default ``beta_norm = 2.0``)
   plus optional causal erase pressure ``tanh(max(0, -log(alpha) - mu_d) / tau_erase)``
   per GDN head BEFORE reducing ``H_V = 48 -> H_kv = 4`` FA KV heads in one fused kernel
   with zero sequential loops.

3. **System #5 — ``triton_elastic_pre_rope_merge_scores`` & ``elastic_pre_rope_merge_pairs_fp64``:**
   Fast batched candidate scoring kernel enforcing the mandatory quadruple
   anti-hallucination guard:
     - Guard 1: ``cos(k_nope_i, k_nope_j) >= tau_k`` (default ``0.94``)
     - Guard 2: ``cos(v_i, v_j) >= tau_v`` (default ``0.95``) AND
                ``||v_i|| / (||v_j|| + eps) in [0.8, 1.25]``
     - Guard 3: ``|pos_i - pos_j| <= 4096``
     - Guard 4: protected mask exclusion (``~is_protected`` and ``pos >= sink_tokens``)
   paired with exact FP64 co-moving Pre-RoPE complex-phase centroid rotation and
   Gaussian spectral damping ``exp(-0.5 * sigma_t2 * omega_m^2)``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .darboux_condenser import fwht_pow2
from .elastic_merge import (
    compute_effective_rope_key,
    gaussian_spectral_damping,
    rope_inv_freq_fp64,
    rotate_rope_1d_fp64,
)

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - triton unavailable fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# =============================================================================
# Triton GPU Kernels (@triton.jit)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _hadamard_matrix_16():
        r = tl.arange(0, 16)[:, None]
        c = tl.arange(0, 16)[None, :]
        p = r & c
        p = p ^ (p >> 2)
        p = p ^ (p >> 1)
        return tl.where((p & 1) == 0, 0.25, -0.25).to(tl.float32)

    @triton.jit
    def _hadamard_matrix_32():
        r = tl.arange(0, 32)[:, None]
        c = tl.arange(0, 32)[None, :]
        p = r & c
        p = p ^ (p >> 4)
        p = p ^ (p >> 2)
        p = p ^ (p >> 1)
        # 1 / sqrt(32) = 0.17677669529663687
        return tl.where((p & 1) == 0, 0.17677669529663687, -0.17677669529663687).to(tl.float32)

    @triton.jit
    def _fwht_vec_triton(x_vec, BLOCK_N: tl.constexpr):
        """Exact orthonormal Walsh-Hadamard transform of 1D vector [BLOCK_N] in registers."""
        if BLOCK_N == 256:
            h16 = _hadamard_matrix_16()
            x_mat = tl.reshape(x_vec, (16, 16))
            y_mat = tl.dot(h16, tl.dot(x_mat, h16, input_precision="ieee"), input_precision="ieee")
            return tl.reshape(y_mat, (256,))
        elif BLOCK_N == 512:
            h32 = _hadamard_matrix_32()
            h16 = _hadamard_matrix_16()
            x_mat = tl.reshape(x_vec, (32, 16))
            y_mat = tl.dot(h32, tl.dot(x_mat, h16, input_precision="ieee"), input_precision="ieee")
            return tl.reshape(y_mat, (512,))
        elif BLOCK_N == 1024:
            h32 = _hadamard_matrix_32()
            x_mat = tl.reshape(x_vec, (32, 32))
            y_mat = tl.dot(h32, tl.dot(x_mat, h32, input_precision="ieee"), input_precision="ieee")
            return tl.reshape(y_mat, (1024,))
        elif BLOCK_N == 128:
            # 128 = 16 * 8 via H_16 on rows and direct H_8 on cols
            h16 = _hadamard_matrix_16()
            x_mat = tl.reshape(x_vec, (16, 8))
            # Apply H_8 along axis 1 using bitwise parity [8, 8]
            r8 = tl.arange(0, 8)[:, None]
            c8 = tl.arange(0, 8)[None, :]
            p8 = r8 & c8
            p8 = p8 ^ (p8 >> 2)
            p8 = p8 ^ (p8 >> 1)
            # 1 / sqrt(8) = 0.3535533905932738
            h8 = tl.where((p8 & 1) == 0, 0.3535533905932738, -0.3535533905932738).to(tl.float32)
            # tmp[16, 8]: sum_k x_mat[r, k] * h8[c, k]
            tmp = tl.sum(x_mat[:, None, :] * h8[None, :, :], axis=2)
            # Apply H_16 along axis 0: [16, 16] @ [16, 8] via sum
            y_mat = tl.sum(h16[:, :, None] * tmp[None, :, :], axis=1)
            return tl.reshape(y_mat, (128,))
        else:
            # Direct bitwise Walsh-Hadamard for BLOCK_N in {16, 32, 64}
            r = tl.arange(0, BLOCK_N)[:, None]
            c = tl.arange(0, BLOCK_N)[None, :]
            p = r & c
            p = p ^ (p >> 4)
            p = p ^ (p >> 2)
            p = p ^ (p >> 1)
            inv_s = 1.0 / tl.sqrt(BLOCK_N * 1.0)
            h_mat = tl.where((p & 1) == 0, inv_s, -inv_s).to(tl.float32)
            return tl.sum(h_mat * x_vec[None, :], axis=1)

    @triton.jit
    def _darboux_lse_fuse_kernel(
        Q_NOPE_PTR,
        Q_ROPE_PTR,
        O_EXACT_PTR,
        LSE_EXACT_PTR,
        M_RAD_PTR,
        Z_RAD_PTR,
        MU_K_PTR,
        SIGMA_K2_PTR,
        VAR_R_PTR,
        N_RAD_PTR,
        OUT_PTR,
        LSE_OUT_PTR,
        V_RAD_OUT_PTR,
        LSE_RAD_OUT_PTR,
        stride_qnr,
        stride_qnd,
        stride_qrr,
        stride_qrd,
        stride_or,
        stride_ov,
        stride_mh,
        stride_mv,
        stride_mp,
        stride_zh,
        stride_zp,
        stride_muh,
        stride_mud,
        stride_sh,
        stride_sd,
        stride_outr,
        stride_outv,
        stride_vrr,
        stride_vrv,
        H_Q,
        G_REP,
        D_NOPE,
        D_ROPE,
        D_V,
        D_PHI,
        D_H,
        ROPE_VAR_WEIGHT,
        MAX_VAR_TERM,
        TAU_MAX_GAP,
        EPS,
        HAS_TAU_MAX: tl.constexpr,
        SIGMA_IS_DIAG: tl.constexpr,
        HAS_VAR_R: tl.constexpr,
        SAVE_AUX: tl.constexpr,
        USE_FWHT: tl.constexpr,
        BLOCK_PHI: tl.constexpr,
        BLOCK_ROPE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused System #3 Darboux feature-map + bath readout + 2nd-order cumulant FP32 LSE fusion."""
        row_id = tl.program_id(0)
        h_q = row_id % H_Q
        h_kv = h_q // G_REP

        n_rad = tl.load(N_RAD_PTR + h_kv).to(tl.float32)
        has_rad = n_rad > 1e-12

        lse_ex = tl.load(LSE_EXACT_PTR + row_id).to(tl.float32)
        has_exact = lse_ex > -1e30

        # 1. Load q_nope [BLOCK_PHI] (zero-padded beyond D_NOPE)
        p_offs = tl.arange(0, BLOCK_PHI)
        kn_mask = p_offs < D_NOPE
        p_mask = p_offs < D_PHI
        q_nope_vec = tl.load(
            Q_NOPE_PTR + row_id * stride_qnr + p_offs * stride_qnd,
            mask=kn_mask,
            other=0.0,
        ).to(tl.float32)

        # 2. Load q_rope [BLOCK_ROPE] and compute ||q_rope||^2
        r_offs = tl.arange(0, BLOCK_ROPE)
        r_mask = r_offs < D_ROPE
        q_rope_vec = tl.load(
            Q_ROPE_PTR + row_id * stride_qrr + r_offs * stride_qrd,
            mask=r_mask,
            other=0.0,
        ).to(tl.float32)
        q_rope_sq = tl.sum(q_rope_vec * q_rope_vec, axis=0)

        # 3. 1st & 2nd cumulants for lse_rad
        mu_k_vec = tl.load(
            MU_K_PTR + h_kv * stride_muh + p_offs * stride_mud,
            mask=kn_mask,
            other=0.0,
        ).to(tl.float32)
        mu_s = tl.sum(q_nope_vec * mu_k_vec, axis=0) / tl.sqrt(D_H * 1.0)

        if SIGMA_IS_DIAG:
            sig_vec = tl.load(
                SIGMA_K2_PTR + h_kv * stride_sh + p_offs * stride_sd,
                mask=kn_mask,
                other=0.0,
            ).to(tl.float32)
            sig_vec = tl.maximum(sig_vec, 0.0)
            var_s_nope = tl.sum(q_nope_vec * q_nope_vec * sig_vec, axis=0)
            if HAS_VAR_R:
                var_r = tl.maximum(tl.load(VAR_R_PTR + h_kv).to(tl.float32), 0.0)
            else:
                var_r = tl.sum(sig_vec, axis=0) / (D_NOPE * 1.0)
        else:
            sig_scalar = tl.maximum(tl.load(SIGMA_K2_PTR + h_kv).to(tl.float32), 0.0)
            var_s_nope = sig_scalar * tl.sum(q_nope_vec * q_nope_vec, axis=0)
            if HAS_VAR_R:
                var_r = tl.maximum(tl.load(VAR_R_PTR + h_kv).to(tl.float32), 0.0)
            else:
                var_r = sig_scalar

        var_s_rope = ROPE_VAR_WEIGHT * var_r * q_rope_sq
        var_s = (var_s_nope + var_s_rope) / (D_H * 1.0)
        cumulant2 = tl.minimum(tl.maximum(0.5 * var_s, 0.0), MAX_VAR_TERM)

        log_n = tl.log(tl.maximum(n_rad, 1e-12))
        lse_rad = tl.where(has_rad, log_n + mu_s + cumulant2, -float("inf"))

        # 4. Compute exact FP32 LSE mixing weight pi_rad and merged lse_total
        both = has_rad & has_exact
        raw_gap = tl.where(both, lse_rad - lse_ex, 0.0)
        if HAS_TAU_MAX:
            eff_gap = tl.minimum(raw_gap, TAU_MAX_GAP)
        else:
            eff_gap = raw_gap

        pi_rad = tl.where(
            both,
            tl.sigmoid(eff_gap),
            tl.where(has_rad & (~has_exact), 1.0, 0.0),
        )

        lse_eff_rad = tl.where(both, lse_ex + eff_gap, lse_rad)
        m_max = tl.maximum(lse_ex, lse_eff_rad)
        lse_both = m_max + tl.log(tl.exp(lse_ex - m_max) + tl.exp(lse_eff_rad - m_max))
        lse_total = tl.where(
            both,
            lse_both,
            tl.where(has_rad, lse_rad, lse_ex),
        )
        tl.store(LSE_OUT_PTR + row_id, lse_total)
        if SAVE_AUX:
            tl.store(LSE_RAD_OUT_PTR + row_id, lse_rad)

        # 5. Deterministic bounded positive feature map phi(q_nope) in S^{d_phi - 1}
        if USE_FWHT:
            rot = _fwht_vec_triton(q_nope_vec, BLOCK_N=BLOCK_PHI)
        else:
            rot = q_nope_vec

        z_feat = rot / tl.sqrt(D_NOPE * 1.0)
        psi = tl.where(z_feat > 0.0, z_feat + 1.0, tl.exp(z_feat))
        psi = tl.where(p_mask, psi, 0.0)
        psi_norm = tl.sqrt(tl.sum(psi * psi, axis=0))
        phi = psi / tl.maximum(psi_norm, 1e-8)

        # 6. Continuous radiation denominator z_rad @ phi + eps
        z_vec = tl.load(
            Z_RAD_PTR + h_kv * stride_zh + p_offs * stride_zp,
            mask=p_mask,
            other=0.0,
        ).to(tl.float32)
        z_dot = tl.sum(z_vec * phi, axis=0)
        inv_z = 1.0 / (tl.maximum(z_dot, 0.0) + EPS)

        # 7. Tiled M_rad @ phi and FP32 fusion with o_exact
        for v_start in range(0, D_V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < D_V
            m_ptrs = (
                M_RAD_PTR
                + h_kv * stride_mh
                + v_offs[:, None] * stride_mv
                + p_offs[None, :] * stride_mp
            )
            m_tile = tl.load(
                m_ptrs,
                mask=v_mask[:, None] & p_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v_rad_tile = tl.sum(m_tile * phi[None, :], axis=1) * inv_z
            v_rad_tile = tl.where(has_rad, v_rad_tile, 0.0)

            o_ex_tile = tl.load(
                O_EXACT_PTR + row_id * stride_or + v_offs * stride_ov,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            o_fused = (1.0 - pi_rad) * o_ex_tile + pi_rad * v_rad_tile
            tl.store(
                OUT_PTR + row_id * stride_outr + v_offs * stride_outv,
                o_fused,
                mask=v_mask,
            )
            if SAVE_AUX:
                tl.store(
                    V_RAD_OUT_PTR + row_id * stride_vrr + v_offs * stride_vrv,
                    v_rad_tile,
                    mask=v_mask,
                )

    @triton.jit
    def _wy_resonance_fused_kernel(
        U_PTR,
        V_PTR,
        BETA_PTR,
        ALPHA_PTR,
        OUT_PTR,
        stride_ub,
        stride_uh,
        stride_uc,
        stride_ud,
        stride_vb,
        stride_vh,
        stride_vc,
        stride_vd,
        stride_bb,
        stride_bh,
        stride_bc,
        stride_ab,
        stride_ah,
        stride_ac,
        stride_ob,
        stride_oc,
        stride_og,
        C_LEN,
        D_V,
        GROUP_SIZE,
        BETA_NORM,
        GAMMA_BETA,
        GAMMA_ERASE,
        MU_D,
        TAU_ERASE,
        BETA_MIN,
        EPS,
        HAS_ALPHA: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused System #4 WY resonance score: per-head product BEFORE 48->4 head reduction."""
        bc_id = tl.program_id(0)
        g_id = tl.program_id(1)
        b_id = bc_id // C_LEN
        t_id = bc_id % C_LEN

        g_offs = tl.arange(0, BLOCK_G)
        g_mask = g_offs < GROUP_SIZE
        h_offs = g_id * GROUP_SIZE + g_offs

        beta_ptrs = BETA_PTR + b_id * stride_bb + h_offs * stride_bh + t_id * stride_bc
        beta_g = tl.load(beta_ptrs, mask=g_mask, other=0.0).to(tl.float32)
        beta_safe = tl.maximum(beta_g, BETA_MIN)

        norm_d_sq = tl.zeros([BLOCK_G], dtype=tl.float32)
        norm_v_sq = tl.zeros([BLOCK_G], dtype=tl.float32)
        norm_vp_sq = tl.zeros([BLOCK_G], dtype=tl.float32)

        for d_start in range(0, D_V, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_V
            tile_mask = g_mask[:, None] & d_mask[None, :]

            u_ptrs = (
                U_PTR
                + b_id * stride_ub
                + h_offs[:, None] * stride_uh
                + t_id * stride_uc
                + d_offs[None, :] * stride_ud
            )
            v_ptrs = (
                V_PTR
                + b_id * stride_vb
                + h_offs[:, None] * stride_vh
                + t_id * stride_vc
                + d_offs[None, :] * stride_vd
            )
            u_tile = tl.load(u_ptrs, mask=tile_mask, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptrs, mask=tile_mask, other=0.0).to(tl.float32)

            delta_tile = u_tile / beta_safe[:, None]
            vp_tile = v_tile - delta_tile

            norm_d_sq += tl.sum(delta_tile * delta_tile, axis=1)
            norm_v_sq += tl.sum(v_tile * v_tile, axis=1)
            norm_vp_sq += tl.sum(vp_tile * vp_tile, axis=1)

        delta_hat = tl.sqrt(norm_d_sq) / (tl.sqrt(norm_v_sq) + tl.sqrt(norm_vp_sq) + EPS)
        delta_hat = tl.minimum(tl.maximum(delta_hat, 0.0), 1.0)
        beta_tilde = tl.minimum(tl.maximum(beta_g / BETA_NORM, 0.0), 1.0)

        if HAS_ALPHA:
            alpha_ptrs = ALPHA_PTR + b_id * stride_ab + h_offs * stride_ah + t_id * stride_ac
            alpha_g = tl.load(alpha_ptrs, mask=g_mask, other=1.0).to(tl.float32)
            erase_rate = tl.maximum(0.0, -tl.log(tl.maximum(alpha_g, 1e-12)))
            x_e = tl.maximum(0.0, erase_rate - MU_D) / TAU_ERASE
            # Overflow-safe tanh(x) = 2 * sigmoid(2x) - 1
            erase_hat = 2.0 * tl.sigmoid(2.0 * x_e) - 1.0
        else:
            erase_hat = tl.zeros([BLOCK_G], dtype=tl.float32)

        # Strictly per-head product BEFORE reducing GROUP_SIZE GDN heads -> 1 FA KV head
        head_score = GAMMA_BETA * (beta_tilde * delta_hat) + GAMMA_ERASE * erase_hat
        head_score = tl.minimum(tl.maximum(head_score, 0.0), 1.0)
        head_score = tl.where(g_mask, head_score, 0.0)

        group_score = tl.sum(head_score, axis=0) / (GROUP_SIZE * 1.0)
        group_score = tl.minimum(tl.maximum(group_score, 0.0), 1.0)
        tl.store(OUT_PTR + b_id * stride_ob + t_id * stride_oc + g_id * stride_og, group_score)

    @triton.jit
    def _elastic_merge_scores_kernel(
        K_UNIT_PTR,
        V_UNIT_PTR,
        V_NORM_PTR,
        POS_PTR,
        PROT_PTR,
        SCORE_PTR,
        VALID_PTR,
        stride_kb,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vn,
        stride_vd,
        stride_vnb,
        stride_vnn,
        stride_pb,
        stride_pn,
        stride_prb,
        stride_prn,
        stride_sb,
        stride_sm,
        stride_sn,
        stride_mb,
        stride_mm,
        stride_mn,
        N_TOK,
        D_NOPE,
        D_V,
        TAU_K,
        TAU_V,
        MIN_NORM_RATIO,
        MAX_NORM_RATIO,
        MAX_DT,
        SINK_TOKENS,
        EPS,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused System #5 candidate scoring kernel enforcing the quadruple anti-hallucination guard."""
        b_id = tl.program_id(0)
        m_blk = tl.program_id(1)
        n_blk = tl.program_id(2)

        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < N_TOK
        n_mask = n_offs < N_TOK
        pair_in_bounds = m_mask[:, None] & n_mask[None, :]

        pos_m = tl.load(POS_PTR + b_id * stride_pb + m_offs * stride_pn, mask=m_mask, other=-1.0).to(tl.float32)
        pos_n = tl.load(POS_PTR + b_id * stride_pb + n_offs * stride_pn, mask=n_mask, other=-1.0).to(tl.float32)

        prot_m = tl.load(PROT_PTR + b_id * stride_prb + m_offs * stride_prn, mask=m_mask, other=1) != 0
        prot_n = tl.load(PROT_PTR + b_id * stride_prb + n_offs * stride_prn, mask=n_mask, other=1) != 0

        vn_m = tl.load(V_NORM_PTR + b_id * stride_vnb + m_offs * stride_vnn, mask=m_mask, other=0.0).to(tl.float32)
        vn_n = tl.load(V_NORM_PTR + b_id * stride_vnb + n_offs * stride_vnn, mask=n_mask, other=0.0).to(tl.float32)

        # Guard 4: Structural exclusions (protected flags, sink tokens, self-merge i == j)
        ok_guard4 = (
            (~prot_m[:, None])
            & (~prot_n[None, :])
            & (pos_m[:, None] >= SINK_TOKENS)
            & (pos_n[None, :] >= SINK_TOKENS)
            & (m_offs[:, None] != n_offs[None, :])
        )

        # Guard 3: Temporal proximity |pos_i - pos_j| <= max_dt
        dt = tl.abs(pos_m[:, None] - pos_n[None, :])
        ok_guard3 = dt <= MAX_DT

        # Guard 2 (norm ratio): ||v_i|| / (||v_j|| + eps) in [min_norm_ratio, max_norm_ratio]
        # Symmetric check: ratio_ij and ratio_ji both bounded
        ratio_ij = vn_m[:, None] / (vn_n[None, :] + EPS)
        ratio_ji = vn_n[None, :] / (vn_m[:, None] + EPS)
        ok_norm = (
            (ratio_ij >= MIN_NORM_RATIO)
            & (ratio_ij <= MAX_NORM_RATIO)
            & (ratio_ji >= MIN_NORM_RATIO)
            & (ratio_ji <= MAX_NORM_RATIO)
            & (vn_m[:, None] > EPS)
            & (vn_n[None, :] > EPS)
        )

        # Guard 1: cos(k_nope_i, k_nope_j) via tiled IEEE FP32 dot product
        cos_k = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d_start in range(0, D_NOPE, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_NOPE
            km = tl.load(
                K_UNIT_PTR + b_id * stride_kb + m_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd,
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            kn = tl.load(
                K_UNIT_PTR + b_id * stride_kb + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            cos_k += tl.dot(km, tl.trans(kn), input_precision="ieee")

        # Guard 2 (direction): cos(v_i, v_j) via tiled IEEE FP32 dot product
        cos_v = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d_start in range(0, D_V, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_V
            vm = tl.load(
                V_UNIT_PTR + b_id * stride_vb + m_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd,
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            vn = tl.load(
                V_UNIT_PTR + b_id * stride_vb + n_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            cos_v += tl.dot(vm, tl.trans(vn), input_precision="ieee")

        valid = pair_in_bounds & ok_guard4 & ok_guard3 & ok_norm & (cos_k >= TAU_K) & (cos_v >= TAU_V)
        score = tl.where(valid, 0.5 * (cos_k + cos_v), 0.0)

        tl.store(
            SCORE_PTR + b_id * stride_sb + m_offs[:, None] * stride_sm + n_offs[None, :] * stride_sn,
            score,
            mask=pair_in_bounds,
        )
        tl.store(
            VALID_PTR + b_id * stride_mb + m_offs[:, None] * stride_mm + n_offs[None, :] * stride_mn,
            valid.to(tl.int8),
            mask=pair_in_bounds,
        )


# =============================================================================
# System #3: Darboux FP32 LSE Fusion (Triton GPU + Exact PyTorch Reference)
# =============================================================================


def darboux_lse_fuse_ref(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    o_exact: torch.Tensor,
    lse_exact: torch.Tensor,
    M_rad: torch.Tensor,
    z_rad: torch.Tensor,
    mu_k: torch.Tensor,
    sigma_k2: torch.Tensor,
    n_rad: torch.Tensor,
    d_h: int | None = None,
    *,
    var_rope: torch.Tensor | None = None,
    rope_var_weight: float = 0.5,
    max_var_term: float = 6.0,
    tau_max_lse_gap: float | None = 12.0,
    eps: float = 1e-8,
    use_fwht_feature_map: bool = True,
    return_details: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Exact FP32 PyTorch reference for System #3 Darboux feature-map + 2nd-order LSE fusion."""
    orig_dtype = o_exact.dtype
    dev = q_nope.device
    batch_dims = q_nope.shape[:-2]
    h_q = int(q_nope.shape[-2])
    d_nope = int(q_nope.shape[-1])
    d_rope = int(q_rope.shape[-1])
    d_v = int(o_exact.shape[-1])
    h_kv = int(M_rad.shape[0])
    d_phi = int(M_rad.shape[2])
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv}).")
    g_rep = h_q // h_kv
    eff_dh = (d_rope + d_nope) if d_h is None else int(d_h)

    qn = q_nope.to(device=dev, dtype=torch.float32).reshape(-1, h_q, d_nope)
    qr = q_rope.to(device=dev, dtype=torch.float32).reshape(-1, h_q, d_rope)
    oe = o_exact.to(device=dev, dtype=torch.float32).reshape(-1, h_q, d_v)
    le = lse_exact.to(device=dev, dtype=torch.float32).reshape(-1, h_q)
    bsz = qn.shape[0]

    m_f = M_rad.to(device=dev, dtype=torch.float32)
    z_f = z_rad.to(device=dev, dtype=torch.float32)
    mu_f = mu_k.to(device=dev, dtype=torch.float32)
    sig_f = sigma_k2.to(device=dev, dtype=torch.float32).clamp_min(0.0)
    n_f = n_rad.to(device=dev, dtype=torch.float32)

    # 1. Deterministic bounded positive feature map phi(q_nope) in S^{d_phi - 1}
    fwht_dim = _next_power_of_2(max(d_nope, d_phi))
    if use_fwht_feature_map:
        pad_len = fwht_dim - d_nope
        q_pad = F.pad(qn, (0, pad_len)) if pad_len > 0 else qn
        rot = fwht_pow2(q_pad)[..., :d_phi]
    else:
        rot = F.pad(qn, (0, d_phi - d_nope)) if d_phi > d_nope else qn[..., :d_phi]

    psi = F.elu(rot / math.sqrt(float(d_nope))) + 1.0
    phi = F.normalize(psi, p=2, dim=-1, eps=1e-8)  # [B, H_q, d_phi]

    # 2. Continuous radiation bath readout v_rad = (M_rad @ phi) / (z_rad @ phi + eps)
    m_e = m_f.repeat_interleave(g_rep, dim=0)  # [H_q, d_v, d_phi]
    z_e = z_f.repeat_interleave(g_rep, dim=0)  # [H_q, d_phi]
    num = torch.einsum("hvp,bhp->bhv", m_e, phi)
    den = torch.einsum("hp,bhp->bh", z_e, phi).clamp_min(0.0) + eps
    v_rad = num / den.unsqueeze(-1)

    # 3. 2nd-order cumulant lse_rad
    has_rad_kv = n_f > 1e-12
    has_rad = has_rad_kv.repeat_interleave(g_rep, dim=0).unsqueeze(0).expand(bsz, h_q)
    log_n = torch.log(n_f.clamp_min(1e-12)).repeat_interleave(g_rep, dim=0).unsqueeze(0)

    mu_e = mu_f.repeat_interleave(g_rep, dim=0).unsqueeze(0)  # [1, H_q, d_nope]
    mu_s = (qn * mu_e).sum(dim=-1) / math.sqrt(float(eff_dh))

    q_rope_sq = (qr * qr).sum(dim=-1)
    if sig_f.ndim == 2:
        sig_e = sig_f.repeat_interleave(g_rep, dim=0).unsqueeze(0)  # [1, H_q, d_nope]
        var_s_nope = (qn * qn * sig_e).sum(dim=-1)
        if var_rope is not None:
            vr_kv = var_rope.to(device=dev, dtype=torch.float32).clamp_min(0.0)
        else:
            vr_kv = sig_f.mean(dim=-1)
    else:
        sig_e = sig_f.repeat_interleave(g_rep, dim=0).unsqueeze(0)  # [1, H_q]
        var_s_nope = sig_e * (qn * qn).sum(dim=-1)
        vr_kv = (
            var_rope.to(device=dev, dtype=torch.float32).clamp_min(0.0)
            if var_rope is not None
            else sig_f
        )

    vr_e = vr_kv.repeat_interleave(g_rep, dim=0).unsqueeze(0)
    var_s_rope = float(rope_var_weight) * vr_e * q_rope_sq
    cumulant2 = (0.5 * (var_s_nope + var_s_rope) / float(eff_dh)).clamp(0.0, float(max_var_term))

    lse_rad = torch.where(has_rad, log_n + mu_s + cumulant2, torch.full_like(le, float("-inf")))
    v_rad = torch.where(has_rad.unsqueeze(-1), v_rad, torch.zeros_like(v_rad))

    # 4. Exact FP32 Log-Sum-Exp fusion
    has_exact = torch.isfinite(le)
    both = has_rad & has_exact
    raw_gap = torch.where(both, lse_rad - le, torch.zeros_like(le))
    eff_gap = raw_gap.clamp(max=float(tau_max_lse_gap)) if tau_max_lse_gap is not None else raw_gap

    pi_rad = torch.where(
        both,
        torch.sigmoid(eff_gap),
        torch.where(has_rad & (~has_exact), torch.ones_like(le), torch.zeros_like(le)),
    )
    o_fused = ((1.0 - pi_rad.unsqueeze(-1)) * oe + pi_rad.unsqueeze(-1) * v_rad).to(dtype=orig_dtype)
    lse_eff_rad = torch.where(both, le + eff_gap, lse_rad)
    lse_total = torch.logaddexp(le, lse_eff_rad)

    o_out = o_fused.reshape(*batch_dims, h_q, d_v)
    if not return_details:
        return o_out
    return {
        "output": o_out,
        "v_rad": v_rad.reshape(*batch_dims, h_q, d_v),
        "lse_rad": lse_rad.reshape(*batch_dims, h_q),
        "lse_total": lse_total.reshape(*batch_dims, h_q),
        "pi_rad": pi_rad.reshape(*batch_dims, h_q),
    }


def triton_darboux_lse_fuse(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    o_exact: torch.Tensor,
    lse_exact: torch.Tensor,
    M_rad: torch.Tensor,
    z_rad: torch.Tensor,
    mu_k: torch.Tensor,
    sigma_k2: torch.Tensor,
    n_rad: torch.Tensor,
    d_h: int | None = None,
    *,
    var_rope: torch.Tensor | None = None,
    rope_var_weight: float = 0.5,
    max_var_term: float = 6.0,
    tau_max_lse_gap: float | None = 12.0,
    eps: float = 1e-8,
    use_fwht_feature_map: bool = True,
    return_details: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Triton-accelerated System #3 Darboux FP32 LSE fusion with automatic exact CPU fallback.

    Args:
        q_nope: Query NoPE tensor of shape ``(..., H_q, d_nope)``.
        q_rope: Query RoPE tensor of shape ``(..., H_q, d_rope)``.
        o_exact: Exact attention output over ``W_local U B_sol``, shape ``(..., H_q, d_v)``.
        lse_exact: Exact log-sum-exp in nats, shape ``(..., H_q)``.
        M_rad: FP32 radiation value-feature matrix ``(H_kv, d_v, d_phi)``.
        z_rad: FP32 radiation normalizer vector ``(H_kv, d_phi)``.
        mu_k: FP32 mean radiated NoPE key ``(H_kv, d_nope)``.
        sigma_k2: FP32 scalar variance ``(H_kv,)`` or diagonal variance ``(H_kv, d_nope)``.
        n_rad: Effective radiated token mass ``(H_kv,)``.
        d_h: Total attention head dimension (defaults to ``d_rope + d_nope``).
        var_rope: Optional explicit RoPE mean-squared energy ``(H_kv,)``.
        rope_var_weight: Weight applied to RoPE variance term (default ``0.5``).
        max_var_term: Upper clamp on 2nd-order cumulant ``0.5 * var_s`` (default ``6.0``).
        tau_max_lse_gap: Optional cap on ``lse_rad - lse_exact`` (default ``12.0``).
        eps: Numerical floor in radiation denominator (default ``1e-8``).
        use_fwht_feature_map: Whether to apply orthonormal FWHT before ``elu + 1`` (default ``True``).
        return_details: If ``True``, returns dict with ``output``, ``v_rad``, ``lse_rad``,
            ``lse_total``, and ``pi_rad``.
    """
    d_nope = int(q_nope.shape[-1])
    d_rope = int(q_rope.shape[-1])
    d_phi = int(M_rad.shape[2])
    block_phi = _next_power_of_2(max(d_nope, d_phi))

    use_triton = (
        _TRITON_AVAILABLE
        and q_nope.is_cuda
        and block_phi in (16, 32, 64, 128, 256, 512, 1024)
        and d_rope <= 512
    )
    if not use_triton:
        return darboux_lse_fuse_ref(
            q_nope=q_nope,
            q_rope=q_rope,
            o_exact=o_exact,
            lse_exact=lse_exact,
            M_rad=M_rad,
            z_rad=z_rad,
            mu_k=mu_k,
            sigma_k2=sigma_k2,
            n_rad=n_rad,
            d_h=d_h,
            var_rope=var_rope,
            rope_var_weight=rope_var_weight,
            max_var_term=max_var_term,
            tau_max_lse_gap=tau_max_lse_gap,
            eps=eps,
            use_fwht_feature_map=use_fwht_feature_map,
            return_details=return_details,
        )

    orig_dtype = o_exact.dtype
    dev = q_nope.device
    batch_dims = q_nope.shape[:-2]
    h_q = int(q_nope.shape[-2])
    d_v = int(o_exact.shape[-1])
    h_kv = int(M_rad.shape[0])
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv}).")
    g_rep = h_q // h_kv
    eff_dh = (d_rope + d_nope) if d_h is None else int(d_h)

    qn_2d = q_nope.to(device=dev, dtype=torch.float32).reshape(-1, d_nope).contiguous()
    qr_2d = q_rope.to(device=dev, dtype=torch.float32).reshape(-1, d_rope).contiguous()
    oe_2d = o_exact.to(device=dev, dtype=torch.float32).reshape(-1, d_v).contiguous()
    le_1d = lse_exact.to(device=dev, dtype=torch.float32).reshape(-1).contiguous()
    n_rows = int(qn_2d.shape[0])

    m_c = M_rad.to(device=dev, dtype=torch.float32).contiguous()
    z_c = z_rad.to(device=dev, dtype=torch.float32).contiguous()
    mu_c = mu_k.to(device=dev, dtype=torch.float32).contiguous()
    sig_c = sigma_k2.to(device=dev, dtype=torch.float32).contiguous()
    n_c = n_rad.to(device=dev, dtype=torch.float32).contiguous()
    has_var_r = var_rope is not None
    vr_c = (
        var_rope.to(device=dev, dtype=torch.float32).contiguous()
        if has_var_r
        else torch.empty((1,), dtype=torch.float32, device=dev)
    )

    out_2d = torch.empty((n_rows, d_v), dtype=torch.float32, device=dev)
    lse_out_1d = torch.empty((n_rows,), dtype=torch.float32, device=dev)
    v_rad_2d = torch.empty((n_rows, d_v), dtype=torch.float32, device=dev) if return_details else out_2d
    lse_rad_1d = torch.empty((n_rows,), dtype=torch.float32, device=dev) if return_details else lse_out_1d

    sigma_is_diag = sig_c.ndim == 2
    stride_sh = int(sig_c.stride(0))
    stride_sd = int(sig_c.stride(1)) if sigma_is_diag else 0
    block_rope = max(16, _next_power_of_2(max(d_rope, 1)))
    block_v = 16 if block_phi <= 256 else 8

    _darboux_lse_fuse_kernel[(n_rows,)](
        qn_2d,
        qr_2d,
        oe_2d,
        le_1d,
        m_c,
        z_c,
        mu_c,
        sig_c,
        vr_c,
        n_c,
        out_2d,
        lse_out_1d,
        v_rad_2d,
        lse_rad_1d,
        qn_2d.stride(0),
        qn_2d.stride(1),
        qr_2d.stride(0),
        qr_2d.stride(1),
        oe_2d.stride(0),
        oe_2d.stride(1),
        m_c.stride(0),
        m_c.stride(1),
        m_c.stride(2),
        z_c.stride(0),
        z_c.stride(1),
        mu_c.stride(0),
        mu_c.stride(1),
        stride_sh,
        stride_sd,
        out_2d.stride(0),
        out_2d.stride(1),
        v_rad_2d.stride(0),
        v_rad_2d.stride(1),
        h_q,
        g_rep,
        d_nope,
        d_rope,
        d_v,
        d_phi,
        eff_dh,
        float(rope_var_weight),
        float(max_var_term),
        0.0 if tau_max_lse_gap is None else float(tau_max_lse_gap),
        float(eps),
        HAS_TAU_MAX=(tau_max_lse_gap is not None),
        SIGMA_IS_DIAG=sigma_is_diag,
        HAS_VAR_R=has_var_r,
        SAVE_AUX=return_details,
        USE_FWHT=use_fwht_feature_map,
        BLOCK_PHI=block_phi,
        BLOCK_ROPE=block_rope,
        BLOCK_V=block_v,
        num_warps=4 if block_phi <= 256 else 8,
    )

    o_out = out_2d.to(dtype=orig_dtype).reshape(*batch_dims, h_q, d_v)
    if not return_details:
        return o_out

    lse_rad_out = lse_rad_1d.reshape(*batch_dims, h_q)
    lse_tot_out = lse_out_1d.reshape(*batch_dims, h_q)
    # Recover pi_rad cleanly for diagnostics
    le_orig = lse_exact.to(device=dev, dtype=torch.float32)
    has_rad_m = torch.isfinite(lse_rad_out)
    has_ex_m = torch.isfinite(le_orig)
    both_m = has_rad_m & has_ex_m
    gap_m = torch.where(both_m, lse_rad_out - le_orig, torch.zeros_like(le_orig))
    if tau_max_lse_gap is not None:
        gap_m = gap_m.clamp(max=float(tau_max_lse_gap))
    pi_rad_out = torch.where(
        both_m,
        torch.sigmoid(gap_m),
        torch.where(has_rad_m & (~has_ex_m), torch.ones_like(le_orig), torch.zeros_like(le_orig)),
    )
    return {
        "output": o_out,
        "v_rad": v_rad_2d.reshape(*batch_dims, h_q, d_v),
        "lse_rad": lse_rad_out,
        "lse_total": lse_tot_out,
        "pi_rad": pi_rad_out,
    }


# =============================================================================
# System #4: Fused WY Cross-Fiber Resonance Score (Triton GPU + Exact Reference)
# =============================================================================


def wy_resonance_score_ref(
    u_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor | None = None,
    *,
    num_fa_kv_heads: int = 4,
    beta_norm: float = 2.0,
    gamma_beta: float = 1.0,
    gamma_erase: float = 0.25,
    mu_d: float = 0.0,
    tau_erase: float = 1.0,
    beta_min: float = 1e-4,
    eps: float = 1e-6,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference for System #4 WY Cross-Fiber Resonance scoring."""
    if u_chunk.ndim != 4 or v_chunk.ndim != 4:
        raise ValueError(
            f"Expected u_chunk and v_chunk of shape (B, H_V, C, d_v), got {tuple(u_chunk.shape)}"
        )
    b, hv, clen, _ = u_chunk.shape
    if hv % num_fa_kv_heads != 0:
        raise ValueError(f"H_V ({hv}) must be divisible by num_fa_kv_heads ({num_fa_kv_heads}).")
    group_size = hv // num_fa_kv_heads

    uf = u_chunk.float()
    vf = v_chunk.float()
    bf = beta.float()
    b_safe = bf.clamp_min(beta_min).unsqueeze(-1)

    delta = uf / b_safe
    v_pred = vf - delta

    norm_d = torch.linalg.vector_norm(delta, ord=2, dim=-1)
    norm_v = torch.linalg.vector_norm(vf, ord=2, dim=-1)
    norm_vp = torch.linalg.vector_norm(v_pred, ord=2, dim=-1)
    delta_hat = (norm_d / (norm_v + norm_vp + eps)).clamp(0.0, 1.0)

    beta_tilde = (bf / float(beta_norm)).clamp(0.0, 1.0)

    if alpha is not None:
        erase_rate = (-torch.log(alpha.float().clamp_min(1e-12))).clamp_min(0.0)
        erase_hat = torch.tanh((erase_rate - float(mu_d)).clamp_min(0.0) / float(tau_erase))
    else:
        erase_hat = torch.zeros_like(delta_hat)

    # Strictly per-head product BEFORE reducing H_V -> num_fa_kv_heads
    head_score = (float(gamma_beta) * (beta_tilde * delta_hat) + float(gamma_erase) * erase_hat).clamp(0.0, 1.0)
    grouped = (
        head_score.view(b, num_fa_kv_heads, group_size, clen)
        .mean(dim=2)
        .transpose(1, 2)
        .clamp(0.0, 1.0)
    )
    return grouped.to(dtype=output_dtype)


def triton_wy_resonance_score(
    u_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor | None = None,
    *,
    num_fa_kv_heads: int = 4,
    beta_norm: float = 2.0,
    gamma_beta: float = 1.0,
    gamma_erase: float = 0.25,
    mu_d: float = 0.0,
    tau_erase: float = 1.0,
    beta_min: float = 1e-4,
    eps: float = 1e-6,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fused Triton kernel (with exact CPU fallback) for System #4 WY Resonance Score.

    Computes bounded symmetric triangular innovation
    ``Delta_hat = ||delta|| / (||v|| + ||v - delta|| + eps) in [0, 1]`` from
    ``delta = u_chunk / max(beta, beta_min)``, evaluates
    ``clamp(beta / beta_norm, 0, 1) * Delta_hat`` (default ``beta_norm = 2.0``)
    and optional erase pressure per GDN head BEFORE reducing ``H_V -> H_kv``
    (e.g. ``48 -> 4``) in a single fused pass with zero sequential loops.

    Args:
        u_chunk: WY chunk innovation ``(B, H_V, C, d_v)`` (equals ``beta * (v - v_pred)``).
        v_chunk: Target value chunk ``(B, H_V, C, d_v)``.
        beta: GDN step size ``(B, H_V, C)`` in ``(0, 2)``.
        alpha: Optional GDN retention factor ``(B, H_V, C)`` in ``(0, 1]``.
        num_fa_kv_heads: Target Full-Attention KV head count (default ``4``).
        beta_norm: Normalization divisor for ``beta`` (default ``2.0`` -> ``clamp(beta/2, 0, 1)``).
        gamma_beta: Weight of ``beta_tilde * Delta_hat`` (default ``1.0``).
        gamma_erase: Weight of causal erase pressure (default ``0.25``).
        mu_d: Fixed causal erase baseline (default ``0.0``).
        tau_erase: Erase temperature (default ``1.0``).
        beta_min: Safe floor for dividing ``u_chunk / max(beta, beta_min)`` (default ``1e-4``).
        eps: Denominator floor in symmetric triangular norm (default ``1e-6``).
        output_dtype: Output tensor dtype (default ``torch.float32``; use ``torch.float16``
            for 8 B/tok ephemeral station buffers).

    Returns:
        Grouped resonance tensor of shape ``(B, C, num_fa_kv_heads)`` in ``[0, 1]``.
    """
    if u_chunk.ndim != 4 or v_chunk.ndim != 4:
        raise ValueError(
            f"Expected u_chunk and v_chunk of shape (B, H_V, C, d_v), got {tuple(u_chunk.shape)}"
        )
    b, hv, clen, d_v = u_chunk.shape
    if hv % num_fa_kv_heads != 0:
        raise ValueError(f"H_V ({hv}) must be divisible by num_fa_kv_heads ({num_fa_kv_heads}).")

    if not (_TRITON_AVAILABLE and u_chunk.is_cuda):
        return wy_resonance_score_ref(
            u_chunk=u_chunk,
            v_chunk=v_chunk,
            beta=beta,
            alpha=alpha,
            num_fa_kv_heads=num_fa_kv_heads,
            beta_norm=beta_norm,
            gamma_beta=gamma_beta,
            gamma_erase=gamma_erase,
            mu_d=mu_d,
            tau_erase=tau_erase,
            beta_min=beta_min,
            eps=eps,
            output_dtype=output_dtype,
        )

    dev = u_chunk.device
    group_size = hv // num_fa_kv_heads
    u_c = u_chunk.contiguous()
    v_c = v_chunk.contiguous()
    b_c = beta.contiguous()
    has_alpha = alpha is not None
    a_c = alpha.contiguous() if has_alpha else torch.empty((1, 1, 1), dtype=torch.float32, device=dev)

    out_f32 = torch.empty((b, clen, num_fa_kv_heads), dtype=torch.float32, device=dev)
    block_g = _next_power_of_2(max(group_size, 1))
    block_d = 64 if d_v <= 64 else 128

    _wy_resonance_fused_kernel[(b * clen, num_fa_kv_heads)](
        u_c,
        v_c,
        b_c,
        a_c,
        out_f32,
        u_c.stride(0),
        u_c.stride(1),
        u_c.stride(2),
        u_c.stride(3),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        v_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        a_c.stride(0) if has_alpha else 0,
        a_c.stride(1) if has_alpha else 0,
        a_c.stride(2) if has_alpha else 0,
        out_f32.stride(0),
        out_f32.stride(1),
        out_f32.stride(2),
        clen,
        d_v,
        group_size,
        float(beta_norm),
        float(gamma_beta),
        float(gamma_erase),
        float(mu_d),
        float(tau_erase),
        float(beta_min),
        float(eps),
        HAS_ALPHA=has_alpha,
        BLOCK_G=block_g,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_f32.to(dtype=output_dtype)


# =============================================================================
# System #5: Pre-RoPE Elastic Merge Candidate Scoring & FP64 Phase/Envelope Merge
# =============================================================================


def elastic_pre_rope_merge_scores_ref(
    k_nope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    is_protected: torch.Tensor,
    *,
    tau_k: float = 0.94,
    tau_v: float = 0.95,
    min_norm_ratio: float = 0.8,
    max_norm_ratio: float = 1.25,
    max_dt: float = 4096.0,
    sink_tokens: int = 64,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Exact FP32 PyTorch reference for System #5 batched quadruple-guard candidate scoring."""
    unbatched = k_nope.ndim == 2
    if unbatched:
        kn = k_nope.unsqueeze(0).float()
        vf = v.unsqueeze(0).float()
        pos = positions.unsqueeze(0).float()
        prot = is_protected.unsqueeze(0).to(dtype=torch.bool)
    elif k_nope.ndim == 3:
        kn = k_nope.float()
        vf = v.float()
        pos = positions.float()
        prot = is_protected.to(dtype=torch.bool)
    else:
        raise ValueError(f"Expected k_nope of shape (N, d) or (B, N, d), got {tuple(k_nope.shape)}")

    b, n_tok, _ = kn.shape
    dev = kn.device

    k_norm = torch.linalg.vector_norm(kn, ord=2, dim=-1)  # [B, N]
    v_norm = torch.linalg.vector_norm(vf, ord=2, dim=-1)  # [B, N]
    k_unit = kn / k_norm.clamp_min(eps).unsqueeze(-1)
    v_unit = vf / v_norm.clamp_min(eps).unsqueeze(-1)

    cos_k = torch.bmm(k_unit, k_unit.transpose(1, 2))  # [B, N, N]
    cos_v = torch.bmm(v_unit, v_unit.transpose(1, 2))  # [B, N, N]

    # Guard 4: Structural exclusions (protected flags, sinks < sink_tokens, self-pairs)
    eye = torch.eye(n_tok, dtype=torch.bool, device=dev).unsqueeze(0)
    ok_guard4 = (
        (~prot.unsqueeze(2))
        & (~prot.unsqueeze(1))
        & (pos.unsqueeze(2) >= float(sink_tokens))
        & (pos.unsqueeze(1) >= float(sink_tokens))
        & (~eye)
    )

    # Guard 3: Temporal proximity |pos_i - pos_j| <= max_dt
    dt = (pos.unsqueeze(2) - pos.unsqueeze(1)).abs()
    ok_guard3 = dt <= float(max_dt)

    # Guard 2 (norm ratio): ||v_i|| / (||v_j|| + eps) in [0.8, 1.25] symmetrically
    ratio_ij = v_norm.unsqueeze(2) / (v_norm.unsqueeze(1) + eps)
    ratio_ji = v_norm.unsqueeze(1) / (v_norm.unsqueeze(2) + eps)
    ok_norm = (
        (ratio_ij >= float(min_norm_ratio))
        & (ratio_ij <= float(max_norm_ratio))
        & (ratio_ji >= float(min_norm_ratio))
        & (ratio_ji <= float(max_norm_ratio))
        & (v_norm.unsqueeze(2) > eps)
        & (v_norm.unsqueeze(1) > eps)
    )

    valid = ok_guard4 & ok_guard3 & ok_norm & (cos_k >= float(tau_k)) & (cos_v >= float(tau_v))
    scores = torch.where(valid, 0.5 * (cos_k + cos_v), torch.zeros_like(cos_k))

    has_partner = valid.any(dim=-1)
    best_score, best_idx = scores.max(dim=-1)
    best_partner = torch.where(has_partner, best_idx, torch.full_like(best_idx, -1))
    best_score = torch.where(has_partner, best_score, torch.zeros_like(best_score))

    if unbatched:
        return {
            "scores": scores.squeeze(0),
            "valid_mask": valid.squeeze(0),
            "best_partner": best_partner.squeeze(0),
            "best_score": best_score.squeeze(0),
        }
    return {
        "scores": scores,
        "valid_mask": valid,
        "best_partner": best_partner,
        "best_score": best_score,
    }


def triton_elastic_pre_rope_merge_scores(
    k_nope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    is_protected: torch.Tensor,
    *,
    tau_k: float = 0.94,
    tau_v: float = 0.95,
    min_norm_ratio: float = 0.8,
    max_norm_ratio: float = 1.25,
    max_dt: float = 4096.0,
    sink_tokens: int = 64,
    eps: float = 1e-8,
    k_rope_pre: torch.Tensor | None = None,
    rope_theta: float = 10_000_000.0,
) -> dict[str, torch.Tensor]:
    """Triton-accelerated System #5 quadruple-guard merge candidate scoring (+ optional FP64 merge).

    Enforces all four anti-hallucination guards simultaneously in one tiled GPU kernel
    (with exact PyTorch CPU fallback):
      - ``cos(k_nope_i, k_nope_j) >= tau_k``
      - ``cos(v_i, v_j) >= tau_v``
      - ``||v_i|| / ||v_j|| in [min_norm_ratio, max_norm_ratio]`` (default ``[0.8, 1.25]``)
      - ``|pos_i - pos_j| <= max_dt`` (default ``4096``)
      - ``~is_protected[i] & ~is_protected[j] & (pos >= sink_tokens)``

    If ``k_rope_pre`` is supplied, also executes greedy non-overlapping FP64 co-moving
    Pre-RoPE complex-phase & Gaussian spectral envelope merging on the accepted pairs
    and attaches the merged bank tensors under ``"merged"``.
    """
    if not (_TRITON_AVAILABLE and k_nope.is_cuda):
        res = elastic_pre_rope_merge_scores_ref(
            k_nope=k_nope,
            v=v,
            positions=positions,
            is_protected=is_protected,
            tau_k=tau_k,
            tau_v=tau_v,
            min_norm_ratio=min_norm_ratio,
            max_norm_ratio=max_norm_ratio,
            max_dt=max_dt,
            sink_tokens=sink_tokens,
            eps=eps,
        )
    else:
        unbatched = k_nope.ndim == 2
        if unbatched:
            kn = k_nope.unsqueeze(0).float().contiguous()
            vf = v.unsqueeze(0).float().contiguous()
            pos = positions.unsqueeze(0).float().contiguous()
            prot = is_protected.unsqueeze(0).to(dtype=torch.int8).contiguous()
        elif k_nope.ndim == 3:
            kn = k_nope.float().contiguous()
            vf = v.float().contiguous()
            pos = positions.float().contiguous()
            prot = is_protected.to(dtype=torch.int8).contiguous()
        else:
            raise ValueError(f"Expected k_nope of shape (N, d) or (B, N, d), got {tuple(k_nope.shape)}")

        b, n_tok, d_nope = kn.shape
        d_v = int(vf.shape[-1])
        dev = kn.device

        k_norm = torch.linalg.vector_norm(kn, ord=2, dim=-1).contiguous()
        v_norm = torch.linalg.vector_norm(vf, ord=2, dim=-1).contiguous()
        k_unit = (kn / k_norm.clamp_min(eps).unsqueeze(-1)).contiguous()
        v_unit = (vf / v_norm.clamp_min(eps).unsqueeze(-1)).contiguous()

        scores = torch.empty((b, n_tok, n_tok), dtype=torch.float32, device=dev)
        valid_i8 = torch.empty((b, n_tok, n_tok), dtype=torch.int8, device=dev)

        block_m, block_n, block_d = 32, 32, 64
        grid = (b, triton.cdiv(n_tok, block_m), triton.cdiv(n_tok, block_n))
        _elastic_merge_scores_kernel[grid](
            k_unit,
            v_unit,
            v_norm,
            pos,
            prot,
            scores,
            valid_i8,
            k_unit.stride(0),
            k_unit.stride(1),
            k_unit.stride(2),
            v_unit.stride(0),
            v_unit.stride(1),
            v_unit.stride(2),
            v_norm.stride(0),
            v_norm.stride(1),
            pos.stride(0),
            pos.stride(1),
            prot.stride(0),
            prot.stride(1),
            scores.stride(0),
            scores.stride(1),
            scores.stride(2),
            valid_i8.stride(0),
            valid_i8.stride(1),
            valid_i8.stride(2),
            n_tok,
            d_nope,
            d_v,
            float(tau_k),
            float(tau_v),
            float(min_norm_ratio),
            float(max_norm_ratio),
            float(max_dt),
            float(sink_tokens),
            float(eps),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
        )

        valid = valid_i8 != 0
        has_partner = valid.any(dim=-1)
        best_score, best_idx = scores.max(dim=-1)
        best_partner = torch.where(has_partner, best_idx, torch.full_like(best_idx, -1))
        best_score = torch.where(has_partner, best_score, torch.zeros_like(best_score))

        if unbatched:
            res = {
                "scores": scores.squeeze(0),
                "valid_mask": valid.squeeze(0),
                "best_partner": best_partner.squeeze(0),
                "best_score": best_score.squeeze(0),
            }
        else:
            res = {
                "scores": scores,
                "valid_mask": valid,
                "best_partner": best_partner,
                "best_score": best_score,
            }

    if k_rope_pre is not None:
        if k_nope.ndim != 2:
            raise ValueError("Inline FP64 merge via k_rope_pre expects unbatched (N, d) tensors.")
        res["merged"] = elastic_pre_rope_merge_pairs_fp64(
            k_nope=k_nope,
            k_rope_pre=k_rope_pre,
            v=v,
            positions=positions,
            valid_mask=res["valid_mask"],
            scores=res["scores"],
            rope_theta=rope_theta,
        )
    return res


def elastic_pre_rope_merge_pairs_fp64(
    k_nope: torch.Tensor,
    k_rope_pre: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    valid_mask: torch.Tensor,
    scores: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    sigma_t2: torch.Tensor | None = None,
    rope_theta: float = 10_000_000.0,
) -> dict[str, Any]:
    """Execute greedy disjoint merges in exact FP64 co-moving Pre-RoPE complex frame.

    Given candidate ``valid_mask [N, N]`` and ``scores [N, N]`` from
    ``triton_elastic_pre_rope_merge_scores``, pairs mutually valid slots in descending
    score order and computes for every merged pair ``(a, b)``:
      - ``w_ab = w_a + w_b`` (exact multiplicity weight, contributing ``+log(w_ab)``)
      - ``t_ab = (w_a * t_a + w_b * t_b) / w_ab`` (FP64 centroid)
      - ``sigma_ab^2 = (w_a*((t_a-t_ab)^2 + sigma_a^2) + w_b*((t_b-t_ab)^2 + sigma_b^2)) / w_ab``
      - Co-moving Pre-RoPE FP64 weighted average of ``k_nope, k_rope_pre, v``
      - Effective rotated key ``k_rope_eff = R_FP64(t_ab) * k_rope_pre_ab * exp(-0.5 * sigma_ab^2 * omega^2)``.

    Unmerged slots are copied untouched with exact ``k_rope_eff``.
    """
    n_tok = int(k_nope.shape[0])
    d_rope = int(k_rope_pre.shape[-1])
    dev = k_nope.device
    inv_freq = rope_inv_freq_fp64(d_rope, rope_theta, device=dev)

    pos64 = positions.to(device=dev, dtype=torch.float64)
    w64 = (
        torch.ones((n_tok,), dtype=torch.float64, device=dev)
        if weights is None
        else weights.to(device=dev, dtype=torch.float64)
    )
    var64 = (
        torch.zeros((n_tok,), dtype=torch.float64, device=dev)
        if sigma_t2 is None
        else sigma_t2.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    )

    # Extract strictly upper-triangular valid pairs sorted by descending score
    upper = torch.triu(valid_mask, diagonal=1)
    pair_idx = torch.nonzero(upper, as_tuple=False)  # [P, 2]

    used = [False] * n_tok
    merged_pairs: list[tuple[int, int]] = []
    if pair_idx.numel() > 0:
        pair_scores = scores[pair_idx[:, 0], pair_idx[:, 1]]
        order = torch.argsort(pair_scores, descending=True)
        for idx in order.tolist():
            a = int(pair_idx[idx, 0].item())
            b = int(pair_idx[idx, 1].item())
            if not used[a] and not used[b]:
                used[a] = True
                used[b] = True
                merged_pairs.append((a, b))

    out_kn: list[torch.Tensor] = []
    out_kr_pre: list[torch.Tensor] = []
    out_kr_eff: list[torch.Tensor] = []
    out_v: list[torch.Tensor] = []
    out_t: list[float] = []
    out_var: list[float] = []
    out_w: list[float] = []

    for a, b in merged_pairs:
        wa = float(w64[a].item())
        wb = float(w64[b].item())
        wab = wa + wb
        aa, ab = wa / wab, wb / wab
        ta, tb = float(pos64[a].item()), float(pos64[b].item())
        va, vb = float(var64[a].item()), float(var64[b].item())

        tab = aa * ta + ab * tb
        var_ab = max(aa * ((ta - tab) ** 2 + va) + ab * ((tb - tab) ** 2 + vb), 0.0)

        kn_ab = (aa * k_nope[a].to(torch.float64) + ab * k_nope[b].to(torch.float64)).to(k_nope.dtype)
        kr_pre_ab = (
            aa * k_rope_pre[a].to(torch.float64) + ab * k_rope_pre[b].to(torch.float64)
        ).to(k_rope_pre.dtype)
        v_ab = (aa * v[a].to(torch.float64) + ab * v[b].to(torch.float64)).to(v.dtype)
        kr_eff_ab = compute_effective_rope_key(kr_pre_ab, tab, var_ab, inv_freq)

        out_kn.append(kn_ab)
        out_kr_pre.append(kr_pre_ab)
        out_kr_eff.append(kr_eff_ab)
        out_v.append(v_ab)
        out_t.append(tab)
        out_var.append(var_ab)
        out_w.append(wab)

    for i in range(n_tok):
        if not used[i]:
            ti = float(pos64[i].item())
            vi = float(var64[i].item())
            out_kn.append(k_nope[i])
            out_kr_pre.append(k_rope_pre[i])
            out_kr_eff.append(compute_effective_rope_key(k_rope_pre[i], ti, vi, inv_freq))
            out_v.append(v[i])
            out_t.append(ti)
            out_var.append(vi)
            out_w.append(float(w64[i].item()))

    t_out = torch.tensor(out_t, dtype=torch.float64, device=dev)
    var_out = torch.tensor(out_var, dtype=torch.float64, device=dev)
    w_out = torch.tensor(out_w, dtype=torch.float64, device=dev)

    return {
        "k_nope": torch.stack(out_kn, dim=0),
        "k_rope_pre": torch.stack(out_kr_pre, dim=0),
        "k_rope_eff": torch.stack(out_kr_eff, dim=0),
        "v": torch.stack(out_v, dim=0),
        "positions": t_out,
        "sigma_t2": var_out,
        "weights": w_out,
        "log_weights": torch.log(w_out),
        "merged_pairs": merged_pairs,
        "num_merges": len(merged_pairs),
        "gaussian_envelope": gaussian_spectral_damping(var_out, inv_freq, dtype=torch.float64),
        "rotated_check": rotate_rope_1d_fp64(
            torch.stack(out_kr_pre, dim=0), t_out, inv_freq, sign=1.0, preserve_dtype=True
        ),
    }


__all__ = [
    "darboux_lse_fuse_ref",
    "triton_darboux_lse_fuse",
    "wy_resonance_score_ref",
    "triton_wy_resonance_score",
    "elastic_pre_rope_merge_scores_ref",
    "triton_elastic_pre_rope_merge_scores",
    "elastic_pre_rope_merge_pairs_fp64",
]
