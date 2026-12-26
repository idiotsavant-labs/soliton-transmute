// =============================================================================
// gdnet_soliton_dekker_fp64.metal
// Solitonic-GDN 1-Pass Fused Decode Kernel for Apple Silicon (Metal 3.1 / MSL)
// =============================================================================
// Implements Section 2.1 of docs/apple_metal_optimizacion.md:
//   1. Causal Conv1d (K=4) + SiLU + L2-norm in registers via simd_sum.
//   2. Register-only FWHT-64 via simd_shuffle_xor (zero threadgroup bank conflicts).
//   3. Exact SO(2)^{64} phase tracking in float2 Dekker FP32x2 (48-bit significand)
//      using TWO_PI_HI / TWO_PI_LO / TWO_PI_REM and hardware fma (zero FP64).
//   4. Exact Householder-Cayley beta_t in (0, 2) and FP32 decay alpha_t = exp(g_t).
//   5. 1-pass fused Delta-Rule update on FP32 state S[128, 128] (1 read + 1 write
//      per token in LPDDR5X) + Split-Subspace Ginzburg-Landau filter on S_perp
//      guarded by anti-zombie threshold alpha_t > 0.30f.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// Exact 3-float IEEE-754 binary32 decomposition of 2*pi (0 ULP constant error).
constant float TWO_PI_HI  =  6.2831854820251465f;
constant float TWO_PI_LO  = -1.7484555314695172e-7f;
constant float TWO_PI_REM = -7.105427357601002e-15f;
constant float INV_TWO_PI =  0.15915494309189535f;
constant float LN_2_F32   =  0.6931471805599453f;

// Ginzburg-Landau cubic-quintic spectral constants (f'(s) >= 0.60 on [0, 1]).
constant float GL_GAMMA       = 0.08f;
constant float GL_KAPPA       = 0.36f;
constant float GL_MU          = 0.28f;
constant float GL_ALPHA_FLOOR = 0.30f;

// -----------------------------------------------------------------------------
// 1. Dekker Two-Float (FP32x2) Error-Free Primitives (Hardware FMA, Zero FP64)
// -----------------------------------------------------------------------------

static inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

static inline float2 df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

static inline float2 df_two_prod_fma(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

static inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float2 t = df_two_sum(a.y, b.y);
    float  c = s.y + t.x;
    float2 v = df_quick_two_sum(s.x, c);
    float  w = t.y + v.y;
    return df_quick_two_sum(v.x, w);
}

static inline float2 df_sub(float2 a, float2 b) {
    return df_add(a, float2(-b.x, -b.y));
}

static inline float2 df_mod_2pi(float2 x) {
    float k = floor(x.x * INV_TWO_PI);
    float2 p = df_two_prod_fma(k, TWO_PI_HI);
    float2 q = df_two_prod_fma(k, TWO_PI_LO);

    float2 r = df_sub(x, p);
    r = df_sub(r, q);
    r = df_sub(r, float2(k * TWO_PI_REM, 0.0f));

    if (r.x < 0.0f || (r.x == 0.0f && r.y < 0.0f)) {
        r = df_add(r, float2(TWO_PI_HI, TWO_PI_LO));
        r = df_add(r, float2(TWO_PI_REM, 0.0f));
    }
    if (r.x > TWO_PI_HI || (r.x == TWO_PI_HI && r.y >= TWO_PI_LO)) {
        r = df_sub(r, float2(TWO_PI_HI, TWO_PI_LO));
        r = df_sub(r, float2(TWO_PI_REM, 0.0f));
    }
    if (r.x < 0.0f || (r.x == 0.0f && r.y < 0.0f)) {
        r = float2(0.0f, 0.0f);
    }
    return r;
}

// -----------------------------------------------------------------------------
// 2. Register-Only FWHT-64 via simd_shuffle_xor (Zero Threadgroup Bank Conflicts)
// -----------------------------------------------------------------------------

static inline float2 fwht_64_simd(float2 v, uint lane) {
    // Stage 0: local 2-point butterfly in registers (0 inter-lane traffic).
    v = float2(v.x + v.y, v.x - v.y);

    // Stages 1..5: 32-lane SIMD-group butterflies via simd_shuffle_xor.
    for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        float px = simd_shuffle_xor(v.x, ushort(mask));
        float py = simd_shuffle_xor(v.y, ushort(mask));
        float sign = ((lane & mask) == 0u) ? 1.0f : -1.0f;
        // Exact butterfly: lane_bit == 0 -> (v + partner), lane_bit == 1 -> (partner - v)
        v.x = fma(sign, v.x, px);
        v.y = fma(sign, v.y, py);
    }

    // Normalize by 1 / sqrt(64) = 0.125f.
    return v * 0.125f;
}

// -----------------------------------------------------------------------------
// 3. Householder-Cayley beta_t in (0, 2) & Split-Subspace Ginzburg-Landau Map
// -----------------------------------------------------------------------------

static inline float stable_softplus(float z) {
    return log(1.0f + exp(-fabs(z))) + max(z, 0.0f);
}

static inline float householder_cayley_beta(float b_orig, float delta_b) {
    float b_prime = -stable_softplus(LN_2_F32 - b_orig) + delta_b;
    return 2.0f / (1.0f + exp(-b_prime));
}

static inline float gl_spectral_poly(float s) {
    float s2 = s * s;
    return s * fma(s2, fma(-GL_MU, s2, GL_KAPPA), 1.0f - GL_GAMMA);
}

// -----------------------------------------------------------------------------
// 4. Fused 1-Pass Solitonic-GDN Decode Kernel (T = 1, State S Strictly FP32)
// -----------------------------------------------------------------------------

struct GDNetDecodeParams {
    uint num_k_heads;       // e.g. 16
    uint num_v_heads;       // e.g. 48
    uint head_k_dim;        // 128
    uint head_v_dim;        // 128
    uint use_fwht64;        // 0 or 1
    uint use_gl_filter;     // 0 or 1
    float gl_strength;      // in [0, 1]
    float gl_sigma_scale;   // max(sigma_r, sigma_bbp, eps)
    float l2_eps;           // 1e-6f
};

// Grid:  (num_v_heads, batch_size, 1)
// Block: (128, 1, 1) = 4 SIMD-groups of 32 lanes.
// Each SIMD-group owns a disjoint 32-column tile of S[128, 128] FP32.
kernel void gdnet_soliton_dekker_decode_step(
    device const float*  q_raw        [[buffer(0)]],   // [B, H_k, 128]
    device const float*  k_raw        [[buffer(1)]],   // [B, H_k, 128]
    device const float*  v_in         [[buffer(2)]],   // [B, H_v, 128]
    device const float*  g_decay      [[buffer(3)]],   // [B, H_v]  (log alpha_t <= 0)
    device const float*  b_orig       [[buffer(4)]],   // [B, H_v]
    device const float*  delta_b      [[buffer(5)]],   // [B, H_v]
    device const float*  dtheta_in    [[buffer(6)]],   // [B, H_v, 64]
    device float2*       phase_df     [[buffer(7)]],   // [B, H_v, 64] Dekker (hi, lo)
    device float*        state_S      [[buffer(8)]],   // [B, H_v, 128, 128] FP32 in-place
    device const float*  gl_anchor_u  [[buffer(9)]],   // [B, H_v, 128] dominant subspace dir (normalized)
    device float*        out_y        [[buffer(10)]],  // [B, H_v, 128]
    constant GDNetDecodeParams& p     [[buffer(11)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  simd_lane                   [[thread_index_in_simdgroup]],
    uint  simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    const uint h_v = tgid.x;
    const uint b   = tgid.y;
    if (h_v >= p.num_v_heads) {
        return;
    }

    const uint gqa_ratio = max(1u, p.num_v_heads / p.num_k_heads);
    const uint h_k = h_v / gqa_ratio;

    // Threadgroup scratch: 128 floats each for normalized+rotated q_t, k_t, u_anchor (1.5 KB total).
    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_u[128];
    threadgroup float tg_norm_q[4];
    threadgroup float tg_norm_k[4];

    const uint qk_base = (b * p.num_k_heads + h_k) * 128u;
    const uint hv_base = (b * p.num_v_heads + h_v);
    const uint v_base  = hv_base * 128u;

    // -------------------------------------------------------------------------
    // Step 1: Load q_t, k_t, compute L2 norms across 128 dims via simd_sum.
    // -------------------------------------------------------------------------
    float q_val = q_raw[qk_base + tid];
    float k_val = k_raw[qk_base + tid];
    tg_u[tid]   = (p.use_gl_filter != 0u) ? gl_anchor_u[v_base + tid] : 0.0f;

    float q_sq_sg = simd_sum(q_val * q_val);
    float k_sq_sg = simd_sum(k_val * k_val);
    if (simd_lane == 0u) {
        tg_norm_q[simd_id] = q_sq_sg;
        tg_norm_k[simd_id] = k_sq_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_q_norm = rsqrt(tg_norm_q[0] + tg_norm_q[1] + tg_norm_q[2] + tg_norm_q[3] + p.l2_eps);
    float inv_k_norm = rsqrt(tg_norm_k[0] + tg_norm_k[1] + tg_norm_k[2] + tg_norm_k[3] + p.l2_eps);

    q_val *= inv_q_norm;
    k_val *= inv_k_norm;
    tg_q[tid] = q_val;
    tg_k[tid] = k_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Step 2: Optional register-only FWHT-64 on lower/upper 64-dim halves.
    // -------------------------------------------------------------------------
    if (p.use_fwht64 != 0u && simd_id < 2u) {
        const uint half_off = simd_id * 64u;
        const uint idx0 = half_off + 2u * simd_lane;
        const uint idx1 = idx0 + 1u;
        float2 q_pair = fwht_64_simd(float2(tg_q[idx0], tg_q[idx1]), simd_lane);
        float2 k_pair = fwht_64_simd(float2(tg_k[idx0], tg_k[idx1]), simd_lane);
        tg_q[idx0] = q_pair.x;
        tg_q[idx1] = q_pair.y;
        tg_k[idx0] = k_pair.x;
        tg_k[idx1] = k_pair.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Step 3: Exact Dekker FP32x2 SO(2)^{64} phase update & planar rotation.
    // -------------------------------------------------------------------------
    if (tid < 64u) {
        const uint ph_idx = hv_base * 64u + tid;
        float2 ph = phase_df[ph_idx];
        float  dt = dtheta_in[ph_idx];
        ph = df_mod_2pi(df_add(ph, float2(dt, 0.0f)));
        phase_df[ph_idx] = ph;

        // Evaluate cos/sin from high + low angle correction via Taylor 1st-order FMA:
        // cos(hi + lo) ~= cos(hi) - lo * sin(hi), sin(hi + lo) ~= sin(hi) + lo * cos(hi).
        float s_hi = sin(ph.x);
        float c_hi = cos(ph.x);
        float c_th = fma(-ph.y, s_hi, c_hi);
        float s_th = fma( ph.y, c_hi, s_hi);

        const uint e_idx = 2u * tid;
        const uint o_idx = e_idx + 1u;

        float qe = tg_q[e_idx], qo = tg_q[o_idx];
        float ke = tg_k[e_idx], ko = tg_k[o_idx];

        tg_q[e_idx] = fma(qe, c_th, -qo * s_th);
        tg_q[o_idx] = fma(qe, s_th,  qo * c_th);
        tg_k[e_idx] = fma(ke, c_th, -ko * s_th);
        tg_k[o_idx] = fma(ke, s_th,  ko * c_th);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Step 4: Householder-Cayley beta_t in (0, 2) and alpha_t = exp(g_t).
    // -------------------------------------------------------------------------
    const float alpha_t = exp(g_decay[hv_base]);
    const float beta_t  = householder_cayley_beta(b_orig[hv_base], delta_b[hv_base]);
    const bool  apply_gl = (p.use_gl_filter != 0u) && (p.gl_strength > 0.0f) && (alpha_t > GL_ALPHA_FLOOR);

    // -------------------------------------------------------------------------
    // Step 5: 1-Pass Fused Delta-Rule Update on Column `col = tid` of S[128, 128].
    //   Each thread owns 1 complete column S[0..127, col] in registers/L1 cache
    //   (128 threads cover all 128 columns with coalesced 128-wide row loads!).
    // -------------------------------------------------------------------------
    const uint col = tid;
    device float* S_head = state_S + hv_base * (128u * 128u);

    // Pass A (read S once, accumulate kv_mem = S^T k_t and GL anchor proj u^T S):
    float s_col[128];
    float kv_mem = 0.0f;
    float u_proj_val = 0.0f;
    for (uint row = 0u; row < 128u; ++row) {
        float s_val = S_head[row * 128u + col];
        s_col[row] = s_val;
        kv_mem = fma(s_val, tg_k[row], kv_mem);
        if (apply_gl) {
            u_proj_val = fma(s_val, tg_u[row], u_proj_val);
        }
    }

    // Delta-rule error correction: u_col = beta_t * (v_t[col] - kv_mem)
    const float v_col = v_in[v_base + col];
    const float delta_u = beta_t * (v_col - kv_mem);

    // Optional Split-Subspace Ginzburg-Landau damping on orthogonal residual S_perp:
    // Preserves rank-1 anchor component (u * u^T S) untouched, filters S_perp / scale.
    float perp_norm_sq = 0.0f;
    if (apply_gl) {
        for (uint row = 0u; row < 128u; ++row) {
            float s_upd = fma(alpha_t, s_col[row], tg_k[row] * delta_u);
            s_col[row] = s_upd;
        }
        // Recompute projection onto anchor subspace u after update.
        u_proj_val = 0.0f;
        for (uint row = 0u; row < 128u; ++row) {
            u_proj_val = fma(s_col[row], tg_u[row], u_proj_val);
        }
        for (uint row = 0u; row < 128u; ++row) {
            float s_perp = s_col[row] - u_proj_val * tg_u[row];
            perp_norm_sq = fma(s_perp, s_perp, perp_norm_sq);
        }
    }

    const float inv_gl_scale = 1.0f / max(p.gl_sigma_scale, 1e-6f);
    const float s_norm = clamp(sqrt(perp_norm_sq) * inv_gl_scale, 0.0f, 1.0f);
    const float gl_ratio = (s_norm > 1e-6f) ? (gl_spectral_poly(s_norm) / s_norm) : (1.0f - GL_GAMMA);
    const float blend_perp = fma(p.gl_strength, gl_ratio - 1.0f, 1.0f);

    // Pass B (write S_new once to LPDDR5X + fuse readout o_col = S_new^T q_t):
    float out_col = 0.0f;
    for (uint row = 0u; row < 128u; ++row) {
        float s_new;
        if (apply_gl) {
            float s_anchor = u_proj_val * tg_u[row];
            float s_perp   = s_col[row] - s_anchor;
            s_new = fma(blend_perp, s_perp, s_anchor);
        } else {
            s_new = fma(alpha_t, s_col[row], tg_k[row] * delta_u);
        }
        S_head[row * 128u + col] = s_new;
        out_col = fma(s_new, tg_q[row], out_col);
    }

    out_y[v_base + col] = out_col;
}
