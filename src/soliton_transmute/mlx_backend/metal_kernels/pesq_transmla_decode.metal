// =============================================================================
// pesq_transmla_decode.metal
// Absorbed PESQ-TransMLA Decode Kernel for Apple Silicon (Metal 3.1 / MSL)
// =============================================================================
// Implements Section 2.4 of docs/apple_metal_optimizacion.md:
//   1. Absorbed latent decode using simdgroup_matrix<half, 8, 8> accumulating
//      into simdgroup_matrix<float, 8, 8> (zero K_nope / V materialization).
//   2. Bank-conflict-free threadgroup staging buffer:
//        threadgroup half tg_c[64][68]  (+4 half stride eliminates 32-bank conflicts).
//   3. Register-level MLX affine uint32 dequantization (4-bit and 8-bit, g=64)
//      using hardware fma(half(q), scale, bias).
//   4. Register-only FWHT-64 via simd_shuffle_xor when K_rope is stored in
//      8-bit affine g=64 Hadamard domain.
//   5. Exact cached inv_rms_k (r_knorm) applied STRICTLY to the K latent dot
//      product and NEVER to V (o_lat accumulates pure softmax(s) * c_kv).
//   6. Numerically stable online softmax LSE reduction over 64-token KV tiles.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint TILE_K    = 64u;
constant uint GROUP_SZ  = 64u;
constant uint TG_STRIDE = 68u; // 64 + 4 half padding for Apple GPU bank-conflict avoidance
constant uint ROPE_DIM  = 64u;

// -----------------------------------------------------------------------------
// 1. Register-Only FWHT-64 via simd_shuffle_xor (PESQ K_rope 8-bit Domain)
// -----------------------------------------------------------------------------

static inline float2 fwht_64_simd(float2 v, uint lane) {
    v = float2(v.x + v.y, v.x - v.y);
    for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        float px = simd_shuffle_xor(v.x, ushort(mask));
        float py = simd_shuffle_xor(v.y, ushort(mask));
        float sign = ((lane & mask) == 0u) ? 1.0f : -1.0f;
        v.x = fma(sign, v.x, px);
        v.y = fma(sign, v.y, py);
    }
    return v * 0.125f;
}

// -----------------------------------------------------------------------------
// 2. MLX Bit-Exact Affine Asymmetric uint32 Dequantization in Registers (g=64)
// -----------------------------------------------------------------------------

static inline void dequant_u4_x8_reg(
    uint packed,
    half scale,
    half bias,
    thread half out[8]
) {
    out[0] = fma(half( packed        & 0xFu), scale, bias);
    out[1] = fma(half((packed >>  4) & 0xFu), scale, bias);
    out[2] = fma(half((packed >>  8) & 0xFu), scale, bias);
    out[3] = fma(half((packed >> 12) & 0xFu), scale, bias);
    out[4] = fma(half((packed >> 16) & 0xFu), scale, bias);
    out[5] = fma(half((packed >> 20) & 0xFu), scale, bias);
    out[6] = fma(half((packed >> 24) & 0xFu), scale, bias);
    out[7] = fma(half((packed >> 28) & 0xFu), scale, bias);
}

static inline void dequant_u8_x4_reg(
    uint packed,
    half scale,
    half bias,
    thread half out[4]
) {
    out[0] = fma(half( packed        & 0xFFu), scale, bias);
    out[1] = fma(half((packed >>  8) & 0xFFu), scale, bias);
    out[2] = fma(half((packed >> 16) & 0xFFu), scale, bias);
    out[3] = fma(half((packed >> 24) & 0xFFu), scale, bias);
}

// -----------------------------------------------------------------------------
// 3. Absorbed PESQ-TransMLA Decode Kernel (B, H_kv, GQA n_rep <= 8)
// -----------------------------------------------------------------------------

struct PesqTransMLAParams {
    uint seq_len;        // Number of cached KV tokens T_k
    uint num_kv_heads;   // e.g. 4
    uint gqa_n_rep;      // num_q_heads / num_kv_heads (e.g. 6 <= 8)
    uint c_kv_dim;       // 512 or 768 (multiple of 64)
    uint k_rope_is_q8;   // 0 = FP16 K_rope (512 B/tok), 1 = 8-bit affine g=64 after FWHT-64 (272 B/tok)
    uint c_kv_is_q8;     // 0 = 4-bit affine g=64 (default), 1 = 8-bit affine g=64
    float scaling;       // 1 / sqrt(head_dim) = 1 / 16.0f for head_dim=256
};

// Grid:  (num_kv_heads, batch_size, 1)
// Block: (128, 1, 1) = 4 SIMD-groups of 32 lanes.
// Outputs o_lat[B, H_q, c_kv_dim] ready for single post-SDPA projection o_lat @ W_uv^T.
kernel void pesq_transmla_absorbed_decode(
    device const half*  q_rope         [[buffer(0)]],   // [B, H_q, 64]
    device const half*  q_lat          [[buffer(1)]],   // [B, H_q, c_kv_dim] (pre-absorbed q_nope @ W_uk_folded)
    device const half*  k_rope_fp16    [[buffer(2)]],   // [B, T_k, H_kv, 64] (used if k_rope_is_q8 == 0)
    device const uint*  k_rope_q8      [[buffer(3)]],   // [B, T_k, H_kv, 16] (used if k_rope_is_q8 == 1)
    device const half*  k_rope_scales  [[buffer(4)]],   // [B, T_k, H_kv, 1]
    device const half*  k_rope_biases  [[buffer(5)]],   // [B, T_k, H_kv, 1]
    device const uint*  c_kv_packed    [[buffer(6)]],   // [B, T_k, c_kv_dim / (32/bits)]
    device const half*  c_kv_scales    [[buffer(7)]],   // [B, T_k, c_kv_dim / 64]
    device const half*  c_kv_biases    [[buffer(8)]],   // [B, T_k, c_kv_dim / 64]
    device const half*  inv_rms_k      [[buffer(9)]],   // [B, T_k, H_kv]  (8 B/tok/layer)
    device float*       out_o_lat      [[buffer(10)]],  // [B, H_q, c_kv_dim]
    constant PesqTransMLAParams& p     [[buffer(11)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  tid                          [[thread_index_in_threadgroup]],
    uint  simd_lane                    [[thread_index_in_simdgroup]],
    uint  simd_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint h_kv = tgid.x;
    const uint b    = tgid.y;
    if (h_kv >= p.num_kv_heads) {
        return;
    }

    const uint n_rep      = min(p.gqa_n_rep, 8u);
    const uint num_q_h    = p.num_kv_heads * p.gqa_n_rep;
    const uint q_head_off = (b * num_q_h + h_kv * p.gqa_n_rep);
    const uint n_c_blocks = p.c_kv_dim / GROUP_SZ;
    const uint c_words_per_grp = (p.c_kv_is_q8 != 0u) ? 16u : 8u; // 64 elems / (4 or 8)
    const uint c_words_per_tok = n_c_blocks * c_words_per_grp;

    // Bank-conflict-padded threadgroup memory (+4 half stride per row).
    // Total ~17.1 KB (strictly <= 32 KB Apple Silicon hardware threadgroup limit, supports any c_kv_dim!).
    threadgroup half  tg_c[64][68];
    threadgroup half  tg_q_tile[8][68];
    threadgroup float tg_q_rope[8][64];
    threadgroup float tg_scores[8][64];
    threadgroup half  tg_probs[8][68];
    threadgroup float tg_o_tile[8][64];
    threadgroup float tg_m_prev[8];
    threadgroup float tg_l_prev[8];
    threadgroup float tg_alpha[8];

    // -------------------------------------------------------------------------
    // Step 1: Load & optionally FWHT-64 rotate q_rope for the GQA head group.
    // -------------------------------------------------------------------------
    for (uint r = 0u; r < n_rep; ++r) {
        if (tid < ROPE_DIM) {
            tg_q_rope[r][tid] = float(q_rope[(q_head_off + r) * ROPE_DIM + tid]);
        }
        const uint out_base = (q_head_off + r) * p.c_kv_dim;
        for (uint c = tid; c < p.c_kv_dim; c += 128u) {
            out_o_lat[out_base + c] = 0.0f;
        }
    }
    if (tid < 8u) {
        tg_m_prev[tid] = -INFINITY;
        tg_l_prev[tid] = 0.0f;
        tg_alpha[tid]  = 1.0f;
    }
    for (uint r = 0u; r < 8u; ++r) {
        if (tid < TILE_K) {
            tg_probs[r][tid] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.k_rope_is_q8 != 0u && simd_id == 0u) {
        for (uint r = 0u; r < n_rep; ++r) {
            float2 qr = fwht_64_simd(
                float2(tg_q_rope[r][2u * simd_lane], tg_q_rope[r][2u * simd_lane + 1u]),
                simd_lane
            );
            tg_q_rope[r][2u * simd_lane]      = qr.x;
            tg_q_rope[r][2u * simd_lane + 1u] = qr.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -------------------------------------------------------------------------
    // Step 2: Stream over cached KV tokens in tiles of TILE_K = 64.
    // -------------------------------------------------------------------------
    for (uint t_start = 0u; t_start < p.seq_len; t_start += TILE_K) {
        const uint tile_len = min(TILE_K, p.seq_len - t_start);

        // Zero latent score accumulator for this 64-token tile.
        for (uint r = 0u; r < 8u; ++r) {
            if (tid < TILE_K) {
                tg_scores[r][tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // 2a) Accumulate dot_lat[r, k] = <q_lat[r], c_kv[t_start + k]> across
        //     all 64-dim latent groups using simdgroup_matrix<half, 8, 8>.
        // ---------------------------------------------------------------------
        for (uint grp = 0u; grp < n_c_blocks; ++grp) {
            const uint c_off = grp * GROUP_SZ;

            // Load q_lat slice [n_rep, 64] into tg_q_tile[8][68].
            for (uint r = 0u; r < 8u; ++r) {
                if (tid < GROUP_SZ) {
                    tg_q_tile[r][tid] = (r < n_rep)
                        ? q_lat[(q_head_off + r) * p.c_kv_dim + c_off + tid]
                        : half(0.0h);
                }
            }

            // Cooperative affine uint32 dequantization of c_kv tile [tile_len, 64]
            // directly into bank-conflict-free tg_c[64][68].
            // 128 threads = 64 rows x 2 halves (32 elements per thread).
            const uint row_k = tid >> 1u;          // 0..63
            const uint half_chunk = tid & 1u;      // 0 or 1 (elements 0..31 or 32..63)
            const uint tok_idx = t_start + row_k;

            if (row_k < tile_len) {
                const uint tok_global = b * p.seq_len + tok_idx;
                const uint sb_idx = tok_global * n_c_blocks + grp;
                const half sc = c_kv_scales[sb_idx];
                const half bi = c_kv_biases[sb_idx];
                const uint pk_base = tok_global * c_words_per_tok + grp * c_words_per_grp;

                if (p.c_kv_is_q8 == 0u) {
                    // 4-bit affine g=64: 8 words/group -> 4 words per thread (32 values).
                    for (uint w = 0u; w < 4u; ++w) {
                        uint word_idx = half_chunk * 4u + w;
                        half vals[8];
                        dequant_u4_x8_reg(c_kv_packed[pk_base + word_idx], sc, bi, vals);
                        const uint col_base = word_idx * 8u;
                        for (uint e = 0u; e < 8u; ++e) {
                            tg_c[row_k][col_base + e] = vals[e];
                        }
                    }
                } else {
                    // 8-bit affine g=64: 16 words/group -> 8 words per thread (32 values).
                    for (uint w = 0u; w < 8u; ++w) {
                        uint word_idx = half_chunk * 8u + w;
                        half vals[4];
                        dequant_u8_x4_reg(c_kv_packed[pk_base + word_idx], sc, bi, vals);
                        const uint col_base = word_idx * 4u;
                        for (uint e = 0u; e < 4u; ++e) {
                            tg_c[row_k][col_base + e] = vals[e];
                        }
                    }
                }
            } else {
                const uint col_base = half_chunk * 32u;
                for (uint e = 0u; e < 32u; ++e) {
                    tg_c[row_k][col_base + e] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // simdgroup_matrix<half, 8, 8> GEMM:
            //   scores_lat[0..7, k_tile..k_tile+7] += Q_tile[0..7, 0..63] * C_tile[k_tile..k_tile+7, 0..63]^T
            // 4 SIMD-groups partition the 8 K-blocks (8x8 each -> 2 blocks per SIMD-group).
            for (uint blk_step = 0u; blk_step < 2u; ++blk_step) {
                const uint k_blk = (simd_id * 2u + blk_step) * 8u;
                simdgroup_matrix<float, 8, 8> acc;
                simdgroup_load(acc, &tg_scores[0][k_blk], TILE_K);

                for (uint d_blk = 0u; d_blk < GROUP_SZ; d_blk += 8u) {
                    simdgroup_matrix<half, 8, 8> mat_q;
                    simdgroup_matrix<half, 8, 8> mat_c_t;
                    simdgroup_load(mat_q, &tg_q_tile[0][d_blk], TG_STRIDE);
                    // Load C[k_blk..k_blk+7, d_blk..d_blk+7] transposed (8x8) -> C^T[d_blk, k_blk]
                    simdgroup_load(mat_c_t, &tg_c[k_blk][d_blk], TG_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, mat_q, mat_c_t, acc);
                }
                simdgroup_store(acc, &tg_scores[0][k_blk], TILE_K);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ---------------------------------------------------------------------
        // 2b) Compute <q_rope, k_rope> and combine with STRICT K-only inv_rms_k:
        //       logit[r, k] = scaling * (dot_rope[r, k] + inv_rms_k[k] * dot_lat[r, k])
        // ---------------------------------------------------------------------
        if (tid < TILE_K) {
            const uint k_idx = tid;
            if (k_idx < tile_len) {
                const uint tok_global = b * p.seq_len + (t_start + k_idx);
                const uint kv_head_idx = tok_global * p.num_kv_heads + h_kv;
                const float r_k = float(inv_rms_k[kv_head_idx]);

                float k_r_reg[ROPE_DIM];
                if (p.k_rope_is_q8 == 0u) {
                    const uint kr_base = kv_head_idx * ROPE_DIM;
                    for (uint d = 0u; d < ROPE_DIM; ++d) {
                        k_r_reg[d] = float(k_rope_fp16[kr_base + d]);
                    }
                } else {
                    const half sc = k_rope_scales[kv_head_idx];
                    const half bi = k_rope_biases[kv_head_idx];
                    const uint kr_base = kv_head_idx * 16u;
                    for (uint w = 0u; w < 16u; ++w) {
                        half vals[4];
                        dequant_u8_x4_reg(k_rope_q8[kr_base + w], sc, bi, vals);
                        k_r_reg[w * 4u + 0u] = float(vals[0]);
                        k_r_reg[w * 4u + 1u] = float(vals[1]);
                        k_r_reg[w * 4u + 2u] = float(vals[2]);
                        k_r_reg[w * 4u + 3u] = float(vals[3]);
                    }
                }

                for (uint r = 0u; r < n_rep; ++r) {
                    float dot_rope = 0.0f;
                    for (uint d = 0u; d < ROPE_DIM; ++d) {
                        dot_rope = fma(tg_q_rope[r][d], k_r_reg[d], dot_rope);
                    }
                    // CRITICAL INVARIANT: inv_rms_k scales ONLY the K latent dot product!
                    float logit = p.scaling * fma(r_k, tg_scores[r][k_idx], dot_rope);
                    tg_scores[r][k_idx] = logit;
                }
            } else {
                for (uint r = 0u; r < n_rep; ++r) {
                    tg_scores[r][k_idx] = -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // 2c) Numerically stable online softmax LSE update across the 64-token tile.
        // ---------------------------------------------------------------------
        if (tid < n_rep) {
            const uint r = tid;
            float m_tile = -INFINITY;
            for (uint k = 0u; k < tile_len; ++k) {
                m_tile = max(m_tile, tg_scores[r][k]);
            }
            float m_old = tg_m_prev[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);

            float l_tile = 0.0f;
            for (uint k = 0u; k < TILE_K; ++k) {
                float p_val = (k < tile_len) ? exp(tg_scores[r][k] - m_new) : 0.0f;
                tg_probs[r][k] = half(p_val);
                l_tile += p_val;
            }
            tg_alpha[r]  = alpha;
            tg_m_prev[r] = m_new;
            tg_l_prev[r] = fma(alpha, tg_l_prev[r], l_tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // 2d) Accumulate latent value output o_lat[r, c] = alpha*o_lat + sum(p * c_kv).
        //     NEVER multiply c_kv / V by inv_rms_k!
        // ---------------------------------------------------------------------
        for (uint grp = 0u; grp < n_c_blocks; ++grp) {
            const uint c_off = grp * GROUP_SZ;

            // Re-stage dequantized c_kv[tile_len, 64] into tg_c[64][68].
            const uint row_k = tid >> 1u;
            const uint half_chunk = tid & 1u;
            const uint tok_idx = t_start + row_k;

            if (row_k < tile_len) {
                const uint tok_global = b * p.seq_len + tok_idx;
                const uint sb_idx = tok_global * n_c_blocks + grp;
                const half sc = c_kv_scales[sb_idx];
                const half bi = c_kv_biases[sb_idx];
                const uint pk_base = tok_global * c_words_per_tok + grp * c_words_per_grp;

                if (p.c_kv_is_q8 == 0u) {
                    for (uint w = 0u; w < 4u; ++w) {
                        uint word_idx = half_chunk * 4u + w;
                        half vals[8];
                        dequant_u4_x8_reg(c_kv_packed[pk_base + word_idx], sc, bi, vals);
                        const uint col_base = word_idx * 8u;
                        for (uint e = 0u; e < 8u; ++e) {
                            tg_c[row_k][col_base + e] = vals[e];
                        }
                    }
                } else {
                    for (uint w = 0u; w < 8u; ++w) {
                        uint word_idx = half_chunk * 8u + w;
                        half vals[4];
                        dequant_u8_x4_reg(c_kv_packed[pk_base + word_idx], sc, bi, vals);
                        const uint col_base = word_idx * 4u;
                        for (uint e = 0u; e < 4u; ++e) {
                            tg_c[row_k][col_base + e] = vals[e];
                        }
                    }
                }
            } else {
                const uint col_base = half_chunk * 32u;
                for (uint e = 0u; e < 32u; ++e) {
                    tg_c[row_k][col_base + e] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Load & rescale existing 64-col tile of out_o_lat into tg_o_tile[8][64].
            for (uint r = 0u; r < 8u; ++r) {
                if (tid < GROUP_SZ) {
                    tg_o_tile[r][tid] = (r < n_rep)
                        ? (out_o_lat[(q_head_off + r) * p.c_kv_dim + c_off + tid] * tg_alpha[r])
                        : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // simdgroup_matrix<half, 8, 8> accumulation:
            //   tg_o_tile[0..7, d_blk..d_blk+7] += P[0..7, 0..63] * C[0..63, d_blk..d_blk+7]
            for (uint blk_step = 0u; blk_step < 2u; ++blk_step) {
                const uint d_blk = (simd_id * 2u + blk_step) * 8u;
                simdgroup_matrix<float, 8, 8> acc_v;
                simdgroup_load(acc_v, &tg_o_tile[0][d_blk], GROUP_SZ);

                for (uint k_blk = 0u; k_blk < TILE_K; k_blk += 8u) {
                    simdgroup_matrix<half, 8, 8> mat_p;
                    simdgroup_matrix<half, 8, 8> mat_c;
                    simdgroup_load(mat_p, &tg_probs[0][k_blk], TG_STRIDE);
                    simdgroup_load(mat_c, &tg_c[k_blk][d_blk], TG_STRIDE);
                    simdgroup_multiply_accumulate(acc_v, mat_p, mat_c, acc_v);
                }
                simdgroup_store(acc_v, &tg_o_tile[0][d_blk], GROUP_SZ);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Write updated 64-col tile back to L1/L2-hot out_o_lat.
            for (uint r = 0u; r < n_rep; ++r) {
                if (tid < GROUP_SZ) {
                    out_o_lat[(q_head_off + r) * p.c_kv_dim + c_off + tid] = tg_o_tile[r][tid];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: Normalize by final online softmax denominator l_prev in-place.
    // -------------------------------------------------------------------------
    for (uint r = 0u; r < n_rep; ++r) {
        const float inv_l = 1.0f / max(tg_l_prev[r], 1e-12f);
        const uint out_base = (q_head_off + r) * p.c_kv_dim;
        for (uint c = tid; c < p.c_kv_dim; c += 128u) {
            out_o_lat[out_base + c] *= inv_l;
        }
    }
}
