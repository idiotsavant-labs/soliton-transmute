#!/usr/bin/env python3
"""Apple MLX (mlx>=0.33) Soliton-Core 4B + Native Qwen3.5 MTP (k=2) Benchmark.

Uses ONLY `mlx.core`, `mlx.nn`, `numpy`, and Python stdlib on macOS (zero `mlx-lm` or `transformers`).
Implements the exact 32-layer Qwen3.5-4B Soliton-Core architecture:
  - 24 Gated DeltaNet (GDN) layers with fused Metal recurrence kernel (`mx.fast.metal_kernel`)
  - 8 TransMLA Full Attention layers (`c_kv=768`, partial RoPE `dims=64`, `mx.fast.scaled_dot_product_attention`)
  - 4-bit affine `mx.quantized_matmul` (`group_size=64`, `bits=4`) for all linear layers + tied `embed_tokens`/`lm_head`
  - Zone 1 scalar invariants (`A_log`, `dt_bias`, `conv1d`, `norm`, `in_proj_a/b`, `W_kr`) kept unquantized FP32/FP16
  - Native Qwen3.5 MTP (`k=2`) with lossless greedy verify (`B=3`) and exact GDN/conv/KV rollback.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Fused Metal Kernel for GDN Delta-Rule Recurrence (supports T=1, T=3, T=256+)
# ---------------------------------------------------------------------------

_GDN_RECURRENCE_SRC = r"""
    // Grid: (Hv=32, 1, 1) threadgroups, (128, 1, 1) threads per threadgroup.
    // Each threadgroup handles one V-head h in [0, 31]; each thread handles dv in [0, 127].
    // Shapes:
    //   q:      [T, 16, 128] float32 (already L2-normed & scaled by 1/sqrt(128))
    //   k:      [T, 16, 128] float32 (already L2-normed)
    //   v:      [T, 32, 128] float32
    //   decay:  [T, 32]      float32 = exp(-exp(A_log) * softplus(a + dt_bias))
    //   beta:   [T, 32]      float32 = sigmoid(b)
    //   S_in:   [32, 128, 128] float32
    //   out:    [T, 32, 128] float32
    //   S_out:  [32, 128, 128] float32  (final state after T steps)
    uint h  = threadgroup_position_in_grid.x;
    uint dv = thread_position_in_threadgroup.x;
    uint T  = q_shape[0];
    uint hk = h >> 1;  // rep = 32 / 16 = 2

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];

    // Load column S[h, :, dv] into thread-private array? No, 128 floats spills on Apple GPU;
    // keep S_out[h, dk, dv] in device memory (coalesced across dv=0..127, fits in 2MB L2/SLC!).
    uint s_base = h * 16384u + dv;

    // Copy S_in -> S_out first (only if T == 0; otherwise fuse first step read from S_in)
    if (T == 0u) {
        for (uint dk = 0u; dk < 128u; ++dk) {
            S_out[s_base + dk * 128u] = S_in[s_base + dk * 128u];
        }
        return;
    }

    for (uint t = 0u; t < T; ++t) {
        uint qk_off = (t * 16u + hk) * 128u + dv;
        sh_q[dv] = q[qk_off];
        sh_k[dv] = k[qk_off];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dec = decay[t * 32u + h];
        float b   = beta[t * 32u + h];
        float v_val = v[(t * 32u + h) * 128u + dv];

        float kv_mem = 0.0f;
        if (t == 0u) {
            for (uint dk = 0u; dk < 128u; ++dk) {
                float s = S_in[s_base + dk * 128u] * dec;
                S_out[s_base + dk * 128u] = s;
                kv_mem = fma(s, sh_k[dk], kv_mem);
            }
        } else {
            for (uint dk = 0u; dk < 128u; ++dk) {
                float s = S_out[s_base + dk * 128u] * dec;
                S_out[s_base + dk * 128u] = s;
                kv_mem = fma(s, sh_k[dk], kv_mem);
            }
        }

        float delta = (v_val - kv_mem) * b;
        float o_val = 0.0f;
        for (uint dk = 0u; dk < 128u; ++dk) {
            float s = fma(sh_k[dk], delta, S_out[s_base + dk * 128u]);
            S_out[s_base + dk * 128u] = s;
            o_val = fma(s, sh_q[dk], o_val);
        }
        out[(t * 32u + h) * 128u + dv] = o_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_GDN_VERIFY_SRC = r"""
    // Same as _GDN_RECURRENCE_SRC, but saves state after EVERY step t in [0, T-1] into S_snaps[T, 32, 128, 128]
    // for zero-recompute lossless MTP rollback (T=3).
    uint h  = threadgroup_position_in_grid.x;
    uint dv = thread_position_in_threadgroup.x;
    uint T  = q_shape[0];
    uint hk = h >> 1;

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];

    uint s_base = h * 16384u + dv;
    uint stride_t = 32u * 16384u;

    for (uint t = 0u; t < T; ++t) {
        uint qk_off = (t * 16u + hk) * 128u + dv;
        sh_q[dv] = q[qk_off];
        sh_k[dv] = k[qk_off];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dec = decay[t * 32u + h];
        float b   = beta[t * 32u + h];
        float v_val = v[(t * 32u + h) * 128u + dv];

        uint cur_base = t * stride_t + s_base;
        uint prev_base = (t > 0u) ? ((t - 1u) * stride_t + s_base) : s_base;

        float kv_mem = 0.0f;
        for (uint dk = 0u; dk < 128u; ++dk) {
            float s_prev = (t == 0u) ? S_in[s_base + dk * 128u] : S_snaps[prev_base + dk * 128u];
            float s = s_prev * dec;
            S_snaps[cur_base + dk * 128u] = s;
            kv_mem = fma(s, sh_k[dk], kv_mem);
        }

        float delta = (v_val - kv_mem) * b;
        float o_val = 0.0f;
        for (uint dk = 0u; dk < 128u; ++dk) {
            float s = fma(sh_k[dk], delta, S_snaps[cur_base + dk * 128u]);
            S_snaps[cur_base + dk * 128u] = s;
            o_val = fma(s, sh_q[dk], o_val);
        }
        out[(t * 32u + h) * 128u + dv] = o_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_GDN_KERNEL = mx.fast.metal_kernel(
    name="soliton_gdn_recurrence",
    input_names=["q", "k", "v", "decay", "beta", "S_in"],
    output_names=["out", "S_out"],
    source=_GDN_RECURRENCE_SRC,
)

_GDN_VERIFY_KERNEL = mx.fast.metal_kernel(
    name="soliton_gdn_verify",
    input_names=["q", "k", "v", "decay", "beta", "S_in"],
    output_names=["out", "S_snaps"],
    source=_GDN_VERIFY_SRC,
)


def gdn_recurrence_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    S_in: mx.array,
) -> tuple[mx.array, mx.array]:
    T = q.shape[0]
    out, S_out = _GDN_KERNEL(
        inputs=[q, k, v, decay, beta, S_in],
        grid=(32 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 32, 128), (32, 128, 128)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return out, S_out


def gdn_verify_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    S_in: mx.array,
) -> tuple[mx.array, mx.array]:
    T = q.shape[0]
    out, S_snaps = _GDN_VERIFY_KERNEL(
        inputs=[q, k, v, decay, beta, S_in],
        grid=(32 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 32, 128), (T, 32, 128, 128)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return out, S_snaps


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def qlinear(x: mx.array, w: mx.array, s: mx.array, b: mx.array) -> mx.array:
    return mx.quantized_matmul(x, w, scales=s, biases=b, transpose=True, group_size=64, bits=4)


@mx.compile
def _silu_mul(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@mx.compile
def _gdn_prep_qk_gates(
    qkv_silu: mx.array,
    a: mx.array,
    b: mx.array,
    neg_exp_A: mx.array,
    dt_bias: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    T = qkv_silu.shape[0]
    q_raw = qkv_silu[:, :2048].reshape(T, 16, 128).astype(mx.float32)
    k_raw = qkv_silu[:, 2048:4096].reshape(T, 16, 128).astype(mx.float32)
    v = qkv_silu[:, 4096:].reshape(T, 32, 128).astype(mx.float32)

    inv_sqrt_dk = 1.0 / math.sqrt(128.0)
    q = q_raw * (inv_sqrt_dk * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6))
    k = k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)

    a_f = a.astype(mx.float32) + dt_bias
    sp = mx.where(a_f > 20.0, a_f, mx.log1p(mx.exp(a_f)))
    decay = mx.exp(neg_exp_A * sp)
    beta = mx.sigmoid(b.astype(mx.float32))
    return q, k, v, decay, beta


@mx.compile
def _gdn_post_norm_gate(o: mx.array, z: mx.array, norm_w: mx.array) -> mx.array:
    # Standard RMSNorm (NOT 1 + w) * silu(z)
    o_norm = mx.fast.rms_norm(o, norm_w, 1e-6)
    return (o_norm * nn.silu(z.astype(mx.float32))).astype(mx.float16)


# ---------------------------------------------------------------------------
# Model Definition
# ---------------------------------------------------------------------------

class QLinearWeights:
    __slots__ = ("w", "s", "b", "is_q4")

    def __init__(self, weights: dict[str, mx.array], prefix: str):
        if f"{prefix}.scales" in weights:
            self.w = weights[f"{prefix}.weight"]
            self.s = weights[f"{prefix}.scales"]
            self.b = weights[f"{prefix}.biases"]
            self.is_q4 = True
        else:
            # Dense Zone-1 protected linear (e.g. final layer o_proj) -> FP16 matmul
            self.w = weights[f"{prefix}.weight"].astype(mx.float16).T
            self.s = None
            self.b = None
            self.is_q4 = False

    def __call__(self, x: mx.array) -> mx.array:
        if self.is_q4:
            return qlinear(x, self.w, self.s, self.b)
        return x @ self.w


class MLPBlock:
    __slots__ = ("gate", "up", "down")

    def __init__(self, weights: dict[str, mx.array], prefix: str):
        self.gate = QLinearWeights(weights, f"{prefix}.gate_proj")
        self.up = QLinearWeights(weights, f"{prefix}.up_proj")
        self.down = QLinearWeights(weights, f"{prefix}.down_proj")

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(_silu_mul(self.gate(x), self.up(x)))


class GDNLayer:
    def __init__(self, weights: dict[str, mx.array], idx: int):
        p = f"layers.{idx}"
        self.in_ln = (1.0 + weights[f"{p}.input_layernorm.weight"]).astype(mx.float16)
        self.post_ln = (1.0 + weights[f"{p}.post_attention_layernorm.weight"]).astype(mx.float16)
        lp = f"{p}.linear_attn"
        self.in_proj_qkv = QLinearWeights(weights, f"{lp}.in_proj_qkv")
        self.in_proj_z = QLinearWeights(weights, f"{lp}.in_proj_z")
        self.in_proj_a_T = weights[f"{lp}.in_proj_a.weight"].T  # [2560, 32] fp16
        self.in_proj_b_T = weights[f"{lp}.in_proj_b.weight"].T  # [2560, 32] fp16
        self.out_proj = QLinearWeights(weights, f"{lp}.out_proj")
        # conv1d.weight: [8192, 1, 4] -> [4, 8192] fp16 for fast depthwise conv
        cw = weights[f"{lp}.conv1d.weight"].reshape(8192, 4).T.astype(mx.float16)
        self.conv_w0 = cw[0]
        self.conv_w1 = cw[1]
        self.conv_w2 = cw[2]
        self.conv_w3 = cw[3]
        self.neg_exp_A = -mx.exp(weights[f"{lp}.A_log"].astype(mx.float32))
        self.dt_bias = weights[f"{lp}.dt_bias"].astype(mx.float32)
        self.norm_w = weights[f"{lp}.norm.weight"].astype(mx.float32)
        self.mlp = MLPBlock(weights, f"{p}.mlp")

    def forward(
        self,
        x: mx.array,
        conv_state: mx.array,
        rec_state: mx.array,
        save_snaps: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array]:
        # x: [T, 2560] fp16, conv_state: [3, 8192] fp16, rec_state: [32, 128, 128] fp32
        T = x.shape[0]
        h = mx.fast.rms_norm(x, self.in_ln, 1e-6)
        qkv = self.in_proj_qkv(h)  # [T, 8192] fp16
        z = self.in_proj_z(h).reshape(T, 32, 128)
        a = h @ self.in_proj_a_T
        b = h @ self.in_proj_b_T

        # Causal depthwise conv1d (kernel=4): concat [conv_state(3), qkv(T)] -> [T+3, 8192]
        seq = mx.concatenate([conv_state, qkv], axis=0)
        conv_out = (
            seq[0:T] * self.conv_w0
            + seq[1:T + 1] * self.conv_w1
            + seq[2:T + 2] * self.conv_w2
            + seq[3:T + 3] * self.conv_w3
        )
        qkv_silu = nn.silu(conv_out)
        # If save_snaps (verify T=3), return full seq [T+3, 8192] so caller can slice conv_state for any n_accept!
        new_conv = seq if save_snaps else seq[T:]

        q, k, v, decay, beta = _gdn_prep_qk_gates(qkv_silu, a, b, self.neg_exp_A, self.dt_bias)
        if save_snaps:
            o, new_rec = gdn_verify_metal(q, k, v, decay, beta, rec_state)
        else:
            o, new_rec = gdn_recurrence_metal(q, k, v, decay, beta, rec_state)

        y = _gdn_post_norm_gate(o, z, self.norm_w).reshape(T, 4096)
        x = x + self.out_proj(y)
        x = x + self.mlp(mx.fast.rms_norm(x, self.post_ln, 1e-6))
        return x, new_conv, new_rec


class TransMLALayer:
    def __init__(self, weights: dict[str, mx.array], idx: int):
        p = f"layers.{idx}"
        self.in_ln = (1.0 + weights[f"{p}.input_layernorm.weight"]).astype(mx.float16)
        self.post_ln = (1.0 + weights[f"{p}.post_attention_layernorm.weight"]).astype(mx.float16)
        ap = f"{p}.self_attn"
        self.q_proj = QLinearWeights(weights, f"{ap}.q_proj")
        self.W_dkv = QLinearWeights(weights, f"{ap}.W_dkv")
        self.W_kr_T = weights[f"{ap}.W_kr.weight"].T  # [2560, 256] fp16
        self.W_uk = QLinearWeights(weights, f"{ap}.W_uk")
        self.W_uv = QLinearWeights(weights, f"{ap}.W_uv")
        self.o_proj = QLinearWeights(weights, f"{ap}.o_proj")
        self.q_norm = (1.0 + weights[f"{ap}.q_norm.weight"]).astype(mx.float16)
        self.k_norm = (1.0 + weights[f"{ap}.k_norm.weight"]).astype(mx.float16)
        self.mlp = MLPBlock(weights, f"{p}.mlp")
        self.scale = 1.0 / math.sqrt(256.0)

    def forward(
        self,
        x: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        pos: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        # x: [T, 2560] fp16
        T = x.shape[0]
        h = mx.fast.rms_norm(x, self.in_ln, 1e-6)

        q_out = self.q_proj(h).reshape(1, T, 16, 512)
        q_raw = q_out[..., :256]
        gate = q_out[..., 256:].reshape(T, 4096)

        k_rope_pre = (h @ self.W_kr_T).reshape(1, T, 4, 64)
        c_kv = self.W_dkv(h)
        k_nope_pre = self.W_uk(c_kv).reshape(1, T, 4, 192)
        v_raw = self.W_uv(c_kv).reshape(1, T, 4, 256)

        k_pre = mx.concatenate([k_rope_pre, k_nope_pre], axis=-1)
        q = mx.fast.rms_norm(q_raw, self.q_norm, 1e-6).transpose(0, 2, 1, 3)  # [1, 16, T, 256]
        k = mx.fast.rms_norm(k_pre, self.k_norm, 1e-6).transpose(0, 2, 1, 3)  # [1, 4, T, 256]
        v = v_raw.transpose(0, 2, 1, 3)  # [1, 4, T, 256]

        q_r = mx.fast.rope(q[..., :64], dims=64, traditional=False, base=10000000.0, scale=1.0, offset=pos)
        k_r = mx.fast.rope(k[..., :64], dims=64, traditional=False, base=10000000.0, scale=1.0, offset=pos)
        q = mx.concatenate([q_r, q[..., 64:]], axis=-1)
        k = mx.concatenate([k_r, k[..., 64:]], axis=-1)

        k_cache[:, :, pos:pos + T, :] = k
        v_cache[:, :, pos:pos + T, :] = v

        k_view = k_cache[:, :, :pos + T, :]
        v_view = v_cache[:, :, :pos + T, :]
        mask = "causal" if T > 1 else None
        attn_out = mx.fast.scaled_dot_product_attention(q, k_view, v_view, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(T, 4096) * mx.sigmoid(gate)

        x = x + self.o_proj(attn_out)
        x = x + self.mlp(mx.fast.rms_norm(x, self.post_ln, 1e-6))
        return x, k_cache, v_cache


class MTPLayer:
    def __init__(self, weights: dict[str, mx.array]):
        self.pre_fc_norm_emb = (1.0 + weights["mtp.pre_fc_norm_embedding.weight"]).astype(mx.float16)
        self.pre_fc_norm_hid = (1.0 + weights["mtp.pre_fc_norm_hidden.weight"]).astype(mx.float16)
        self.fc = QLinearWeights(weights, "mtp.fc")
        self.norm = (1.0 + weights["mtp.norm.weight"]).astype(mx.float16)

        p = "mtp.layers.0"
        self.in_ln = (1.0 + weights[f"{p}.input_layernorm.weight"]).astype(mx.float16)
        self.post_ln = (1.0 + weights[f"{p}.post_attention_layernorm.weight"]).astype(mx.float16)
        ap = f"{p}.self_attn"
        self.q_proj = QLinearWeights(weights, f"{ap}.q_proj")
        self.k_proj = QLinearWeights(weights, f"{ap}.k_proj")
        self.v_proj = QLinearWeights(weights, f"{ap}.v_proj")
        self.o_proj = QLinearWeights(weights, f"{ap}.o_proj")
        self.q_norm = (1.0 + weights[f"{ap}.q_norm.weight"]).astype(mx.float16)
        self.k_norm = (1.0 + weights[f"{ap}.k_norm.weight"]).astype(mx.float16)
        self.mlp = MLPBlock(weights, f"{p}.mlp")
        self.scale = 1.0 / math.sqrt(256.0)

    def forward(
        self,
        emb: mx.array,
        hid: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        pos: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        # emb: [T, 2560], hid: [T, 2560]
        T = emb.shape[0]
        e_n = mx.fast.rms_norm(emb, self.pre_fc_norm_emb, 1e-6)
        h_n = mx.fast.rms_norm(hid, self.pre_fc_norm_hid, 1e-6)
        x = self.fc(mx.concatenate([e_n, h_n], axis=-1))

        h = mx.fast.rms_norm(x, self.in_ln, 1e-6)
        q_out = self.q_proj(h).reshape(1, T, 16, 512)
        q_raw = q_out[..., :256]
        gate = q_out[..., 256:].reshape(T, 4096)

        k_raw = self.k_proj(h).reshape(1, T, 4, 256)
        v_raw = self.v_proj(h).reshape(1, T, 4, 256)

        q = mx.fast.rms_norm(q_raw, self.q_norm, 1e-6).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k_raw, self.k_norm, 1e-6).transpose(0, 2, 1, 3)
        v = v_raw.transpose(0, 2, 1, 3)

        q_r = mx.fast.rope(q[..., :64], dims=64, traditional=False, base=10000000.0, scale=1.0, offset=pos)
        k_r = mx.fast.rope(k[..., :64], dims=64, traditional=False, base=10000000.0, scale=1.0, offset=pos)
        q = mx.concatenate([q_r, q[..., 64:]], axis=-1)
        k = mx.concatenate([k_r, k[..., 64:]], axis=-1)

        k_cache[:, :, pos:pos + T, :] = k
        v_cache[:, :, pos:pos + T, :] = v

        k_view = k_cache[:, :, :pos + T, :]
        v_view = v_cache[:, :, :pos + T, :]
        mask = "causal" if T > 1 else None
        attn_out = mx.fast.scaled_dot_product_attention(q, k_view, v_view, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(T, 4096) * mx.sigmoid(gate)

        x = x + self.o_proj(attn_out)
        x = x + self.mlp(mx.fast.rms_norm(x, self.post_ln, 1e-6))
        return x, k_cache, v_cache


class Soliton4BMLX:
    def __init__(self, model_dir: Path, max_ctx: int = 1024):
        weights = mx.load(str(model_dir / "model.safetensors"))
        self.emb_w = weights["embed_tokens.weight"]
        self.emb_s = weights["embed_tokens.scales"]
        self.emb_b = weights["embed_tokens.biases"]
        self.norm_w = (1.0 + weights["norm.weight"]).astype(mx.float16)

        self.layers: list[GDNLayer | TransMLALayer] = []
        self.is_full: list[bool] = []
        for i in range(32):
            if (i + 1) % 4 == 0:
                self.layers.append(TransMLALayer(weights, i))
                self.is_full.append(True)
            else:
                self.layers.append(GDNLayer(weights, i))
                self.is_full.append(False)

        self.mtp = MTPLayer(weights)
        self.max_ctx = max_ctx
        # Materialize all weights so load_s includes full load
        mx.eval(self.emb_w, self.emb_s, self.emb_b, self.norm_w)

    def embed(self, token_ids: mx.array) -> mx.array:
        return mx.dequantize(
            self.emb_w[token_ids],
            self.emb_s[token_ids],
            self.emb_b[token_ids],
            group_size=64,
            bits=4,
        )

    def lm_head_argmax(self, h: mx.array, norm_w: mx.array | None = None) -> mx.array:
        w = self.norm_w if norm_w is None else norm_w
        h_n = mx.fast.rms_norm(h, w, 1e-6)
        logits = qlinear(h_n, self.emb_w, self.emb_s, self.emb_b)
        return mx.argmax(logits, axis=-1)

    def alloc_state(self) -> dict[str, Any]:
        conv_states = {}
        rec_states = {}
        k_caches = {}
        v_caches = {}
        for i in range(32):
            if self.is_full[i]:
                k_caches[i] = mx.zeros((1, 4, self.max_ctx, 256), dtype=mx.float16)
                v_caches[i] = mx.zeros((1, 4, self.max_ctx, 256), dtype=mx.float16)
            else:
                conv_states[i] = mx.zeros((3, 8192), dtype=mx.float16)
                rec_states[i] = mx.zeros((32, 128, 128), dtype=mx.float32)
        mtp_k = mx.zeros((1, 4, self.max_ctx, 256), dtype=mx.float16)
        mtp_v = mx.zeros((1, 4, self.max_ctx, 256), dtype=mx.float16)
        return {
            "pos": 0,
            "conv": conv_states,
            "rec": rec_states,
            "k": k_caches,
            "v": v_caches,
            "mtp_pos": 0,
            "mtp_k": mtp_k,
            "mtp_v": mtp_v,
        }

    def forward_backbone(
        self,
        token_ids: mx.array,
        state: dict[str, Any],
        save_snaps: bool = False,
    ) -> tuple[mx.array, dict[int, mx.array] | None, dict[int, mx.array] | None]:
        x = self.embed(token_ids)
        pos = state["pos"]
        conv_snaps = {} if save_snaps else None
        rec_snaps = {} if save_snaps else None

        for i, layer in enumerate(self.layers):
            if self.is_full[i]:
                x, state["k"][i], state["v"][i] = layer.forward(x, state["k"][i], state["v"][i], pos)
            else:
                x, new_conv, new_rec = layer.forward(x, state["conv"][i], state["rec"][i], save_snaps=save_snaps)
                if save_snaps:
                    conv_snaps[i] = new_conv
                    rec_snaps[i] = new_rec
                else:
                    state["conv"][i] = new_conv
                    state["rec"][i] = new_rec

        if not save_snaps:
            state["pos"] = pos + int(token_ids.shape[0])
        return x, conv_snaps, rec_snaps

    def prefill_and_first_token(
        self,
        prompt_ids: list[int],
        state: dict[str, Any],
        sync_mtp: bool = True,
    ) -> tuple[int, mx.array]:
        toks = mx.array(prompt_ids, dtype=mx.int32)
        h_all, _, _ = self.forward_backbone(toks, state, save_snaps=False)
        h_last = h_all[-1:]
        tok0 = self.lm_head_argmax(h_last)[0]

        if sync_mtp and len(prompt_ids) > 1:
            # Populate MTP KV cache for positions 0 .. P-2 using (embed(t[1:]), h_all[:-1])
            emb_shift = self.embed(toks[1:])
            _, state["mtp_k"], state["mtp_v"] = self.mtp.forward(
                emb_shift, h_all[:-1], state["mtp_k"], state["mtp_v"], 0
            )
            state["mtp_pos"] = len(prompt_ids) - 1
            mx.eval(tok0, h_last, state["mtp_k"], state["mtp_v"])
        else:
            mx.eval(tok0, h_last)
        return int(tok0.item()), h_last

    def decode_mtp0(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        stop_ids: set[int],
    ) -> tuple[list[int], float]:
        state = self.alloc_state()
        tok0, _ = self.prefill_and_first_token(prompt_ids, state, sync_mtp=False)
        seq = [tok0]
        t0 = time.perf_counter()
        while len(seq) < max_new_tokens and seq[-1] not in stop_ids:
            t_in = mx.array([seq[-1]], dtype=mx.int32)
            h, _, _ = self.forward_backbone(t_in, state, save_snaps=False)
            nxt = self.lm_head_argmax(h)[0]
            mx.eval(nxt)
            seq.append(int(nxt.item()))
        dt = time.perf_counter() - t0
        return seq, dt

    def decode_mtp2(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        stop_ids: set[int],
    ) -> tuple[list[int], float, int, int, int]:
        state = self.alloc_state()
        cur_tok, h_prev = self.prefill_and_first_token(prompt_ids, state, sync_mtp=True)
        seq = [cur_tok]
        drafted = 0
        accepted = 0
        steps = 0

        t0 = time.perf_counter()
        while len(seq) < max_new_tokens and seq[-1] not in stop_ids:
            steps += 1
            mtp_pos = state["mtp_pos"]

            # Draft 1 (d=0): writes MTP KV at mtp_pos
            e0 = self.embed(mx.array([cur_tok], dtype=mx.int32))
            h_m1, state["mtp_k"], state["mtp_v"] = self.mtp.forward(
                e0, h_prev, state["mtp_k"], state["mtp_v"], mtp_pos
            )
            d1_arr = self.lm_head_argmax(h_m1, self.mtp.norm)

            # Draft 2 (d=1): writes tentative MTP KV at mtp_pos + 1
            e1 = self.embed(d1_arr)
            h_m2, state["mtp_k"], state["mtp_v"] = self.mtp.forward(
                e1, h_m1, state["mtp_k"], state["mtp_v"], mtp_pos + 1
            )
            d2_arr = self.lm_head_argmax(h_m2, self.mtp.norm)

            # Backbone verify batch B=3: [cur_tok, d1, d2] in ONE forward pass!
            ver_in = mx.concatenate([mx.array([cur_tok], dtype=mx.int32), d1_arr, d2_arr], axis=0)
            h_ver, conv_snaps, rec_snaps = self.forward_backbone(ver_in, state, save_snaps=True)
            v_toks = self.lm_head_argmax(h_ver)
            mx.eval(d1_arr, d2_arr, v_toks, h_ver)

            d1 = int(d1_arr[0].item())
            d2 = int(d2_arr[0].item())
            v0 = int(v_toks[0].item())
            v1 = int(v_toks[1].item())
            v2 = int(v_toks[2].item())

            drafted += 2
            if v0 != d1:
                n_acc = 0
                emitted = [v0]
                n_commit = 1
                h_next = h_ver[0:1]
                cur_tok = v0
            elif v1 != d2:
                n_acc = 1
                emitted = [d1, v1]
                n_commit = 2
                h_next = h_ver[1:2]
                cur_tok = v1
            else:
                n_acc = 2
                emitted = [d1, d2, v2]
                n_commit = 3
                h_next = h_ver[2:3]
                cur_tok = v2
            accepted += n_acc

            # Commit exact backbone state for n_commit tokens (1, 2, or 3)
            state["pos"] += n_commit
            for i in range(32):
                if not self.is_full[i]:
                    # conv_snaps[i] has shape [6, 8192] = [old_3, qkv_0, qkv_1, qkv_2]
                    state["conv"][i] = conv_snaps[i][n_commit:n_commit + 3]
                    state["rec"][i] = rec_snaps[i][n_commit - 1]

            # Sync MTP KV for newly committed backbone hidden states
            # Note: position mtp_pos was ALREADY computed with (cur_tok_old, h_prev_old) during Draft 1!
            if n_commit == 2:
                # Commit (d1, h_ver[0:1]) at mtp_pos + 1
                _, state["mtp_k"], state["mtp_v"] = self.mtp.forward(
                    e1, h_ver[0:1], state["mtp_k"], state["mtp_v"], mtp_pos + 1
                )
            elif n_commit == 3:
                # Commit [(d1, h_ver[0]), (d2, h_ver[1])] at mtp_pos + 1 .. mtp_pos + 2
                e12 = self.embed(mx.array([d1, d2], dtype=mx.int32))
                _, state["mtp_k"], state["mtp_v"] = self.mtp.forward(
                    e12, h_ver[0:2], state["mtp_k"], state["mtp_v"], mtp_pos + 1
                )
            state["mtp_pos"] = mtp_pos + n_commit
            h_prev = h_next

            for t in emitted:
                seq.append(t)
                if len(seq) >= max_new_tokens or t in stop_ids:
                    break

        dt = time.perf_counter() - t0
        return seq, dt, drafted, accepted, steps


def verify_gdn_kernel_parity() -> float:
    """Quick 0.1s numerical check: Metal GDN kernel vs FP32 NumPy reference."""
    rng = np.random.default_rng(42)
    T = 4
    q = rng.standard_normal((T, 16, 128)).astype(np.float32) * 0.1
    k = rng.standard_normal((T, 16, 128)).astype(np.float32) * 0.1
    v = rng.standard_normal((T, 32, 128)).astype(np.float32) * 0.1
    decay = np.exp(-np.abs(rng.standard_normal((T, 32)).astype(np.float32) * 0.2))
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((T, 32)).astype(np.float32)))
    S0 = rng.standard_normal((32, 128, 128)).astype(np.float32) * 0.05

    # NumPy ref
    S = S0.copy()
    out_ref = np.zeros((T, 32, 128), dtype=np.float32)
    for t in range(T):
        for h in range(32):
            hk = h // 2
            S[h] *= decay[t, h]
            kv = S[h].T @ k[t, hk]
            delta = (v[t, h] - kv) * beta[t, h]
            S[h] += np.outer(k[t, hk], delta)
            out_ref[t, h] = S[h].T @ q[t, hk]

    out_m, S_m = gdn_recurrence_metal(
        mx.array(q), mx.array(k), mx.array(v), mx.array(decay), mx.array(beta), mx.array(S0)
    )
    mx.eval(out_m, S_m)
    max_err = float(np.max(np.abs(np.array(out_m) - out_ref)))
    assert max_err < 1e-4, f"GDN Metal kernel parity failed: max_err={max_err}"
    return max_err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--prompts-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    pdata = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    prefill_256 = [int(x) for x in pdata["prefill_256_ids"]]
    prompts_ids: dict[str, list[int]] = {
        k: [int(x) for x in v] for k, v in pdata["prompts_ids"].items()
    }
    stop_ids = set(int(x) for x in pdata.get("stop_token_ids", [248044, 248046]))

    print('@@TP fase=mlx_load tope=120 detalle="Cargando MLX Q4 (4B Soliton-Core + MTP)"', flush=True)
    parity_err = verify_gdn_kernel_parity()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model = Soliton4BMLX(args.model_dir, max_ctx=1024)
    load_s = time.perf_counter() - t0
    print(
        f'@@TP hecho=1 total=1 unidad=modelos detalle="MLX cargado en {load_s:.2f}s (gdn_err={parity_err:.1e})"',
        flush=True,
    )

    # Warmup (prefill 256 + 3 MTP2 steps)
    print('@@TP fase=mlx_prefill tope=180 detalle="Warmup MLX + 3x prefill 256 tokens"', flush=True)
    tw0 = time.perf_counter()
    w_state = model.alloc_state()
    _ = model.prefill_and_first_token(prefill_256, w_state, sync_mtp=True)
    _ = model.decode_mtp2(prompts_ids["code_python"], max_new_tokens=6, stop_ids=stop_ids)
    warmup_s = time.perf_counter() - tw0
    print(f'@@TP hecho=1 total=4 unidad=runs detalle="Warmup listo en {warmup_s:.2f}s"', flush=True)

    # 3 timed prefill runs (256 tokens)
    prefill_tps_list = []
    for i in range(3):
        st = model.alloc_state()
        mx.eval(st["k"][3])  # ensure allocs settled
        t_pf0 = time.perf_counter()
        _ = model.prefill_and_first_token(prefill_256, st, sync_mtp=False)
        dt = time.perf_counter() - t_pf0
        tps = len(prefill_256) / max(dt, 1e-6)
        prefill_tps_list.append(tps)
        print(
            f'@@TP hecho={i + 2} total=4 unidad=runs detalle="Prefill 256 run {i + 1}/3: {tps:.1f} tok/s ({dt*1000:.1f} ms)"',
            flush=True,
        )
    prefill_tok_s_median = statistics.median(prefill_tps_list)

    # Decode 3 prompts (MTP=0 lossless reference + MTP=2 headline)
    print('@@TP fase=mlx_decode tope=240 detalle="Decode MLX 3 prompts (MTP=2 k=2, max_new_tokens=128)"', flush=True)
    prompt_names = ["code_python", "technical_es", "prose_en"]
    prompt_results = {}
    mtp0_tps_list = []
    mtp2_tps_list = []
    total_drafted = 0
    total_accepted = 0
    all_lossless = True

    for idx, pname in enumerate(prompt_names):
        p_ids = prompts_ids[pname]
        seq0, d0_s = model.decode_mtp0(p_ids, args.max_new_tokens, stop_ids)
        tps0 = max(1, len(seq0) - 1) / max(d0_s, 1e-6)
        mtp0_tps_list.append(tps0)

        seq2, d2_s, drafted, accepted, steps = model.decode_mtp2(p_ids, args.max_new_tokens, stop_ids)
        tps2 = max(1, len(seq2) - 1) / max(d2_s, 1e-6)
        mtp2_tps_list.append(tps2)

        acc_pct = 100.0 * accepted / max(drafted, 1)
        lossless = (seq2 == seq0)
        all_lossless = all_lossless and lossless
        total_drafted += drafted
        total_accepted += accepted

        prompt_results[pname] = {
            "prompt_tokens": len(p_ids),
            "generated_tokens": len(seq2),
            "decode_mtp0_tok_s": round(tps0, 2),
            "decode_mtp2_tok_s": round(tps2, 2),
            "mtp2_speedup": round(tps2 / max(tps0, 1e-6), 3),
            "mtp_acceptance_pct": round(acc_pct, 2),
            "mean_tokens_per_step": round((len(seq2) - 1) / max(steps, 1), 3),
            "lossless_exact_match": lossless,
            "output_token_ids": seq2,
        }
        print(
            f'@@TP hecho={idx + 1} total={len(prompt_names)} unidad=prompts '
            f'detalle="{pname}: MTP=2 {tps2:.1f} tok/s (MTP=0 {tps0:.1f}, acc={acc_pct:.1f}%, lossless={lossless})"',
            flush=True,
        )

    peak_mlx_gib = mx.get_peak_memory() / (1024.0 ** 3)
    mean_mtp0_tps = statistics.mean(mtp0_tps_list)
    mean_mtp2_tps = statistics.mean(mtp2_tps_list)
    agg_acc_pct = 100.0 * total_accepted / max(total_drafted, 1)

    result = {
        "engine": "apple-mlx-q4-mtp2",
        "mlx_version": mx.__version__,
        "quantization": "mlx_affine_q4_g64 + fp16_zone1_invariants",
        "gdn_kernel_parity_max_err": parity_err,
        "load_s": round(load_s, 3),
        "warmup_s": round(warmup_s, 3),
        "peak_mlx_mem_gib": round(peak_mlx_gib, 3),
        "prefill_256_runs_tok_s": [round(x, 2) for x in prefill_tps_list],
        "prefill_tok_s": round(prefill_tok_s_median, 2),
        "decode_mtp0_tok_s": round(mean_mtp0_tps, 2),
        "decode_mtp2_tok_s": round(mean_mtp2_tps, 2),
        "mtp_acceptance_pct": round(agg_acc_pct, 2),
        "all_lossless": all_lossless,
        "prompts": prompt_results,
    }
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f'@@TP resultado="ok Apple MLX Q4+MTP2: prefill={prefill_tok_s_median:.1f} tok/s, '
        f'decode_mtp2={mean_mtp2_tps:.1f} tok/s (acc={agg_acc_pct:.1f}%, peak_mem={peak_mlx_gib:.2f} GiB, lossless={all_lossless})"',
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
