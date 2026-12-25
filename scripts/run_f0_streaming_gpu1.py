#!/usr/bin/env python3
"""Real 64-layer streaming Causal F0 (2x2) Ablation & Full-Attn MRoPE FWHT-INT8 audit on GPU 1.

Streams all 64 layers of ``Qwen3.8-27B`` BF16 one layer at a time strictly on GPU 1
under ``sysguard.CandadoGPU(gpu_id=1, ...)`` (never touching GPU 0):

1. **On all 48 ``linear_attention`` (GDN) layers** using real ``cais/hle`` prompts packed to
   ``T=2048`` tokens (``> t_{1/2}^{max,FP16} = 1,419.2``):
   Evaluates all 4 cells of the exact F0 2x2 factorial matrix on the real hidden stream:
     - ``F0_FP32_BF16`` (oracle: FP32 state + exact BF16 ``in_proj_a/b``)
     - ``F0_FP16_BF16`` (exact ``gdn_arbol.cu`` ``HDT=0``: FP16 state writeback every step + BF16)
     - ``F0_FP32_W4``   (FP32 state + W4 g128 symmetric ``in_proj_a/b`` mimicking ``PN155``)
     - ``F0_FP16_W4``   (production baseline: FP16 state every step + W4 g128 ``in_proj_a/b``)
   Measures per-layer and aggregated:
     - State relative Frobenius drift ``||S_cell - S_oracle||_F / ||S_oracle||_F``
     - Output cosine similarity ``cos(y_cell, y_oracle)`` and relative L2 error (full + tail ``t >= 1420``)
     - Exact FP16 stagnation rate ``frac(round_fp16(alpha * S) == S)`` on slow heads (``alpha > 1 - 2^-12``)
     - Exact FP16 swamping rate ``frac(|beta * d * k^T| < 2^-12 * |S|)``
     - Exact W4 exponential decay drift ``mean(|sum_t (g_w4 - g_bf16)|)`` and ``max(|sum_t delta_g|)``

2. **On all 16 ``full_attention`` layers** on real ``BabyVision``/``MathVision`` + ``HLE`` prompts:
   Measures real ``||k_MRoPE||_2 / ||k_NoPE||_2`` per layer/KV-head and ``FWHT-256 + INT8``
   quantization error of ``k_MRoPE`` BEFORE vs AFTER isometric
   ``gamma = sqrt(||k_NoPE||_2 / ||k_MRoPE||_2)`` balancing (with exact dot-product invariance).

Supports ``--dry-run`` (100% CPU, zero GPU access, tiny 4-layer synthetic hybrid checkpoint
+ real offline dataset loader verification).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import time
from contextlib import nullcontext
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_SRC_27B = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
DEFAULT_OUT_JSON = ROOT / "outputs" / "f0_27b_causal_report.json"
DEFAULT_DRYRUN_JSON = ROOT / "outputs" / "f0_27b_causal_report_dryrun.json"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Streaming 64-layer Causal F0 (2x2) Ablation on GPU 1 (or --dry-run CPU)."
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 100% on CPU with a tiny 4-layer synthetic hybrid model + real offline datasets.",
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_SRC_27B,
        help="Path to Qwen3.8-27B BF16 checkpoint directory.",
    )
    p.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output JSON report path.",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=2048,
        help="HLE sequence length T (default: 2048 > t_{1/2}^{max,FP16}=1419.2).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Number of packed HLE sequences (default: 2).",
    )
    p.add_argument(
        "--mm-seq-len",
        type=int,
        default=256,
        help="BabyVision/MathVision spatial text prompt sequence length (default: 256).",
    )
    p.add_argument(
        "--w4-group-size",
        type=int,
        default=128,
        help="Symmetric W4 group size mimicking PN155 on in_proj_a/b (default: 128).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed (default: 42).",
    )
    return p.parse_args(argv)


def _quantize_w4_sym_group(w: Any, group_size: int) -> Any:
    """Symmetric W4 quantization mimicking PN155 (q in [-7, 7], FP16 per-group scales)."""
    import torch

    out_f, in_f = w.shape
    eff_g = group_size if (group_size > 0 and in_f % group_size == 0) else min(in_f, max(1, group_size))
    while eff_g > 1 and in_f % eff_g != 0:
        eff_g //= 2
    w32 = w.float().reshape(out_f, in_f // eff_g, eff_g)
    max_abs = w32.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(max_abs / 7.0, min=1e-12).to(torch.float16).float()
    q = torch.clamp(torch.round(w32 / scale), -7.0, 7.0)
    return (q * scale).reshape(out_f, in_f).to(dtype=w.dtype)


def _run_fp16_paired_gdn_recurrence(
    q_h: Any,
    k_h: Any,
    v_h: Any,
    g_bf16: Any,
    beta_bf16: Any,
    g_w4: Any,
    beta_w4: Any,
) -> dict[str, Any]:
    """Exact token-by-token FP16-state GDN recurrence (exact ``gdn_arbol.cu`` ``HDT=0``) for BOTH
    ``F0_FP16_BF16`` and ``F0_FP16_W4`` in a single vectorized ``bmm`` loop with ZERO GPU->CPU syncs.

    Inputs:
      - ``q_h, k_h``: ``[B, H_v, T, d_k]`` float32 (already L2-normed, ``q_h`` scaled by ``d_k^-0.5``)
      - ``v_h``: ``[B, H_v, T, d_v]`` float32
      - ``g_bf16, beta_bf16, g_w4, beta_w4``: ``[B, H_v, T]`` float32
    """
    import torch

    b, h_v, seq_len, d_k = k_h.shape
    d_v = v_h.shape[-1]
    device = k_h.device
    half_n = b * h_v
    total_n = 2 * half_n

    # Stack [F0_FP16_BF16, F0_FP16_W4] along the N = 2*B*H_v axis -> single batched GEMM per token
    # Shape: [T, N, 1, d] for fast contiguous slice indexing per step
    q_seq = torch.cat([q_h, q_h], dim=0).reshape(total_n, seq_len, d_k).permute(1, 0, 2).contiguous().unsqueeze(2)
    k_seq = torch.cat([k_h, k_h], dim=0).reshape(total_n, seq_len, d_k).permute(1, 0, 2).contiguous().unsqueeze(2)
    v_seq = torch.cat([v_h, v_h], dim=0).reshape(total_n, seq_len, d_v).permute(1, 0, 2).contiguous().unsqueeze(2)

    alpha_seq = torch.exp(torch.cat([g_bf16, g_w4], dim=0).reshape(total_n, seq_len)).permute(1, 0).contiguous()
    beta_seq = torch.cat([beta_bf16, beta_w4], dim=0).reshape(total_n, seq_len).permute(1, 0).contiguous()

    # Exact FP16 state stored in HBM between steps (HDT=0)
    state_h = torch.zeros((total_n, d_k, d_v), dtype=torch.float16, device=device)
    out_seq = torch.empty((seq_len, total_n, d_v), dtype=torch.float32, device=device)

    # Zero-sync GPU scalar accumulators for exact FP16 stagnation & swamping rates
    slow_thresh = 1.0 - (2.0**-12)  # 0.999755859375 -> t_{1/2} > 1419.2 tokens
    swamp_eps = 2.0**-12

    stag_slow_num_bf16 = torch.zeros((), dtype=torch.int64, device=device)
    stag_slow_den_bf16 = torch.zeros((), dtype=torch.int64, device=device)
    stag_all_num_bf16 = torch.zeros((), dtype=torch.int64, device=device)
    stag_all_den_bf16 = torch.zeros((), dtype=torch.int64, device=device)
    slow_steps_bf16 = torch.zeros((), dtype=torch.int64, device=device)

    stag_slow_num_w4 = torch.zeros((), dtype=torch.int64, device=device)
    stag_slow_den_w4 = torch.zeros((), dtype=torch.int64, device=device)
    slow_steps_w4 = torch.zeros((), dtype=torch.int64, device=device)

    swamp_num_bf16 = torch.zeros((), dtype=torch.int64, device=device)
    swamp_den_bf16 = torch.zeros((), dtype=torch.int64, device=device)
    swamp_num_w4 = torch.zeros((), dtype=torch.int64, device=device)
    swamp_den_w4 = torch.zeros((), dtype=torch.int64, device=device)

    for t in range(seq_len):
        alpha_t = alpha_seq[t]  # [N]
        beta_t = beta_seq[t].view(total_n, 1, 1)
        k_t = k_seq[t]  # [N, 1, d_k]
        v_t = v_seq[t]  # [N, 1, d_v]
        q_t = q_seq[t]  # [N, 1, d_k]

        state_f = state_h.float()
        s_dec = state_f * alpha_t.view(total_n, 1, 1)

        # Exact FP16 stagnation measurement: round_fp16(alpha * S) == S on non-zero S
        s_dec_h = s_dec.to(torch.float16)
        nz_prev = state_h != 0
        stag_hit = (s_dec_h == state_h) & nz_prev
        slow_mask = alpha_t > slow_thresh  # [N]

        # Slice 0: F0_FP16_BF16
        slow_0 = slow_mask[:half_n]
        slow_steps_bf16 += slow_0.sum()
        nz_0 = nz_prev[:half_n]
        stag_0 = stag_hit[:half_n]
        stag_all_num_bf16 += stag_0.sum()
        stag_all_den_bf16 += nz_0.sum()
        slow_0_3d = slow_0.view(half_n, 1, 1)
        stag_slow_num_bf16 += (stag_0 & slow_0_3d).sum()
        stag_slow_den_bf16 += (nz_0 & slow_0_3d).sum()

        # Slice 1: F0_FP16_W4
        slow_1 = slow_mask[half_n:]
        slow_steps_w4 += slow_1.sum()
        nz_1 = nz_prev[half_n:]
        stag_1 = stag_hit[half_n:]
        slow_1_3d = slow_1.view(half_n, 1, 1)
        stag_slow_num_w4 += (stag_1 & slow_1_3d).sum()
        stag_slow_den_w4 += (nz_1 & slow_1_3d).sum()

        # Gated Delta Rule update: d_t = v_t - k_t @ S_dec; S_next = S_dec + k_t^T (beta_t * d_t)
        kv_mem = torch.bmm(k_t, s_dec)  # [N, 1, d_v]
        u_t = beta_t * (v_t - kv_mem)  # [N, 1, d_v]
        upd = k_t.transpose(1, 2) * u_t  # [N, d_k, d_v]

        # Exact FP16 swamping measurement: |beta * d * k^T| < 2^-12 * |S_dec| on |S_dec| > 0
        abs_dec = s_dec.abs()
        nz_dec = abs_dec > 0.0
        swamp_hit = (upd.abs() < (swamp_eps * abs_dec)) & nz_dec
        swamp_num_bf16 += swamp_hit[:half_n].sum()
        swamp_den_bf16 += nz_dec[:half_n].sum()
        swamp_num_w4 += swamp_hit[half_n:].sum()
        swamp_den_w4 += nz_dec[half_n:].sum()

        # Exact gdn_arbol.cu HDT=0 FP16 writeback after EVERY token step
        state_h = (s_dec + upd).to(torch.float16)
        out_seq[t] = torch.bmm(q_t, state_h.float()).squeeze(1)

    # Reshape outputs to [B, H_v, T, d_v] and final states to [B, H_v, d_k, d_v]
    out_all = out_seq.permute(1, 0, 2).contiguous()  # [2*B*H_v, T, d_v]
    y_fp16_bf16 = out_all[:half_n].reshape(b, h_v, seq_len, d_v)
    y_fp16_w4 = out_all[half_n:].reshape(b, h_v, seq_len, d_v)

    s_final_f = state_h.float()
    s_fp16_bf16 = s_final_f[:half_n].reshape(b, h_v, d_k, d_v)
    s_fp16_w4 = s_final_f[half_n:].reshape(b, h_v, d_k, d_v)

    total_head_steps = float(max(1, half_n * seq_len))

    def _ratio(num: Any, den: Any) -> float:
        d_val = float(den.item())
        return float(num.item()) / d_val if d_val > 0.0 else 0.0

    return {
        "y_fp16_bf16": y_fp16_bf16,
        "s_fp16_bf16": s_fp16_bf16,
        "y_fp16_w4": y_fp16_w4,
        "s_fp16_w4": s_fp16_w4,
        "stats_bf16": {
            "slow_head_step_frac": round(float(slow_steps_bf16.item()) / total_head_steps, 6),
            "fp16_stagnation_rate_slow_heads": round(_ratio(stag_slow_num_bf16, stag_slow_den_bf16), 6),
            "fp16_stagnation_rate_all_heads": round(_ratio(stag_all_num_bf16, stag_all_den_bf16), 6),
            "fp16_swamping_rate": round(_ratio(swamp_num_bf16, swamp_den_bf16), 6),
        },
        "stats_w4": {
            "slow_head_step_frac": round(float(slow_steps_w4.item()) / total_head_steps, 6),
            "fp16_stagnation_rate_slow_heads": round(_ratio(stag_slow_num_w4, stag_slow_den_w4), 6),
            "fp16_swamping_rate": round(_ratio(swamp_num_w4, swamp_den_w4), 6),
        },
    }


def _cell_error_metrics(
    y_cell: Any,
    y_oracle: Any,
    s_cell: Any,
    s_oracle: Any,
    tail_start: int,
) -> dict[str, float]:
    """Compute exact state Frobenius drift, output cosine similarity, and relative L2 errors."""
    import torch
    import torch.nn.functional as F

    # State relative Frobenius drift: ||S_cell - S_oracle||_F / ||S_oracle||_F
    s_diff = (s_cell.float() - s_oracle.float()).norm().item()
    s_ref = s_oracle.float().norm().item()
    state_rel_frob = float(s_diff / max(s_ref, 1e-12))

    # Output full sequence metrics
    yc = y_cell.float()
    yo = y_oracle.float()
    cos_full = float(F.cosine_similarity(yc.reshape(1, -1), yo.reshape(1, -1)).item())
    rel_l2_full = float((yc - yo).norm().item() / max(yo.norm().item(), 1e-12))

    # Tail window metrics (t >= 1420 > t_{1/2}^{max,FP16} = 1,419.2)
    t_len = yo.shape[2]
    ts = min(tail_start, max(0, t_len - 1))
    yc_tail = yc[:, :, ts:, :]
    yo_tail = yo[:, :, ts:, :]
    cos_tail = float(F.cosine_similarity(yc_tail.reshape(1, -1), yo_tail.reshape(1, -1)).item())
    rel_l2_tail = float((yc_tail - yo_tail).norm().item() / max(yo_tail.norm().item(), 1e-12))

    return {
        "state_rel_frob_drift": round(state_rel_frob, 6),
        "output_cos_sim": round(cos_full, 6),
        "output_rel_l2_err": round(rel_l2_full, 6),
        "tail_output_cos_sim": round(cos_tail, 6),
        "tail_output_rel_l2_err": round(rel_l2_tail, 6),
    }


def _fwht_int8_mrope_audit(
    q: Any,
    k: Any,
    rotary_dim: int,
) -> dict[str, Any]:
    """Measure real ``||k_MRoPE||_2 / ||k_NoPE||_2`` and ``FWHT-D + INT8`` quantization error
    BEFORE vs AFTER isometric ``gamma = sqrt(||k_NoPE||_2 / ||k_MRoPE||_2)`` balancing.

    Inputs:
      - ``q``: ``[B, H_q, T, head_dim]`` (post q_norm + partial MRoPE)
      - ``k``: ``[B, H_kv, T, head_dim]`` (post k_norm + partial MRoPE)
    """
    import torch

    from soliton_transmute.quant_v3.e8_svd import fwht

    qf = q.float()
    kf = k.float()
    b, h_q, seq_len, head_dim = qf.shape
    h_kv = kf.shape[1]
    n_rep = h_q // h_kv

    k_mrope = kf[..., :rotary_dim]
    k_nope = kf[..., rotary_dim:]

    # Real norm ratio ||k_MRoPE||_2 / ||k_NoPE||_2 per KV head
    norm_mrope_h = k_mrope.norm(dim=-1).mean(dim=(0, 2))  # [H_kv]
    norm_nope_h = k_nope.norm(dim=-1).mean(dim=(0, 2))  # [H_kv]
    ratio_h = norm_mrope_h / torch.clamp(norm_nope_h, min=1e-12)

    # Isometric balancing factor gamma = sqrt(||k_NoPE||_2 / ||k_MRoPE||_2)
    gamma_h = torch.sqrt(torch.clamp(norm_nope_h, min=1e-12) / torch.clamp(norm_mrope_h, min=1e-12))
    g_k = gamma_h.view(1, h_kv, 1, 1)
    g_q = gamma_h.repeat_interleave(n_rep).view(1, h_q, 1, 1)

    k_bal = torch.cat([k_mrope * g_k, k_nope / g_k], dim=-1)
    q_bal = torch.cat([qf[..., :rotary_dim] / g_q, qf[..., rotary_dim:] * g_q], dim=-1)

    # Prove exact dot-product invariance <q_bal, k_bal> == <q, k>
    k_rep = kf[:, :, None, :, :].expand(b, h_kv, n_rep, seq_len, head_dim).reshape(b, h_q, seq_len, head_dim)
    k_bal_rep = k_bal[:, :, None, :, :].expand(b, h_kv, n_rep, seq_len, head_dim).reshape(b, h_q, seq_len, head_dim)
    dot_orig = (qf * k_rep).sum(dim=-1)
    dot_bal = (q_bal * k_bal_rep).sum(dim=-1)
    dot_inv_max_err = float((dot_bal - dot_orig).abs().max().item())
    dot_inv_rel_err = float((dot_bal - dot_orig).norm().item() / max(dot_orig.norm().item(), 1e-12))

    # Per-token-head FWHT + symmetric INT8 quantization
    def _fwht_sym_int8(x: Any) -> Any:
        x_rot = fwht(x)
        scale = torch.clamp(x_rot.abs().amax(dim=-1, keepdim=True) / 127.0, min=1e-12)
        q_i8 = torch.clamp(torch.round(x_rot / scale), -127.0, 127.0)
        return fwht(q_i8 * scale)

    k_hat_before = _fwht_sym_int8(kf)
    k_mrope_before = k_hat_before[..., :rotary_dim]

    k_bal_hat = _fwht_sym_int8(k_bal)
    k_mrope_after = k_bal_hat[..., :rotary_dim] / g_k
    k_nope_after = k_bal_hat[..., rotary_dim:] * g_k
    k_hat_after = torch.cat([k_mrope_after, k_nope_after], dim=-1)

    def _rel_l2_and_snr(ref: Any, hat: Any) -> tuple[float, float]:
        err_sq = (ref - hat).pow(2).mean().item()
        sig_sq = ref.pow(2).mean().item()
        rel_l2 = math.sqrt(max(err_sq, 0.0) / max(sig_sq, 1e-12))
        snr_db = 10.0 * math.log10(max(sig_sq, 1e-12) / max(err_sq, 1e-12))
        return rel_l2, snr_db

    mrope_l2_before, mrope_snr_before = _rel_l2_and_snr(k_mrope, k_mrope_before)
    mrope_l2_after, mrope_snr_after = _rel_l2_and_snr(k_mrope, k_mrope_after)
    full_l2_before, full_snr_before = _rel_l2_and_snr(kf, k_hat_before)
    full_l2_after, full_snr_after = _rel_l2_and_snr(kf, k_hat_after)

    return {
        "norm_ratio_mrope_over_nope_mean": round(float(ratio_h.mean().item()), 6),
        "norm_ratio_mrope_over_nope_per_head": [round(float(v), 5) for v in ratio_h.tolist()],
        "gamma_per_head": [round(float(v), 5) for v in gamma_h.tolist()],
        "dot_invariance_max_abs_err": dot_inv_max_err,
        "dot_invariance_rel_err": dot_inv_rel_err,
        "k_mrope_rel_l2_before": round(mrope_l2_before, 6),
        "k_mrope_rel_l2_after": round(mrope_l2_after, 6),
        "k_mrope_err_reduction_x": round(mrope_l2_before / max(mrope_l2_after, 1e-12), 4),
        "k_mrope_snr_db_before": round(mrope_snr_before, 3),
        "k_mrope_snr_db_after": round(mrope_snr_after, 3),
        "k_mrope_snr_gain_db": round(mrope_snr_after - mrope_snr_before, 3),
        "k_full_rel_l2_before": round(full_l2_before, 6),
        "k_full_rel_l2_after": round(full_l2_after, 6),
        "k_full_snr_db_before": round(full_snr_before, 3),
        "k_full_snr_db_after": round(full_snr_after, 3),
    }


def _fast_full_attn_forward_and_qk(
    layer_weights: dict[str, Any],
    hidden_states: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    partial_rotary_factor: float,
    rope_theta: float,
    mrope_section: list[int] | None,
    attn_output_gate: bool,
    rms_norm_eps: float,
) -> tuple[Any, Any, Any]:
    """Exact Qwen3.8 Full-Attention forward using O(T) Flash/SDPA + returns post-MRoPE ``(q, k)``."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.operators.trans_mla import (
        apply_partial_rotary_pos_emb,
        compute_partial_mrope_cos_sin,
    )

    b, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    device = hidden_states.device
    rotary_dim = int(round(head_dim * partial_rotary_factor))

    q_out = F.linear(hidden_states, layer_weights["q_proj.weight"])
    if attn_output_gate:
        q_raw, gate = torch.chunk(q_out.view(b, seq_len, num_heads, head_dim * 2), 2, dim=-1)
        gate = gate.reshape(b, seq_len, num_heads * head_dim)
    else:
        q_raw = q_out.view(b, seq_len, num_heads, head_dim)
        gate = None

    k_raw = F.linear(hidden_states, layer_weights["k_proj.weight"]).view(b, seq_len, num_kv_heads, head_dim)
    v_raw = F.linear(hidden_states, layer_weights["v_proj.weight"]).view(b, seq_len, num_kv_heads, head_dim)

    q_norm_w = layer_weights["q_norm.weight"].float()
    k_norm_w = layer_weights["k_norm.weight"].float()

    def _zc_rms(x: Any, w: Any) -> Any:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps) * (1.0 + w)).to(dtype)

    q = _zc_rms(q_raw, q_norm_w).transpose(1, 2)  # [B, H_q, T, head_dim]
    k = _zc_rms(k_raw, k_norm_w).transpose(1, 2)  # [B, H_kv, T, head_dim]
    v = v_raw.transpose(1, 2)

    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
    cos, sin = compute_partial_mrope_cos_sin(
        pos_ids,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        dtype=dtype,
    )
    q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

    n_rep = num_heads // num_kv_heads
    if n_rep > 1:
        k_rep = k[:, :, None, :, :].expand(b, num_kv_heads, n_rep, seq_len, head_dim).reshape(b, num_heads, seq_len, head_dim)
        v_rep = v[:, :, None, :, :].expand(b, num_kv_heads, n_rep, seq_len, head_dim).reshape(b, num_heads, seq_len, head_dim)
    else:
        k_rep, v_rep = k, v

    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    attn_out = attn_out.transpose(1, 2).contiguous().reshape(b, seq_len, num_heads * head_dim)
    if gate is not None:
        attn_out = attn_out * torch.sigmoid(gate)
    out = F.linear(attn_out, layer_weights["o_proj.weight"])
    return out, q, k


def _build_synthetic_layer_weights(
    layer_idx: int,
    layer_type: str,
    cfg: dict[str, Any],
    seed: int,
    dtype: Any,
    device: Any,
) -> dict[str, Any]:
    """Deterministic tiny hybrid layer weights for ``--dry-run`` CPU verification."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 97)
    d = cfg["hidden_size"]
    d_ff = cfg["intermediate_size"]

    def _rn(shape: tuple[int, ...], scale: float = 0.04) -> Any:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    w: dict[str, Any] = {
        "input_layernorm.weight": torch.zeros((d,), dtype=dtype, device=device),
        "post_attention_layernorm.weight": torch.zeros((d,), dtype=dtype, device=device),
        "mlp.gate_proj.weight": _rn((d_ff, d)),
        "mlp.up_proj.weight": _rn((d_ff, d)),
        "mlp.down_proj.weight": _rn((d, d_ff)),
    }
    if layer_type == "linear_attention":
        hk = cfg["linear_num_key_heads"]
        hv = cfg["linear_num_value_heads"]
        dk = cfg["linear_key_head_dim"]
        dv = cfg["linear_value_head_dim"]
        qkv_dim = 2 * hk * dk + hv * dv
        v_dim = hv * dv
        # Include slow heads with alpha > 1 - 2^-12 so FP16 stagnation is directly exercised!
        a_log = torch.linspace(-6.5, -1.0, hv, dtype=torch.float32, device=device)
        dt_bias = torch.linspace(-3.5, 0.5, hv, dtype=torch.float32, device=device)
        w.update(
            {
                "linear_attn.A_log": a_log,
                "linear_attn.dt_bias": dt_bias,
                "linear_attn.norm.weight": torch.ones((dv,), dtype=dtype, device=device),
                "linear_attn.conv1d.weight": _rn((qkv_dim, 1, 4), scale=0.25),
                "linear_attn.in_proj_a.weight": _rn((hv, d), scale=0.08),
                "linear_attn.in_proj_b.weight": _rn((hv, d), scale=0.08),
                "linear_attn.in_proj_qkv.weight": _rn((qkv_dim, d), scale=0.05),
                "linear_attn.in_proj_z.weight": _rn((v_dim, d), scale=0.05),
                "linear_attn.out_proj.weight": _rn((d, v_dim), scale=0.05),
            }
        )
    else:
        hq = cfg["num_attention_heads"]
        hkv = cfg["num_key_value_heads"]
        hd = cfg["head_dim"]
        q_out = hq * 2 * hd
        kv_out = hkv * hd
        # Deliberately attenuate k_norm on MRoPE slice slightly to mirror real RoPE/NoPE imbalance
        k_norm_w = torch.zeros((hd,), dtype=dtype, device=device)
        k_norm_w[: cfg["rotary_dim"]] = -0.35
        w.update(
            {
                "self_attn.q_norm.weight": torch.zeros((hd,), dtype=dtype, device=device),
                "self_attn.k_norm.weight": k_norm_w,
                "self_attn.q_proj.weight": _rn((q_out, d), scale=0.05),
                "self_attn.k_proj.weight": _rn((kv_out, d), scale=0.05),
                "self_attn.v_proj.weight": _rn((kv_out, d), scale=0.05),
                "self_attn.o_proj.weight": _rn((d, hq * hd), scale=0.05),
            }
        )
    return w


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    # Pin device BEFORE importing torch (NEVER touch GPU 0!)
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402
    from soliton_transmute.eval_suite.f0_ablation_27b import (  # noqa: E402
        cargar_hle_local,
        cargar_metadatos_babyvision,
        cargar_metadatos_mathvision,
        formatear_prompt_froggeric_v22_4,
    )

    out_path = args.output or (DEFAULT_DRYRUN_JSON if args.dry_run else DEFAULT_OUT_JSON)
    t0 = time.monotonic()

    _tp("pasos=preparar_prompts,ablacion_f0,resumen")

    if not args.dry_run and not (args.model_dir / "config.json").is_file():
        _tp(f'resultado="MAL preparar_prompts: falta {args.model_dir}/config.json"')
        return 1

    lock_ctx = (
        nullcontext()
        if args.dry_run
        else sysguard.CandadoGPU(
            gpu_id=1,
            nombre="soliton_f0_causal_27b",
            min_vram_gb=14.0,
            min_ram_gb=12.0,
            min_disk_gb=50.0,
        )
    )

    with lock_ctx:
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        from soliton_transmute.config import inspect_qwen_checkpoint  # noqa: PLC0415
        from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
        from soliton_transmute.operators.solitonic_gdn import (  # noqa: PLC0415
            causal_depthwise_conv1d,
            inverse_free_bbp_wy_chunk_rule,
            l2norm,
        )
        from soliton_transmute.transmuter import (  # noqa: PLC0415
            StreamingShardReader,
            _zero_centered_rmsnorm,
            tokenize_calibration_texts,
        )

        device = torch.device("cpu" if args.dry_run else "cuda:0")  # cuda:0 == physical GPU 1
        compute_dtype = torch.float32 if args.dry_run else torch.bfloat16

        # ------------------------------------------------------------------
        # Stage 1: preparar_prompts (offline HLE + BabyVision + MathVision)
        # ------------------------------------------------------------------
        _tp('fase=preparar_prompts tope=180 detalle="Cargando HLE, BabyVision y MathVision locales"')
        _tp('hecho=0 total=4 unidad=pasos detalle="Cargando cais/hle local"')
        hle_samples, hle_summary = cargar_hle_local(solo_texto=True, limite=32, semilla=args.seed)
        hle_prompts = [
            formatear_prompt_froggeric_v22_4(m.pregunta, enable_thinking=True)["prompt"]
            for m in hle_samples
        ]
        _tp(
            f'hecho=1 total=4 unidad=pasos detalle="HLE cargado ({len(hle_prompts)} prompts solo texto)"'
        )

        baby_summary = cargar_metadatos_babyvision(limite_muestras=12)
        math_summary = cargar_metadatos_mathvision(limite_muestras=12)
        mm_texts: list[str] = []
        for rec in list(baby_summary.ejemplos_meta) + list(math_summary.ejemplos_meta):
            txt = " | ".join(f"{k}: {v}" for k, v in rec.items() if v is not None)
            if txt.strip():
                mm_texts.append(txt)
        if not mm_texts:
            mm_texts = hle_prompts[:4]
        _tp(
            f'hecho=2 total=4 unidad=pasos detalle="BabyVision ({baby_summary.total_filas}) + MathVision ({math_summary.total_filas})"'
        )

        if args.dry_run:
            seq_len = min(args.seq_len, 128)
            mm_seq_len = min(args.mm_seq_len, 64)
            batch_size = args.batch_size
            tail_start = max(1, int(seq_len * 0.7))
            cfg: dict[str, Any] = {
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "hidden_size": 128,
                "intermediate_size": 256,
                "vocab_size": 1024,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "partial_rotary_factor": 0.25,
                "rotary_dim": 16,
                "rope_theta": 10000000.0,
                "mrope_section": [3, 3, 2],
                "attn_output_gate": True,
                "rms_norm_eps": 1e-6,
            }
            reader = None
            ckpt = None
            gen = torch.Generator().manual_seed(args.seed)
            embed_w = torch.randn((cfg["vocab_size"], cfg["hidden_size"]), generator=gen, dtype=torch.float32) * 0.2
            # Deterministic byte-hashed token IDs from real HLE & BabyVision/MathVision prompts
            hle_bytes = ("\n\n".join(hle_prompts)).encode("utf-8")
            mm_bytes = ("\n\n".join(mm_texts)).encode("utf-8")
            hle_ids = torch.tensor(
                [hle_bytes[i % len(hle_bytes)] % cfg["vocab_size"] for i in range(batch_size * seq_len)],
                dtype=torch.long,
            ).reshape(batch_size, seq_len)
            mm_ids = torch.tensor(
                [mm_bytes[i % len(mm_bytes)] % cfg["vocab_size"] for i in range(mm_seq_len)],
                dtype=torch.long,
            ).reshape(1, mm_seq_len)
            with torch.no_grad():
                h_cur = F.embedding(hle_ids, embed_w).to(compute_dtype)
                h_mm = F.embedding(mm_ids, embed_w).to(compute_dtype)
            del embed_w
            _tp('hecho=3 total=4 unidad=pasos detalle="Dry-run sintetico 4 capas listo en CPU"')
        else:
            seq_len = args.seq_len
            mm_seq_len = args.mm_seq_len
            batch_size = args.batch_size
            tail_start = 1420  # t > t_{1/2}^{max,FP16} = 1,419.2 tokens
            ckpt = inspect_qwen_checkpoint(args.model_dir)
            cfg = {
                "num_hidden_layers": ckpt.num_hidden_layers,
                "layer_types": list(ckpt.layer_types),
                "hidden_size": ckpt.hidden_size,
                "intermediate_size": ckpt.intermediate_size,
                "vocab_size": ckpt.vocab_size,
                "linear_num_key_heads": ckpt.linear_num_key_heads,
                "linear_num_value_heads": ckpt.linear_num_value_heads,
                "linear_key_head_dim": ckpt.linear_key_head_dim,
                "linear_value_head_dim": ckpt.linear_value_head_dim,
                "num_attention_heads": ckpt.num_attention_heads,
                "num_key_value_heads": ckpt.num_key_value_heads,
                "head_dim": ckpt.head_dim,
                "partial_rotary_factor": ckpt.partial_rotary_factor,
                "rotary_dim": ckpt.rotary_dim,
                "rope_theta": float(ckpt.rope_parameters.get("rope_theta", 10000000.0)),
                "mrope_section": ckpt.rope_parameters.get("mrope_section"),
                "attn_output_gate": ckpt.attn_output_gate,
                "rms_norm_eps": ckpt.rms_norm_eps,
            }
            _tp('hecho=3 total=4 unidad=pasos detalle="Tokenizando HLE (T=2048) y BabyVision/MathVision"')
            hle_ids = tokenize_calibration_texts(
                args.model_dir,
                hle_prompts,
                seq_len=seq_len,
                max_seqs=batch_size,
                vocab_size=ckpt.vocab_size,
            )
            mm_ids = tokenize_calibration_texts(
                args.model_dir,
                mm_texts,
                seq_len=mm_seq_len,
                max_seqs=1,
                vocab_size=ckpt.vocab_size,
            )
            reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
            embed_w = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device="cpu")
            with torch.no_grad():
                h_cur = F.embedding(hle_ids, embed_w).to(torch.bfloat16)
                h_mm = F.embedding(mm_ids, embed_w).to(torch.bfloat16)
            del embed_w

        _tp('hecho=4 total=4 unidad=pasos detalle="Embeddings listos"')
        _tp(
            f'resultado="ok preparar_prompts: mode={"dry-run" if args.dry_run else "gpu1"} '
            f'L={cfg["num_hidden_layers"]} HLE={batch_size}x{seq_len} MM=1x{mm_seq_len}"'
        )

        # ------------------------------------------------------------------
        # Stage 2: ablacion_f0 (streaming layer-by-layer)
        # ------------------------------------------------------------------
        num_layers = cfg["num_hidden_layers"]
        _tp(
            f'fase=ablacion_f0 tope=3600 detalle="Corriendo ablacion causal F0 2x2 en {num_layers} capas"'
        )
        _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Iniciando streaming"')

        gdn_layer_reports: list[dict[str, Any]] = []
        fa_layer_reports: list[dict[str, Any]] = []

        hk = cfg["linear_num_key_heads"]
        hv = cfg["linear_num_value_heads"]
        dk = cfg["linear_key_head_dim"]
        dv = cfg["linear_value_head_dim"]
        key_dim = hk * dk
        value_dim = hv * dv

        for l_idx in range(num_layers):
            lt = cfg["layer_types"][l_idx]
            if args.dry_run:
                raw = _build_synthetic_layer_weights(l_idx, lt, cfg, args.seed, compute_dtype, device)
            else:
                assert reader is not None and ckpt is not None
                raw = reader.load_layer_tensors(ckpt.layers_prefix, l_idx, device=device)

            h_gpu = h_cur.to(device=device, dtype=compute_dtype)
            h_mm_gpu = h_mm.to(device=device, dtype=compute_dtype)
            in_ln_w = raw["input_layernorm.weight"].to(device=device, dtype=compute_dtype)
            post_ln_w = raw["post_attention_layernorm.weight"].to(device=device, dtype=compute_dtype)

            with torch.no_grad():
                x_attn = _zero_centered_rmsnorm(h_gpu, in_ln_w, cfg["rms_norm_eps"])
                x_mm_attn = _zero_centered_rmsnorm(h_mm_gpu, in_ln_w, cfg["rms_norm_eps"])

                if lt == "linear_attention":
                    sub = {
                        k[len("linear_attn.") :]: v.to(device=device)
                        for k, v in raw.items()
                        if k.startswith("linear_attn.")
                    }
                    w_qkv = sub["in_proj_qkv.weight"].to(compute_dtype)
                    w_z = sub["in_proj_z.weight"].to(compute_dtype)
                    w_b = sub["in_proj_b.weight"].to(compute_dtype)
                    w_a = sub["in_proj_a.weight"].to(compute_dtype)
                    w_conv = sub["conv1d.weight"].to(compute_dtype)
                    a_log = sub["A_log"].float()
                    dt_bias = sub["dt_bias"].float()
                    norm_w = sub["norm.weight"].to(compute_dtype)
                    w_out = sub["out_proj.weight"].to(compute_dtype)

                    # Exact Q, K, V after causal conv1d + silu + L2 norm (shared across all 4 F0 cells)
                    mixed_qkv = F.linear(x_attn, w_qkv).transpose(1, 2)
                    mixed_qkv = causal_depthwise_conv1d(mixed_qkv, w_conv, activation="silu").transpose(1, 2)
                    q_raw, k_raw, v_raw = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
                    q_4d = q_raw.reshape(batch_size, seq_len, hk, dk)
                    k_4d = k_raw.reshape(batch_size, seq_len, hk, dk)
                    v_4d = v_raw.reshape(batch_size, seq_len, hv, dv)
                    if hk != hv:
                        rep = hv // hk
                        q_4d = q_4d.repeat_interleave(rep, dim=2)
                        k_4d = k_4d.repeat_interleave(rep, dim=2)
                    q_h = l2norm(q_4d.transpose(1, 2).float(), dim=-1, eps=1e-6) * (dk**-0.5)
                    k_h = l2norm(k_4d.transpose(1, 2).float(), dim=-1, eps=1e-6)
                    v_h = v_4d.transpose(1, 2).float()

                    # Exact BF16 gates
                    a_bf16 = F.linear(x_attn, w_a).float()
                    b_bf16 = F.linear(x_attn, w_b).float()
                    g_bf16 = (-a_log.exp() * F.softplus(a_bf16 + dt_bias)).transpose(1, 2).contiguous()
                    beta_bf16 = torch.sigmoid(b_bf16).transpose(1, 2).contiguous()

                    # W4 g128 symmetric quantization of in_proj_a & in_proj_b (mimicking PN155)
                    w_a_w4 = _quantize_w4_sym_group(w_a, args.w4_group_size)
                    w_b_w4 = _quantize_w4_sym_group(w_b, args.w4_group_size)
                    a_w4 = F.linear(x_attn, w_a_w4).float()
                    b_w4 = F.linear(x_attn, w_b_w4).float()
                    g_w4 = (-a_log.exp() * F.softplus(a_w4 + dt_bias)).transpose(1, 2).contiguous()
                    beta_w4 = torch.sigmoid(b_w4).transpose(1, 2).contiguous()

                    # Exact W4 exponential decay drift metrics
                    delta_g = g_w4 - g_bf16  # [B, H_v, T]
                    cum_delta_g = delta_g.sum(dim=-1)  # [B, H_v]
                    w4_mean_abs_cum_dg = float(cum_delta_g.abs().mean().item())
                    w4_max_abs_cum_dg = float(cum_delta_g.abs().max().item())
                    w4_mean_abs_step_dg = float(delta_g.abs().mean().item())
                    w4_max_exp_factor = float(torch.exp(cum_delta_g.abs().clamp(max=50.0)).max().item())
                    w4_beta_mae = float((beta_w4 - beta_bf16).abs().mean().item())

                    # Cells 1 & 3: F0_FP32_BF16 (oracle) & F0_FP32_W4 via batched exact chunkwise WY
                    q_pair = torch.cat([q_h, q_h], dim=0)
                    k_pair = torch.cat([k_h, k_h], dim=0)
                    v_pair = torch.cat([v_h, v_h], dim=0)
                    g_pair = torch.cat([g_bf16, g_w4], dim=0)
                    b_pair = torch.cat([beta_bf16, beta_w4], dim=0)
                    y_fp32_pair, s_fp32_pair = inverse_free_bbp_wy_chunk_rule(
                        q_pair, k_pair, v_pair, g_pair, b_pair, chunk_size=64
                    )
                    y_oracle = y_fp32_pair[:batch_size]
                    s_oracle = s_fp32_pair[:batch_size]
                    y_fp32_w4 = y_fp32_pair[batch_size:]
                    s_fp32_w4 = s_fp32_pair[batch_size:]

                    # Cells 2 & 4: F0_FP16_BF16 & F0_FP16_W4 via exact per-step FP16 writeback (HDT=0)
                    fp16_res = _run_fp16_paired_gdn_recurrence(
                        q_h, k_h, v_h, g_bf16, beta_bf16, g_w4, beta_w4
                    )

                    m_fp16_bf16 = _cell_error_metrics(
                        fp16_res["y_fp16_bf16"], y_oracle, fp16_res["s_fp16_bf16"], s_oracle, tail_start
                    )
                    m_fp32_w4 = _cell_error_metrics(
                        y_fp32_w4, y_oracle, s_fp32_w4, s_oracle, tail_start
                    )
                    m_fp16_w4 = _cell_error_metrics(
                        fp16_res["y_fp16_w4"], y_oracle, fp16_res["s_fp16_w4"], s_oracle, tail_start
                    )

                    # Also measure post-out_proj cosine similarity for each cell against oracle
                    z_h = F.linear(x_attn, w_z).reshape(batch_size, seq_len, hv, dv)
                    z_silu = F.silu(z_h.reshape(-1, dv).float())

                    def _gdn_post_out(core_bhtd: Any) -> Any:
                        c_bthd = core_bhtd.transpose(1, 2).to(compute_dtype)
                        xf = c_bthd.reshape(-1, dv).float()
                        xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + cfg["rms_norm_eps"])
                        xn = norm_w * xn.to(compute_dtype)
                        xg = (xn * z_silu).to(compute_dtype)
                        return F.linear(xg.reshape(batch_size, seq_len, value_dim), w_out)

                    y_mix = _gdn_post_out(y_oracle)
                    for m_dict, y_cell_core in (
                        (m_fp16_bf16, fp16_res["y_fp16_bf16"]),
                        (m_fp32_w4, y_fp32_w4),
                        (m_fp16_w4, fp16_res["y_fp16_w4"]),
                    ):
                        y_proj_cell = _gdn_post_out(y_cell_core)
                        m_dict["out_proj_cos_sim"] = round(
                            float(
                                F.cosine_similarity(
                                    y_proj_cell.float().reshape(1, -1),
                                    y_mix.float().reshape(1, -1),
                                ).item()
                            ),
                            6,
                        )

                    # Advance compact multimodal stream through oracle chunkwise GDN
                    mm_qkv = F.linear(x_mm_attn, w_qkv).transpose(1, 2)
                    mm_qkv = causal_depthwise_conv1d(mm_qkv, w_conv, activation="silu").transpose(1, 2)
                    mq, mk, mv = torch.split(mm_qkv, [key_dim, key_dim, value_dim], dim=-1)
                    mq = mq.reshape(1, mm_seq_len, hk, dk)
                    mk = mk.reshape(1, mm_seq_len, hk, dk)
                    mv = mv.reshape(1, mm_seq_len, hv, dv)
                    if hk != hv:
                        rep = hv // hk
                        mq = mq.repeat_interleave(rep, dim=2)
                        mk = mk.repeat_interleave(rep, dim=2)
                    mq_h = l2norm(mq.transpose(1, 2).float(), dim=-1, eps=1e-6) * (dk**-0.5)
                    mk_h = l2norm(mk.transpose(1, 2).float(), dim=-1, eps=1e-6)
                    mv_h = mv.transpose(1, 2).float()
                    mm_g = (-a_log.exp() * F.softplus(F.linear(x_mm_attn, w_a).float() + dt_bias)).transpose(1, 2)
                    mm_beta = torch.sigmoid(F.linear(x_mm_attn, w_b).float()).transpose(1, 2)
                    mm_core, _ = inverse_free_bbp_wy_chunk_rule(mq_h, mk_h, mv_h, mm_g, mm_beta, chunk_size=64)
                    mm_z = F.linear(x_mm_attn, w_z).reshape(1, mm_seq_len, hv, dv)
                    mm_xf = mm_core.transpose(1, 2).to(compute_dtype).reshape(-1, dv).float()
                    mm_xn = norm_w * (mm_xf * torch.rsqrt(mm_xf.pow(2).mean(dim=-1, keepdim=True) + cfg["rms_norm_eps"])).to(compute_dtype)
                    y_mm_mix = F.linear((mm_xn * F.silu(mm_z.reshape(-1, dv).float())).to(compute_dtype).reshape(1, mm_seq_len, value_dim), w_out)

                    layer_entry = {
                        "layer_idx": l_idx,
                        "layer_type": lt,
                        "F0_FP16_BF16": {**m_fp16_bf16, **fp16_res["stats_bf16"]},
                        "F0_FP32_W4": m_fp32_w4,
                        "F0_FP16_W4": {**m_fp16_w4, **fp16_res["stats_w4"]},
                        "w4_decay_drift": {
                            "mean_abs_cum_delta_g": round(w4_mean_abs_cum_dg, 6),
                            "max_abs_cum_delta_g": round(w4_max_abs_cum_dg, 6),
                            "mean_abs_step_delta_g": round(w4_mean_abs_step_dg, 8),
                            "max_exp_drift_factor": round(w4_max_exp_factor, 4),
                            "beta_mae": round(w4_beta_mae, 6),
                        },
                    }
                    gdn_layer_reports.append(layer_entry)
                    det = (
                        f"GDN dS[fp16={m_fp16_bf16['state_rel_frob_drift']:.3f} "
                        f"w4={m_fp32_w4['state_rel_frob_drift']:.3f} "
                        f"both={m_fp16_w4['state_rel_frob_drift']:.3f}] "
                        f"stag={fp16_res['stats_bf16']['fp16_stagnation_rate_slow_heads']:.3f}"
                    )
                else:
                    sub = {
                        k[len("self_attn.") :]: v.to(device=device, dtype=compute_dtype)
                        for k, v in raw.items()
                        if k.startswith("self_attn.")
                    }
                    y_mix, q_hle, k_hle = _fast_full_attn_forward_and_qk(
                        sub,
                        x_attn,
                        num_heads=cfg["num_attention_heads"],
                        num_kv_heads=cfg["num_key_value_heads"],
                        head_dim=cfg["head_dim"],
                        partial_rotary_factor=cfg["partial_rotary_factor"],
                        rope_theta=cfg["rope_theta"],
                        mrope_section=cfg["mrope_section"],
                        attn_output_gate=cfg["attn_output_gate"],
                        rms_norm_eps=cfg["rms_norm_eps"],
                    )
                    y_mm_mix, q_mm, k_mm = _fast_full_attn_forward_and_qk(
                        sub,
                        x_mm_attn,
                        num_heads=cfg["num_attention_heads"],
                        num_kv_heads=cfg["num_key_value_heads"],
                        head_dim=cfg["head_dim"],
                        partial_rotary_factor=cfg["partial_rotary_factor"],
                        rope_theta=cfg["rope_theta"],
                        mrope_section=cfg["mrope_section"],
                        attn_output_gate=cfg["attn_output_gate"],
                        rms_norm_eps=cfg["rms_norm_eps"],
                    )
                    hle_audit = _fwht_int8_mrope_audit(q_hle, k_hle, rotary_dim=cfg["rotary_dim"])
                    mm_audit = _fwht_int8_mrope_audit(q_mm, k_mm, rotary_dim=cfg["rotary_dim"])
                    fa_layer_reports.append(
                        {
                            "layer_idx": l_idx,
                            "layer_type": lt,
                            "hle": hle_audit,
                            "babyvision_mathvision": mm_audit,
                        }
                    )
                    det = (
                        f"FA ratio={mm_audit['norm_ratio_mrope_over_nope_mean']:.3f} "
                        f"SNR {mm_audit['k_mrope_snr_db_before']:.1f}->{mm_audit['k_mrope_snr_db_after']:.1f}dB "
                        f"dot_err={mm_audit['dot_invariance_max_abs_err']:.1e}"
                    )

                # Advance both hidden streams through SwiGLU MLP
                h_mid = h_gpu + y_mix
                h_mm_mid = h_mm_gpu + y_mm_mix
                x_mlp = _zero_centered_rmsnorm(h_mid, post_ln_w, cfg["rms_norm_eps"])
                x_mm_mlp = _zero_centered_rmsnorm(h_mm_mid, post_ln_w, cfg["rms_norm_eps"])
                mlp_w = {
                    k[len("mlp.") :]: v.to(device=device, dtype=compute_dtype)
                    for k, v in raw.items()
                    if k.startswith("mlp.")
                }
                h_cur = (h_mid + swiglu_mlp_reference_forward(mlp_w, x_mlp)).cpu()
                h_mm = (h_mm_mid + swiglu_mlp_reference_forward(mlp_w, x_mm_mlp)).cpu()

            del raw, h_gpu, h_mm_gpu, x_attn, x_mm_attn, sub, y_mix, y_mm_mix, h_mid, h_mm_mid, x_mlp, x_mm_mlp, mlp_w
            if device.type == "cuda":
                torch.cuda.empty_cache()

            _tp(
                f'hecho={l_idx + 1} total={num_layers} unidad=capas '
                f'detalle="L{l_idx:02d} {det}"'
            )

        if reader is not None:
            reader.close()
        gc.collect()

        # ------------------------------------------------------------------
        # Stage 3: resumen (aggregate causal F0 & Full-Attn findings)
        # ------------------------------------------------------------------
        _tp('fase=resumen tope=120 detalle="Agregando resultados causales F0 y escribiendo reporte"')
        _tp('hecho=0 total=2 unidad=archivos detalle="Calculando estadisticas globales"')

        def _mean(vals: list[float]) -> float:
            return round(sum(vals) / max(1, len(vals)), 6)

        def _max(vals: list[float]) -> float:
            return round(max(vals), 6) if vals else 0.0

        agg_gdn = {
            "num_gdn_layers": len(gdn_layer_reports),
            "F0_FP16_BF16": {
                "mean_state_rel_frob_drift": _mean([r["F0_FP16_BF16"]["state_rel_frob_drift"] for r in gdn_layer_reports]),
                "max_state_rel_frob_drift": _max([r["F0_FP16_BF16"]["state_rel_frob_drift"] for r in gdn_layer_reports]),
                "mean_output_cos_sim": _mean([r["F0_FP16_BF16"]["output_cos_sim"] for r in gdn_layer_reports]),
                "mean_tail_output_cos_sim": _mean([r["F0_FP16_BF16"]["tail_output_cos_sim"] for r in gdn_layer_reports]),
                "mean_output_rel_l2_err": _mean([r["F0_FP16_BF16"]["output_rel_l2_err"] for r in gdn_layer_reports]),
                "mean_out_proj_cos_sim": _mean([r["F0_FP16_BF16"]["out_proj_cos_sim"] for r in gdn_layer_reports]),
                "mean_slow_head_step_frac": _mean([r["F0_FP16_BF16"]["slow_head_step_frac"] for r in gdn_layer_reports]),
                "mean_fp16_stagnation_rate_slow_heads": _mean([r["F0_FP16_BF16"]["fp16_stagnation_rate_slow_heads"] for r in gdn_layer_reports]),
                "mean_fp16_stagnation_rate_all_heads": _mean([r["F0_FP16_BF16"]["fp16_stagnation_rate_all_heads"] for r in gdn_layer_reports]),
                "mean_fp16_swamping_rate": _mean([r["F0_FP16_BF16"]["fp16_swamping_rate"] for r in gdn_layer_reports]),
            },
            "F0_FP32_W4": {
                "mean_state_rel_frob_drift": _mean([r["F0_FP32_W4"]["state_rel_frob_drift"] for r in gdn_layer_reports]),
                "max_state_rel_frob_drift": _max([r["F0_FP32_W4"]["state_rel_frob_drift"] for r in gdn_layer_reports]),
                "mean_output_cos_sim": _mean([r["F0_FP32_W4"]["output_cos_sim"] for r in gdn_layer_reports]),
                "mean_tail_output_cos_sim": _mean([r["F0_FP32_W4"]["tail_output_cos_sim"] for r in gdn_layer_reports]),
                "mean_output_rel_l2_err": _mean([r["F0_FP32_W4"]["output_rel_l2_err"] for r in gdn_layer_reports]),
                "mean_out_proj_cos_sim": _mean([r["F0_FP32_W4"]["out_proj_cos_sim"] for r in gdn_layer_reports]),
            },
            "F0_FP16_W4": {
                "mean_state_rel_frob_drift": _mean([r["F0_FP16_W4"]["state_rel_frob_drift"] for r in gdn_layer_reports]),
                "max_state_rel_frob_drift": _max([r["F0_FP16_W4"]["state_rel_frob_drift"] for r in gdn_layer_reports]),
                "mean_output_cos_sim": _mean([r["F0_FP16_W4"]["output_cos_sim"] for r in gdn_layer_reports]),
                "mean_tail_output_cos_sim": _mean([r["F0_FP16_W4"]["tail_output_cos_sim"] for r in gdn_layer_reports]),
                "mean_output_rel_l2_err": _mean([r["F0_FP16_W4"]["output_rel_l2_err"] for r in gdn_layer_reports]),
                "mean_out_proj_cos_sim": _mean([r["F0_FP16_W4"]["out_proj_cos_sim"] for r in gdn_layer_reports]),
                "mean_fp16_stagnation_rate_slow_heads": _mean([r["F0_FP16_W4"]["fp16_stagnation_rate_slow_heads"] for r in gdn_layer_reports]),
                "mean_fp16_swamping_rate": _mean([r["F0_FP16_W4"]["fp16_swamping_rate"] for r in gdn_layer_reports]),
            },
            "w4_decay_drift": {
                "mean_abs_cum_delta_g": _mean([r["w4_decay_drift"]["mean_abs_cum_delta_g"] for r in gdn_layer_reports]),
                "max_abs_cum_delta_g": _max([r["w4_decay_drift"]["max_abs_cum_delta_g"] for r in gdn_layer_reports]),
                "mean_beta_mae": _mean([r["w4_decay_drift"]["beta_mae"] for r in gdn_layer_reports]),
            },
        }

        def _agg_fa(key: str) -> dict[str, Any]:
            items = [r[key] for r in fa_layer_reports]
            return {
                "num_full_attn_layers": len(items),
                "mean_norm_ratio_mrope_over_nope": _mean([x["norm_ratio_mrope_over_nope_mean"] for x in items]),
                "max_dot_invariance_abs_err": max((x["dot_invariance_max_abs_err"] for x in items), default=0.0),
                "mean_k_mrope_rel_l2_before": _mean([x["k_mrope_rel_l2_before"] for x in items]),
                "mean_k_mrope_rel_l2_after": _mean([x["k_mrope_rel_l2_after"] for x in items]),
                "mean_k_mrope_snr_db_before": _mean([x["k_mrope_snr_db_before"] for x in items]),
                "mean_k_mrope_snr_db_after": _mean([x["k_mrope_snr_db_after"] for x in items]),
                "mean_k_mrope_snr_gain_db": _mean([x["k_mrope_snr_gain_db"] for x in items]),
                "mean_k_mrope_err_reduction_x": _mean([x["k_mrope_err_reduction_x"] for x in items]),
            }

        report = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "dry_run_cpu" if args.dry_run else "gpu1_real_27b",
            "model_dir": str(args.model_dir),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "config": {
                "num_layers": num_layers,
                "hle_batch_size": batch_size,
                "hle_seq_len": seq_len,
                "tail_start_token": tail_start,
                "mm_seq_len": mm_seq_len,
                "w4_group_size": args.w4_group_size,
                "fp16_slow_head_alpha_threshold": 1.0 - (2.0**-12),
                "fp16_t_half_max_tokens": 1419.2,
            },
            "datasets": {
                "hle_total_rows": hle_summary.total_filas,
                "hle_text_only_rows": hle_summary.filas_solo_texto,
                "babyvision_rows": baby_summary.total_filas,
                "mathvision_rows": math_summary.total_filas,
            },
            "aggregate_gdn_f0": agg_gdn,
            "aggregate_full_attn_mrope": {
                "hle": _agg_fa("hle"),
                "babyvision_mathvision": _agg_fa("babyvision_mathvision"),
            },
            "gdn_layers": gdn_layer_reports,
            "full_attn_layers": fa_layer_reports,
        }

        _tp(f'hecho=1 total=2 unidad=archivos detalle="Escribiendo {out_path.name}"')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        _tp('hecho=2 total=2 unidad=archivos detalle="Reporte F0 guardado"')

        _tp(
            f'resultado="ok ablacion_f0: dS[FP16_BF16={agg_gdn["F0_FP16_BF16"]["mean_state_rel_frob_drift"]:.4f} '
            f'FP32_W4={agg_gdn["F0_FP32_W4"]["mean_state_rel_frob_drift"]:.4f} '
            f'FP16_W4={agg_gdn["F0_FP16_W4"]["mean_state_rel_frob_drift"]:.4f}] '
            f'stag_slow={agg_gdn["F0_FP16_BF16"]["mean_fp16_stagnation_rate_slow_heads"]:.4f} '
            f'swamp={agg_gdn["F0_FP16_BF16"]["mean_fp16_swamping_rate"]:.4f} '
            f'FA_MRoPE_SNR_gain={report["aggregate_full_attn_mrope"]["babyvision_mathvision"]["mean_k_mrope_snr_gain_db"]:+.2f}dB"'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
