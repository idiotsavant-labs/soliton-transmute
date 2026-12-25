"""Comprehensive CPU-only unit tests for ``soliton_transmute.quant_v3``."""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from soliton_transmute.quant_v3.calib_v3 import (
    DEFAULT_HF_HUB_CACHE,
    CalibV3Config,
    build_calib_v3,
    inspect_cached_datasets,
    save_calib_v3_manifest,
)
from soliton_transmute.quant_v3.e8_svd import (
    E8P_ALLOWED_MAGNITUDES,
    apply_factorized_rotation,
    build_e8p_abs_codebook,
    compute_mean_kurtosis,
    dequantize_bound_state_e8_svd,
    dequantize_lloyd_max_3bit,
    optimize_cayley_spinquant,
    pesq_kv_block_hadamard,
    pesq_merge_raw,
    pesq_split_and_quantize,
    pesq_split_raw,
    quantize_bound_state_e8_svd,
    quantize_lloyd_max_3bit,
)
from soliton_transmute.quant_v3.exporter_v3 import (
    Qwen38ArchSpec,
    build_quant_plan,
    estimate_profile_budget,
    export_streaming_safetensors,
)
from soliton_transmute.quant_v3.ra_gptq import (
    build_lyapunov_hessian,
    compute_lyapunov_weights,
    compute_lyapunov_weights_naive,
    ra_gptq_quantize,
    zero_dt_bias_drift,
)


def test_lyapunov_omega_exact_parity() -> dict[str, Any]:
    """Verify O(T * H_v) reverse-cumulative omega_t matches naive O(T^2) to < 1e-6."""
    torch.manual_seed(101)
    # Test 1: direct H_v=48 queries [T, 48, 32]
    t_len, h_v, d_k = 192, 48, 32
    alpha = torch.empty((t_len, h_v), dtype=torch.float32).uniform_(0.85, 0.999)
    beta = torch.empty((t_len, h_v), dtype=torch.float32).uniform_(0.05, 1.5)
    q = torch.randn((t_len, h_v, d_k), dtype=torch.float32)

    w_fast = compute_lyapunov_weights(alpha, beta, q, dtype=torch.float64)
    w_naive = compute_lyapunov_weights_naive(alpha, beta, q, dtype=torch.float64)
    abs_diff_1 = float((w_fast - w_naive).abs().max().item())
    rel_diff_1 = float(((w_fast - w_naive).abs() / (w_naive.abs() + 1e-12)).max().item())
    assert abs_diff_1 < 1e-6, f"abs_diff={abs_diff_1}"
    assert rel_diff_1 < 1e-6, f"rel_diff={rel_diff_1}"

    # Test 2: GDN head broadcast H_k=16 -> H_v=48
    q_16 = torch.randn((t_len, 16, d_k), dtype=torch.float32)
    w_fast_b = compute_lyapunov_weights(alpha, beta, q_16, dtype=torch.float64)
    w_naive_b = compute_lyapunov_weights_naive(alpha, beta, q_16, dtype=torch.float64)
    abs_diff_2 = float((w_fast_b - w_naive_b).abs().max().item())
    rel_diff_2 = float(((w_fast_b - w_naive_b).abs() / (w_naive_b.abs() + 1e-12)).max().item())
    assert abs_diff_2 < 1e-6, f"broadcast abs_diff={abs_diff_2}"
    assert rel_diff_2 < 1e-6, f"broadcast rel_diff={rel_diff_2}"

    # Test 3: O(T * H_v) speed smoke test at T=8192, H_v=48
    t_long = 8192
    alpha_l = torch.empty((t_long, 48)).uniform_(0.95, 0.999)
    beta_l = torch.empty((t_long, 48)).uniform_(0.1, 1.0)
    q_l = torch.randn((t_long, 16, 16))
    t0 = time.perf_counter()
    w_long = compute_lyapunov_weights(alpha_l, beta_l, q_l)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert w_long.shape == (t_long,)
    assert torch.isfinite(w_long).all()
    assert elapsed_ms < 5000.0, f"O(T) kernel too slow: {elapsed_ms:.1f} ms"

    return {
        "max_abs_diff": max(abs_diff_1, abs_diff_2),
        "max_rel_diff": max(rel_diff_1, rel_diff_2),
        "t8192_ms": round(elapsed_ms, 2),
    }


def test_ra_gptq_layer7_notch_safety() -> dict[str, Any]:
    """Verify Layer 7 exact g[c]==0 notch rule avoids NaNs and prevents energy leakage."""
    torch.manual_seed(202)
    t_len, d_in, d_out = 256, 128, 96
    notch_idx = 37  # Scaled stand-in for channel #3994

    # Pre-weight unit-normalized activations with massive spike on notch channel
    n_pre = torch.randn((t_len, d_in), dtype=torch.float32)
    n_pre[:, notch_idx] = 500.0 * torch.sign(torch.randn((t_len,)))

    # RMSNorm effective weights g where g[notch_idx] == 0.0 exact
    g_eff = torch.ones((d_in,), dtype=torch.float32)
    g_eff[notch_idx] = 0.0
    x_post = n_pre * g_eff.unsqueeze(0)

    # Lyapunov weights
    alpha = torch.empty((t_len, 8)).uniform_(0.9, 0.99)
    beta = torch.empty((t_len, 8)).uniform_(0.2, 1.0)
    q = torch.randn((t_len, 8, 16))
    omega = compute_lyapunov_weights(alpha, beta, q)

    # Build Layer 7 Hessian via explicit H_n rule
    h_lyap, meta = build_lyapunov_hessian(
        x_post,
        omega,
        layer_idx=7,
        rmsnorm_weight=g_eff,
        pre_weight_n=n_pre,
    )
    assert meta["used_h_n_rule"] is True
    assert meta["notch_channels"] == [notch_idx]
    assert torch.isfinite(h_lyap).all()
    # Cross terms on notch channel MUST be identically zero (no energy leakage)
    off_diag = h_lyap[notch_idx, :].clone()
    off_diag[notch_idx] = 0.0
    max_leak = float(off_diag.abs().max().item())
    assert max_leak == 0.0, f"Notch energy leaked into off-diagonal H: {max_leak}"
    assert float(h_lyap[notch_idx, notch_idx].item()) > 0.0

    # Quantize with RA-GPTQ and compare against naive RTN
    w = torch.randn((d_out, d_in), dtype=torch.float32) * 0.05
    res = ra_gptq_quantize(
        w,
        h_lyap,
        bits=4,
        group_size=64,
        notch_channels=meta["notch_channels"],
    )
    assert torch.isfinite(res.weight_deq).all()
    assert torch.isfinite(res.scales).all()

    # Naive RTN W4_G64 loss under the same H_lyap
    w_g = w.reshape(d_out, d_in // 64, 64)
    s_rtn = torch.clamp(w_g.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-12)
    w_rtn = (torch.clamp(torch.round(w_g / s_rtn), -7, 7) * s_rtn).reshape(d_out, d_in)
    diff_rtn = (w - w_rtn).to(torch.float64)
    rtn_loss = float(torch.sum((diff_rtn @ h_lyap) * diff_rtn).item())

    # RA-GPTQ must reduce Hessian loss compared to RTN
    assert res.hessian_loss < rtn_loss, f"RA-GPTQ loss {res.hessian_loss} >= RTN loss {rtn_loss}"

    # Also test fallback when pre_weight_n is omitted (reconstructed_H_n_isolated)
    h_recon, meta_recon = build_lyapunov_hessian(
        x_post,
        omega,
        layer_idx=7,
        rmsnorm_weight=g_eff,
        pre_weight_n=None,
    )
    assert meta_recon["notch_channels"] == [notch_idx]
    assert torch.isfinite(h_recon).all()
    res_recon = ra_gptq_quantize(w, h_recon, bits=4, group_size=64, notch_channels=[notch_idx])
    assert torch.isfinite(res_recon.weight_deq).all()

    return {
        "notch_offdiag_leak": max_leak,
        "ra_gptq_hessian_loss": round(res.hessian_loss, 6),
        "rtn_hessian_loss": round(rtn_loss, 6),
        "loss_reduction_pct": round(100.0 * (1.0 - res.hessian_loss / rtn_loss), 2),
    }


def test_newton_dt_bias_drift_zeroing() -> dict[str, Any]:
    """Verify 3-step scalar Newton zeroes per-head mean log-decay drift to < 1e-6."""
    torch.manual_seed(303)
    t_len, h_v = 2048, 48
    a_log = torch.empty((h_v,), dtype=torch.float32).uniform_(-2.5, 0.5)
    dt_bias = torch.empty((h_v,), dtype=torch.float32).uniform_(-1.5, 1.5)
    a_bf16 = torch.randn((t_len, h_v), dtype=torch.float32) * 0.8

    # Simulate W4/W8 quantization bias + noise on in_proj_a(x)
    head_bias = torch.empty((1, h_v), dtype=torch.float32).uniform_(-0.08, 0.08)
    a_quant = a_bf16 + head_bias + torch.randn_like(a_bf16) * 0.02

    # Reference BF16/FP32 g_t = -exp(A_log) * softplus(a_t + dt_bias)
    exp_a = torch.exp(a_log.to(torch.float64))
    g_bf16 = (-exp_a * F.softplus(a_bf16.to(torch.float64) + dt_bias.to(torch.float64))).to(torch.float32)

    cal = zero_dt_bias_drift(a_quant, g_bf16, a_log, dt_bias, num_steps=3)
    init_max_drift = float(cal.initial_mean_drift.abs().max().item())
    final_max_drift = cal.max_abs_drift

    assert init_max_drift > 1e-3, f"Expected non-trivial initial drift, got {init_max_drift}"
    assert final_max_drift < 1e-6, f"Newton 3-step final max drift {final_max_drift} >= 1e-6"
    assert cal.dt_bias_new.dtype == torch.float32
    assert cal.delta_dt_bias.dtype == torch.float32

    # Verify cumulative decay ratio exp(T * mean_drift) is ~1.0000 after correction
    cum_ratio_before = math.exp(min(50.0, t_len * init_max_drift))
    cum_ratio_after = math.exp(t_len * final_max_drift)
    assert abs(cum_ratio_after - 1.0) < 1e-2, f"Cumulative ratio after drift zeroing: {cum_ratio_after}"

    return {
        "init_max_mean_drift": round(init_max_drift, 6),
        "final_max_mean_drift": final_max_drift,
        "cum_ratio_after_2048tok": round(cum_ratio_after, 8),
    }


def test_e8_svd_beats_plain_e8_anisotropic() -> dict[str, Any]:
    """Verify Bound-State Top-r SVD FP16 + E8P 2-bit beats plain E8P on anisotropic weights."""
    torch.manual_seed(404)
    # Check exact E8P codebook properties first (256 x 8 = 4 KB FP16, exact allowed magnitudes)
    cb_fp16 = build_e8p_abs_codebook(torch.float16)
    assert cb_fp16.shape == (256, 8)
    assert cb_fp16.numel() * cb_fp16.element_size() == 4096
    unique_vals = set(float(v) for v in torch.unique(cb_fp16.to(torch.float32)).tolist())
    assert unique_vals.issubset(E8P_ALLOWED_MAGNITUDES), f"Unexpected codebook values: {unique_vals}"

    # Construct an anisotropic matrix: heavy rank-16 bound states + isotropic Gaussian bulk
    out_f, in_f = 512, 512
    u_true = torch.linalg.qr(torch.randn((out_f, 16)))[0]
    v_true = torch.linalg.qr(torch.randn((in_f, 16)))[0]
    s_true = torch.linspace(25.0, 6.0, 16)
    w_aniso = (u_true * s_true.unsqueeze(0)) @ v_true.T + torch.randn((out_f, in_f)) * 0.05

    # Activation covariance with anisotropic directions
    x_cal = torch.randn((256, in_f))
    x_cal[:, :32] *= 3.0
    cov_x = (x_cal.T @ x_cal) / x_cal.shape[0]

    res_plain = quantize_bound_state_e8_svd(w_aniso, cov_x=cov_x, rank=0, group_size=64)
    res_svd = quantize_bound_state_e8_svd(w_aniso, cov_x=cov_x, rank=16, group_size=64)

    # Check balanced FP16 factors ||B_r||_F == ||A_r||_F
    assert res_svd.b_r is not None and res_svd.a_r is not None
    assert res_svd.b_r.dtype == torch.float16 and res_svd.a_r.dtype == torch.float16
    norm_b = float(res_svd.b_r.to(torch.float32).norm().item())
    norm_a = float(res_svd.a_r.to(torch.float32).norm().item())
    balance_rel_err = abs(norm_b - norm_a) / max(norm_b, 1e-12)
    assert balance_rel_err < 2e-3, f"Unbalanced SVD factors: ||B||={norm_b}, ||A||={norm_a}"

    # Verify dequantization roundtrip consistency
    w_hat_svd = dequantize_bound_state_e8_svd(res_svd)
    w_hat_plain = dequantize_bound_state_e8_svd(res_plain)

    # Activation-weighted output error ||(W - W_hat) X^T||_F
    err_plain_act = float(((w_aniso - w_hat_plain) @ x_cal.T).pow(2).mean().item())
    err_svd_act = float(((w_aniso - w_hat_svd) @ x_cal.T).pow(2).mean().item())

    snr_gain_db = res_svd.snr_db - res_plain.snr_db
    assert res_svd.mse < res_plain.mse * 0.25, f"SVD+E8 MSE {res_svd.mse} not much better than plain E8 {res_plain.mse}"
    assert err_svd_act < err_plain_act * 0.25, f"SVD+E8 act MSE {err_svd_act} >= plain E8 {err_plain_act}"
    assert snr_gain_db > 6.0, f"Expected > 6 dB SNR gain on anisotropic matrix, got {snr_gain_db:.2f} dB"

    # Also verify exact 2.38 bpw at Qwen3.8 FFN dimensions (17408 x 5120, r=32, g=64)
    bpw_27b_ffn = 2.25 + (32 * (17408 + 5120) * 16) / (17408 * 5120)
    assert abs(bpw_27b_ffn - 2.38) < 0.005, f"Expected ~2.38 bpw, got {bpw_27b_ffn}"

    return {
        "plain_e8_snr_db": round(res_plain.snr_db, 2),
        "svd16_e8_snr_db": round(res_svd.snr_db, 2),
        "snr_gain_db": round(snr_gain_db, 2),
        "act_mse_reduction_x": round(err_plain_act / max(err_svd_act, 1e-12), 2),
        "factor_balance_rel_err": round(balance_rel_err, 6),
        "bpw_27b_ffn_r32": round(bpw_27b_ffn, 4),
    }


def test_lloyd_max_3bit_gaussian_snr() -> dict[str, Any]:
    """Verify Lloyd-Max 3-bit W3_LLOYD_G64 achieves near-optimal Gaussian SNR (~14.5 dB) & 3.25 bpw."""
    torch.manual_seed(505)
    w = torch.randn((512, 512), dtype=torch.float32)
    res = quantize_lloyd_max_3bit(w, group_size=64, use_hadamard=True)
    w_hat = dequantize_lloyd_max_3bit(res)

    mse_check = float((w - w_hat).pow(2).mean().item())
    assert abs(mse_check - res.mse) < 1e-6
    assert abs(res.bpw - 3.25) < 1e-9
    assert res.snr_db > 14.2, f"Lloyd-Max 3-bit SNR too low: {res.snr_db:.2f} dB (expected > 14.2 dB)"
    assert int(res.qcodes.min().item()) >= 0 and int(res.qcodes.max().item()) <= 7

    return {
        "snr_db": round(res.snr_db, 3),
        "mse": round(res.mse, 5),
        "bpw": res.bpw,
    }


def test_cayley_spinquant_orthogonality_and_kurtosis() -> dict[str, Any]:
    """Verify Cayley-SpinQuant on D=5120 (20x256) with massive activation channel #3994."""
    torch.manual_seed(606)
    n_tok, dim = 64, 5120  # 20 * 256
    soliton_channel = 3994  # Exact Qwen3.8-27B carrier channel (#3994 = 15 * 256 + 154)

    x = torch.randn((n_tok, dim), dtype=torch.float32)
    # Inject massive activation soliton carrier on channel #3994 (~120x background std,
    # matching the ~70+ crest factor measured in Qwen3.8-27B)
    x[:, soliton_channel] = 120.0 * (1.0 + 0.1 * torch.randn((n_tok,)))

    res = optimize_cayley_spinquant(
        x,
        num_blocks=20,
        hadamard_size=256,
        num_steps=60,
        lr=0.5,
        seed=42,
    )

    assert res.r_matrix.shape == (20, 20)
    assert res.ortho_error < 1e-6, f"Orthogonality violated: ||R^T R - I|| = {res.ortho_error}"
    assert abs(res.det_r - 1.0) < 1e-5, f"Not in SO(20): det(R) = {res.det_r}"

    # Verify exact norm preservation of x @ (R_20 (x) H_256)
    z = apply_factorized_rotation(x, res.r_matrix, hadamard_size=256)
    norm_rel_diff = float(((z.norm(dim=-1) - x.norm(dim=-1)).abs() / x.norm(dim=-1)).max().item())
    assert norm_rel_diff < 1e-4, f"Norm not preserved: max rel diff = {norm_rel_diff}"

    # Verify kurtosis reduction over BOTH raw x and Hadamard-only (I_20 (x) H_256),
    # driving post-rotation distribution into the sub-Gaussian regime (< 3.2)
    z_kurt = float(compute_mean_kurtosis(z).item())
    assert res.optimized_kurtosis < 3.2, (
        f"Cayley-SpinQuant kurtosis not sub-Gaussian: {res.optimized_kurtosis:.2f}"
    )
    assert res.optimized_kurtosis < res.hadamard_only_kurtosis * 0.35, (
        f"Cayley-SpinQuant failed to crush block kurtosis: {res.hadamard_only_kurtosis:.2f} -> {res.optimized_kurtosis:.2f}"
    )
    assert z_kurt < res.raw_kurtosis * 0.01, (
        f"Total kurtosis reduction insufficient: {res.raw_kurtosis:.2f} -> {z_kurt:.2f}"
    )

    return {
        "ortho_error": res.ortho_error,
        "det_r": round(res.det_r, 8),
        "norm_rel_diff": norm_rel_diff,
        "raw_kurtosis": round(res.raw_kurtosis, 2),
        "hadamard_only_kurtosis": round(res.hadamard_only_kurtosis, 2),
        "optimized_kurtosis": round(res.optimized_kurtosis, 2),
        "steps_run": res.steps_run,
    }


def test_pesq_rope_split_27b_shapes_and_roundtrip() -> dict[str, Any]:
    """Verify PESQ splitter shapes for Qwen3.8-27B ([1792, 5120] RoPE W8 + [12544, 5120] NoPE W4)."""
    torch.manual_seed(707)
    d_model = 5120
    q_proj = torch.randn((12288, d_model), dtype=torch.float32) * 0.02
    k_proj = torch.randn((1024, d_model), dtype=torch.float32) * 0.02
    v_proj = torch.randn((1024, d_model), dtype=torch.float32) * 0.02

    # Lossless split & merge check
    w_rope, w_nope = pesq_split_raw(q_proj, k_proj, v_proj)
    assert w_rope.shape == (1792, 5120), f"Expected [1792, 5120], got {tuple(w_rope.shape)}"
    assert w_nope.shape == (12544, 5120), f"Expected [12544, 5120], got {tuple(w_nope.shape)}"

    q_rec, k_rec, v_rec = pesq_merge_raw(w_rope, w_nope)
    assert torch.equal(q_rec, q_proj)
    assert torch.equal(k_rec, k_proj)
    assert torch.equal(v_rec, v_proj)

    # Quantized PESQ check: W8_SYM_PC on RoPE vs W4_SYM_G64 on NoPE
    pesq = pesq_split_and_quantize(q_proj, k_proj, v_proj, nope_group_size=64)
    assert pesq.w_qk_rope_q.shape == (1792, 5120)
    assert pesq.w_qk_rope_scale.shape == (1792,)
    assert pesq.w_qkvg_nope_q.shape == (12544, 5120)
    assert pesq.w_qkvg_nope_scale.shape == (12544, 5120 // 64)
    assert pesq.rope_snr_db > pesq.nope_snr_db + 18.0, (
        f"RoPE W8 SNR ({pesq.rope_snr_db:.2f}) not much higher than NoPE W4 ({pesq.nope_snr_db:.2f})"
    )

    # Verify PESQ KV block-Hadamard R_KV = H_64 (+) (I_3 (x) H_64) preserves inner products
    q_kv = torch.randn((16, 4, 256), dtype=torch.float32)
    k_kv = torch.randn((16, 4, 256), dtype=torch.float32)
    rq = pesq_kv_block_hadamard(q_kv, rope_dim=64)
    rk = pesq_kv_block_hadamard(k_kv, rope_dim=64)
    dot_orig = (q_kv * k_kv).sum(dim=-1)
    dot_rot = (rq * rk).sum(dim=-1)
    max_dot_err = float((dot_orig - dot_rot).abs().max().item())
    assert max_dot_err < 1e-4, f"PESQ KV rotation broke inner product: {max_dot_err}"

    return {
        "rope_shape": list(pesq.w_qk_rope_q.shape),
        "nope_shape": list(pesq.w_qkvg_nope_q.shape),
        "rope_w8_snr_db": round(pesq.rope_snr_db, 2),
        "nope_w4_snr_db": round(pesq.nope_snr_db, 2),
        "kv_inner_prod_max_err": max_dot_err,
    }


def test_exporter_v3_size_budgets_and_streaming() -> dict[str, Any]:
    """Verify exact 0-error 27B param count, profile GB budgets, and streaming safetensors export."""
    arch = Qwen38ArchSpec()

    # 1. Exact parameter audit vs arq_sinergica.md Table 3.1
    b_full = estimate_profile_budget(
        "single_gpu_equilibrado",
        arch,
        vocab_size=248_320,
        include_vision=True,
        include_mtp=True,
    )
    assert b_full.total_params == 27_781_427_952, f"Expected 27,781,427,952 params, got {b_full.total_params}"

    # 2. Exact profile budgets (Table 5.4 & Section 17.3)
    b_tp2 = estimate_profile_budget("tp2_w4a8_soliton", arch)
    b_eq = estimate_profile_budget("single_gpu_equilibrado", arch)
    b_u65 = estimate_profile_budget("single_gpu_ultracompacto", arch, vocab_size=65_536)
    b_u248 = estimate_profile_budget("single_gpu_ultracompacto", arch, vocab_size=248_320)

    assert b_eq.total_params == 26_895_998_464, f"Text backbone params mismatch: {b_eq.total_params}"
    assert 18.2 <= b_tp2.total_gb <= 19.2, f"TP2 budget out of range: {b_tp2.total_gb:.3f} GB"
    assert 12.5 <= b_eq.total_gb <= 13.1, f"Equilibrado budget out of range: {b_eq.total_gb:.3f} GB"
    assert 9.2 <= b_u65.total_gb <= 9.75, f"UltraCompacto 65k budget out of range: {b_u65.total_gb:.3f} GB"
    assert 10.6 <= b_u248.total_gb <= 11.2, f"UltraCompacto 248k budget out of range: {b_u248.total_gb:.3f} GB"

    # Verify Zone 1 protection in Equilibrado plan
    plan_eq = build_quant_plan("single_gpu_equilibrado", arch)
    plan_by_name = {p.name: p for p in plan_eq}
    assert plan_by_name["model.language_model.layers.0.linear_attn.A_log"].scheme == "FP32"
    assert plan_by_name["model.language_model.layers.0.linear_attn.dt_bias"].scheme == "FP32"
    assert plan_by_name["model.language_model.layers.0.linear_attn.in_proj_a.weight"].scheme == "W16_FP16"
    assert plan_by_name["model.language_model.layers.3.self_attn.w_qk_rope.weight"].scheme == "W8_SYM_PC"
    assert plan_by_name["model.language_model.layers.63.self_attn.o_proj.weight"].scheme == "W8_SYM_PC"
    ffn_e8_layers = [
        p.layer_idx for p in plan_eq if p.name.endswith(".mlp.gate_proj.weight") and p.scheme == "W2_E8_SVD32_G64"
    ]
    ffn_lloyd_layers = [
        p.layer_idx for p in plan_eq if p.name.endswith(".mlp.gate_proj.weight") and p.scheme == "W3_LLOYD_G64"
    ]
    assert len(ffn_e8_layers) == 30, f"Expected 30 E8+SVD32 FFN layers, got {len(ffn_e8_layers)}"
    assert len(ffn_lloyd_layers) == 30, f"Expected 30 Lloyd-Max FFN layers, got {len(ffn_lloyd_layers)}"

    # 3. End-to-end streaming export smoke test on a scaled 4-layer hybrid model (3 GDN + 1 Full-Attn)
    toy_arch = Qwen38ArchSpec(
        num_layers=4,
        full_attention_interval=4,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        vocab_size_pruned=128,
        gdn_num_k_heads=2,
        gdn_num_v_heads=4,
        gdn_head_k_dim=32,
        gdn_head_v_dim=32,
        gdn_conv_kernel=4,
        fa_num_q_heads=4,
        fa_num_kv_heads=2,
        fa_head_dim=32,
        fa_rope_dim=8,
        fa_has_q_gate=True,
    )

    def _toy_layer_stream():
        torch.manual_seed(808)
        yield (
            "embeddings",
            {
                "model.language_model.embed_tokens.weight": torch.randn((256, 128)) * 0.02,
                "lm_head.weight": torch.randn((256, 128)) * 0.02,
                "model.language_model.norm.weight": torch.ones((128,)),
            },
        )
        for l in range(4):
            p = f"model.language_model.layers.{l}"
            blk = {
                f"{p}.input_layernorm.weight": torch.ones((128,)),
                f"{p}.post_attention_layernorm.weight": torch.ones((128,)),
                f"{p}.mlp.gate_proj.weight": torch.randn((256, 128)) * 0.02,
                f"{p}.mlp.up_proj.weight": torch.randn((256, 128)) * 0.02,
                f"{p}.mlp.down_proj.weight": torch.randn((128, 256)) * 0.02,
            }
            if toy_arch.is_full_attn(l):
                blk.update(
                    {
                        f"{p}.self_attn.q_norm.weight": torch.ones((32,)),
                        f"{p}.self_attn.k_norm.weight": torch.ones((32,)),
                        f"{p}.self_attn.q_proj.weight": torch.randn((256, 128)) * 0.02,
                        f"{p}.self_attn.k_proj.weight": torch.randn((64, 128)) * 0.02,
                        f"{p}.self_attn.v_proj.weight": torch.randn((64, 128)) * 0.02,
                        f"{p}.self_attn.o_proj.weight": torch.randn((128, 128)) * 0.02,
                    }
                )
            else:
                blk.update(
                    {
                        f"{p}.linear_attn.A_log": torch.randn((4,)),
                        f"{p}.linear_attn.dt_bias": torch.randn((4,)),
                        f"{p}.linear_attn.norm.weight": torch.ones((32,)),
                        f"{p}.linear_attn.conv1d.weight": torch.randn((256, 1, 4)) * 0.02,
                        f"{p}.linear_attn.in_proj_a.weight": torch.randn((4, 128)) * 0.02,
                        f"{p}.linear_attn.in_proj_b.weight": torch.randn((4, 128)) * 0.02,
                        f"{p}.linear_attn.in_proj_qkv.weight": torch.randn((256, 128)) * 0.02,
                        f"{p}.linear_attn.in_proj_z.weight": torch.randn((128, 128)) * 0.02,
                        f"{p}.linear_attn.out_proj.weight": torch.randn((128, 128)) * 0.02,
                    }
                )
            yield (f"layer_{l}", blk)

    with tempfile.TemporaryDirectory(prefix="soliton_export_v3_") as tmpdir:
        manifest = export_streaming_safetensors(
            _toy_layer_stream(),
            tmpdir,
            profile="single_gpu_equilibrado",
            arch=toy_arch,
            total_blocks=5,
            max_shard_bytes=200_000,  # Force multi-shard streaming
            check_sysguard=True,
            min_disk_gb=1.0,
            min_ram_gb=1.0,
            emit_tp=False,
        )
        assert len(manifest.shards) >= 2, f"Expected multi-shard output, got {manifest.shards}"
        assert Path(manifest.index_path).exists()
        assert Path(manifest.manifest_path).exists()
        # Reload all shards and confirm PESQ split & Zone 1 FP32 preservation
        loaded: dict[str, torch.Tensor] = {}
        for sh in manifest.shards:
            loaded.update(load_file(str(Path(tmpdir) / sh)))
        assert "model.language_model.layers.3.self_attn.w_qk_rope.qweight" in loaded
        assert "model.language_model.layers.3.self_attn.w_qkvg_nope.qweight" in loaded
        assert loaded["model.language_model.layers.0.linear_attn.A_log"].dtype == torch.float32
        assert loaded["model.language_model.layers.0.linear_attn.in_proj_a.weight"].dtype == torch.float16
        assert len(loaded) == manifest.total_exported_tensors

    return {
        "total_params_exact": b_full.total_params,
        "tp2_w4a8_gb": round(b_tp2.total_gb, 3),
        "equilibrado_248k_gb": round(b_eq.total_gb, 3),
        "equilibrado_bpw": round(b_eq.effective_bpw, 3),
        "ultracompacto_65k_gb": round(b_u65.total_gb, 3),
        "ultracompacto_248k_gb": round(b_u248.total_gb, 3),
        "streaming_shards_verified": len(manifest.shards),
    }


def test_calib_v3_cached_datasets_smoke() -> dict[str, Any]:
    """Verify calib_v3 reads real locally cached HF datasets with 50/30/20 stratification."""
    report = inspect_cached_datasets(DEFAULT_HF_HUB_CACHE)
    available_by_regime = {
        reg: [info.repo_dir_name for info in infos if info.available]
        for reg, infos in report.items()
    }
    for reg, avail in available_by_regime.items():
        assert len(avail) >= 1, f"No cached datasets found on disk for regime {reg}"

    cfg = CalibV3Config(
        hub_dir=DEFAULT_HF_HUB_CACHE,
        num_samples=20,  # Exact 10 / 6 / 4 = 50% / 30% / 20%
        seed=1234,
        target_chars_by_regime={
            "agentic_code": 2048,
            "long_think": 4096,
            "multimodal_spatial": 1024,
        },
        max_rows_per_file=32,
        pack_long_sequences=True,
        emit_tp=False,
        allow_synthetic_fallback=False,  # Must come 100% from real disk cache!
    )
    samples_a = build_calib_v3(cfg)
    samples_b = build_calib_v3(cfg)

    assert len(samples_a) == 20
    # Strict determinism check
    assert [s.text for s in samples_a] == [s.text for s in samples_b]

    counts = {"agentic_code": 0, "long_think": 0, "multimodal_spatial": 0}
    sources_used: set[str] = set()
    for s in samples_a:
        counts[s.regime] += 1
        sources_used.update(s.source_datasets)
        assert s.char_len >= 100
        assert "synthetic_fallback" not in s.source_datasets
        if s.regime == "long_think":
            assert "<think>" in s.text and "</think>" in s.text

    assert counts == {"agentic_code": 10, "long_think": 6, "multimodal_spatial": 4}, f"Bad stratification: {counts}"

    with tempfile.TemporaryDirectory(prefix="soliton_calib_v3_") as tmpdir:
        summary = save_calib_v3_manifest(samples_a, tmpdir)
        assert summary["num_samples"] == 20
        manifest_data = json.loads((Path(tmpdir) / "calib_v3_manifest.json").read_text(encoding="utf-8"))
        assert manifest_data["counts_by_regime"] == counts

    return {
        "counts": counts,
        "available_by_regime_count": {k: len(v) for k, v in available_by_regime.items()},
        "sources_used": sorted(sources_used),
        "total_est_tokens": sum(s.est_tokens for s in samples_a),
    }


ALL_TESTS = (
    ("lyapunov_omega_exact_parity", test_lyapunov_omega_exact_parity),
    ("ra_gptq_layer7_notch_safety", test_ra_gptq_layer7_notch_safety),
    ("newton_dt_bias_drift_zeroing", test_newton_dt_bias_drift_zeroing),
    ("e8_svd_beats_plain_e8_anisotropic", test_e8_svd_beats_plain_e8_anisotropic),
    ("lloyd_max_3bit_gaussian_snr", test_lloyd_max_3bit_gaussian_snr),
    ("cayley_spinquant_orthogonality_and_kurtosis", test_cayley_spinquant_orthogonality_and_kurtosis),
    ("pesq_rope_split_27b_shapes_and_roundtrip", test_pesq_rope_split_27b_shapes_and_roundtrip),
    ("exporter_v3_size_budgets_and_streaming", test_exporter_v3_size_budgets_and_streaming),
    ("calib_v3_cached_datasets_smoke", test_calib_v3_cached_datasets_smoke),
)
