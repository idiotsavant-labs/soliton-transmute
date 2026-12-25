#!/usr/bin/env python3
"""CPU-only unit & integration test suite for System #5 (Elastic Merge) & System #7 (Page-SVD E8P).

Run via ``testspane-run`` with ``CUDA_VISIBLE_DEVICES=""``:
    CUDA_VISIBLE_DEVICES="" testspane-run \
      --nombre "test-kv-elastic-page-svd" \
      --pasos "unit_tests" --tope 180 --silencio 60 -- \
      /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
      tests/test_kv_elastic_and_page_svd.py
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/home/usuario/proyectos/soliton-transmute")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from soliton_transmute.kv_soliton.elastic_merge import (  # noqa: E402
    ComplexPhaseElasticMerger,
    ElasticMergeConfig,
    ElasticSlot,
    TransMLAElasticSlot,
    compute_effective_rope_key,
    elastic_merge_transmla_slots,
    elastic_merged_attention,
    gaussian_spectral_damping,
    reference_unmerged_attention,
    rope_inv_freq_fp64,
    rotate_rope_1d_fp64,
)
from soliton_transmute.kv_soliton.page_e8_svd import (  # noqa: E402
    compress_page_7a_e8p,
    compress_page_7b_svd4_e8p,
    decompress_page_7a_e8p,
    decompress_page_7b_svd4_e8p,
    page_bpw_report,
)


def test_sys5_exact_identity_dt0() -> dict[str, Any]:
    """Verify exact softmax identity at dt = 0 (k_a == k_b, v_a == v_b):
    rel_err < 1e-12 in FP64 and < 1e-5 in FP32, including at T = 262,144 and in GQA + TransMLA.
    """
    torch.manual_seed(501)
    d_r, d_n, d_v = 64, 192, 256
    h_q, h_kv = 8, 4
    merger = ComplexPhaseElasticMerger(ElasticMergeConfig(rope_dim=d_r, sink_tokens=64))
    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0)

    # 1) FP64 exact identity in multi-head GQA at long position t = 262,144
    n_other = 10
    k_r_other = torch.randn((n_other, h_kv, d_r), dtype=torch.float64)
    k_n_other = torch.randn((n_other, h_kv, d_n), dtype=torch.float64)
    v_other = torch.randn((n_other, h_kv, d_v), dtype=torch.float64)
    pos_other = [100.0 + 17.0 * i for i in range(n_other)]

    # Duplicate soliton at t = 262,144.0 (3 identical copies -> w = 3.0 -> +log(3.0))
    t_dup = 262_144.0
    k_r_dup = torch.randn((h_kv, d_r), dtype=torch.float64)
    k_n_dup = torch.randn((h_kv, d_n), dtype=torch.float64)
    v_dup = torch.randn((h_kv, d_v), dtype=torch.float64)

    k_r_all = torch.cat([k_r_other, k_r_dup.unsqueeze(0).repeat(3, 1, 1)], dim=0)
    k_n_all = torch.cat([k_n_other, k_n_dup.unsqueeze(0).repeat(3, 1, 1)], dim=0)
    v_all = torch.cat([v_other, v_dup.unsqueeze(0).repeat(3, 1, 1)], dim=0)
    pos_all = pos_other + [t_dup, t_dup, t_dup]

    q_r_pre = torch.randn((h_q, 4, d_r), dtype=torch.float64)
    q_r = rotate_rope_1d_fp64(q_r_pre, t_dup + 5.0, inv_freq, sign=1.0, preserve_dtype=True)
    q_n = torch.randn((h_q, 4, d_n), dtype=torch.float64)

    out_ref64 = reference_unmerged_attention(q_r, q_n, k_r_all, k_n_all, v_all, pos_all)

    # Merge the 3 identical copies sequentially into one slot with w = 3.0
    s1 = ElasticSlot(k_nope=k_n_dup, k_rope_pre=k_r_dup, v=v_dup, t_eff=t_dup, weight_w=1.0)
    s2 = ElasticSlot(k_nope=k_n_dup.clone(), k_rope_pre=k_r_dup.clone(), v=v_dup.clone(), t_eff=t_dup, weight_w=1.0)
    s3 = ElasticSlot(k_nope=k_n_dup.clone(), k_rope_pre=k_r_dup.clone(), v=v_dup.clone(), t_eff=t_dup, weight_w=1.0)
    ok12, s12, _ = merger.try_merge(s1, s2)
    assert ok12 and s12 is not None
    ok123, s123, _ = merger.try_merge(s12, s3)
    assert ok123 and s123 is not None
    assert abs(s123.weight_w - 3.0) < 1e-15
    assert abs(s123.sigma_t2) < 1e-15
    assert abs(s123.log_w - math.log(3.0)) < 1e-15

    bank64 = [
        ElasticSlot(k_nope=k_n_other[i], k_rope_pre=k_r_other[i], v=v_other[i], t_eff=pos_other[i])
        for i in range(n_other)
    ] + [s123]
    out_merged64 = elastic_merged_attention(q_r, q_n, bank64)
    assert isinstance(out_merged64, torch.Tensor)
    rel_err_fp64 = float((out_merged64 - out_ref64).norm().item() / (out_ref64.norm().item() + 1e-30))
    assert rel_err_fp64 < 1e-12, f"FP64 dt=0 rel_err={rel_err_fp64:.3e} >= 1e-12"

    # 2) FP32 exact identity (< 1e-5)
    out_ref32 = reference_unmerged_attention(
        q_r.float(), q_n.float(), k_r_all.float(), k_n_all.float(), v_all.float(), pos_all
    )
    s1_32 = ElasticSlot(k_nope=k_n_dup.float(), k_rope_pre=k_r_dup.float(), v=v_dup.float(), t_eff=t_dup)
    s2_32 = ElasticSlot(k_nope=k_n_dup.float(), k_rope_pre=k_r_dup.float(), v=v_dup.float(), t_eff=t_dup)
    s3_32 = ElasticSlot(k_nope=k_n_dup.float(), k_rope_pre=k_r_dup.float(), v=v_dup.float(), t_eff=t_dup)
    ok_a, sm_a, _ = merger.try_merge(s1_32, s2_32)
    assert ok_a and sm_a is not None
    ok_b, sm_b, _ = merger.try_merge(sm_a, s3_32)
    assert ok_b and sm_b is not None
    bank32 = [
        ElasticSlot(k_nope=k_n_other[i].float(), k_rope_pre=k_r_other[i].float(), v=v_other[i].float(), t_eff=pos_other[i])
        for i in range(n_other)
    ] + [sm_b]
    out_merged32 = elastic_merged_attention(q_r.float(), q_n.float(), bank32)
    assert isinstance(out_merged32, torch.Tensor)
    rel_err_fp32 = float((out_merged32 - out_ref32).norm().item() / (out_ref32.norm().item() + 1e-12))
    assert rel_err_fp32 < 1e-5, f"FP32 dt=0 rel_err={rel_err_fp32:.3e} >= 1e-5"

    # 3) TransMLA direct slot variant exactness at dt = 0
    c_dup = torch.randn((768,), dtype=torch.float64)
    r_dup = torch.full((h_kv,), 0.87, dtype=torch.float64)
    ts1 = TransMLAElasticSlot(c_kv=c_dup, k_rope_pre=k_r_dup, r_knorm=r_dup, t_eff=t_dup)
    ts2 = TransMLAElasticSlot(c_kv=c_dup.clone(), k_rope_pre=k_r_dup.clone(), r_knorm=r_dup.clone(), t_eff=t_dup)
    ok_mla, tm_slot, _ = merger.try_merge_transmla(ts1, ts2)
    assert ok_mla and tm_slot is not None
    assert abs(tm_slot.weight_w - 2.0) < 1e-15
    assert float((tm_slot.c_kv - c_dup).abs().max().item()) < 1e-14
    # Also verify functional API elastic_merge_transmla_slots
    kr_eff_dup = compute_effective_rope_key(k_r_dup, t_dup, 0.0, inv_freq)
    ok_fn, res_fn = elastic_merge_transmla_slots(
        c_dup, kr_eff_dup, r_dup, t_dup, 0.0, 1.0, 1,
        c_dup, kr_eff_dup, r_dup, t_dup, 0.0, 1.0, 1,
    )
    assert ok_fn and abs(float(res_fn["log_w"]) - math.log(2.0)) < 1e-14
    kr_roundtrip_err = float((res_fn["kr_eff"] - kr_eff_dup).abs().max().item())
    assert kr_roundtrip_err < 1e-12

    return {
        "rel_err_fp64": rel_err_fp64,
        "rel_err_fp32": rel_err_fp32,
        "transmla_kr_roundtrip_err": kr_roundtrip_err,
        "merged_weight_w": s123.weight_w,
    }


def test_sys5_quadruple_guard_blocking() -> dict[str, Any]:
    """Verify 100% merge blocking on variable reassignment, value norm jump, 3D MRoPE, sinks, and dt > max_dt."""
    torch.manual_seed(502)
    d_r, d_n, d_v = 64, 192, 256
    merger = ComplexPhaseElasticMerger(
        ElasticMergeConfig(
            rope_dim=d_r,
            tau_k=0.94,
            tau_v=0.95,
            max_rel_v_norm_diff=0.15,
            max_dt=4096.0,
            sink_tokens=64,
        )
    )

    k_base = F.normalize(torch.randn((d_n,)), dim=-1) * 10.0
    # Perturb slightly so cos(k_a, k_b) ~ 0.992 >= 0.94
    noise_k = torch.randn((d_n,))
    noise_k = F.normalize(noise_k - (noise_k @ k_base / (k_base @ k_base)) * k_base, dim=-1) * 10.0
    k_sim = F.normalize(0.992 * k_base + math.sqrt(1.0 - 0.992**2) * noise_k, dim=-1) * 10.0
    cos_k_actual = float(F.cosine_similarity(k_base.unsqueeze(0), k_sim.unsqueeze(0)).item())
    assert cos_k_actual >= 0.99

    kr_pre = torch.randn((d_r,))
    v_a = F.normalize(torch.randn((d_v,)), dim=-1) * 10.0
    v_b_raw = torch.randn((d_v,))
    v_b_ortho = F.normalize(v_b_raw - (v_b_raw @ v_a / (v_a @ v_a)) * v_a, dim=-1) * 10.0

    # 1) Variable reassignment: cos(k) >= 0.99, v_a != v_b (orthogonal) -> MUST BLOCK
    ok_reass, m_reass, dec_reass = merger.try_merge(
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=200.0),
        ElasticSlot(k_nope=k_sim, k_rope_pre=kr_pre, v=v_b_ortho, t_eff=210.0),
    )
    assert (not ok_reass) and (m_reass is None) and dec_reass.reason == "guard2_value_cosine_low"

    # 2) Same-direction value norm jump (x=10 -> x=25: cos(v)=1.0, rel_norm=0.60 > 0.15) -> MUST BLOCK
    ok_norm, _, dec_norm = merger.try_merge(
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=200.0),
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a * 2.5, t_eff=210.0),
    )
    assert (not ok_norm) and dec_norm.reason == "guard2_value_norm_mismatch"

    # 3) 3D MRoPE multimodal patch (even with identical k, v, t) -> MUST BLOCK
    ok_3d, _, dec_3d = merger.try_merge(
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=200.0, is_3d_mrope=True),
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=200.0, is_3d_mrope=False),
    )
    assert (not ok_3d) and dec_3d.reason == "guard4_3d_mrope_excluded"

    # 4) Sink tokens (pos < 64, even with identical k, v) -> MUST BLOCK
    for pos_sink in (0.0, 10.0, 63.0):
        ok_sk, _, dec_sk = merger.try_merge(
            ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=pos_sink),
            ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=pos_sink + 1.0),
        )
        assert (not ok_sk) and dec_sk.reason == "guard4_sink_excluded"

    # 5) Exceeding temporal horizon |t_a - t_b| > 4096 -> MUST BLOCK
    ok_dt, _, dec_dt = merger.try_merge(
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=100.0),
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=4197.0),
    )
    assert (not ok_dt) and dec_dt.reason == "guard3_dt_exceeds_max"

    # 6) Bank-level test: variable reassignment keeps BOTH exact slots intact
    bank_in = [
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a, t_eff=200.0),
        ElasticSlot(k_nope=k_sim, k_rope_pre=kr_pre, v=v_b_ortho, t_eff=220.0),
        ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_a * 1.02, t_eff=240.0),  # Compatible with slot 0!
    ]
    bank_out, stats = merger.merge_bank(bank_in)
    assert len(bank_out) == 2, f"Expected 2 slots (slot0+2 merged, slot1 preserved), got {len(bank_out)}"
    assert stats.merges_accepted == 1
    assert abs(bank_out[0].weight_w - 2.0) < 1e-12
    assert abs(bank_out[1].weight_w - 1.0) < 1e-12
    assert float((bank_out[1].v - v_b_ortho).abs().max().item()) == 0.0

    # 7) TransMLA functional API blocks 3D MRoPE (flags bit 0 == 0)
    c_v = torch.randn((768,))
    r_v = torch.ones((4,))
    kr_v = torch.randn((4, d_r))
    ok_t3d, info_t3d = elastic_merge_transmla_slots(
        c_v, kr_v, r_v, 200.0, 0.0, 1.0, 0,
        c_v, kr_v, r_v, 201.0, 0.0, 1.0, 1,
    )
    assert (not ok_t3d) and info_t3d["reason"] == "guard4_3d_mrope_excluded"

    return {
        "cos_k_reassignment": round(cos_k_actual, 4),
        "reassignment_blocked": True,
        "norm_jump_blocked": True,
        "3d_mrope_blocked": True,
        "sink_blocked": True,
        "dt_exceeded_blocked": True,
        "bank_output_slots": len(bank_out),
    }


def test_sys5_prerope_damping_vs_postrope() -> dict[str, Any]:
    """Verify Pre-RoPE Gaussian damping avoids destructive interference & sign flips at omega_m * dt ~ pi,
    and FP64 phase wrapping avoids FP32 ULP drift at T = 262,144.
    """
    torch.manual_seed(503)
    d_r, d_n, d_v = 64, 192, 256
    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0)

    # Plane m=0 has omega_0 = 1.0 rad/tok. Choose t_a = 100.0, t_b = 100.0 + pi so omega_0 * dt = pi!
    t_a = 100.0
    t_b = 100.0 + math.pi
    t_mid = 0.5 * (t_a + t_b)
    sigma_t2 = (0.5 * (t_b - t_a)) ** 2  # (pi/2)^2

    # Unit-amplitude key concentrated on plane m=0 (Re=1, Im=0) to isolate the omega_0*dt=pi interference
    k_r_pre = torch.zeros((d_r,), dtype=torch.float64)
    k_r_pre[0] = 1.0
    k_nope = torch.ones((d_n,), dtype=torch.float64)
    v = torch.ones((d_v,), dtype=torch.float64)

    # Naive Post-RoPE average: 0.5 * (R(t_a) k_pre + R(t_b) k_pre) -> cos(pi/2) == 0 destructive cancellation!
    kr_a_rot = rotate_rope_1d_fp64(k_r_pre, t_a, inv_freq, sign=1.0)
    kr_b_rot = rotate_rope_1d_fp64(k_r_pre, t_b, inv_freq, sign=1.0)
    kr_post_avg = 0.5 * (kr_a_rot + kr_b_rot)
    amp_post_pi = float(kr_post_avg.norm().item())

    # Pre-RoPE Gaussian damped merge: amplitude = exp(-0.5 * (pi/2)^2 * 1^2) = exp(-pi^2/8) ~= 0.2912 > 0
    merger = ComplexPhaseElasticMerger(ElasticMergeConfig(rope_dim=d_r, sink_tokens=64))
    ok, merged, _ = merger.try_merge(
        ElasticSlot(k_nope=k_nope, k_rope_pre=k_r_pre, v=v, t_eff=t_a),
        ElasticSlot(k_nope=k_nope, k_rope_pre=k_r_pre, v=v, t_eff=t_b),
    )
    assert ok and merged is not None and merged.k_rope_eff is not None
    amp_pre_pi = float(merged.k_rope_eff.norm().item())
    expected_amp_pi = math.exp(-0.5 * sigma_t2 * 1.0)

    assert amp_post_pi < 1e-12, f"Expected near-zero post-RoPE amplitude at dt=pi, got {amp_post_pi}"
    assert abs(amp_pre_pi - expected_amp_pi) < 1e-12
    assert amp_pre_pi > 0.25

    # Beyond pi (omega_0 * dt = 1.5 * pi): Post-RoPE flips SIGN (negative dot product with R(t_mid) k_pre!),
    # while Pre-RoPE Gaussian damping stays strictly positive!
    t_b2 = 100.0 + 1.5 * math.pi
    t_mid2 = 0.5 * (t_a + t_b2)
    ref_dir2 = rotate_rope_1d_fp64(k_r_pre, t_mid2, inv_freq, sign=1.0)
    kr_post_avg2 = 0.5 * (
        rotate_rope_1d_fp64(k_r_pre, t_a, inv_freq, sign=1.0)
        + rotate_rope_1d_fp64(k_r_pre, t_b2, inv_freq, sign=1.0)
    )
    ok2, merged2, _ = merger.try_merge(
        ElasticSlot(k_nope=k_nope, k_rope_pre=k_r_pre, v=v, t_eff=t_a),
        ElasticSlot(k_nope=k_nope, k_rope_pre=k_r_pre, v=v, t_eff=t_b2),
    )
    assert ok2 and merged2 is not None and merged2.k_rope_eff is not None
    align_post_1p5pi = float((kr_post_avg2 * ref_dir2).sum().item())
    align_pre_1p5pi = float((merged2.k_rope_eff * ref_dir2).sum().item())
    assert align_post_1p5pi < -0.5, f"Expected negative sign flip in post-RoPE, got {align_post_1p5pi}"
    assert align_pre_1p5pi > 0.0, f"Expected strictly positive Pre-RoPE damping, got {align_pre_1p5pi}"

    # Full-spectrum comparison at dt = pi across all 32 planes
    k_full_pre = F.normalize(torch.randn((d_r,), dtype=torch.float64), dim=-1)
    env_full = gaussian_spectral_damping(sigma_t2, inv_freq, dtype=torch.float64)
    assert float(env_full.min().item()) > 0.0 and float(env_full.max().item()) <= 1.0

    # Verify FP64 phase wrap vs naive FP32 angle at T = 262,144.375
    t_long = 262_144.375
    rot_fp64 = rotate_rope_1d_fp64(k_full_pre, t_long, inv_freq, sign=1.0)
    # Inverse rotation must recover k_full_pre to < 1e-14 in FP64
    rec_fp64 = rotate_rope_1d_fp64(rot_fp64, t_long, inv_freq, sign=-1.0)
    fp64_cycle_err = float((rec_fp64 - k_full_pre).abs().max().item())
    assert fp64_cycle_err < 1e-14

    # Naive FP32 angle computation at T = 262,144.375 loses fractional precision
    angles_fp32_naive = torch.tensor(t_long, dtype=torch.float32) * inv_freq.float()
    angles_fp64_exact = torch.remainder(t_long * inv_freq, 2.0 * math.pi)
    fp32_phase_drift_rad = float(
        (torch.cos(angles_fp32_naive.double()) - torch.cos(angles_fp64_exact)).abs().max().item()
    )
    assert fp32_phase_drift_rad > 1e-3, f"Expected visible FP32 phase drift at T=262K, got {fp32_phase_drift_rad}"

    return {
        "amp_post_rope_at_pi": amp_post_pi,
        "amp_pre_rope_damped_at_pi": round(amp_pre_pi, 6),
        "align_post_rope_at_1p5pi": round(align_post_1p5pi, 6),
        "align_pre_rope_at_1p5pi": round(align_pre_1p5pi, 6),
        "fp64_cycle_err_at_262k": fp64_cycle_err,
        "naive_fp32_cos_drift_at_262k": round(fp32_phase_drift_rad, 6),
    }


def test_sys7_page_bpw_and_snr() -> dict[str, Any]:
    """Verify exact 2.25 bpw (7A), 2.88 bpw (7B), falsified r=16 > INT4, and SNR >= 28 dB for 7B."""
    report = page_bpw_report(block_size=64, head_dim=256, num_kv_heads=4, group_size=64, rank_7b=4)
    assert report["certifications"]["7a_is_exact_2_25_bpw"]
    assert report["certifications"]["7a_is_960_bytes_per_tok"]
    assert report["certifications"]["7b_is_2_88_bpw"]
    assert report["certifications"]["7b_is_1042_bytes_per_tok_aligned128"]
    assert report["certifications"]["r16_worse_than_int4"]
    assert abs(report["7A"]["bpw_exact"] - 2.25) < 1e-12
    assert abs(report["7B"]["bpw_exact"] - 2.8828125) < 1e-12
    assert report["falsified_r16"]["bpw_exact"] > report["INT4_g64"]["bpw_exact"]

    # Generate correlated 64x256 pages (rank-4 bound modes + low-amplitude isotropic bulk)
    torch.manual_seed(707)
    n_pages = 8
    snr_7a_vals: list[float] = []
    snr_7b_vals: list[float] = []

    for _ in range(n_pages):
        u_true = torch.randn((64, 4))
        w_true = torch.randn((4, 256))
        s_vals = torch.tensor([4.2, 2.8, 1.9, 1.1])
        signal = (u_true * s_vals.unsqueeze(0)) @ w_true
        noise = torch.randn((64, 256)) * (0.055 * float(signal.std().item()))
        v_page = signal + noise

        r7a = compress_page_7a_e8p(v_page)
        rec_7a = decompress_page_7a_e8p(r7a)
        assert abs(r7a.bpw - 2.25) < 1e-12
        assert r7a.svd_count == 0
        mse_rec_7a = float((v_page - rec_7a).pow(2).mean().item())
        assert abs(mse_rec_7a - r7a.mse) < 1e-6

        r7b = compress_page_7b_svd4_e8p(v_page, rank=4, n_subspace_iters=2)
        rec_7b = decompress_page_7b_svd4_e8p(r7b)
        assert abs(r7b.bpw - 2.8828125) < 1e-12
        assert abs(round(r7b.bpw, 2) - 2.88) < 1e-12
        mse_rec_7b = float((v_page - rec_7b).pow(2).mean().item())
        assert abs(mse_rec_7b - r7b.mse) < 1e-6
        assert r7b.snr_db >= 28.0, f"7B SNR={r7b.snr_db:.2f} dB < 28.0 dB"

        snr_7a_vals.append(r7a.snr_db)
        snr_7b_vals.append(r7b.snr_db)

    # Multi-head [NH=4, BS=64, D=256] smoke test
    v_mh = torch.stack(
        [
            (torch.randn((64, 4)) * torch.tensor([4.0, 2.5, 1.7, 1.0])) @ torch.randn((4, 256))
            + 0.05 * torch.randn((64, 256))
            for _ in range(4)
        ],
        dim=0,
    )
    r7a_mh = compress_page_7a_e8p(v_mh)
    r7b_mh = compress_page_7b_svd4_e8p(v_mh)
    assert decompress_page_7a_e8p(r7a_mh).shape == (4, 64, 256)
    assert decompress_page_7b_svd4_e8p(r7b_mh).shape == (4, 64, 256)
    assert abs(r7a_mh.bpw - 2.25) < 1e-12
    assert abs(round(r7b_mh.bpw, 2) - 2.88) < 1e-12
    assert r7b_mh.snr_db >= 28.0

    return {
        "7A_bpw": report["7A"]["bpw_exact"],
        "7A_bytes_per_tok": report["7A"]["bytes_per_tok_layer_aligned128"],
        "7A_mean_snr_db": round(sum(snr_7a_vals) / len(snr_7a_vals), 2),
        "7B_bpw_exact": report["7B"]["bpw_exact"],
        "7B_bytes_per_tok_aligned128": report["7B"]["bytes_per_tok_layer_aligned128"],
        "7B_mean_snr_db": round(sum(snr_7b_vals) / len(snr_7b_vals), 2),
        "7B_min_snr_db": round(min(snr_7b_vals), 2),
        "7B_multihead_snr_db": round(r7b_mh.snr_db, 2),
        "falsified_r16_bpw": report["falsified_r16"]["bpw_exact"],
    }


def test_falsificacion_cli_cpu_quick_smoke() -> dict[str, Any]:
    """Run scripts/eval_kv_soliton_falsificacion.py --device cpu --quick and assert rc=0 & all PASS."""
    script = ROOT / "scripts" / "eval_kv_soliton_falsificacion.py"
    assert script.is_file(), f"Missing script: {script}"

    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "falsificacion_quick.json"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, str(script), "--device", "cpu", "--quick", "--out", str(out_json)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Falsification CLI failed with rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert out_json.is_file(), "JSON output report was not written"
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["overall_status"] == "PASS", f"Expected overall PASS, got {data['overall_status']}"
        for key in (
            "prueba1_niah_multikv",
            "prueba2_niah_reassign",
            "prueba3_cwe_fwe_rad",
            "prueba4_3d_mrope_pesq",
            "prueba5_page_svd_e8p",
        ):
            assert data[key]["status"] == "PASS", f"{key} failed: {data[key]}"

        return {
            "cli_rc": proc.returncode,
            "overall_status": data["overall_status"],
            "cli_elapsed_s": data["elapsed_s"],
            "p2_hallucinated_merges": data["prueba2_niah_reassign"]["hallucinated_merges_sys5"],
            "p3_gain_pts": data["prueba3_cwe_fwe_rad"]["gain_over_pure_eviction_pts"],
            "p4_phase_reduction_x": data["prueba4_3d_mrope_pesq"]["phase_error_reduction_x"],
            "p5_7b_snr_db": data["prueba5_page_svd_e8p"]["7B_mean_snr_db"],
        }


ALL_TESTS = [
    ("test_sys5_exact_identity_dt0", test_sys5_exact_identity_dt0),
    ("test_sys5_quadruple_guard_blocking", test_sys5_quadruple_guard_blocking),
    ("test_sys5_prerope_damping_vs_postrope", test_sys5_prerope_damping_vs_postrope),
    ("test_sys7_page_bpw_and_snr", test_sys7_page_bpw_and_snr),
    ("test_falsificacion_cli_cpu_quick_smoke", test_falsificacion_cli_cpu_quick_smoke),
]


def main() -> int:
    total = len(ALL_TESTS)
    print("@@TP pasos=unit_tests", flush=True)
    print(f'@@TP fase=unit_tests tope=180 detalle="Ejecutando {total} suites System #5 + #7 en CPU"', flush=True)
    print(f'@@TP hecho=0 total={total} unidad=casos detalle="Inicio"', flush=True)

    passed = 0
    failed = 0
    summary: dict[str, Any] = {}

    for idx, (name, fn) in enumerate(ALL_TESTS, start=1):
        t0 = time.perf_counter()
        try:
            metrics = fn()
            dt = time.perf_counter() - t0
            passed += 1
            summary[name] = {"status": "ok", "elapsed_s": round(dt, 3), "metrics": metrics}
            print(
                f'@@TP hecho={idx} total={total} unidad=casos detalle="ok {name} ({dt:.2f}s)"',
                flush=True,
            )
            print(f'@@TP resultado="ok {name}: {json.dumps(metrics, ensure_ascii=False)}"', flush=True)
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            failed += 1
            summary[name] = {"status": "MAL", "elapsed_s": round(dt, 3), "error": str(exc)}
            print(
                f'@@TP hecho={idx} total={total} unidad=casos detalle="MAL {name} ({dt:.2f}s)"',
                flush=True,
            )
            print(f'@@TP resultado="MAL {name}: {exc}"', flush=True)
            traceback.print_exc()

    print("\n=== KV_ELASTIC_AND_PAGE_SVD_TEST_SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if failed > 0:
        print(f'@@TP resultado="MAL {passed}/{total} casos pasaron ({failed} fallaron)"', flush=True)
        return 1
    print(f'@@TP resultado="ok {passed}/{total} casos System #5 + #7 + falsificacion pasaron en CPU"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
