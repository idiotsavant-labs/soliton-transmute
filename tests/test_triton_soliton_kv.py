"""Verification suite for Triton Solitonic KV kernels, SK30 Virtual Group g30+1, and RULER/NIAH Harness.

Covers:
  1. CPU parity tests (``Δ_max < 1e-5``) for:
     - ``triton_darboux_lse_fuse`` vs ``SolitonDarbouxCondenser`` and exact 2nd-order cumulant formula
     - ``triton_wy_resonance_score`` vs ``CrossFiberResonanceScorer`` + adversarial silent head
       (``||v|| = 1e-5`` -> ``< 0.10``) vs orthogonal needle (``> 0.85``) + decoupled false-positive check
     - ``triton_elastic_pre_rope_merge_scores`` quadruple guard (0 orthogonal/norm-jump corruptions,
       protected/sink/dt exclusions) + FP64 Pre-RoPE complex phase & Gaussian envelope merge
     - ``sk30_union_with_darboux`` exact online-softmax LSE identity (both nats and base-2 ``sk30_union``)
     - End-to-end ``scripts/eval_kv_ruler_niah_suite.py --quick --device cpu`` execution + ``@@TP`` checks
  2. GPU-conditional Triton ``@triton.jit`` parity tests (``@pytest.mark.skipif(not torch.cuda.is_available(), ...)``)
     ready for Phase 2 verification on GPU 1.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/usuario/proyectos/soliton-transmute")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from soliton_transmute.kv_soliton.darboux_condenser import SolitonDarbouxCondenser
from soliton_transmute.kv_soliton.elastic_merge import (
    compute_effective_rope_key,
    rope_inv_freq_fp64,
)
from soliton_transmute.kv_soliton.gdn_resonance import CrossFiberResonanceScorer
from soliton_transmute.kv_soliton.sk30_virtual_group import (
    append_darboux_to_sk30_buffers,
    pack_condenser_as_sk30_group,
    pack_darboux_as_sk30_group,
    sk30_lse_from_ml,
    sk30_online_softmax_reduce,
    sk30_union_with_darboux,
    split_exact_kv_to_sk30,
)
from soliton_transmute.kv_soliton.triton_soliton_kv import (
    darboux_lse_fuse_ref,
    elastic_pre_rope_merge_pairs_fp64,
    elastic_pre_rope_merge_scores_ref,
    triton_darboux_lse_fuse,
    triton_elastic_pre_rope_merge_scores,
    triton_wy_resonance_score,
    wy_resonance_score_ref,
)


# =============================================================================
# 1. CPU Tests — Exact Parity & Falsification Invariants
# =============================================================================


def test_darboux_lse_fuse_cpu_parity_with_condenser() -> None:
    """Verify triton_darboux_lse_fuse matches SolitonDarbouxCondenser & scalar cumulant (< 1e-5)."""
    torch.manual_seed(101)
    bsz, h_q, h_kv = 3, 24, 4
    d_rope, d_nope, d_v = 64, 192, 256
    d_h = d_rope + d_nope

    condenser = SolitonDarbouxCondenser(
        num_kv_heads=h_kv,
        d_rope=d_rope,
        d_nope=d_nope,
        d_v=d_v,
        w_local=0,
        b_sol=0,
        eta=0.9995,
        tau_max_lse_gap=12.0,
        device="cpu",
    )
    k_nope_ev = torch.randn(180, h_kv, d_nope) * 0.6 + 0.2
    k_rope_ev = torch.randn(180, h_kv, d_rope) * 0.5
    v_ev = torch.randn(180, h_kv, d_v)
    condenser.absorb_evicted_tokens(k_nope_ev[:90], v_ev[:90], k_rope=k_rope_ev[:90])
    condenser.absorb_evicted_tokens(k_nope_ev[90:], v_ev[90:], k_rope=k_rope_ev[90:])

    q_nope = torch.randn(bsz, h_q, d_nope) * 0.5
    q_rope = torch.randn(bsz, h_q, d_rope) * 0.5
    o_exact = torch.randn(bsz, h_q, d_v)
    lse_exact = torch.randn(bsz, h_q) * 2.0 + 4.0

    # Extract exact condenser statistics
    n_s = condenser.n_norm.clamp_min(1e-8)
    mu_k = condenser.k_sum / n_s.unsqueeze(-1)
    var_k_diag = (condenser.k_sq_sum / n_s.unsqueeze(-1) - mu_k * mu_k).clamp_min(0.0)
    var_r = (condenser.k_rope_sq_sum / n_s).clamp_min(0.0)

    o_ref, lse_ref = condenser.merge_with_exact_lse(q_rope, q_nope, o_exact, lse_exact, return_lse=True)
    v_rad_ref, lse_rad_ref, _ = condenser.compute_radiation_summary(q_rope, q_nope)

    det = triton_darboux_lse_fuse(
        q_nope=q_nope,
        q_rope=q_rope,
        o_exact=o_exact,
        lse_exact=lse_exact,
        M_rad=condenser.M_rad,
        z_rad=condenser.z_rad,
        mu_k=mu_k,
        sigma_k2=var_k_diag,
        n_rad=condenser.N_true.float(),
        d_h=d_h,
        var_rope=var_r,
        tau_max_lse_gap=12.0,
        return_details=True,
    )
    assert isinstance(det, dict)
    assert float((det["output"] - o_ref).abs().max().item()) < 1e-5
    assert float((det["v_rad"] - v_rad_ref).abs().max().item()) < 1e-5
    assert float((det["lse_rad"] - lse_rad_ref).abs().max().item()) < 1e-5
    assert float((det["lse_total"] - lse_ref).abs().max().item()) < 1e-5

    # Scalar sigma_k2 [H_kv] exact formula check:
    # lse_rad = log(n_rad) + <q_nope, mu_k>/sqrt(d_h) + (sigma_k2/(2*d_h))*(||q_nope||^2 + 0.5*||q_rope||^2)
    sigma_scalar = torch.tensor([0.25, 0.40, 0.15, 0.55], dtype=torch.float32)
    det_s = triton_darboux_lse_fuse(
        q_nope=q_nope,
        q_rope=q_rope,
        o_exact=o_exact,
        lse_exact=lse_exact,
        M_rad=condenser.M_rad,
        z_rad=condenser.z_rad,
        mu_k=mu_k,
        sigma_k2=sigma_scalar,
        n_rad=condenser.N_true.float(),
        d_h=d_h,
        max_var_term=100.0,
        tau_max_lse_gap=None,
        return_details=True,
    )
    assert isinstance(det_s, dict)
    g_rep = h_q // h_kv
    mu_e = mu_k.repeat_interleave(g_rep, dim=0).unsqueeze(0)
    sig_e = sigma_scalar.repeat_interleave(g_rep, dim=0).unsqueeze(0)
    n_e = condenser.N_true.float().repeat_interleave(g_rep, dim=0).unsqueeze(0)
    expected_lse_rad = (
        torch.log(n_e)
        + (q_nope * mu_e).sum(dim=-1) / math.sqrt(float(d_h))
        + (sig_e / (2.0 * float(d_h))) * ((q_nope ** 2).sum(dim=-1) + 0.5 * (q_rope ** 2).sum(dim=-1))
    )
    assert float((det_s["lse_rad"] - expected_lse_rad).abs().max().item()) < 1e-5

    # Edge cases: empty radiation -> returns o_exact identically; empty exact -> returns v_rad identically
    o_no_rad = triton_darboux_lse_fuse(
        q_nope, q_rope, o_exact, lse_exact,
        condenser.M_rad, condenser.z_rad, mu_k, sigma_scalar,
        torch.zeros_like(sigma_scalar), d_h,
    )
    assert isinstance(o_no_rad, torch.Tensor)
    assert float((o_no_rad - o_exact).abs().max().item()) == 0.0

    o_only_rad = triton_darboux_lse_fuse(
        q_nope, q_rope, o_exact, torch.full_like(lse_exact, float("-inf")),
        condenser.M_rad, condenser.z_rad, mu_k, var_k_diag,
        condenser.N_true.float(), d_h, var_rope=var_r,
    )
    assert isinstance(o_only_rad, torch.Tensor)
    assert float((o_only_rad - v_rad_ref).abs().max().item()) < 1e-5


def test_wy_resonance_score_cpu_parity_and_adversarial_silent_head() -> None:
    """Verify exact parity (< 1e-5), silent V head (< 0.10), needle (> 0.85), and per-head order."""
    torch.manual_seed(202)
    bsz, hv, hkv, clen, d_v = 2, 48, 4, 24, 128

    v = torch.randn(bsz, hv, clen, d_v)
    v_pred = torch.randn(bsz, hv, clen, d_v) * 0.5
    beta = torch.rand(bsz, hv, clen) * 1.9 + 0.05
    alpha = torch.rand(bsz, hv, clen) * 0.9 + 0.08
    u_chunk = beta.unsqueeze(-1) * (v - v_pred)

    # 1. Exact parity with CrossFiberResonanceScorer when beta_norm=1.0
    scorer = CrossFiberResonanceScorer(num_gdn_v_heads=hv, num_fa_kv_heads=hkv, beta_norm=1.0)
    ref_scorer = scorer.compute_wy_chunk_resonance(
        v=v, v_pred=None, beta=beta, alpha=alpha, u_chunk=u_chunk, output_dtype=torch.float32
    )
    assert isinstance(ref_scorer, torch.Tensor)
    out_bn1 = triton_wy_resonance_score(
        u_chunk, v, beta, alpha, num_fa_kv_heads=hkv, beta_norm=1.0, output_dtype=torch.float32
    )
    assert float((out_bn1 - ref_scorer).abs().max().item()) < 1e-5

    # 2. Exact parity with default beta_norm=2.0 (clamp(beta/2, 0, 1) * Delta_hat)
    out_bn2 = triton_wy_resonance_score(u_chunk, v, beta, alpha, num_fa_kv_heads=hkv)
    ref_bn2 = wy_resonance_score_ref(u_chunk, v, beta, alpha, num_fa_kv_heads=hkv)
    assert float((out_bn2 - ref_bn2).abs().max().item()) < 1e-6

    # 3. Adversarial silent V head: ||v|| = 1e-5, ||v_pred|| = 1.0, beta = 0.01, alpha = 1.0
    v_silent = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1) * 1e-5
    vp_silent = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1) * 1.0
    beta_silent = torch.full((1, hv, 1), 0.01)
    alpha_silent = torch.ones((1, hv, 1))
    u_silent = beta_silent.unsqueeze(-1) * (v_silent - vp_silent)

    # Confirm naive ratio explodes > 1e4 while bounded symmetric triangular score stays < 0.10
    naive_ratio = float(((v_silent - vp_silent).norm(dim=-1) / (v_silent.norm(dim=-1) + 1e-6)).max().item())
    assert naive_ratio > 1e4
    score_silent = triton_wy_resonance_score(u_silent, v_silent, beta_silent, alpha_silent)
    assert float(score_silent.max().item()) < 0.10, f"Silent head score {score_silent.max().item():.4f} >= 0.10"

    # 4. High-surprise orthogonal needle: ||v|| = 1.0, v_pred = 0, beta = 1.8, alpha = 1.0
    v_needle = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1) * 1.0
    beta_needle = torch.full((1, hv, 1), 1.8)
    alpha_needle = torch.ones((1, hv, 1))
    u_needle = beta_needle.unsqueeze(-1) * v_needle  # v_pred == 0 -> delta == v -> Delta_hat == 1.0
    score_needle = triton_wy_resonance_score(u_needle, v_needle, beta_needle, alpha_needle)
    assert float(score_needle.min().item()) > 0.85, f"Needle score {score_needle.min().item():.4f} <= 0.85"

    # 5. Per-head product BEFORE 48->4 reduction prevents decoupled false positives
    v_dec = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    u_dec = torch.zeros_like(v_dec)
    b_dec = torch.zeros((1, hv, 1))
    # Even heads: beta=1.8, delta=0; Odd heads: beta=0.01, delta=v (Delta_hat=1)
    b_dec[:, 0::2, :] = 1.8
    b_dec[:, 1::2, :] = 0.01
    u_dec[:, 1::2, :, :] = 0.01 * v_dec[:, 1::2, :, :]
    score_dec = triton_wy_resonance_score(u_dec, v_dec, b_dec, torch.ones((1, hv, 1)))
    assert float(score_dec.max().item()) < 0.05


def test_elastic_pre_rope_merge_scores_quadruple_guard_and_fp64_merge() -> None:
    """Verify quadruple guard (0 orthogonal/norm corruptions, protected/sink/dt guards) + FP64 merge."""
    torch.manual_seed(303)
    d_nope, d_rope, d_v = 192, 64, 256

    # Build 12 slots covering every guard condition:
    # (0, 1): Orthogonal values, identical k_nope -> MUST REJECT (Guard 2 cos_v)
    # (2, 3): Collinear values with norm ratio 2.5 outside [0.8, 1.25] -> MUST REJECT (Guard 2 norm)
    # (4, 5): Compatible k & v, but |dt| = 5000 > 4096 -> MUST REJECT (Guard 3 dt)
    # (6, 7): Identical k & v, but slot 6 has is_protected=True (3D MRoPE) -> MUST REJECT (Guard 4)
    # (8, 9): Identical k & v, but slot 8 is inside sink_tokens < 64 -> MUST REJECT (Guard 4)
    # (10, 11): Compatible redundant pair (cos_k=1, cos_v~0.999, ratio=1.05, dt=16) -> MUST ACCEPT
    k_base = F.normalize(torch.randn(6, d_nope), dim=-1) * math.sqrt(float(d_nope))
    kr_base = F.normalize(torch.randn(6, d_rope), dim=-1) * math.sqrt(float(d_rope))
    v_base = F.normalize(torch.randn(6, d_v), dim=-1) * 10.0

    # Strictly orthogonal value for slot 1
    v1_raw = torch.randn(d_v)
    v1_orth = F.normalize(v1_raw - (v1_raw @ v_base[0] / (v_base[0] @ v_base[0])) * v_base[0], dim=-1) * 10.0

    k_nope = torch.stack(
        [
            k_base[0], k_base[0],
            k_base[1], k_base[1],
            k_base[2], k_base[2],
            k_base[3], k_base[3],
            k_base[4], k_base[4],
            k_base[5], k_base[5],
        ],
        dim=0,
    )
    k_rope_pre = torch.stack(
        [kr_base[i // 2] for i in range(12)],
        dim=0,
    )
    v = torch.stack(
        [
            v_base[0], v1_orth,            # Orthogonal!
            v_base[1], v_base[1] * 2.5,    # Norm ratio 2.5 > 1.25!
            v_base[2], v_base[2],          # Too far in time!
            v_base[3], v_base[3],          # Protected (3D MRoPE)!
            v_base[4], v_base[4],          # Sink token (pos=12 < 64)!
            v_base[5], v_base[5] * 1.05,   # Valid redundant pair!
        ],
        dim=0,
    )
    positions = torch.tensor(
        [200.0, 220.0, 300.0, 320.0, 400.0, 5400.0, 600.0, 610.0, 12.0, 80.0, 900.0, 916.0],
        dtype=torch.float64,
    )
    is_protected = torch.tensor(
        [False, False, False, False, False, False, True, False, False, False, False, False],
        dtype=torch.bool,
    )

    out = triton_elastic_pre_rope_merge_scores(
        k_nope=k_nope,
        v=v,
        positions=positions,
        is_protected=is_protected,
        k_rope_pre=k_rope_pre,
    )
    valid = out["valid_mask"]
    # Zero illegal merges on pairs (0,1), (2,3), (4,5), (6,7), (8,9)
    for a in (0, 2, 4, 6, 8):
        assert not bool(valid[a, a + 1].item()), f"Pair ({a}, {a + 1}) should have been rejected!"
        assert not bool(valid[a + 1, a].item())
    # Compatible pair (10, 11) MUST be accepted
    assert bool(valid[10, 11].item()) and bool(valid[11, 10].item())
    assert int(out["best_partner"][10].item()) == 11
    assert int(out["best_partner"][11].item()) == 10

    merged = out["merged"]
    assert merged["num_merges"] == 1
    assert merged["merged_pairs"] == [(10, 11)]
    assert merged["k_nope"].shape[0] == 11  # 12 slots -> 11 after 1 merge
    assert abs(float(merged["weights"][0].item()) - 2.0) < 1e-12
    assert abs(float(merged["positions"][0].item()) - 908.0) < 1e-12
    assert abs(float(merged["sigma_t2"][0].item()) - 64.0) < 1e-12  # ((8^2 + 8^2)/2) = 64

    # Exact softmax conservation check at dt=0 for merged identical pair with +log(w)
    inv_freq = rope_inv_freq_fp64(d_rope, 10_000_000.0)
    pos_same = torch.tensor([1000.0, 1000.0, 1200.0], dtype=torch.float64)
    kn_3 = torch.stack([k_base[5], k_base[5], k_base[0]], dim=0)
    kr_3 = torch.stack([kr_base[5], kr_base[5], kr_base[0]], dim=0)
    v_3 = torch.stack([v_base[5], v_base[5], v_base[0]], dim=0)
    prot_3 = torch.zeros(3, dtype=torch.bool)
    res_3 = triton_elastic_pre_rope_merge_scores(kn_3, v_3, pos_same, prot_3, k_rope_pre=kr_3)
    m3 = res_3["merged"]
    assert m3["num_merges"] == 1

    qn = torch.randn(d_nope) * 0.5
    qr = torch.randn(d_rope) * 0.5
    scale = 1.0 / math.sqrt(float(d_nope + d_rope))
    kr_unm = torch.stack([compute_effective_rope_key(kr_3[i], float(pos_same[i]), 0.0, inv_freq) for i in range(3)])
    o_unmerged = torch.softmax((qr @ kr_unm.T + qn @ kn_3.T) * scale, dim=-1) @ v_3
    o_merged = (
        torch.softmax(
            (qr @ m3["k_rope_eff"].T + qn @ m3["k_nope"].T) * scale + m3["log_weights"].float(),
            dim=-1,
        )
        @ m3["v"]
    )
    assert float((o_merged - o_unmerged).abs().max().item()) < 1e-5


def test_sk30_union_with_darboux_exact_lse_identity() -> None:
    """Verify sk30_union_with_darboux matches exact LSE fusion (< 1e-5) in both nats & log2 modes."""
    torch.manual_seed(404)
    bsz, h_q, h_kv = 2, 16, 4
    d_rope, d_nope, d_v = 64, 192, 256
    d_h = d_rope + d_nope
    t_exact = 96
    scale = 1.0 / math.sqrt(float(d_h))

    q_rope = torch.randn(bsz, h_q, d_rope) * 0.5
    q_nope = torch.randn(bsz, h_q, d_nope) * 0.5
    q_full = torch.cat([q_rope, q_nope], dim=-1)

    k_exact = torch.randn(t_exact, h_kv, d_h) * 0.5
    v_exact = torch.randn(t_exact, h_kv, d_v)

    # Condenser radiation summary
    condenser = SolitonDarbouxCondenser(
        num_kv_heads=h_kv, d_rope=d_rope, d_nope=d_nope, d_v=d_v, w_local=0, b_sol=0, eta=1.0, tau_max_lse_gap=None
    )
    condenser.absorb_evicted_tokens(
        torch.randn(128, h_kv, d_nope) * 0.4,
        torch.randn(128, h_kv, d_v),
        k_rope=torch.randn(128, h_kv, d_rope) * 0.4,
    )
    v_rad, lse_rad, _ = condenser.compute_radiation_summary(q_rope, q_nope)

    # Ground-truth single-pass exact attention + LSE fusion
    g_rep = h_q // h_kv
    qf_g = q_full.view(bsz, h_kv, g_rep, d_h)
    logits_ex = torch.einsum("bhgd,thd->bhgt", qf_g, k_exact) * scale
    lse_ex = torch.logsumexp(logits_ex, dim=-1).reshape(bsz, h_q)
    o_ex = torch.einsum("bhgt,thv->bhgv", torch.softmax(logits_ex, dim=-1), v_exact).reshape(bsz, h_q, d_v)
    o_ref, lse_ref = condenser.merge_with_exact_lse(q_rope, q_nope, o_ex, lse_ex, return_lse=True)

    # Test BOTH mp_in_log2=False (nats) and mp_in_log2=True (sk30_decode_1pasada.cu base-2)
    for mp_in_log2 in (False, True):
        op30, mp30, lp30 = split_exact_kv_to_sk30(
            q_full, k_exact, v_exact, num_groups=8, scale=scale, mp_in_log2=mp_in_log2
        )
        # Verify pack_darboux_as_sk30_group and append_darboux_to_sk30_buffers shapes
        op_r, mp_r, lp_r = pack_darboux_as_sk30_group(v_rad, lse_rad, mp_in_log2=mp_in_log2)
        assert op_r.shape == (1, bsz, h_q, d_v)
        assert mp_r.shape == (1, bsz, h_q)
        assert lp_r.shape == (1, bsz, h_q)

        op_c, mp_c, lp_c = pack_condenser_as_sk30_group(condenser, q_rope, q_nope, mp_in_log2=mp_in_log2)
        assert float((op_c - op_r).abs().max().item()) == 0.0
        assert float((mp_c - mp_r).abs().max().item()) == 0.0
        assert float((lp_c - lp_r).abs().max().item()) == 0.0

        op31, mp31, lp31 = append_darboux_to_sk30_buffers(op30, mp30, lp30, v_rad, lse_rad, mp_in_log2=mp_in_log2)
        assert op31.shape[0] == 9

        o_sk30, m_new, l_new = sk30_union_with_darboux(
            op30, mp30, lp30, v_rad, lse_rad, mp_in_log2=mp_in_log2, return_stats=True
        )
        lse_sk30 = sk30_lse_from_ml(m_new, l_new, mp_in_log2=mp_in_log2)

        assert float((o_sk30 - o_ref).abs().max().item()) < 1e-5
        assert float((lse_sk30 - lse_ref).abs().max().item()) < 1e-5

        # Empty radiation -> exact identity with exact groups only
        o_no_rad = sk30_union_with_darboux(
            op30, mp30, lp30, v_rad, torch.full_like(lse_rad, float("-inf")), mp_in_log2=mp_in_log2
        )
        assert isinstance(o_no_rad, torch.Tensor)
        assert float((o_no_rad - o_ex).abs().max().item()) < 1e-5

        # Empty exact groups -> exact return of o_rad
        o_only_rad = sk30_union_with_darboux(
            torch.zeros_like(op30),
            torch.full_like(mp30, float("-inf")),
            torch.zeros_like(lp30),
            v_rad,
            lse_rad,
            mp_in_log2=mp_in_log2,
        )
        assert isinstance(o_only_rad, torch.Tensor)
        assert float((o_only_rad - v_rad).abs().max().item()) < 1e-6


def test_eval_kv_ruler_niah_suite_quick_cpu(tmp_path: Path) -> None:
    """Execute full RULER/NIAH falsification harness in --quick --device cpu mode."""
    out_json = tmp_path / "ruler_niah_quick.json"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_kv_ruler_niah_suite.py"),
        "--device",
        "cpu",
        "--quick",
        "--out",
        str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Suite failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "@@TP hecho=6 total=6 unidad=pruebas" in proc.stdout
    assert out_json.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    for bench in ("ruler_vt", "ruler_cwe", "ruler_fwe", "niah_multikv", "niah_reassign", "mrope_3d"):
        assert report[bench]["status"] == "PASS", f"Benchmark {bench} failed: {report[bench]}"
    assert report["niah_reassign"]["adversarial_corruptions"] == 0
    assert report["mrope_3d"]["illegal_3d_merges"] == 0


# =============================================================================
# 2. GPU-Conditional Triton Parity Tests (Ready for Phase 2 GPU 1 Verification)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_gpu_darboux_lse_fuse_parity() -> None:
    """Verify Triton GPU _darboux_lse_fuse_kernel matches exact PyTorch FP32 reference (< 1e-5)."""
    torch.manual_seed(501)
    dev = torch.device("cuda")
    bsz, h_q, h_kv = 4, 24, 4
    d_rope, d_nope, d_v, d_phi = 64, 192, 256, 256
    d_h = d_rope + d_nope

    q_nope = (torch.randn(bsz, h_q, d_nope, device=dev) * 0.5).contiguous()
    q_rope = (torch.randn(bsz, h_q, d_rope, device=dev) * 0.5).contiguous()
    o_exact = torch.randn(bsz, h_q, d_v, device=dev)
    lse_exact = torch.randn(bsz, h_q, device=dev) * 2.0 + 3.0
    m_rad = torch.randn(h_kv, d_v, d_phi, device=dev)
    z_rad = torch.rand(h_kv, d_phi, device=dev) + 0.5
    mu_k = torch.randn(h_kv, d_nope, device=dev) * 0.3
    n_rad = torch.tensor([512.0, 1024.0, 2048.0, 0.0], device=dev)

    # Scalar sigma_k2
    sigma_s = torch.tensor([0.2, 0.35, 0.5, 0.1], device=dev)
    got_s = triton_darboux_lse_fuse(
        q_nope, q_rope, o_exact, lse_exact, m_rad, z_rad, mu_k, sigma_s, n_rad, d_h, return_details=True
    )
    ref_s = darboux_lse_fuse_ref(
        q_nope, q_rope, o_exact, lse_exact, m_rad, z_rad, mu_k, sigma_s, n_rad, d_h, return_details=True
    )
    assert isinstance(got_s, dict) and isinstance(ref_s, dict)
    for key in ("output", "v_rad", "lse_total"):
        assert float((got_s[key] - ref_s[key]).abs().max().item()) < 1e-5

    # Diagonal sigma_k2
    sigma_d = torch.rand(h_kv, d_nope, device=dev) * 0.5
    var_r = torch.rand(h_kv, device=dev) * 0.4
    got_d = triton_darboux_lse_fuse(
        q_nope, q_rope, o_exact, lse_exact, m_rad, z_rad, mu_k, sigma_d, n_rad, d_h,
        var_rope=var_r, return_details=True,
    )
    ref_d = darboux_lse_fuse_ref(
        q_nope, q_rope, o_exact, lse_exact, m_rad, z_rad, mu_k, sigma_d, n_rad, d_h,
        var_rope=var_r, return_details=True,
    )
    assert isinstance(got_d, dict) and isinstance(ref_d, dict)
    for key in ("output", "v_rad", "lse_total"):
        assert float((got_d[key] - ref_d[key]).abs().max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_gpu_wy_resonance_score_parity() -> None:
    """Verify Triton GPU _wy_resonance_fused_kernel matches exact PyTorch reference (< 1e-5)."""
    torch.manual_seed(502)
    dev = torch.device("cuda")
    bsz, hv, hkv, clen, d_v = 2, 48, 4, 64, 128

    v = torch.randn(bsz, hv, clen, d_v, device=dev)
    v_pred = torch.randn(bsz, hv, clen, d_v, device=dev) * 0.4
    beta = torch.rand(bsz, hv, clen, device=dev) * 1.9 + 0.05
    alpha = torch.rand(bsz, hv, clen, device=dev) * 0.9 + 0.05
    u_chunk = beta.unsqueeze(-1) * (v - v_pred)

    got = triton_wy_resonance_score(u_chunk, v, beta, alpha, num_fa_kv_heads=hkv)
    ref = wy_resonance_score_ref(u_chunk, v, beta, alpha, num_fa_kv_heads=hkv)
    assert float((got - ref).abs().max().item()) < 1e-5

    # Silent V head immunity on GPU
    v_sil = F.normalize(torch.randn(1, hv, 1, d_v, device=dev), dim=-1) * 1e-5
    vp_sil = F.normalize(torch.randn(1, hv, 1, d_v, device=dev), dim=-1)
    b_sil = torch.full((1, hv, 1), 0.01, device=dev)
    s_sil = triton_wy_resonance_score(b_sil.unsqueeze(-1) * (v_sil - vp_sil), v_sil, b_sil, torch.ones_like(b_sil))
    assert float(s_sil.max().item()) < 0.10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_gpu_elastic_pre_rope_merge_scores_parity() -> None:
    """Verify Triton GPU _elastic_merge_scores_kernel matches PyTorch reference (< 1e-5)."""
    torch.manual_seed(503)
    dev = torch.device("cuda")
    bsz, n_tok, d_nope, d_v = 4, 96, 192, 256

    k_nope = torch.randn(bsz, n_tok, d_nope, device=dev)
    v = torch.randn(bsz, n_tok, d_v, device=dev)
    # Inject duplicate compatible pairs & adversarial orthogonal pairs
    k_nope[:, 20, :] = k_nope[:, 10, :]
    v[:, 20, :] = v[:, 10, :] * 1.05
    k_nope[:, 21, :] = k_nope[:, 11, :]
    v[:, 21, :] = -v[:, 11, :]  # Opposite value -> MUST reject!

    positions = torch.arange(n_tok, dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1) * 10.0 + 100.0
    is_protected = torch.zeros((bsz, n_tok), dtype=torch.bool, device=dev)
    is_protected[:, :4] = True

    got = triton_elastic_pre_rope_merge_scores(k_nope, v, positions, is_protected)
    ref = elastic_pre_rope_merge_scores_ref(k_nope, v, positions, is_protected)

    assert torch.equal(got["valid_mask"], ref["valid_mask"])
    assert torch.equal(got["best_partner"], ref["best_partner"])
    assert float((got["scores"] - ref["scores"]).abs().max().item()) < 1e-5
    assert bool(got["valid_mask"][:, 10, 20].all().item())
    assert not bool(got["valid_mask"][:, 11, 21].any().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_gpu_sk30_union_with_darboux_parity() -> None:
    """Verify Triton GPU _sk30_union_triton_kernel matches exact CPU online softmax (< 1e-5)."""
    torch.manual_seed(504)
    dev = torch.device("cuda")
    g30, bsz, h_q, d_v = 12, 2, 24, 256

    op30_cpu = torch.randn(g30, bsz, h_q, d_v)
    mp30_cpu = torch.randn(g30, bsz, h_q) * 3.0
    lp30_cpu = torch.rand(g30, bsz, h_q) * 8.0 + 0.5
    o_rad_cpu = torch.randn(bsz, h_q, d_v)
    lse_rad_cpu = torch.randn(bsz, h_q) * 3.0 + 2.0

    for mp_in_log2 in (False, True):
        o_cpu, m_cpu, l_cpu = sk30_union_with_darboux(
            op30_cpu, mp30_cpu, lp30_cpu, o_rad_cpu, lse_rad_cpu, mp_in_log2=mp_in_log2, return_stats=True
        )
        o_gpu, m_gpu, l_gpu = sk30_union_with_darboux(
            op30_cpu.to(dev),
            mp30_cpu.to(dev),
            lp30_cpu.to(dev),
            o_rad_cpu.to(dev),
            lse_rad_cpu.to(dev),
            mp_in_log2=mp_in_log2,
            return_stats=True,
        )
        assert float((o_gpu.cpu() - o_cpu).abs().max().item()) < 1e-5
        assert float((m_gpu.cpu() - m_cpu).abs().max().item()) < 1e-5
        assert float((l_gpu.cpu() - l_cpu).abs().max().item()) < 1e-5
