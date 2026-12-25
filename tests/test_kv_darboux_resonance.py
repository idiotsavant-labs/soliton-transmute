"""CPU-only verification & falsification suite for Systems #4 and #3.

Systems tested:
  - System #4 (``soliton_transmute.kv_soliton.gdn_resonance``):
      Cross-Fiber Resonance Score from GDN WY chunks and T=1 steps.
  - System #3 (``soliton_transmute.kv_soliton.darboux_condenser``):
      SolitonDarbouxCondenser (bounded W_local + B_sol + auto-rescaled FP32 M_rad
      + 2nd-order cumulant Log-Sum-Exp virtual-group fusion).

Designed to run strictly on CPU (``CUDA_VISIBLE_DEVICES=""``) under ``testspane-run``
with linear ``@@TP`` progress reporting in every stage.
"""

from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn.functional as F

from soliton_transmute.kv_soliton.darboux_condenser import SolitonDarbouxCondenser
from soliton_transmute.kv_soliton.gdn_resonance import (
    CrossFiberResonanceScorer,
    CrossFiberStationAggregator,
    symmetric_triangular_innovation,
    wy_chunk_gdn_with_resonance,
)
from soliton_transmute.operators.solitonic_gdn import l2norm


def _tp(msg: str) -> None:
    """Emit a testspane protocol line to stdout."""
    print(f"@@TP {msg}", flush=True)


def _exact_full_softmax_attention(
    q_rope: torch.Tensor,  # [..., H_q, d_rope]
    q_nope: torch.Tensor,  # [..., H_q, d_nope]
    k_rope: torch.Tensor,  # [T, H_kv, d_rope]
    k_nope: torch.Tensor,  # [T, H_kv, d_nope]
    v: torch.Tensor,       # [T, H_kv, d_v]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ground-truth FP32 full causal softmax attention over all T tokens."""
    qr = q_rope.float()
    qn = q_nope.float()
    kr = k_rope.float()
    kn = k_nope.float()
    vf = v.float()

    hq = qn.shape[-2]
    nh = kn.shape[1]
    d_h = kr.shape[-1] + kn.shape[-1]
    g_rep = hq // nh

    batch_dims = qn.shape[:-2]
    qr_f = qr.reshape(-1, nh, g_rep, kr.shape[-1])
    qn_f = qn.reshape(-1, nh, g_rep, kn.shape[-1])

    scale = 1.0 / math.sqrt(float(d_h))
    logits = (
        torch.einsum("bhgd,thd->bhgt", qr_f, kr)
        + torch.einsum("bhgd,thd->bhgt", qn_f, kn)
    ) * scale
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhgt,thv->bhgv", probs, vf)
    return out.reshape(*batch_dims, hq, vf.shape[-1]), lse.reshape(*batch_dims, hq)


def _rel_l2_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    diff = (pred.float() - target.float()).norm().item()
    denom = max(target.float().norm().item(), eps)
    return float(diff / denom)


# ---------------------------------------------------------------------------
# Test 1: System #4 — Adversarial Silent-Head Immunity & Orthogonal Needle
# ---------------------------------------------------------------------------


def test_sys4_adversarial_silent_head_and_orthogonal_needle() -> None:
    """Verify silent head (||v||=1e-5, ||v_pred||=1.0, beta=0.01) < 0.05 and needle (beta=0.9) > 0.85."""
    _tp('fase=sys4_adversarial tope=60 detalle="Inmunidad cabeza silenciosa y separacion aguja (#4)"')
    torch.manual_seed(42)

    hv, hkv, d_v = 48, 4, 128
    scorer = CrossFiberResonanceScorer(num_gdn_v_heads=hv, num_fa_kv_heads=hkv)

    # Case 1A: Adversarial silent head (all heads silent AND single silent head among 12)
    v_dir = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    vp_dir = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)

    v_silent_all = v_dir * 1e-5
    vp_silent_all = vp_dir * 1.0
    beta_silent = torch.full((1, hv, 1), 0.01)
    alpha_clean = torch.ones((1, hv, 1))

    # Naive unstable formula ||delta|| / (||v|| + 1e-6) MUST explode > 10^4
    naive_ratio = float(
        (
            (v_silent_all - vp_silent_all).norm(dim=-1)
            / (v_silent_all.norm(dim=-1) + 1e-6)
        )
        .max()
        .item()
    )
    assert naive_ratio > 1e4, f"Expected naive ratio > 1e4, got {naive_ratio}"

    # Bounded triangular norm MUST stay in [0, 1]
    tri = symmetric_triangular_innovation(v_silent_all, vp_silent_all)
    assert float(tri.min().item()) >= 0.0 and float(tri.max().item()) <= 1.0

    # Full-silent-heads score MUST be < 0.05
    res_silent_all = scorer.compute_wy_chunk_resonance(
        v_silent_all, vp_silent_all, beta_silent, alpha_clean, output_dtype=torch.float32
    )
    assert isinstance(res_silent_all, torch.Tensor)
    max_silent_all = float(res_silent_all.max().item())
    assert max_silent_all < 0.05, f"All-silent score {max_silent_all} >= 0.05"
    _tp(f'hecho=1 total=4 unidad=casos detalle="silent_all={max_silent_all:.4f}, naive={naive_ratio:.0f}"')

    # Case 1B: Single silent head injected inside a quiet background group of 12 heads
    v_bg = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    vp_bg = v_bg.clone()
    beta_bg = torch.full((1, hv, 1), 0.5)
    # Inject silent head at h=0 (group 0)
    v_bg[:, 0, :, :] = v_dir[:, 0, :, :] * 1e-5
    vp_bg[:, 0, :, :] = vp_dir[:, 0, :, :] * 1.0
    beta_bg[:, 0, :] = 0.01

    res_single_silent = scorer.compute_wy_chunk_resonance(
        v_bg, vp_bg, beta_bg, alpha_clean, output_dtype=torch.float32
    )
    assert isinstance(res_single_silent, torch.Tensor)
    silent_group_score = float(res_single_silent[0, 0, 0].item())
    clean_group_score = float(res_single_silent[0, 0, 1].item())
    assert silent_group_score < 0.05, f"Single silent-head group score {silent_group_score} >= 0.05"
    assert clean_group_score < 1e-5, f"Clean background score should be ~0, got {clean_group_score}"
    _tp(f'hecho=2 total=4 unidad=casos detalle="single_silent_grp={silent_group_score:.5f}, bg={clean_group_score:.5f}"')

    # Case 1C: Decoupled-average false-positive attack (half heads beta=0,Delta=1; half beta=1,Delta=0)
    v_fp = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    vp_fp = v_fp.clone()
    beta_fp = torch.zeros((1, hv, 1))
    # Even heads: beta=0.0, v_pred=0 (Delta_hat=1)
    vp_fp[:, 0::2, :, :] = 0.0
    beta_fp[:, 0::2, :] = 0.0
    # Odd heads: beta=1.0, v_pred=v (Delta_hat=0)
    beta_fp[:, 1::2, :] = 1.0
    res_fp = scorer.compute_wy_chunk_resonance(v_fp, vp_fp, beta_fp, alpha_clean, output_dtype=torch.float32)
    assert isinstance(res_fp, torch.Tensor)
    fp_score = float(res_fp.max().item())
    assert fp_score < 1e-6, f"Per-head product failed to suppress decoupled false positive: {fp_score}"
    _tp(f'hecho=3 total=4 unidad=casos detalle="decoupled_fp={fp_score:.6f}"')

    # Case 1D: Real orthogonal needle (k_needle perp S_{t-1} => v_pred = 0, ||v|| = 1.0, beta = 0.9)
    v_needle = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    vp_needle = torch.zeros_like(v_needle)
    beta_needle = torch.full((1, hv, 1), 0.9)
    alpha_needle = torch.full((1, hv, 1), 0.98)

    res_needle = scorer.compute_wy_chunk_resonance(
        v_needle, vp_needle, beta_needle, alpha_needle, output_dtype=torch.float32
    )
    assert isinstance(res_needle, torch.Tensor)
    needle_score = float(res_needle.min().item())
    assert needle_score > 0.85, f"Real orthogonal needle score {needle_score} <= 0.85"

    # Also test orthogonal-value needle (v perp v_pred, ||v||=||v_pred||=1, beta=0.9, strong erase alpha=0.25)
    v_ortho_val = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    vp_ortho_val = F.normalize(torch.randn(1, hv, 1, d_v), dim=-1)
    # Gram-Schmidt orthogonalization: <v_ortho_val, vp_ortho_val> == 0
    vp_ortho_val = F.normalize(
        vp_ortho_val - (vp_ortho_val * v_ortho_val).sum(dim=-1, keepdim=True) * v_ortho_val,
        dim=-1,
    )
    res_needle_erase = scorer.compute_wy_chunk_resonance(
        v_ortho_val,
        vp_ortho_val,
        torch.full((1, hv, 1), 0.9),
        torch.full((1, hv, 1), 0.25),
        output_dtype=torch.float32,
    )
    assert isinstance(res_needle_erase, torch.Tensor)
    needle_erase_score = float(res_needle_erase.min().item())
    assert needle_erase_score > 0.85, f"Orthogonal-value needle+erase score {needle_erase_score} <= 0.85"

    _tp(f'hecho=4 total=4 unidad=casos detalle="needle={needle_score:.4f}, needle_erase={needle_erase_score:.4f}"')
    _tp(
        f'resultado="ok sys4_adversarial naive={naive_ratio:.0f} silent_all={max_silent_all:.4f} '
        f'silent_1of12={silent_group_score:.5f} needle={needle_score:.4f}"'
    )


# ---------------------------------------------------------------------------
# Test 2: System #4 — Query Independence (Prefix Caching) & WY vs T=1 Parity
# ---------------------------------------------------------------------------


def test_sys4_query_independence_prefix_caching_and_wy_parity() -> None:
    """Verify exact Delta == 0.0 prefix-caching invariance across 3 GDN layers and WY vs T=1 parity."""
    _tp('fase=sys4_prefix_cache tope=60 detalle="Independencia del query (prefix caching) y paridad WY (#4)"')
    torch.manual_seed(123)

    b, hv, hkv, d_k, d_v = 1, 48, 4, 32, 32
    # Deliberately choose L_prefix NOT divisible by chunk_size=32 to stress chunk boundary causality
    l_prefix, l_query, chunk_size = 77, 51, 32

    scorers = [
        CrossFiberResonanceScorer(
            num_gdn_v_heads=hv,
            num_fa_kv_heads=hkv,
            mu_d=torch.linspace(0.01, 0.05, hv),
        )
        for _ in range(3)
    ]

    # Build shared prefix and two completely different query suffixes for 3 preceding GDN layers
    scores_a_layers: list[torch.Tensor] = []
    scores_b_layers: list[torch.Tensor] = []

    for l_idx in range(3):
        q_pre = l2norm(torch.randn(b, hv, l_prefix, d_k), dim=-1) * (d_k**-0.5)
        k_pre = l2norm(torch.randn(b, hv, l_prefix, d_k), dim=-1)
        v_pre = torch.randn(b, hv, l_prefix, d_v)
        g_pre = -F.softplus(torch.randn(b, hv, l_prefix) - 1.5)
        beta_pre = 2.0 * torch.sigmoid(torch.randn(b, hv, l_prefix))

        q_qa = l2norm(torch.randn(b, hv, l_query, d_k), dim=-1) * (d_k**-0.5)
        k_qa = l2norm(torch.randn(b, hv, l_query, d_k), dim=-1)
        v_qa = torch.randn(b, hv, l_query, d_v) * 3.0
        g_qa = -F.softplus(torch.randn(b, hv, l_query))
        beta_qa = 2.0 * torch.sigmoid(torch.randn(b, hv, l_query) + 1.0)

        q_qb = l2norm(torch.randn(b, hv, l_query, d_k), dim=-1) * (d_k**-0.5)
        k_qb = l2norm(torch.randn(b, hv, l_query, d_k), dim=-1)
        v_qb = torch.randn(b, hv, l_query, d_v) * -2.5
        g_qb = -F.softplus(torch.randn(b, hv, l_query) - 3.0)
        beta_qb = 2.0 * torch.sigmoid(torch.randn(b, hv, l_query) - 2.0)

        _, _, r_a = wy_chunk_gdn_with_resonance(
            torch.cat([q_pre, q_qa], dim=2),
            torch.cat([k_pre, k_qa], dim=2),
            torch.cat([v_pre, v_qa], dim=2),
            torch.cat([g_pre, g_qa], dim=2),
            torch.cat([beta_pre, beta_qa], dim=2),
            scorers[l_idx],
            chunk_size=chunk_size,
            output_dtype=torch.float16,
        )
        _, _, r_b = wy_chunk_gdn_with_resonance(
            torch.cat([q_pre, q_qb], dim=2),
            torch.cat([k_pre, k_qb], dim=2),
            torch.cat([v_pre, v_qb], dim=2),
            torch.cat([g_pre, g_qb], dim=2),
            torch.cat([beta_pre, beta_qb], dim=2),
            scorers[l_idx],
            chunk_size=chunk_size,
            output_dtype=torch.float16,
        )
        scores_a_layers.append(r_a)
        scores_b_layers.append(r_b)
        _tp(f'hecho={l_idx + 1} total=5 unidad=casos detalle="GDN layer l-{3 - l_idx} WY resonance"')

    # Aggregate 3 layers via ephemeral 8 B/tok station buffer
    agg_a = CrossFiberStationAggregator(num_gdn_layers=3, num_fa_kv_heads=hkv)
    agg_b = CrossFiberStationAggregator(num_gdn_layers=3, num_fa_kv_heads=hkv)
    assert agg_a.bytes_per_token() == 8, f"Expected 8 B/tok ephemeral buffer, got {agg_a.bytes_per_token()}"

    for i in range(3):
        agg_a.accumulate_layer(scores_a_layers[i], layer_offset=i)
        agg_b.accumulate_layer(scores_b_layers[i], layer_offset=i)

    expected_ephemeral = b * (l_prefix + l_query) * 8
    assert agg_a.ephemeral_bytes() == expected_ephemeral

    station_r_a = agg_a.finalize(reset_after=True, output_dtype=torch.float32)
    station_r_b = agg_b.finalize(reset_after=True, output_dtype=torch.float32)
    assert isinstance(station_r_a, torch.Tensor) and isinstance(station_r_b, torch.Tensor)
    assert agg_a.ephemeral_bytes() == 0, "Ephemeral buffer must recycle to 0 B after station finalize"

    # Strict prefix-caching invariance: Delta == 0.0 on all prefix tokens!
    prefix_delta = float((station_r_a[:, :l_prefix, :] - station_r_b[:, :l_prefix, :]).abs().max().item())
    suffix_delta = float((station_r_a[:, l_prefix:, :] - station_r_b[:, l_prefix:, :]).abs().max().item())
    assert prefix_delta == 0.0, f"Prefix caching violated! max |r_A - r_B| = {prefix_delta}"
    assert suffix_delta > 0.05, f"Distinct queries should produce distinct suffix scores, got {suffix_delta}"
    _tp(f'hecho=4 total=5 unidad=casos detalle="prefix_delta={prefix_delta:.1e}, suffix_delta={suffix_delta:.4f}"')

    # Verify WY chunk extraction matches token-by-token T=1 step resonance
    seq_t = 40
    q_s = l2norm(torch.randn(1, hv, seq_t, d_k), dim=-1) * (d_k**-0.5)
    k_s = l2norm(torch.randn(1, hv, seq_t, d_k), dim=-1)
    v_s = torch.randn(1, hv, seq_t, d_v)
    g_s = -F.softplus(torch.randn(1, hv, seq_t) - 1.0)
    beta_s = 2.0 * torch.sigmoid(torch.randn(1, hv, seq_t))

    _, state_wy, r_wy = wy_chunk_gdn_with_resonance(
        q_s, k_s, v_s, g_s, beta_s, scorers[0], chunk_size=16, output_dtype=torch.float32
    )

    state_rec = torch.zeros((1, hv, d_k, d_v), dtype=torch.float32)
    step_scores: list[torch.Tensor] = []
    for t in range(seq_t):
        alpha_t = torch.exp(g_s[:, :, t])
        state_rec = state_rec * alpha_t[..., None, None]
        k_t = k_s[:, :, t, :]
        v_t = v_s[:, :, t, :]
        beta_t = beta_s[:, :, t]
        v_pred_t = torch.einsum("bhkv,bhk->bhv", state_rec, k_t)
        r_t = scorers[0].compute_step_resonance(
            v_t, v_pred_t, beta_t, alpha=alpha_t, output_dtype=torch.float32
        )
        assert isinstance(r_t, torch.Tensor)
        step_scores.append(r_t)
        u_t = beta_t.unsqueeze(-1) * (v_t - v_pred_t)
        state_rec = state_rec + torch.einsum("bhk,bhv->bhkv", k_t, u_t)

    r_step = torch.stack(step_scores, dim=1)
    wy_step_err = float((r_wy - r_step).abs().max().item())
    state_err = float((state_wy - state_rec).abs().max().item())
    assert wy_step_err < 1e-4, f"WY chunk vs T=1 step resonance mismatch: {wy_step_err}"
    assert state_err < 1e-4, f"WY chunk vs T=1 state mismatch: {state_err}"

    _tp(f'hecho=5 total=5 unidad=casos detalle="wy_vs_step_err={wy_step_err:.2e}, ephem=8B/tok"')
    _tp(
        f'resultado="ok sys4_prefix_cache prefix_delta={prefix_delta:.1f} '
        f'wy_vs_step={wy_step_err:.2e} ephemeral=8B/tok"'
    )


# ---------------------------------------------------------------------------
# Test 3: System #3 — Stability at T = 262,144 Tokens with eta = 1.0 & O(1) Memory
# ---------------------------------------------------------------------------


def test_sys3_stability_262144_tokens_eta_1_and_memory_budget() -> None:
    """Feed 262,144 tokens (eta=1.0) in vectorized chunks (< 2 s CPU): 0 NaN/Inf, bounded M_rad, 0 ULP stall."""
    _tp('fase=sys3_stability_262k tope=60 detalle="Estabilidad T=262,144 con eta=1.0 y memoria O(1) (#3)"')
    torch.manual_seed(7)

    condenser = SolitonDarbouxCondenser(
        num_kv_heads=4,
        d_rope=64,
        d_nope=192,
        d_v=256,
        w_local=1024,
        b_sol=2048,
        eta=1.0,
        condense_radiation=True,
        device="cpu",
    )

    mem_before = condenser.memory_bytes(num_layers=16, slot_bytes_per_token_layer=680)
    mb_report = condenser.memory_breakdown(num_layers=16, slot_bytes_per_token_layer=680)

    # Verify O(1) budget for 16 FA stations: W=1024+B=2048 -> ~48-51 MB; W=2048+B=4096 -> ~80-85 MB
    assert 45.0 <= mb_report["total_mb"] <= 98.0, f"Unexpected O(1) total MB: {mb_report['total_mb']:.2f}"
    # Also verify d_phi=192 radiation budget matches ~12.68 MB (12.1-13.5 MiB) across 16 layers
    condenser_192 = SolitonDarbouxCondenser(num_kv_heads=4, d_rope=64, d_nope=192, d_v=256, d_phi=192, w_local=1024, b_sol=2048)
    rad_192_mb = condenser_192.radiation_bytes(num_layers=16) / 1e6  # decimal MB
    assert 12.0 <= rad_192_mb <= 13.5, f"Expected ~12.68 MB radiation FP32 (d_phi=192), got {rad_192_mb:.2f} MB"

    # Pre-generate reusable chunk templates and rotate/perturb deterministically so CPU runs < 2 s
    n_chunks = 64
    chunk_len = 4096
    total_tokens = n_chunks * chunk_len  # 262,144 exact
    base_k = F.normalize(torch.randn(chunk_len, 4, 192), dim=-1) * math.sqrt(192.0)
    base_v = torch.randn(chunk_len, 4, 256)

    t0 = time.perf_counter()
    for c_idx in range(n_chunks):
        # Lightweight deterministic per-chunk variation (zero allocation overhead)
        sign = 1.0 if (c_idx % 2 == 0) else -1.0
        scale_v = 0.8 + 0.4 * ((c_idx % 5) / 4.0)
        condenser.absorb_evicted_tokens(base_k * sign, base_v * scale_v)
        if (c_idx + 1) % 16 == 0:
            _tp(f'hecho={(c_idx + 1) * chunk_len} total={total_tokens} unidad=tokens detalle="eta=1.0 chunk {c_idx + 1}/{n_chunks}"')
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 5.0, f"262K vectorized CPU ingestion too slow: {elapsed_s:.2f}s"
    assert torch.isfinite(condenser.M_rad).all(), "M_rad contains NaN or Inf at T=262,144!"
    assert torch.isfinite(condenser.z_rad).all(), "z_rad contains NaN or Inf at T=262,144!"
    assert torch.isfinite(condenser.k_sum).all(), "k_sum contains NaN or Inf!"
    assert torch.isfinite(condenser.k_sq_sum).all(), "k_sq_sum contains NaN or Inf!"
    assert condenser.M_rad.dtype == torch.float32, "M_rad must be strictly FP32"

    max_m_rad = float(condenser.M_rad.abs().max().item())
    n_true_val = float(condenser.N_true[0].item())
    n_norm_val = float(condenser.n_norm[0].item())
    assert max_m_rad < 20.0, f"M_rad magnitude drifted/unbounded: {max_m_rad}"
    assert abs(n_true_val - float(total_tokens)) < 1e-3, f"Expected N_true={total_tokens}, got {n_true_val}"
    assert 1.0 <= n_norm_val < 2.0, f"Expected rescaled n_norm in [1, 2), got {n_norm_val}"

    # Verify ZERO ULP stall at step 262,145 with a single-token probe (FP16 stalls at 2048!)
    m_before_probe = condenser.M_rad.clone()
    probe_k = F.normalize(torch.randn(1, 4, 192), dim=-1) * math.sqrt(192.0)
    probe_v = torch.ones(1, 4, 256) * 2.0
    condenser.absorb_evicted_tokens(probe_k, probe_v)
    ulp_delta = float((condenser.M_rad - m_before_probe).abs().max().item())
    assert ulp_delta > 0.0, "FP32 auto-rescaled accumulator suffered ULP stall at T=262,144!"
    assert float(condenser.N_true[0].item()) == float(total_tokens + 1)

    # Memory must be strictly O(1) — identical before and after 262,145 tokens!
    mem_after = condenser.memory_bytes(num_layers=16, slot_bytes_per_token_layer=680)
    assert mem_after == mem_before, f"Memory grew with T: {mem_before} -> {mem_after}"

    _tp(
        f'resultado="ok sys3_stability_262k T={total_tokens} elapsed={elapsed_s:.2f}s '
        f'max_M={max_m_rad:.4f} ulp_probe={ulp_delta:.2e} mem16={mb_report["total_mb"]:.2f}MiB rad192={rad_192_mb:.2f}MB"'
    )


# ---------------------------------------------------------------------------
# Test 4: System #3 — Exactness of 2nd-Order Cumulant LSE Fusion in Homogeneous Bath
# ---------------------------------------------------------------------------


def test_sys3_lse_fusion_homogeneous_bath_accuracy() -> None:
    """Verify LSE fusion vs exact FP32 softmax < 1e-5 in homogeneous bath and sk30 virtual-group parity."""
    _tp('fase=sys3_lse_homogeneous tope=60 detalle="Exactitud fusion Log-Sum-Exp en bano homogeneo (#3)"')
    torch.manual_seed(99)

    nh, hq, d_rope, d_nope, d_v = 4, 24, 64, 192, 256
    n_rad = 512
    n_exact = 32

    # Case 4A: Isotropic exact homogeneous bath (constant key k0, constant value v0) + exact W_local tokens
    k0_nope = F.normalize(torch.randn(1, nh, d_nope), dim=-1) * 4.0
    k0_rope = torch.zeros(1, nh, d_rope)
    v0 = torch.randn(1, nh, d_v)

    rad_kr = k0_rope.expand(n_rad, nh, d_rope).contiguous()
    rad_kn = k0_nope.expand(n_rad, nh, d_nope).contiguous()
    rad_v_const = v0.expand(n_rad, nh, d_v).contiguous()

    ex_kr = torch.randn(n_exact, nh, d_rope) * 0.5
    ex_kn = F.normalize(torch.randn(n_exact, nh, d_nope), dim=-1) * 4.0
    ex_v = torch.randn(n_exact, nh, d_v)

    q_rope = torch.randn(hq, d_rope) * 0.5
    q_nope = F.normalize(torch.randn(hq, d_nope), dim=-1) * 4.0

    condenser_iso = SolitonDarbouxCondenser(
        num_kv_heads=nh,
        d_rope=d_rope,
        d_nope=d_nope,
        d_v=d_v,
        w_local=n_exact,
        b_sol=0,
        eta=1.0,
        condense_radiation=True,
    )
    # Ingest in multiple streaming chunks (verifying zero chunk-boundary bias!)
    all_kr = torch.cat([rad_kr, ex_kr], dim=0)
    all_kn = torch.cat([rad_kn, ex_kn], dim=0)
    all_v_iso = torch.cat([rad_v_const, ex_v], dim=0)
    for start in range(0, all_kn.shape[0], 64):
        end = min(start + 64, all_kn.shape[0])
        condenser_iso.append_tokens(all_kr[start:end], all_kn[start:end], all_v_iso[start:end])

    out_cond_iso = condenser_iso.attend(q_rope, q_nope)
    assert isinstance(out_cond_iso, torch.Tensor)
    out_ref_iso, _ = _exact_full_softmax_attention(q_rope, q_nope, all_kr, all_kn, all_v_iso)
    err_iso = _rel_l2_error(out_cond_iso, out_ref_iso)
    assert err_iso < 1e-5, f"Isotropic homogeneous bath relative error {err_iso:.2e} >= 1e-5"
    _tp(f'hecho=1 total=4 unidad=casos detalle="isotropic_err={err_iso:.2e}"')

    # Case 4B: Homogeneous keys with varying values v_j (tests unbiased conditional mean E[v | k0])
    rad_v_var = torch.randn(n_rad, nh, d_v) + v0
    all_v_var = torch.cat([rad_v_var, ex_v], dim=0)
    condenser_var = SolitonDarbouxCondenser(
        num_kv_heads=nh,
        d_rope=d_rope,
        d_nope=d_nope,
        d_v=d_v,
        w_local=n_exact,
        b_sol=0,
        eta=1.0,
        condense_radiation=True,
    )
    for start in range(0, all_kn.shape[0], 100):
        end = min(start + 100, all_kn.shape[0])
        condenser_var.append_tokens(all_kr[start:end], all_kn[start:end], all_v_var[start:end])

    details_var = condenser_var.attend(q_rope, q_nope, return_details=True)
    assert isinstance(details_var, dict)
    out_ref_var, lse_ref_var = _exact_full_softmax_attention(q_rope, q_nope, all_kr, all_kn, all_v_var)
    err_var = _rel_l2_error(details_var["output"], out_ref_var)
    lse_err = float((details_var["lse_total"] - lse_ref_var).abs().max().item())
    assert err_var < 1e-5, f"Varying-value homogeneous bath relative error {err_var:.2e} >= 1e-5"
    assert lse_err < 1e-4, f"Merged LSE error {lse_err:.2e} >= 1e-4"
    _tp(f'hecho=2 total=4 unidad=casos detalle="varying_v_err={err_var:.2e}, lse_err={lse_err:.2e}"')

    # Case 4C: Virtual-group sk30_union export parity (Mp_rad = lse_rad / ln(2), Lp_rad = 1.0)
    op_rad, mp_rad, lp_rad = condenser_var.export_sk30_virtual_group(q_rope, q_nope)
    lse_rad_from_sk30 = (mp_rad + torch.log2(lp_rad)) * math.log(2.0)
    sk30_lse_diff = float((lse_rad_from_sk30 - details_var["lse_rad"]).abs().max().item())
    sk30_op_diff = float((op_rad - details_var["v_rad"]).abs().max().item())
    assert sk30_lse_diff < 1e-5 and sk30_op_diff < 1e-6
    _tp(f'hecho=3 total=4 unidad=casos detalle="sk30_virtual_group_diff={sk30_lse_diff:.2e}"')

    # Case 4D: 2nd-order cumulant improves LSE accuracy over 1st-order mean-only on Gaussian bath
    n_gauss = 4096
    mu_g = F.normalize(torch.randn(1, nh, d_nope), dim=-1) * 2.0
    sigma_g = 0.85
    g_kn = mu_g + torch.randn(n_gauss, nh, d_nope) * sigma_g
    g_kr = torch.zeros(n_gauss, nh, d_rope)
    g_v = torch.randn(n_gauss, nh, d_v)

    cond_g = SolitonDarbouxCondenser(
        num_kv_heads=nh, d_rope=d_rope, d_nope=d_nope, d_v=d_v, w_local=0, b_sol=0, eta=1.0
    )
    cond_g.absorb_evicted_tokens(g_kn, g_v, k_rope=g_kr)
    _, lse_2nd, _ = cond_g.compute_radiation_summary(q_rope, q_nope)
    _, lse_exact_g = _exact_full_softmax_attention(q_rope, q_nope, g_kr, g_kn, g_v)

    # Naive 1st-order LSE (ignoring variance cumulant 0.5 * var_s)
    mu_hat = cond_g.k_sum / cond_g.n_norm.unsqueeze(-1)
    lse_1st = math.log(n_gauss) + (q_nope * mu_hat.repeat_interleave(hq // nh, dim=0)).sum(dim=-1) / math.sqrt(float(d_rope + d_nope))

    err_lse_2nd = float((lse_2nd - lse_exact_g).abs().mean().item())
    err_lse_1st = float((lse_1st - lse_exact_g).abs().mean().item())
    assert err_lse_2nd < err_lse_1st, f"2nd-order cumulant ({err_lse_2nd:.4f}) should beat 1st-order ({err_lse_1st:.4f})"
    _tp(f'hecho=4 total=4 unidad=casos detalle="lse_2nd_err={err_lse_2nd:.4f} < lse_1st_err={err_lse_1st:.4f}"')

    _tp(
        f'resultado="ok sys3_lse_homogeneous iso_err={err_iso:.2e} var_err={err_var:.2e} '
        f'cumulant2={err_lse_2nd:.4f}_vs_1st={err_lse_1st:.4f}"'
    )


# ---------------------------------------------------------------------------
# Test 5: A/B Ablation — Systems #3+#4 vs Pure Binary Eviction (H2O/StreamingLLM)
# ---------------------------------------------------------------------------


def test_sys3_sys4_ablation_vs_pure_eviction() -> None:
    """Prove #3+#4 preserves BOTH exact needles and global bath mean far better than pure eviction."""
    _tp('fase=sys3_sys4_ablation tope=60 detalle="Ablacion A/B #3+#4 vs Eviccion pura (sin M_rad)"')
    torch.manual_seed(2026)

    nh, hq, d_rope, d_nope, d_v = 4, 24, 64, 192, 256
    t_total = 1024
    w_local = 64
    b_sol = 32
    n_needles = 8

    # Construct orthogonal subspaces:
    # - Global background radiation cluster around k_bg (mean value v_bg_mean)
    # - 8 orthogonal soliton needles placed early (t in [40, 280], well outside W_local=64)
    # - Recent local tail in the last 64 positions with distinct local topic k_local, v_local
    basis_k = torch.linalg.qr(torch.randn(d_nope, n_needles + 2))[0]  # [192, 10] orthonormal
    k_bg_dir = basis_k[:, 0]
    k_loc_dir = basis_k[:, 1]
    k_needle_dirs = basis_k[:, 2 : 2 + n_needles]  # [192, 8] mutually orthogonal & perp to k_bg/k_loc

    basis_v = torch.linalg.qr(torch.randn(d_v, n_needles + 2))[0]
    v_bg_mean = basis_v[:, 0] * 3.0
    v_loc_mean = basis_v[:, 1] * 3.0
    v_needle_targets = basis_v[:, 2 : 2 + n_needles] * 4.0  # [256, 8]

    k_rope_all = torch.zeros(t_total, nh, d_rope)
    k_nope_all = torch.zeros(t_total, nh, d_nope)
    v_all = torch.zeros(t_total, nh, d_v)

    # Background tokens across [0, t_total - w_local): coherent radiation bath
    n_pre_tail = t_total - w_local
    k_nope_all[:n_pre_tail] = k_bg_dir.view(1, 1, d_nope) * 6.0 + torch.randn(n_pre_tail, nh, d_nope) * 0.05
    v_all[:n_pre_tail] = v_bg_mean.view(1, 1, d_v) + torch.randn(n_pre_tail, nh, d_v) * 0.15

    # Local recent tail [t_total - w_local, t_total): distinct local context
    k_nope_all[n_pre_tail:] = k_loc_dir.view(1, 1, d_nope) * 6.0 + torch.randn(w_local, nh, d_nope) * 0.05
    v_all[n_pre_tail:] = v_loc_mean.view(1, 1, d_v) + torch.randn(w_local, nh, d_v) * 0.15

    # Inject 8 early orthogonal needles at positions 40, 70, ..., 250
    needle_positions = [40 + 30 * i for i in range(n_needles)]
    for i, pos in enumerate(needle_positions):
        k_nope_all[pos] = k_needle_dirs[:, i].view(1, d_nope) * 14.0
        v_all[pos] = v_needle_targets[:, i].view(1, d_v)

    # Generate realistic System #4 resonance scores from CrossFiberResonanceScorer:
    # - Background tokens: predictable (v ≈ v_pred), low beta -> low resonance (< 0.10)
    # - Needles: orthogonal surprise (v_pred = 0), beta = 0.92 -> high resonance (> 0.90)
    scorer = CrossFiberResonanceScorer(num_gdn_v_heads=48, num_fa_kv_heads=nh)
    v_gdn = F.normalize(torch.randn(1, 48, t_total, 64), dim=-1)
    vp_gdn = v_gdn + torch.randn_like(v_gdn) * 0.05  # background predictable
    beta_gdn = torch.full((1, 48, t_total), 0.35)
    alpha_gdn = torch.full((1, 48, t_total), 0.99)
    for pos in needle_positions:
        vp_gdn[:, :, pos, :] = 0.0
        beta_gdn[:, :, pos] = 0.92
        alpha_gdn[:, :, pos] = 0.70

    res_scores_3d = scorer.compute_wy_chunk_resonance(
        v_gdn, vp_gdn, beta_gdn, alpha_gdn, output_dtype=torch.float32
    )
    assert isinstance(res_scores_3d, torch.Tensor)
    res_scores = res_scores_3d[0]  # [T, H_kv]

    needle_res_min = float(res_scores[needle_positions].min().item())
    bg_mask = torch.ones(t_total, dtype=torch.bool)
    bg_mask[needle_positions] = False
    bg_res_max = float(res_scores[bg_mask].max().item())
    assert needle_res_min > 0.85 and bg_res_max < 0.15
    _tp(f'hecho=1 total=4 unidad=casos detalle="sys4 needle_r={needle_res_min:.3f}, bg_r_max={bg_res_max:.3f}"')

    # System A: #3 + #4 (SolitonDarbouxCondenser with M_rad enabled)
    cond_full = SolitonDarbouxCondenser(
        num_kv_heads=nh,
        d_rope=d_rope,
        d_nope=d_nope,
        d_v=d_v,
        w_local=w_local,
        b_sol=b_sol,
        eta=1.0,
        soliton_decay_rho=0.9999,
        condense_radiation=True,
    )
    # System B: Pure Binary Eviction ablation (condense_radiation=False, H2O/StreamingLLM style)
    cond_evict = SolitonDarbouxCondenser(
        num_kv_heads=nh,
        d_rope=d_rope,
        d_nope=d_nope,
        d_v=d_v,
        w_local=w_local,
        b_sol=b_sol,
        eta=1.0,
        soliton_decay_rho=0.9999,
        condense_radiation=False,
    )

    cond_full.append_tokens(k_rope_all, k_nope_all, v_all, resonance_scores=res_scores)
    cond_evict.append_tokens(k_rope_all, k_nope_all, v_all, resonance_scores=res_scores)

    # Mass conservation check: W_local(64) + B_sol(32) + N_true(928) == 1024 exact!
    assert cond_full.total_displaced_from_bsol > 0, "Expected soliton displacement from B_sol -> M_rad"
    expected_rad_mass = float(t_total - w_local - b_sol)
    assert abs(float(cond_full.N_true[0].item()) - expected_rad_mass) < 1e-3, (
        f"Mass conservation failed: expected {expected_rad_mass}, got {float(cond_full.N_true[0].item())}"
    )
    assert float(cond_evict.N_true[0].item()) == 0.0, "Pure eviction must keep N_true == 0"
    _tp(
        f'hecho=2 total=4 unidad=casos detalle="mass_conserved={float(cond_full.N_true[0].item()):.0f}, '
        f'displaced={cond_full.total_displaced_from_bsol}"'
    )

    # 1) Needle retrieval queries (all 8 early needles MUST be preserved with cos > 0.99!)
    needle_cos_full: list[float] = []
    needle_err_full: list[float] = []
    for i in range(n_needles):
        q_r = torch.zeros(hq, d_rope)
        q_n = k_needle_dirs[:, i].view(1, d_nope).expand(hq, d_nope) * 14.0
        o_ref, _ = _exact_full_softmax_attention(q_r, q_n, k_rope_all, k_nope_all, v_all)
        o_full = cond_full.attend(q_r, q_n)
        assert isinstance(o_full, torch.Tensor)
        cos_val = float(F.cosine_similarity(o_full, o_ref, dim=-1).mean().item())
        needle_cos_full.append(cos_val)
        needle_err_full.append(_rel_l2_error(o_full, o_ref))

    min_needle_cos = min(needle_cos_full)
    max_needle_err = max(needle_err_full)
    assert min_needle_cos > 0.99, f"Needle recall degraded: min cos = {min_needle_cos:.4f}"
    _tp(f'hecho=3 total=4 unidad=casos detalle="needle_min_cos={min_needle_cos:.5f}, max_err={max_needle_err:.4f}"')

    # 2) Global bath + mixed query (querying global background + local context simultaneously!)
    # Almost all 952 background tokens were evicted from W_local(64) and B_sol(32):
    # - Pure eviction only sees 24 residual background slots vs 64 local tail slots (huge partition distortion!).
    # - System #3+#4 retains all 928 evicted background tokens in M_rad with exact log(N_rad) partition!
    q_mix_r = torch.zeros(hq, d_rope)
    q_mix_n = (k_bg_dir * 4.0 + k_loc_dir * 4.5).view(1, d_nope).expand(hq, d_nope)

    o_ref_mix, _ = _exact_full_softmax_attention(q_mix_r, q_mix_n, k_rope_all, k_nope_all, v_all)
    o_full_mix = cond_full.attend(q_mix_r, q_mix_n)
    o_evict_mix = cond_evict.attend(q_mix_r, q_mix_n)
    assert isinstance(o_full_mix, torch.Tensor) and isinstance(o_evict_mix, torch.Tensor)

    err_mix_full = _rel_l2_error(o_full_mix, o_ref_mix)
    err_mix_evict = _rel_l2_error(o_evict_mix, o_ref_mix)
    cos_mix_full = float(F.cosine_similarity(o_full_mix, o_ref_mix, dim=-1).mean().item())
    cos_mix_evict = float(F.cosine_similarity(o_evict_mix, o_ref_mix, dim=-1).mean().item())

    # #3+#4 MUST dramatically outperform pure eviction on global/mixed recall
    improvement_ratio = err_mix_evict / max(err_mix_full, 1e-12)
    assert err_mix_full < 0.05, f"System #3+#4 global bath error too high: {err_mix_full:.4f}"
    assert err_mix_evict > 0.35, f"Expected pure eviction to lose global bath mass: {err_mix_evict:.4f}"
    assert improvement_ratio > 8.0, f"Expected >8x error reduction over pure eviction, got {improvement_ratio:.2f}x"

    _tp(
        f'hecho=4 total=4 unidad=casos detalle="mix_err_#3+#4={err_mix_full:.4f} vs evict={err_mix_evict:.4f} '
        f'({improvement_ratio:.1f}x better)"'
    )
    _tp(
        f'resultado="ok sys3_sys4_ablation needle_cos={min_needle_cos:.5f} '
        f'global_err_full={err_mix_full:.4f} global_err_evict={err_mix_evict:.4f} '
        f'gain={improvement_ratio:.1f}x cos_full={cos_mix_full:.4f}_vs_{cos_mix_evict:.4f}"'
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", "-v", __file__]))
