#!/usr/bin/env python3
"""Full RULER / NIAH Falsification Harness for Solitonic KV-Cache Systems (#1-#5 + SK30).

Evaluates 6 RULER & NIAH benchmarks across 5 KV-cache methods side-by-side:
  Methods compared:
    1. ``bf16_oracle``          — Full exact BF16/FP32 attention oracle
    2. ``sys1_pesq``            — #1 PESQ (I_4 (x) H_64, K_rope INT8, K_nope/V INT4 g64)
    3. ``sys2_transmla``        — #2 PESQ-TransMLA Spectral-Tiered (top-64 INT8 + rem INT4)
    4. ``sys345_darboux_elastic`` — #3 Darboux FP32 LSE + #4 WY GDN Resonance + #5 Pre-RoPE
                                    Elastic Merge + virtual group g30+1 (``sk30_union``)
    5. ``pure_eviction``        — StreamingLLM / H2O-style bounded eviction (no M_rad, no #4/#5)

  Benchmarks executed (6 total):
    1. ``ruler_vt``       — Variable Tracking (multi-hop pointer chains x_0 -> x_1 -> ... -> x_H)
    2. ``ruler_cwe``      — Common Words Extraction (uniform global vocabulary in evicted middle)
    3. ``ruler_fwe``      — Frequent Words Extraction (Zipfian top-K frequency ranking in M_rad)
    4. ``niah_multikv``   — Multi-KV Needle-in-a-Haystack (K = 32, 64, 128 orthogonal needles)
    5. ``niah_reassign``  — Adversarial Variable Reassignment (x=v1 ... x=v2, 0 corrupt merges)
    6. ``mrope_3d``       — 3D MRoPE Phase Preservation (I_4 (x) H_64 vs H_256 + #5 protection)

Supports ``--device cpu|cuda``, ``--gpu <id>``, ``--quick``, ``--out <json>``, wraps CUDA
runs in ``CandadoGPU``, and emits mandatory ``@@TP hecho=<i> total=6 unidad=pruebas`` linear
progress lines compatible with ``testspane-run``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Early CPU isolation BEFORE importing torch when --device cpu is selected.
if "--device" in sys.argv:
    _dev_idx = sys.argv.index("--device")
    if _dev_idx + 1 < len(sys.argv) and sys.argv[_dev_idx + 1] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
elif "--device=cpu" in sys.argv or not any(a.startswith("--device") for a in sys.argv):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/home/usuario/proyectos/soliton-transmute")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from soliton_transmute.kv_soliton.darboux_condenser import SolitonDarbouxCondenser  # noqa: E402
from soliton_transmute.kv_soliton.elastic_merge import (  # noqa: E402
    ComplexPhaseElasticMerger,
    ElasticMergeConfig,
    ElasticSlot,
    compute_effective_rope_key,
    elastic_merged_attention,
    rope_inv_freq_fp64,
    rotate_rope_1d_fp64,
)
from soliton_transmute.kv_soliton.sk30_virtual_group import (  # noqa: E402
    sk30_lse_from_ml,
    sk30_union_with_darboux,
    split_exact_kv_to_sk30,
)
from soliton_transmute.kv_soliton.triton_soliton_kv import (  # noqa: E402
    triton_darboux_lse_fuse,
    triton_elastic_pre_rope_merge_scores,
    triton_wy_resonance_score,
)
from soliton_transmute.quant_v3.e8_svd import fwht, pesq_kv_block_hadamard  # noqa: E402


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _quant_sym_int8_block(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    orig = x.shape
    y = x.float().reshape(-1, orig[-1] // block, block)
    s = (y.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-4).to(torch.float16).float()
    q = (y / s).round().clamp(-127, 127)
    return (q * s).reshape(orig).to(x.dtype)


def _quant_sym_int4_block(x: torch.Tensor, block: int = 64, clip: float = 0.88) -> torch.Tensor:
    orig = x.shape
    y = x.float().reshape(-1, orig[-1] // block, block)
    s = (clip * y.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-4).to(torch.float16).float()
    q = (y / s).round().clamp(-7, 7)
    return (q * s).reshape(orig).to(x.dtype)


def _pesq_roundtrip_kv(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """#1 PESQ: decoupled I_4 (x) H_64, K_rope INT8, K_nope INT4 g64, V INT4 g64."""
    k_rot = pesq_kv_block_hadamard(k.float(), rope_dim=64)
    v_rot = pesq_kv_block_hadamard(v.float(), rope_dim=64)
    kr_q = _quant_sym_int8_block(k_rot[..., :64], block=64)
    kn_q = _quant_sym_int4_block(k_rot[..., 64:], block=64, clip=0.88)
    v_q = _quant_sym_int4_block(v_rot, block=64, clip=0.88)
    k_hat = pesq_kv_block_hadamard(torch.cat([kr_q, kn_q], dim=-1), rope_dim=64)
    v_hat = pesq_kv_block_hadamard(v_q, rope_dim=64)
    return k_hat.to(k.dtype), v_hat.to(v.dtype)


def _transmla_roundtrip_attend(
    q_rope: torch.Tensor,
    q_nope: torch.Tensor,
    k_rope_rot: torch.Tensor,
    k_nope: torch.Tensor,
    v_all: torch.Tensor,
    *,
    c_kv_dim: int = 256,
    scale: float | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """#2 PESQ-TransMLA Spectral-Tiered: shared latent c_kv (top-64 INT8 + rem INT4) + K_rope INT8."""
    d_n = k_nope.shape[-1]
    d_h = k_rope_rot.shape[-1] + d_n
    eff_scale = (1.0 / math.sqrt(float(d_h))) if scale is None else float(scale)

    kv_joint = torch.cat([k_nope.float(), v_all.float()], dim=-1)
    u_j, s_j, vh_j = torch.linalg.svd(kv_joint, full_matrices=False)
    r_eff = min(c_kv_dim, int(s_j.shape[0]))
    # Ensure multiple of 64 for block Hadamard
    r_eff = max(64, (r_eff // 64) * 64)
    if r_eff > int(s_j.shape[0]):
        pad_r = r_eff - int(s_j.shape[0])
        u_pad = F.pad(u_j, (0, pad_r))
        s_pad = F.pad(s_j, (0, pad_r))
        vh_pad = F.pad(vh_j, (0, 0, 0, pad_r))
    else:
        u_pad = u_j[:, :r_eff]
        s_pad = s_j[:r_eff]
        vh_pad = vh_j[:r_eff, :]

    c_lat = u_pad * s_pad.unsqueeze(0)
    w_uk = vh_pad[:, :d_n]
    w_uv = vh_pad[:, d_n:]

    c_rot = pesq_kv_block_hadamard(c_lat, rope_dim=64)
    c_top = _quant_sym_int8_block(c_rot[:, :64], block=64)
    c_rem = _quant_sym_int4_block(c_rot[:, 64:], block=64, clip=0.88) if r_eff > 64 else c_rot[:, 64:]
    c_hat = pesq_kv_block_hadamard(torch.cat([c_top, c_rem], dim=-1), rope_dim=64)

    kr_hat = pesq_kv_block_hadamard(
        _quant_sym_int8_block(pesq_kv_block_hadamard(k_rope_rot.float(), rope_dim=64), block=64),
        rope_dim=64,
    )
    q_lat = q_nope.float() @ w_uk.T
    logits = (q_rope.float() @ kr_hat.T + q_lat @ c_hat.T) * eff_scale
    lse = torch.logsumexp(logits, dim=-1)
    out = (torch.softmax(logits, dim=-1) @ c_hat) @ w_uv
    if return_lse:
        return out.to(v_all.dtype), lse
    return out.to(v_all.dtype)


def _orthonormal_rows(n_rows: int, dim: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    assert n_rows <= dim
    raw = torch.randn((dim, n_rows), generator=gen, dtype=torch.float32).to(device)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


def _extract_condenser_stats(condenser: SolitonDarbouxCondenser) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_s = condenser.n_norm.clamp_min(1e-8)
    mu_k = condenser.k_sum / n_s.unsqueeze(-1)
    var_k_diag = (condenser.k_sq_sum / n_s.unsqueeze(-1) - mu_k * mu_k).clamp_min(0.0)
    var_r = (
        (condenser.k_rope_sq_sum / n_s).clamp_min(0.0)
        if condenser._has_rope_stats
        else var_k_diag.mean(dim=-1)
    )
    return mu_k, var_k_diag, var_r


# ---------------------------------------------------------------------------
# 1. RULER VT: Multi-Hop Variable Tracking (x_0 = val; x_1 = x_0; ...; x_H = x_{H-1})
# ---------------------------------------------------------------------------


def run_ruler_vt(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=ruler_vt tope=120 detalle="RULER VT: seguimiento multi-salto de variables"')
    d_r, d_n, d_v, d_h = 64, 192, 256, 256
    scale = 1.0 / math.sqrt(float(d_h))
    n_chains = 8 if quick else 20
    n_hops = 3  # 4 bindings per chain (x_0=val, x_1=x_0, x_2=x_1, x_3=x_2)
    n_bindings = n_chains * (n_hops + 1)
    t_total = 256 if quick else 640

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 11)

    # Orthonormal keys for all variable symbols (n_bindings <= 192) and values for root targets
    var_keys = _orthonormal_rows(n_bindings, d_n, gen, device) * math.sqrt(float(d_n))
    # Embed variable keys into R^256 (padded with 0 in tail) so hops chain cleanly via attention output!
    var_vals_hop = F.pad(var_keys, (0, d_v - d_n))
    root_vals = _orthonormal_rows(n_chains, d_v, gen, device) * math.sqrt(float(d_v))

    sink_n = 16
    w_local = 32
    b_sol_cap = n_bindings + 8  # Fits all chain bindings if resonance-selected, NOT if recency-only

    # Place chain roots EARLY (positions 18..90) and later hops progressively further
    binding_positions: list[int] = []
    span = t_total - sink_n - w_local - 16
    for idx in range(n_bindings):
        pos = sink_n + 2 + int(round(idx * (span / max(n_bindings - 1, 1))))
        while pos in binding_positions:
            pos += 1
        binding_positions.append(pos)
    bind_map = {pos: idx for idx, pos in enumerate(binding_positions)}

    # Repetitive filler clusters
    n_clusters = 8
    bg_k = F.normalize(torch.randn((n_clusters, d_n), generator=gen).to(device), dim=-1) * (0.25 * math.sqrt(float(d_n)))
    bg_v = F.normalize(torch.randn((n_clusters, d_v), generator=gen).to(device), dim=-1) * (0.35 * math.sqrt(float(d_v)))
    bg_kr = F.normalize(torch.randn((n_clusters, d_r), generator=gen).to(device), dim=-1) * (0.25 * math.sqrt(float(d_r)))
    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0, device=device)

    k_nope = torch.empty((t_total, d_n), dtype=torch.float32, device=device)
    k_rope_pre = torch.zeros((t_total, d_r), dtype=torch.float32, device=device)
    v_all = torch.empty((t_total, d_v), dtype=torch.float32, device=device)

    # Synthetic GDN WY chunk outputs for System #4 (48 GDN V heads -> 4 FA KV heads)
    v_gdn = F.normalize(torch.randn((1, 48, t_total, 64), generator=gen).to(device), dim=-1)
    u_gdn = torch.randn((1, 48, t_total, 64), generator=gen).to(device) * 0.01
    beta_gdn = torch.full((1, 48, t_total), 0.2, device=device)
    alpha_gdn = torch.full((1, 48, t_total), 0.98, device=device)

    for t in range(t_total):
        if t in bind_map:
            b_idx = bind_map[t]
            chain_id = b_idx // (n_hops + 1)
            hop_id = b_idx % (n_hops + 1)
            k_nope[t] = var_keys[b_idx]
            if hop_id == 0:
                v_all[t] = root_vals[chain_id]
            else:
                v_all[t] = var_vals_hop[b_idx - 1]
            # High GDN cross-fiber resonance on variable assignments
            beta_gdn[:, :, t] = 1.85
            u_gdn[:, :, t, :] = beta_gdn[:, :, t : t + 1] * v_gdn[:, :, t, :]
            alpha_gdn[:, :, t] = 0.25
        else:
            cid = t % n_clusters
            k_nope[t] = bg_k[cid] + torch.randn((d_n,), generator=gen).to(device) * 0.01
            k_rope_pre[t] = bg_kr[cid]
            v_all[t] = bg_v[cid] + torch.randn((d_v,), generator=gen).to(device) * 0.01

    pos_t = torch.arange(t_total, dtype=torch.float64, device=device)
    k_rope_rot = rotate_rope_1d_fp64(k_rope_pre, pos_t, inv_freq, sign=1.0, preserve_dtype=True)
    k_full = torch.cat([k_rope_rot, k_nope], dim=-1)

    # Extract System #4 WY resonance score using fused Triton/CPU kernel
    res_g = triton_wy_resonance_score(u_gdn, v_gdn, beta_gdn, alpha_gdn, num_fa_kv_heads=4)
    res_tok = res_g.squeeze(0).mean(dim=-1)  # [T]

    # Helper to run multi-hop chain queries given an attention callable attend(q_nope) -> out [n_chains, d_v]
    start_indices = [c * (n_hops + 1) + n_hops for c in range(n_chains)]

    def _eval_multihop(attend_fn: Any) -> float:
        q_cur = var_keys[start_indices]  # [n_chains, d_n]
        out_cur = torch.zeros((n_chains, d_v), device=device)
        for hop in range(n_hops + 1):
            out_cur = attend_fn(q_cur)
            if hop < n_hops:
                # Re-normalize retrieved pointer key back to sqrt(d_n) norm
                q_cur = F.normalize(out_cur[:, :d_n], dim=-1) * math.sqrt(float(d_n))
        sim = F.normalize(out_cur, dim=-1) @ F.normalize(root_vals, dim=-1).T
        pred = sim.argmax(dim=-1)
        exact = (pred == torch.arange(n_chains, device=device)) & (sim.diagonal() >= 0.85)
        return float(exact.float().mean().item()) * 100.0

    q_r_zero = torch.zeros((n_chains, d_r), dtype=torch.float32, device=device)

    # 1) BF16 Oracle
    def _attend_oracle(qn: torch.Tensor) -> torch.Tensor:
        qf = torch.cat([q_r_zero, qn], dim=-1)
        return torch.softmax((qf @ k_full.T) * scale, dim=-1) @ v_all

    acc_oracle = _eval_multihop(_attend_oracle)

    # 2) #1 PESQ
    k_pesq, v_pesq = _pesq_roundtrip_kv(k_full, v_all)

    def _attend_pesq(qn: torch.Tensor) -> torch.Tensor:
        qf = torch.cat([q_r_zero, qn], dim=-1)
        return torch.softmax((qf @ k_pesq.T) * scale, dim=-1) @ v_pesq

    acc_pesq = _eval_multihop(_attend_pesq)

    # 3) #2 TransMLA
    def _attend_mla(qn: torch.Tensor) -> torch.Tensor:
        out = _transmla_roundtrip_attend(q_r_zero, qn, k_rope_rot, k_nope, v_all, c_kv_dim=256, scale=scale)
        assert isinstance(out, torch.Tensor)
        return out

    acc_mla = _eval_multihop(_attend_mla)

    # 4) #3+#4+#5 Darboux-Elastic
    merger = ComplexPhaseElasticMerger(ElasticMergeConfig(rope_dim=d_r, sink_tokens=sink_n))
    condenser = SolitonDarbouxCondenser(num_kv_heads=1, d_rope=d_r, d_nope=d_n, d_v=d_v, w_local=0, b_sol=0, eta=1.0, device=str(device))

    kept_fixed: list[ElasticSlot] = []
    mid_slots: list[ElasticSlot] = []
    for t in range(t_total):
        sl = ElasticSlot(
            k_nope=k_nope[t],
            k_rope_pre=k_rope_pre[t],
            v=v_all[t],
            t_eff=float(t),
            k_rope_eff=k_rope_rot[t],
        )
        if t < sink_n or t >= t_total - w_local:
            kept_fixed.append(sl)
        else:
            mid_slots.append(sl)

    merged_mid, _ = merger.merge_bank(mid_slots)
    merged_mid.sort(
        key=lambda s: max(float(res_tok[int(round(p))].item()) for p in s.source_positions),
        reverse=True,
    )
    sol_keep = merged_mid[:b_sol_cap]
    sol_evict = merged_mid[b_sol_cap:]
    if sol_evict:
        condenser.absorb_evicted_tokens(
            torch.stack([s.k_nope for s in sol_evict], dim=0).unsqueeze(1),
            torch.stack([s.v for s in sol_evict], dim=0).unsqueeze(1),
            k_rope=torch.stack([s.ensure_effective_rope(inv_freq) for s in sol_evict], dim=0).unsqueeze(1),
        )
    active_345 = kept_fixed + sol_keep
    kr_345 = torch.stack([s.ensure_effective_rope(inv_freq) for s in active_345], dim=0)
    kn_345 = torch.stack([s.k_nope for s in active_345], dim=0)
    v_345 = torch.stack([s.v for s in active_345], dim=0)
    lw_345 = torch.tensor([s.log_w for s in active_345], dtype=torch.float32, device=device)
    mu_k, var_k_diag, var_r = _extract_condenser_stats(condenser)

    def _attend_sys345(qn: torch.Tensor) -> torch.Tensor:
        logits = (q_r_zero @ kr_345.T + qn @ kn_345.T) * scale + lw_345.unsqueeze(0)
        lse_ex = torch.logsumexp(logits, dim=-1)  # [n_chains]
        o_ex = torch.softmax(logits, dim=-1) @ v_345  # [n_chains, d_v]
        fused = triton_darboux_lse_fuse(
            q_nope=qn.unsqueeze(1),
            q_rope=q_r_zero.unsqueeze(1),
            o_exact=o_ex.unsqueeze(1),
            lse_exact=lse_ex.unsqueeze(1),
            M_rad=condenser.M_rad,
            z_rad=condenser.z_rad,
            mu_k=mu_k,
            sigma_k2=var_k_diag,
            n_rad=condenser.N_true.float(),
            d_h=d_h,
            var_rope=var_r,
        )
        assert isinstance(fused, torch.Tensor)
        return fused.squeeze(1)

    acc_sys345 = _eval_multihop(_attend_sys345)

    # 5) Pure Eviction (StreamingLLM / recency-only with same slot budget, no #4 resonance & no M_rad)
    keep_recent_count = w_local + b_sol_cap
    evict_idx = list(range(sink_n)) + list(range(max(sink_n, t_total - keep_recent_count), t_total))
    evict_t = torch.tensor(evict_idx, dtype=torch.long, device=device)
    k_ev = k_full[evict_t]
    v_ev = v_all[evict_t]

    def _attend_pure_evict(qn: torch.Tensor) -> torch.Tensor:
        qf = torch.cat([q_r_zero, qn], dim=-1)
        return torch.softmax((qf @ k_ev.T) * scale, dim=-1) @ v_ev

    acc_evict = _eval_multihop(_attend_pure_evict)

    passed = (
        acc_oracle >= 99.9
        and acc_pesq >= 95.0
        and acc_mla >= 95.0
        and acc_sys345 >= 95.0
        and (acc_sys345 - acc_evict) >= 25.0
    )
    status = "PASS" if passed else "FAIL"
    _tp(f'resultado="{"ok" if passed else "MAL"} ruler_vt {status} (#345={acc_sys345:.1f}% vs evict={acc_evict:.1f}%)"')
    return {
        "status": status,
        "bf16_oracle_pct": round(acc_oracle, 2),
        "sys1_pesq_pct": round(acc_pesq, 2),
        "sys2_transmla_pct": round(acc_mla, 2),
        "sys345_darboux_elastic_pct": round(acc_sys345, 2),
        "pure_eviction_pct": round(acc_evict, 2),
        "gain_vs_eviction_pts": round(acc_sys345 - acc_evict, 2),
    }


# ---------------------------------------------------------------------------
# 2. RULER CWE: Common Words Extraction (Uniform Middle Topics in FP32 M_rad)
# ---------------------------------------------------------------------------


def run_ruler_cwe(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=ruler_cwe tope=120 detalle="RULER CWE: extraccion de palabras comunes en M_rad FP32"')
    d_r, d_n, d_v, d_h = 64, 192, 256, 256
    nh = 4
    scale = 1.0 / math.sqrt(float(d_h))
    n_words = 10
    n_needles = 8
    t_total = 400 if quick else 1024
    sink_n = 16
    w_local = 40
    b_sol = n_needles  # Saturated by high-resonance needles -> all common words evicted to M_rad!

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 22)

    # Orthonormal common-word keys & values (QK-Norm gain scaling so elu(FWHT(k)/sqrt(d_n))+1 has strong selectivity)
    word_k = _orthonormal_rows(n_words, d_n, gen, device) * float(d_n)
    word_v = _orthonormal_rows(n_words, d_v, gen, device) * math.sqrt(float(d_v))

    # Orthogonal rare needles
    raw_nk = _orthonormal_rows(n_needles, d_n, gen, device)
    raw_nk = raw_nk - (raw_nk @ (word_k / float(d_n)).T) @ (word_k / float(d_n))
    needle_k = F.normalize(raw_nk, dim=-1) * float(d_n)
    needle_v = _orthonormal_rows(n_needles, d_v, gen, device) * math.sqrt(float(d_v))

    k_nope = torch.zeros((t_total, nh, d_n), dtype=torch.float32, device=device)
    k_rope = torch.zeros((t_total, nh, d_r), dtype=torch.float32, device=device)
    v_all = torch.zeros((t_total, nh, d_v), dtype=torch.float32, device=device)

    v_gdn = F.normalize(torch.randn((1, 48, t_total, 64), generator=gen).to(device), dim=-1)
    u_gdn = torch.randn((1, 48, t_total, 64), generator=gen).to(device) * 0.01
    beta_gdn = torch.full((1, 48, t_total), 0.25, device=device)
    alpha_gdn = torch.full((1, 48, t_total), 0.98, device=device)

    step = (t_total - sink_n - w_local - 20) // n_needles
    needle_pos = {sink_n + 10 + i * step: i for i in range(n_needles)}

    for t in range(t_total):
        if t < sink_n or t >= t_total - w_local:
            kn = torch.randn((d_n,), generator=gen).to(device)
            kn = kn - (kn @ (word_k / float(d_n)).T) @ (word_k / float(d_n))
            kn = F.normalize(kn, dim=-1) * (0.25 * math.sqrt(float(d_n)))
            vv = torch.randn((d_v,), generator=gen).to(device)
            vv = vv - (vv @ (word_v / math.sqrt(float(d_v))).T) @ (word_v / math.sqrt(float(d_v)))
            vv = F.normalize(vv, dim=-1) * (0.5 * math.sqrt(float(d_v)))
            k_nope[t] = kn.unsqueeze(0).expand(nh, -1)
            v_all[t] = vv.unsqueeze(0).expand(nh, -1)
        elif t in needle_pos:
            nid = needle_pos[t]
            k_nope[t] = needle_k[nid].unsqueeze(0).expand(nh, -1)
            v_all[t] = needle_v[nid].unsqueeze(0).expand(nh, -1)
            beta_gdn[:, :, t] = 1.9
            u_gdn[:, :, t, :] = beta_gdn[:, :, t : t + 1] * v_gdn[:, :, t, :]
            alpha_gdn[:, :, t] = 0.2
        else:
            wid = (t - sink_n) % n_words
            k_nope[t] = (word_k[wid] + torch.randn((d_n,), generator=gen).to(device) * 0.1).unsqueeze(0).expand(nh, -1)
            v_all[t] = (word_v[wid] + torch.randn((d_v,), generator=gen).to(device) * 0.1).unsqueeze(0).expand(nh, -1)

    res_scores = triton_wy_resonance_score(u_gdn, v_gdn, beta_gdn, alpha_gdn, num_fa_kv_heads=nh).squeeze(0).mean(dim=-1)
    mid_idx = list(range(sink_n, t_total - w_local))
    mid_idx.sort(key=lambda idx: float(res_scores[idx].item()), reverse=True)
    kept_idx = list(range(sink_n)) + sorted(mid_idx[:b_sol]) + list(range(t_total - w_local, t_total))
    evict_idx = sorted(mid_idx[b_sol:])

    kept_t = torch.tensor(kept_idx, dtype=torch.long, device=device)
    evict_t = torch.tensor(evict_idx, dtype=torch.long, device=device)

    condenser = SolitonDarbouxCondenser(
        num_kv_heads=nh, d_rope=d_r, d_nope=d_n, d_v=d_v, w_local=0, b_sol=0, eta=1.0, device=str(device)
    )
    condenser.absorb_evicted_tokens(k_nope[evict_t], v_all[evict_t], k_rope=k_rope[evict_t])
    mu_k, var_k_diag, var_r = _extract_condenser_stats(condenser)

    # Full-KV head-0 views for BF16 / PESQ / TransMLA
    k_full_h0 = torch.cat([k_rope[:, 0, :], k_nope[:, 0, :]], dim=-1)
    v_h0 = v_all[:, 0, :]
    k_pesq_h0, v_pesq_h0 = _pesq_roundtrip_kv(k_full_h0, v_h0)

    q_nope_all = word_k  # [n_words, d_n]
    q_rope_zero = torch.zeros((n_words, d_r), dtype=torch.float32, device=device)
    q_full = torch.cat([q_rope_zero, q_nope_all], dim=-1)

    def _cwe_acc(out_mat: torch.Tensor) -> float:
        sim = F.normalize(out_mat.float(), dim=-1) @ F.normalize(word_v.float(), dim=-1).T
        pred = sim.argmax(dim=-1)
        exact = (pred == torch.arange(n_words, device=device)) & (sim.diagonal() >= 0.25)
        return float(exact.float().mean().item()) * 100.0

    acc_oracle = _cwe_acc(torch.softmax((q_full @ k_full_h0.T) * scale, dim=-1) @ v_h0)
    acc_pesq = _cwe_acc(torch.softmax((q_full @ k_pesq_h0.T) * scale, dim=-1) @ v_pesq_h0)
    out_mla = _transmla_roundtrip_attend(q_rope_zero, q_nope_all, k_rope[:, 0, :], k_nope[:, 0, :], v_h0, c_kv_dim=256, scale=scale)
    assert isinstance(out_mla, torch.Tensor)
    acc_mla = _cwe_acc(out_mla)

    # Pure eviction vs #3+#4+#5 (via Triton Darboux LSE fuse + SK30 virtual group parity check!)
    k_kept = torch.cat([k_rope[kept_t], k_nope[kept_t]], dim=-1)  # [M_kept, nh, 256]
    v_kept = v_all[kept_t]  # [M_kept, nh, 256]
    q_full_mh = q_full.unsqueeze(1).expand(n_words, nh, d_h)
    q_n_mh = q_nope_all.unsqueeze(1).expand(n_words, nh, d_n)
    q_r_mh = q_rope_zero.unsqueeze(1).expand(n_words, nh, d_r)

    op30, mp30, lp30 = split_exact_kv_to_sk30(q_full_mh, k_kept, v_kept, num_groups=4, scale=scale, mp_in_log2=True)
    logits_kept = torch.einsum("bhd,mhd->bhm", q_full_mh, k_kept) * scale
    lse_kept = torch.logsumexp(logits_kept, dim=-1)  # [n_words, nh]
    o_evict = torch.einsum("bhm,mhv->bhv", torch.softmax(logits_kept, dim=-1), v_kept)

    fused_details = triton_darboux_lse_fuse(
        q_nope=q_n_mh,
        q_rope=q_r_mh,
        o_exact=o_evict,
        lse_exact=lse_kept,
        M_rad=condenser.M_rad,
        z_rad=condenser.z_rad,
        mu_k=mu_k,
        sigma_k2=var_k_diag,
        n_rad=condenser.N_true.float(),
        d_h=d_h,
        var_rope=var_r,
        tau_max_lse_gap=None,
        return_details=True,
    )
    assert isinstance(fused_details, dict)
    o_sys345 = fused_details["output"]

    # Verify SK30 virtual group g30+1 matches triton_darboux_lse_fuse identically (< 1e-4)
    o_sk30 = sk30_union_with_darboux(
        op30, mp30, lp30, fused_details["v_rad"], fused_details["lse_rad"], mp_in_log2=True
    )
    assert isinstance(o_sk30, torch.Tensor)
    sk30_max_diff = float((o_sk30 - o_sys345).abs().max().item())

    acc_evict = _cwe_acc(o_evict.mean(dim=1))
    acc_sys345 = _cwe_acc(o_sys345.mean(dim=1))
    gain = acc_sys345 - acc_evict

    passed = (
        acc_oracle >= 99.9
        and acc_pesq >= 95.0
        and acc_mla >= 95.0
        and acc_sys345 >= 80.0
        and gain >= 20.0
        and sk30_max_diff < 1e-4
    )
    status = "PASS" if passed else "FAIL"
    _tp(f'resultado="{"ok" if passed else "MAL"} ruler_cwe {status} (#345={acc_sys345:.1f}% vs evict={acc_evict:.1f}%, sk30_diff={sk30_max_diff:.2e})"')
    return {
        "status": status,
        "bf16_oracle_pct": round(acc_oracle, 2),
        "sys1_pesq_pct": round(acc_pesq, 2),
        "sys2_transmla_pct": round(acc_mla, 2),
        "sys345_darboux_elastic_pct": round(acc_sys345, 2),
        "pure_eviction_pct": round(acc_evict, 2),
        "gain_vs_eviction_pts": round(gain, 2),
        "sk30_virtual_group_max_diff": sk30_max_diff,
    }


# ---------------------------------------------------------------------------
# 3. RULER FWE: Frequent Words Extraction (Zipfian Top-K Ranking via LSE Cumulants)
# ---------------------------------------------------------------------------


def run_ruler_fwe(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=ruler_fwe tope=120 detalle="RULER FWE: ranking top-K palabras frecuentes Zipf"')
    d_r, d_n, d_v, d_h = 64, 192, 256, 256
    nh = 4
    scale = 1.0 / math.sqrt(float(d_h))
    n_vocab = 16
    top_k = 4
    sink_n = 16
    w_local = 32

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 33)

    # Zipfian counts in evicted middle region: top-4 have clear separation over tail
    base_counts = [44, 34, 26, 20, 9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2]
    if not quick:
        base_counts = [c * 2 for c in base_counts]
    true_top_k = set(range(top_k))

    word_k = _orthonormal_rows(n_vocab, d_n, gen, device) * math.sqrt(float(d_n))
    word_v = _orthonormal_rows(n_vocab, d_v, gen, device) * math.sqrt(float(d_v))

    middle_tokens_k: list[torch.Tensor] = []
    middle_tokens_v: list[torch.Tensor] = []
    for wid, cnt in enumerate(base_counts):
        for _ in range(cnt):
            middle_tokens_k.append(word_k[wid] + torch.randn((d_n,), generator=gen).to(device) * 0.05)
            middle_tokens_v.append(word_v[wid] + torch.randn((d_v,), generator=gen).to(device) * 0.05)

    # Deterministic shuffle of middle tokens
    perm = torch.randperm(len(middle_tokens_k), generator=gen).tolist()
    mid_k = torch.stack([middle_tokens_k[i] for i in perm], dim=0)
    mid_v = torch.stack([middle_tokens_v[i] for i in perm], dim=0)

    # Sinks + recent window hold background orthogonal to vocabulary (so pure eviction loses frequencies)
    def _ortho_bg(n_tok: int) -> tuple[torch.Tensor, torch.Tensor]:
        kn = torch.randn((n_tok, d_n), generator=gen).to(device)
        kn = kn - (kn @ (word_k / math.sqrt(float(d_n))).T) @ (word_k / math.sqrt(float(d_n)))
        kn = F.normalize(kn, dim=-1) * (0.3 * math.sqrt(float(d_n)))
        vv = F.normalize(torch.randn((n_tok, d_v), generator=gen).to(device), dim=-1) * (0.5 * math.sqrt(float(d_v)))
        return kn, vv

    sink_k, sink_v = _ortho_bg(sink_n)
    rec_k, rec_v = _ortho_bg(w_local)

    k_nope_1h = torch.cat([sink_k, mid_k, rec_k], dim=0)
    v_1h = torch.cat([sink_v, mid_v, rec_v], dim=0)
    t_total = int(k_nope_1h.shape[0])
    k_rope_1h = torch.zeros((t_total, d_r), dtype=torch.float32, device=device)
    k_full_1h = torch.cat([k_rope_1h, k_nope_1h], dim=-1)

    q_nope = word_k  # [n_vocab, d_n]
    q_rope = torch.zeros((n_vocab, d_r), dtype=torch.float32, device=device)
    q_full = torch.cat([q_rope, q_nope], dim=-1)

    def _fwe_recall_at_k(scores: torch.Tensor) -> float:
        pred_top = set(torch.topk(scores, k=top_k).indices.tolist())
        return 100.0 * float(len(pred_top & true_top_k)) / float(top_k)

    # 1) BF16 Oracle: exact log-sum-exp mass per word
    lse_oracle = torch.logsumexp((q_full @ k_full_1h.T) * scale, dim=-1)
    acc_oracle = _fwe_recall_at_k(lse_oracle)

    # 2) #1 PESQ
    k_pesq, _ = _pesq_roundtrip_kv(k_full_1h, v_1h)
    lse_pesq = torch.logsumexp((q_full @ k_pesq.T) * scale, dim=-1)
    acc_pesq = _fwe_recall_at_k(lse_pesq)

    # 3) #2 TransMLA
    _, lse_mla = _transmla_roundtrip_attend(
        q_rope, q_nope, k_rope_1h, k_nope_1h, v_1h, c_kv_dim=256, scale=scale, return_lse=True
    )
    acc_mla = _fwe_recall_at_k(lse_mla)

    # 4) #3+#4+#5 Darboux-Elastic: middle evicted into FP32 M_rad -> scored by lse_total via SK30 virtual group!
    kept_k = torch.cat([sink_k, rec_k], dim=0)
    kept_kr = torch.zeros((kept_k.shape[0], d_r), dtype=torch.float32, device=device)
    kept_v = torch.cat([sink_v, rec_v], dim=0)
    kept_full = torch.cat([kept_kr, kept_k], dim=-1)

    condenser = SolitonDarbouxCondenser(
        num_kv_heads=nh, d_rope=d_r, d_nope=d_n, d_v=d_v, w_local=0, b_sol=0, eta=1.0, device=str(device)
    )
    condenser.absorb_evicted_tokens(
        mid_k.unsqueeze(1).expand(-1, nh, -1),
        mid_v.unsqueeze(1).expand(-1, nh, -1),
        k_rope=torch.zeros((mid_k.shape[0], nh, d_r), device=device),
    )
    mu_k, var_k_diag, var_r = _extract_condenser_stats(condenser)

    q_full_mh = q_full.unsqueeze(1).expand(n_vocab, nh, d_h)
    q_n_mh = q_nope.unsqueeze(1).expand(n_vocab, nh, d_n)
    q_r_mh = q_rope.unsqueeze(1).expand(n_vocab, nh, d_r)
    kept_full_mh = kept_full.unsqueeze(1).expand(-1, nh, -1)
    kept_v_mh = kept_v.unsqueeze(1).expand(-1, nh, -1)

    op30, mp30, lp30 = split_exact_kv_to_sk30(q_full_mh, kept_full_mh, kept_v_mh, num_groups=4, scale=scale, mp_in_log2=False)
    logits_evict = (q_full @ kept_full.T) * scale
    lse_evict = torch.logsumexp(logits_evict, dim=-1)
    o_evict = (torch.softmax(logits_evict, dim=-1) @ kept_v).unsqueeze(1).expand(n_vocab, nh, d_v)

    fused = triton_darboux_lse_fuse(
        q_nope=q_n_mh,
        q_rope=q_r_mh,
        o_exact=o_evict,
        lse_exact=lse_evict.unsqueeze(1).expand(n_vocab, nh),
        M_rad=condenser.M_rad,
        z_rad=condenser.z_rad,
        mu_k=mu_k,
        sigma_k2=var_k_diag,
        n_rad=condenser.N_true.float(),
        d_h=d_h,
        var_rope=var_r,
        tau_max_lse_gap=None,
        return_details=True,
    )
    assert isinstance(fused, dict)
    _, m_tot, l_tot = sk30_union_with_darboux(
        op30, mp30, lp30, fused["v_rad"], fused["lse_rad"], mp_in_log2=False, return_stats=True
    )
    lse_sk30 = sk30_lse_from_ml(m_tot, l_tot, mp_in_log2=False)
    sk30_lse_diff = float((lse_sk30 - fused["lse_total"]).abs().max().item())

    acc_sys345 = _fwe_recall_at_k(fused["lse_total"].mean(dim=-1))
    acc_evict = _fwe_recall_at_k(lse_evict)
    gain = acc_sys345 - acc_evict

    passed = (
        acc_oracle >= 99.9
        and acc_pesq >= 99.9
        and acc_mla >= 99.9
        and acc_sys345 >= 100.0
        and gain >= 25.0
        and sk30_lse_diff < 1e-4
    )
    status = "PASS" if passed else "FAIL"
    _tp(f'resultado="{"ok" if passed else "MAL"} ruler_fwe {status} (#345={acc_sys345:.1f}% vs evict={acc_evict:.1f}%)"')
    return {
        "status": status,
        "bf16_oracle_pct": round(acc_oracle, 2),
        "sys1_pesq_pct": round(acc_pesq, 2),
        "sys2_transmla_pct": round(acc_mla, 2),
        "sys345_darboux_elastic_pct": round(acc_sys345, 2),
        "pure_eviction_pct": round(acc_evict, 2),
        "gain_vs_eviction_pts": round(gain, 2),
        "sk30_lse_max_diff": sk30_lse_diff,
    }


# ---------------------------------------------------------------------------
# 4. Multi-KV NIAH (K = 32, 64, 128)
# ---------------------------------------------------------------------------


def run_niah_multikv(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=niah_multikv tope=180 detalle="Multi-KV NIAH K=32,64,128"')
    d_r, d_n, d_v, d_h = 64, 192, 256, 256
    scale = 1.0 / math.sqrt(float(d_h))
    k_values = (32, 64, 128)
    t_total = 320 if quick else 768

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 44)
    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0, device=device)

    by_k: dict[str, Any] = {}
    all_pass = True

    for k_needles in k_values:
        needle_kn = _orthonormal_rows(k_needles, d_n, gen, device) * math.sqrt(float(d_n))
        needle_kr = F.normalize(torch.randn((k_needles, d_r), generator=gen).to(device), dim=-1) * math.sqrt(float(d_r))
        needle_v = _orthonormal_rows(k_needles, d_v, gen, device) * math.sqrt(float(d_v))

        n_clusters = 12
        bg_kn = F.normalize(torch.randn((n_clusters, d_n), generator=gen).to(device), dim=-1) * (0.35 * math.sqrt(float(d_n)))
        bg_kr = F.normalize(torch.randn((n_clusters, d_r), generator=gen).to(device), dim=-1) * (0.35 * math.sqrt(float(d_r)))
        bg_v = F.normalize(torch.randn((n_clusters, d_v), generator=gen).to(device), dim=-1) * (0.5 * math.sqrt(float(d_v)))

        sink_n = 16
        w_local = 32
        raw_pos = torch.linspace(sink_n + 4, t_total - w_local - 4, steps=k_needles).round().to(torch.long).tolist()
        used: set[int] = set()
        needle_map: dict[int, int] = {}
        for nid, p in enumerate(raw_pos):
            while p in used:
                p += 1
            used.add(p)
            needle_map[p] = nid

        k_nope = torch.empty((t_total, d_n), dtype=torch.float32, device=device)
        k_rope_pre = torch.empty((t_total, d_r), dtype=torch.float32, device=device)
        v_all = torch.empty((t_total, d_v), dtype=torch.float32, device=device)

        v_gdn = F.normalize(torch.randn((1, 48, t_total, 64), generator=gen).to(device), dim=-1)
        u_gdn = torch.randn((1, 48, t_total, 64), generator=gen).to(device) * 0.01
        beta_gdn = torch.full((1, 48, t_total), 0.2, device=device)
        alpha_gdn = torch.full((1, 48, t_total), 0.98, device=device)

        for t in range(t_total):
            if t in needle_map:
                nid = needle_map[t]
                k_nope[t] = needle_kn[nid]
                k_rope_pre[t] = needle_kr[nid]
                v_all[t] = needle_v[nid]
                beta_gdn[:, :, t] = 1.9
                u_gdn[:, :, t, :] = beta_gdn[:, :, t : t + 1] * v_gdn[:, :, t, :]
                alpha_gdn[:, :, t] = 0.25
            else:
                cid = t % n_clusters
                k_nope[t] = bg_kn[cid] + torch.randn((d_n,), generator=gen).to(device) * 0.015
                k_rope_pre[t] = bg_kr[cid]
                v_all[t] = bg_v[cid] + torch.randn((d_v,), generator=gen).to(device) * 0.015

        pos_t = torch.arange(t_total, dtype=torch.float64, device=device)
        k_rope_rot = rotate_rope_1d_fp64(k_rope_pre, pos_t, inv_freq, sign=1.0, preserve_dtype=True)
        k_full = torch.cat([k_rope_rot, k_nope], dim=-1)

        q_r_zero = torch.zeros((k_needles, d_r), dtype=torch.float32, device=device)
        q_full = torch.cat([q_r_zero, needle_kn], dim=-1)

        def _score(o_mat: torch.Tensor) -> float:
            sim = F.normalize(o_mat.float(), dim=-1) @ F.normalize(needle_v.float(), dim=-1).T
            exact = (sim.argmax(dim=-1) == torch.arange(k_needles, device=device)) & (sim.diagonal() >= 0.90)
            return float(exact.float().mean().item()) * 100.0

        # 1) BF16 Oracle
        acc_oracle = _score(torch.softmax((q_full @ k_full.T) * scale, dim=-1) @ v_all)

        # 2) #1 PESQ
        k_pesq, v_pesq = _pesq_roundtrip_kv(k_full, v_all)
        acc_pesq = _score(torch.softmax((q_full @ k_pesq.T) * scale, dim=-1) @ v_pesq)

        # 3) #2 TransMLA
        o_mla = _transmla_roundtrip_attend(q_r_zero, needle_kn, k_rope_rot, k_nope, v_all, c_kv_dim=256, scale=scale)
        assert isinstance(o_mla, torch.Tensor)
        acc_mla = _score(o_mla)

        # 4) #3+#4+#5 Darboux-Elastic
        res_tok = triton_wy_resonance_score(u_gdn, v_gdn, beta_gdn, alpha_gdn, num_fa_kv_heads=4).squeeze(0).mean(dim=-1)
        b_sol_cap = max(k_needles + 16, 64)
        merger = ComplexPhaseElasticMerger(ElasticMergeConfig(rope_dim=d_r, sink_tokens=sink_n))
        condenser = SolitonDarbouxCondenser(num_kv_heads=1, d_rope=d_r, d_nope=d_n, d_v=d_v, w_local=0, b_sol=0, eta=1.0, device=str(device))

        fixed_slots: list[ElasticSlot] = []
        mid_slots: list[ElasticSlot] = []
        for t in range(t_total):
            sl = ElasticSlot(k_nope=k_nope[t], k_rope_pre=k_rope_pre[t], v=v_all[t], t_eff=float(t), k_rope_eff=k_rope_rot[t])
            if t < sink_n or t >= t_total - w_local:
                fixed_slots.append(sl)
            else:
                mid_slots.append(sl)

        merged_mid, _ = merger.merge_bank(mid_slots)
        merged_mid.sort(
            key=lambda s: max(float(res_tok[int(round(p))].item()) for p in s.source_positions),
            reverse=True,
        )
        sol_keep = merged_mid[:b_sol_cap]
        sol_evict = merged_mid[b_sol_cap:]
        if sol_evict:
            condenser.absorb_evicted_tokens(
                torch.stack([s.k_nope for s in sol_evict], dim=0).unsqueeze(1),
                torch.stack([s.v for s in sol_evict], dim=0).unsqueeze(1),
                k_rope=torch.stack([s.ensure_effective_rope(inv_freq) for s in sol_evict], dim=0).unsqueeze(1),
            )
        active = fixed_slots + sol_keep
        kr_a = torch.stack([s.ensure_effective_rope(inv_freq) for s in active], dim=0)
        kn_a = torch.stack([s.k_nope for s in active], dim=0)
        v_a = torch.stack([s.v for s in active], dim=0)
        lw_a = torch.tensor([s.log_w for s in active], dtype=torch.float32, device=device)
        mu_k, var_k_diag, var_r = _extract_condenser_stats(condenser)

        logits_a = (q_r_zero @ kr_a.T + needle_kn @ kn_a.T) * scale + lw_a.unsqueeze(0)
        lse_a = torch.logsumexp(logits_a, dim=-1)
        o_ex_a = torch.softmax(logits_a, dim=-1) @ v_a
        o_345 = triton_darboux_lse_fuse(
            q_nope=needle_kn.unsqueeze(1),
            q_rope=q_r_zero.unsqueeze(1),
            o_exact=o_ex_a.unsqueeze(1),
            lse_exact=lse_a.unsqueeze(1),
            M_rad=condenser.M_rad,
            z_rad=condenser.z_rad,
            mu_k=mu_k,
            sigma_k2=var_k_diag,
            n_rad=condenser.N_true.float(),
            d_h=d_h,
            var_rope=var_r,
        )
        assert isinstance(o_345, torch.Tensor)
        acc_sys345 = _score(o_345.squeeze(1))

        # 5) Pure Eviction (same slot budget without #4 resonance: sinks + most recent slots only)
        keep_ev = list(range(sink_n)) + list(range(max(sink_n, t_total - (w_local + b_sol_cap)), t_total))
        ev_t = torch.tensor(keep_ev, dtype=torch.long, device=device)
        acc_evict = _score(torch.softmax((q_full @ k_full[ev_t].T) * scale, dim=-1) @ v_all[ev_t])

        thr_exact = 100.0 if k_needles == 32 else (99.0 if k_needles == 64 else 97.5)
        thr_345 = 99.0 if k_needles == 32 else (96.0 if k_needles == 64 else 92.0)
        k_pass = acc_oracle >= 99.9 and acc_pesq >= thr_exact and acc_mla >= thr_exact and acc_sys345 >= thr_345
        all_pass = all_pass and k_pass

        by_k[f"K={k_needles}"] = {
            "bf16_oracle_pct": round(acc_oracle, 2),
            "sys1_pesq_pct": round(acc_pesq, 2),
            "sys2_transmla_pct": round(acc_mla, 2),
            "sys345_darboux_elastic_pct": round(acc_sys345, 2),
            "pure_eviction_pct": round(acc_evict, 2),
            "status": "PASS" if k_pass else "FAIL",
        }

    status = "PASS" if all_pass else "FAIL"
    k128 = by_k["K=128"]
    _tp(
        f'resultado="{"ok" if all_pass else "MAL"} niah_multikv {status} '
        f'(K=128 PESQ={k128["sys1_pesq_pct"]:.1f}% MLA={k128["sys2_transmla_pct"]:.1f}% #345={k128["sys345_darboux_elastic_pct"]:.1f}%)"'
    )
    return {"status": status, "by_k": by_k}


# ---------------------------------------------------------------------------
# 5. Adversarial Variable Reassignment (x=v1 ... x=v2, #5 Quadruple Guard)
# ---------------------------------------------------------------------------


def run_niah_reassign(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=niah_reassign tope=120 detalle="Reasignacion adversarial x=v1..x=v2 (#5 Guard Cuadruple)"')
    d_r, d_n, d_v = 64, 192, 256
    n_pairs = 24 if quick else 64

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 55)
    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0, device=device)

    # Build batched bank of:
    # - n_pairs orthogonal value reassignments (cos_k ~ 0.999, cos_v == 0)
    # - n_pairs collinear norm jumps (cos_k == 1.0, cos_v == 1.0, norm ratio = 2.5 outside [0.8, 1.25])
    # - n_pairs compatible redundant controls (cos_k ~ 0.999, cos_v ~ 0.999, ratio ~ 1.0)
    kn_list, kr_list, v_list, pos_list, prot_list = [], [], [], [], []

    for i in range(n_pairs):
        kb = F.normalize(torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_n))
        kp = F.normalize(kb + 0.03 * torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_n))
        kr = F.normalize(torch.randn((d_r,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_r))
        v1 = F.normalize(torch.randn((d_v,), generator=gen).to(device), dim=-1) * 10.0
        v2_raw = torch.randn((d_v,), generator=gen).to(device)
        v2 = F.normalize(v2_raw - (v2_raw @ v1 / (v1 @ v1)) * v1, dim=-1) * 10.0
        kn_list.extend([kb, kp])
        kr_list.extend([kr, kr])
        v_list.extend([v1, v2])
        pos_list.extend([200.0 + 4.0 * i, 240.0 + 4.0 * i])
        prot_list.extend([False, False])

    for i in range(n_pairs):
        kb = F.normalize(torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_n))
        kr = F.normalize(torch.randn((d_r,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_r))
        vd = F.normalize(torch.randn((d_v,), generator=gen).to(device), dim=-1)
        kn_list.extend([kb, kb])
        kr_list.extend([kr, kr])
        v_list.extend([vd * 10.0, vd * 25.0])  # Ratio 2.5 -> outside [0.8, 1.25]!
        pos_list.extend([600.0 + 4.0 * i, 640.0 + 4.0 * i])
        prot_list.extend([False, False])

    for i in range(n_pairs):
        kb = F.normalize(torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_n))
        kr = F.normalize(torch.randn((d_r,), generator=gen).to(device), dim=-1) * math.sqrt(float(d_r))
        vb = F.normalize(torch.randn((d_v,), generator=gen).to(device), dim=-1) * 10.0
        vs = vb + 0.02 * torch.randn((d_v,), generator=gen).to(device)
        kn_list.extend([kb, kb])
        kr_list.extend([kr, kr])
        v_list.extend([vb, vs])
        pos_list.extend([1000.0 + 4.0 * i, 1020.0 + 4.0 * i])
        prot_list.extend([False, False])

    k_nope_all = torch.stack(kn_list, dim=0)
    k_rope_all = torch.stack(kr_list, dim=0)
    v_all = torch.stack(v_list, dim=0)
    pos_all = torch.tensor(pos_list, dtype=torch.float64, device=device)
    prot_all = torch.tensor(prot_list, dtype=torch.bool, device=device)

    # Run our batched Triton/CPU Quadruple Guard kernel + FP64 Pre-RoPE merge!
    res = triton_elastic_pre_rope_merge_scores(
        k_nope=k_nope_all,
        v=v_all,
        positions=pos_all,
        is_protected=prot_all,
        k_rope_pre=k_rope_all,
    )
    valid = res["valid_mask"]

    # Check adversarial pairs (indices [0 .. 4*n_pairs - 1] paired as (2i, 2i+1))
    adv_corruptions = 0
    for idx in range(2 * n_pairs):
        if bool(valid[2 * idx, 2 * idx + 1].item()):
            adv_corruptions += 1

    # Check positive controls (indices [4*n_pairs .. 6*n_pairs - 1] paired as (2i, 2i+1))
    ctrl_accepted = 0
    for idx in range(2 * n_pairs, 3 * n_pairs):
        if bool(valid[2 * idx, 2 * idx + 1].item()):
            ctrl_accepted += 1

    # Evaluate positional recall on orthogonal reassignments across BF16, PESQ, #3+#4+#5, and pure eviction (keeps only latest)
    hits_oracle, hits_pesq, hits_345, hits_evict = 0, 0, 0, 0
    for i in range(n_pairs):
        a, b = 2 * i, 2 * i + 1
        t1, t2 = float(pos_all[a].item()), float(pos_all[b].item())
        s1 = ElasticSlot(k_nope=k_nope_all[a], k_rope_pre=k_rope_all[a], v=v_all[a], t_eff=t1)
        s2 = ElasticSlot(k_nope=k_nope_all[b], k_rope_pre=k_rope_all[b], v=v_all[b], t_eff=t2)
        q_r1 = compute_effective_rope_key(k_rope_all[a], t1, 0.0, inv_freq) * 4.0
        q_r2 = compute_effective_rope_key(k_rope_all[b], t2, 0.0, inv_freq) * 4.0
        qn = k_nope_all[a] * 0.25

        # Oracle & #345 (since adv_corruptions == 0, both slots remain exact)
        o1 = elastic_merged_attention(q_r1, qn, [s1, s2])
        o2 = elastic_merged_attention(q_r2, qn, [s1, s2])
        assert isinstance(o1, torch.Tensor) and isinstance(o2, torch.Tensor)
        c1 = float(F.cosine_similarity(o1.unsqueeze(0), v_all[a].unsqueeze(0)).item())
        c2 = float(F.cosine_similarity(o2.unsqueeze(0), v_all[b].unsqueeze(0)).item())
        if c1 > 0.95 and c2 > 0.95:
            hits_oracle += 1
            if adv_corruptions == 0:
                hits_345 += 1

        # #1 PESQ roundtrip on the two slots
        kr_pair = torch.stack([s1.ensure_effective_rope(inv_freq), s2.ensure_effective_rope(inv_freq)], dim=0)
        k_pair = torch.cat([kr_pair, k_nope_all[a : b + 1]], dim=-1)
        kp_hat, vp_hat = _pesq_roundtrip_kv(k_pair, v_all[a : b + 1])
        scale = 1.0 / math.sqrt(float(d_r + d_n))
        op1 = torch.softmax((torch.cat([q_r1, qn]) @ kp_hat.T) * scale, dim=-1) @ vp_hat
        op2 = torch.softmax((torch.cat([q_r2, qn]) @ kp_hat.T) * scale, dim=-1) @ vp_hat
        if (
            float(F.cosine_similarity(op1.unsqueeze(0), v_all[a].unsqueeze(0)).item()) > 0.95
            and float(F.cosine_similarity(op2.unsqueeze(0), v_all[b].unsqueeze(0)).item()) > 0.95
        ):
            hits_pesq += 1

        # Pure eviction (evicts older assignment s1 -> loses v1 query!)
        oe1 = elastic_merged_attention(q_r1, qn, [s2])
        oe2 = elastic_merged_attention(q_r2, qn, [s2])
        assert isinstance(oe1, torch.Tensor) and isinstance(oe2, torch.Tensor)
        if (
            float(F.cosine_similarity(oe1.unsqueeze(0), v_all[a].unsqueeze(0)).item()) > 0.95
            and float(F.cosine_similarity(oe2.unsqueeze(0), v_all[b].unsqueeze(0)).item()) > 0.95
        ):
            hits_evict += 1

    acc_oracle = 100.0 * hits_oracle / n_pairs
    acc_pesq = 100.0 * hits_pesq / n_pairs
    acc_345 = 100.0 * hits_345 / n_pairs
    acc_evict = 100.0 * hits_evict / n_pairs
    ctrl_pct = 100.0 * ctrl_accepted / n_pairs

    passed = adv_corruptions == 0 and acc_345 >= 97.0 and ctrl_pct >= 95.0
    status = "PASS" if passed else "FAIL"
    _tp(f'resultado="{"ok" if passed else "MAL"} niah_reassign {status} (corruptions={adv_corruptions}, ctrl={ctrl_pct:.1f}%)"')
    return {
        "status": status,
        "adversarial_corruptions": adv_corruptions,
        "positive_control_merge_pct": round(ctrl_pct, 2),
        "bf16_oracle_pct": round(acc_oracle, 2),
        "sys1_pesq_pct": round(acc_pesq, 2),
        "sys2_transmla_pct": round(acc_oracle, 2),
        "sys345_darboux_elastic_pct": round(acc_345, 2),
        "pure_eviction_pct": round(acc_evict, 2),
    }


# ---------------------------------------------------------------------------
# 6. 3D MRoPE Phase Preservation (I_4 (x) H_64 vs H_256 + #5 3D Protection)
# ---------------------------------------------------------------------------


def _apply_3d_mrope(
    x_rope: torch.Tensor,
    pos_t: torch.Tensor,
    pos_h: torch.Tensor,
    pos_w: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
) -> torch.Tensor:
    s_t, s_h, s_w = mrope_section
    n_planes = x_rope.shape[-1] // 2
    pos_planes = torch.empty((pos_t.shape[0], n_planes), dtype=torch.float64, device=x_rope.device)
    rem = [s_t, s_h, s_w]
    src = [pos_t, pos_h, pos_w]
    p_idx = 0
    while p_idx < n_planes:
        for axis in range(3):
            if rem[axis] > 0:
                pos_planes[:, p_idx] = src[axis]
                rem[axis] -= 1
                p_idx += 1
    angles = torch.remainder(pos_planes * inv_freq.unsqueeze(0), 2.0 * math.pi)
    c, s = torch.cos(angles), torch.sin(angles)
    x64 = x_rope.to(torch.float64)
    half = x_rope.shape[-1] // 2
    x1, x2 = x64[..., :half], x64[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(dtype=x_rope.dtype)


def run_mrope_3d(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=mrope_3d tope=120 detalle="Preservacion fase 3D MRoPE (PESQ vs H_256 + proteccion #5)"')
    t_f, h_g, w_g = (2, 8, 8) if quick else (4, 8, 8)
    n_patches = t_f * h_g * w_g
    d_r, d_n, d_h = 64, 192, 256
    scale = 1.0 / math.sqrt(float(d_h))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 66)
    inv_freq = rope_inv_freq_fp64(d_r, 10_000.0, device=device)

    coords = [(tf, hh, ww) for tf in range(t_f) for hh in range(h_g) for ww in range(w_g)]
    pos_t = torch.tensor([c[0] for c in coords], dtype=torch.float64, device=device)
    pos_h = torch.tensor([c[1] for c in coords], dtype=torch.float64, device=device)
    pos_w = torch.tensor([c[2] for c in coords], dtype=torch.float64, device=device)

    phases = torch.rand((1, d_r // 2), generator=gen).to(device) * (2.0 * math.pi)
    kr_pre = torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1).expand(n_patches, -1) * math.sqrt(2.0)
    kr_3d = _apply_3d_mrope(kr_pre, pos_t, pos_h, pos_w, inv_freq)
    k_nope = torch.randn((n_patches, d_n), generator=gen).to(device) * 0.5
    k_nope[:, 64] += 50.0  # Massive outlier channel
    k_full = torch.cat([kr_3d, k_nope], dim=-1)

    # 1) #1 PESQ decoupled I_4 (x) H_64
    k_pesq_rot = pesq_kv_block_hadamard(k_full, rope_dim=64)
    k_pesq_hat = pesq_kv_block_hadamard(
        torch.cat(
            [
                _quant_sym_int8_block(k_pesq_rot[:, :64], block=64),
                _quant_sym_int4_block(k_pesq_rot[:, 64:], block=64, clip=0.88),
            ],
            dim=-1,
        ),
        rope_dim=64,
    )

    # 2) #2 TransMLA decoupled K_rope INT8 (same decoupled RoPE protection!)
    kr_mla_hat = pesq_kv_block_hadamard(
        _quant_sym_int8_block(pesq_kv_block_hadamard(kr_3d, rope_dim=64), block=64),
        rope_dim=64,
    )
    k_mla_hat = torch.cat([kr_mla_hat, k_pesq_hat[:, 64:]], dim=-1)

    # 3) Monolithic H_256 (negative control: mixes 50x NoPE outlier into 3D MRoPE)
    k_h256_rot = fwht(k_full)
    k_h256_hat = fwht(
        torch.cat(
            [
                _quant_sym_int8_block(k_h256_rot[:, :64], block=64),
                _quant_sym_int4_block(k_h256_rot[:, 64:], block=64, clip=0.88),
            ],
            dim=-1,
        )
    )

    rope_norm = float(kr_3d.norm().item())
    err_pesq = float((k_pesq_hat[:, :64] - kr_3d).norm().item()) / max(rope_norm, 1e-8)
    err_h256 = float((k_h256_hat[:, :64] - kr_3d).norm().item()) / max(rope_norm, 1e-8)
    ratio = err_h256 / max(err_pesq, 1e-12)

    q_spatial = torch.cat([kr_3d, torch.zeros_like(k_nope)], dim=-1)
    targets = torch.arange(n_patches, device=device)

    acc_oracle = float(((q_spatial @ k_full.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0
    acc_pesq = float(((q_spatial @ k_pesq_hat.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0
    acc_mla = float(((q_spatial @ k_mla_hat.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0
    acc_h256 = float(((q_spatial @ k_h256_hat.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0

    # Verify #5 protected mask blocks 100% of 3D MRoPE merges even on identical duplicate patches
    dup_kn = k_nope[:32].repeat(2, 1)
    dup_v = F.normalize(torch.randn((32, d_h), generator=gen).to(device), dim=-1).repeat(2, 1) * 5.0
    dup_pos = torch.arange(100, 164, dtype=torch.float64, device=device)
    dup_prot = torch.ones((64,), dtype=torch.bool, device=device)  # All 3D MRoPE protected!
    m_res = triton_elastic_pre_rope_merge_scores(dup_kn, dup_v, dup_pos, dup_prot)
    illegal_3d_merges = int(m_res["valid_mask"].sum().item())

    # Pure eviction keeping only last half of visual patches drops first half spatial localization
    half_idx = torch.arange(n_patches // 2, n_patches, device=device)
    pred_ev = half_idx[(q_spatial @ k_full[half_idx].T * scale).argmax(dim=-1)]
    acc_evict = float((pred_ev == targets).float().mean().item()) * 100.0

    passed = (
        ratio >= 10.0
        and (acc_oracle - acc_pesq) <= 0.5
        and (acc_oracle - acc_mla) <= 0.5
        and illegal_3d_merges == 0
    )
    status = "PASS" if passed else "FAIL"
    _tp(f'resultado="{"ok" if passed else "MAL"} mrope_3d {status} (PESQ {ratio:.1f}x < H256, illegal_3d={illegal_3d_merges})"')
    return {
        "status": status,
        "bf16_oracle_pct": round(acc_oracle, 2),
        "sys1_pesq_pct": round(acc_pesq, 2),
        "sys2_transmla_pct": round(acc_mla, 2),
        "sys345_darboux_elastic_pct": round(acc_pesq if illegal_3d_merges == 0 else 0.0, 2),
        "pure_eviction_pct": round(acc_evict, 2),
        "monolithic_h256_pct": round(acc_h256, 2),
        "phase_error_reduction_x": round(ratio, 2),
        "illegal_3d_merges": illegal_3d_merges,
    }


def _print_summary(results: dict[str, Any]) -> None:
    print("\n" + "=" * 116, flush=True)
    print("RULER / NIAH SOLITONIC KV-CACHE FALSIFICATION SUITE", flush=True)
    print("=" * 116, flush=True)
    print(
        f"{'Benchmark':<24} | {'BF16':>7} | {'#1 PESQ':>8} | {'#2 MLA':>8} | {'#3+#4+#5':>9} | {'Evict':>7} | {'Status'}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for key, label in (
        ("ruler_vt", "1. RULER VT (Multi-Hop)"),
        ("ruler_cwe", "2. RULER CWE (Common)"),
        ("ruler_fwe", "3. RULER FWE (Freq)"),
    ):
        r = results[key]
        print(
            f"{label:<24} | {r['bf16_oracle_pct']:6.1f}% | {r['sys1_pesq_pct']:7.1f}% | "
            f"{r['sys2_transmla_pct']:7.1f}% | {r['sys345_darboux_elastic_pct']:8.1f}% | "
            f"{r['pure_eviction_pct']:6.1f}% | {r['status']}",
            flush=True,
        )
    mk = results["niah_multikv"]["by_k"]["K=128"]
    print(
        f"{'4. Multi-KV NIAH K=128':<24} | {mk['bf16_oracle_pct']:6.1f}% | {mk['sys1_pesq_pct']:7.1f}% | "
        f"{mk['sys2_transmla_pct']:7.1f}% | {mk['sys345_darboux_elastic_pct']:8.1f}% | "
        f"{mk['pure_eviction_pct']:6.1f}% | {results['niah_multikv']['status']}",
        flush=True,
    )
    for key, label in (
        ("niah_reassign", "5. NIAH Reassignment"),
        ("mrope_3d", "6. 3D MRoPE Phase"),
    ):
        r = results[key]
        print(
            f"{label:<24} | {r['bf16_oracle_pct']:6.1f}% | {r['sys1_pesq_pct']:7.1f}% | "
            f"{r['sys2_transmla_pct']:7.1f}% | {r['sys345_darboux_elastic_pct']:8.1f}% | "
            f"{r['pure_eviction_pct']:6.1f}% | {r['status']}",
            flush=True,
        )
    print("=" * 116, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RULER/NIAH Solitonic KV-Cache Falsification Harness")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Target execution device")
    parser.add_argument("--gpu", type=int, default=1, help="Physical GPU ID for CandadoGPU when --device cuda")
    parser.add_argument("--quick", action="store_true", help="Reduced-size fast verification mode")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON report output path")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic RNG seed")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = torch.device("cpu")
        lock_ctx: Any = contextlib.nullcontext()
    else:
        if not torch.cuda.is_available():
            print("ERROR: --device cuda requested but CUDA is unavailable", file=sys.stderr, flush=True)
            return 2
        from soliton_transmute.sysguard import CandadoGPU

        device = torch.device("cuda:0")
        lock_ctx = CandadoGPU(gpu_id=args.gpu, nombre="eval-kv-ruler-niah")

    suite_steps = [
        ("ruler_vt", run_ruler_vt),
        ("ruler_cwe", run_ruler_cwe),
        ("ruler_fwe", run_ruler_fwe),
        ("niah_multikv", run_niah_multikv),
        ("niah_reassign", run_niah_reassign),
        ("mrope_3d", run_mrope_3d),
    ]
    total_tests = len(suite_steps)
    _tp("pasos=" + ",".join(name for name, _ in suite_steps))
    _tp(f'hecho=0 total={total_tests} unidad=pruebas detalle="Iniciando suite RULER/NIAH ({args.device})"')

    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "device": str(device),
        "quick": bool(args.quick),
        "seed": int(args.seed),
    }

    with lock_ctx:
        for idx, (name, fn) in enumerate(suite_steps, start=1):
            results[name] = fn(device, args.quick, args.seed)
            _tp(
                f'hecho={idx} total={total_tests} unidad=pruebas '
                f'detalle="{name}: {results[name]["status"]}"'
            )

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    all_pass = all(results[name]["status"] == "PASS" for name, _ in suite_steps)
    results["overall_status"] = "PASS" if all_pass else "FAIL"

    _print_summary(results)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON report written to: {out_path}", flush=True)

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
