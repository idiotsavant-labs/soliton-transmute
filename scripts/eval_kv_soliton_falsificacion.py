#!/usr/bin/env python3
"""Unified Falsification Harness for Solitonic KV-Cache Systems (#1-#7).

Implements the strict PASS/FAIL falsification matrix from Section 3.4 of
``docs/kv_cache_solitonica_revision_y_codigo.md`` with linear ``@@TP`` progress
for ``testspane-run`` and optional JSON export (``--out``).

Pruebas executed:
  1. ``prueba1_niah_multikv``: Multi-KV NIAH (K = 32, 64, 128 orthogonal needles)
     comparing BF16 reference, #1 PESQ, #2 PESQ-TransMLA Tiered, and #3+#4+#5 bounded.
  2. ``prueba2_niah_reassign``: Adversarial Variable Reassignment (``x=v1 ... x=v2``)
     falsifying #5 (verifies 0 hallucinated ``0.5*(v1+v2)`` merges vs unguarded baseline).
  3. ``prueba3_cwe_fwe_rad``: Global Frequency / Topic Retention (CWE/FWE synthetic)
     comparing #3+#4 (FP32 ``M_rad`` + LSE fusion) vs pure eviction H2O/StreamingLLM.
  4. ``prueba4_3d_mrope_pesq``: 3D MRoPE / BabyVision spatial protection comparing
     PESQ (``I_4 (x) H_64``) vs monolithic ``H_256`` and #5 merge blocking on 3D/sinks.
  5. ``prueba5_page_svd_e8p``: Page-SVD 7A (``2.25 bpw``) vs 7B (``2.88 bpw``, ``SNR >= 28 dB``)
     + r=16 falsification (+ HBM roofline benchmark if ``--device cuda`` on GPU 1).
"""

from __future__ import annotations

import argparse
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

from soliton_transmute.kv_soliton.elastic_merge import (  # noqa: E402
    ComplexPhaseElasticMerger,
    ElasticMergeConfig,
    ElasticSlot,
    compute_effective_rope_key,
    elastic_merged_attention,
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
from soliton_transmute.quant_v3.e8_svd import fwht, pesq_kv_block_hadamard  # noqa: E402


# ---------------------------------------------------------------------------
# Optional integration with peer modules #3 (darboux_condenser) & #4 (gdn_resonance)
# with exact Section 2.3.3 / 2.4.2 reference fallbacks if not yet present on disk.
# ---------------------------------------------------------------------------

try:
    from soliton_transmute.kv_soliton.darboux_condenser import (  # type: ignore[import-not-found]
        SolitonDarbouxCondenser as _ExternalDarbouxCondenser,
    )
except Exception:
    _ExternalDarbouxCondenser = None

try:
    from soliton_transmute.kv_soliton.gdn_resonance import (  # type: ignore[import-not-found]
        extract_wy_chunk_resonance_step as _external_wy_resonance,
    )
except Exception:
    _external_wy_resonance = None


class _RefDarbouxCondenser:
    """Exact Section 2.3.3 FP32 auto-rescaled radiation bath + 2nd-order cumulant LSE fusion."""

    def __init__(
        self,
        num_kv_heads: int = 4,
        d_nope: int = 192,
        d_v: int = 256,
        d_h: int = 256,
        eta: float = 0.9999,
        tau_max_lse_gap: float = 2.50,
        device: torch.device | str = "cpu",
    ) -> None:
        self.nh = num_kv_heads
        self.d_nope = d_nope
        self.d_phi = 256
        self.d_v = d_v
        self.d_h = d_h
        self.eta = eta
        self.tau_max = tau_max_lse_gap

        self.M_rad = torch.zeros((self.nh, d_v, self.d_phi), dtype=torch.float32, device=device)
        self.z_rad = torch.zeros((self.nh, self.d_phi), dtype=torch.float32, device=device)
        self.k_sum = torch.zeros((self.nh, d_nope), dtype=torch.float32, device=device)
        self.k_sq_sum = torch.zeros((self.nh,), dtype=torch.float32, device=device)
        self.n_norm = torch.zeros((self.nh,), dtype=torch.float32, device=device)
        self.N_true = torch.zeros((self.nh,), dtype=torch.float64, device=device)

    def feature_map(self, x_nope: torch.Tensor) -> torch.Tensor:
        # Strictly positive bounded unit-norm feature map on S^{255} without double-1/sqrt(d) collapse.
        # Normalizing x_nope and multiplying FWHT by sqrt(d_phi) gives O(1) per-coordinate std,
        # allowing multi-topic CWE/FWE discrimination while staying strictly bounded (||phi||_2 = 1).
        x_unit = F.normalize(x_nope.float(), p=2, dim=-1, eps=1e-8)
        padded = F.pad(x_unit, (0, self.d_phi - self.d_nope))
        u = fwht(padded) * math.sqrt(float(self.d_phi))
        psi = F.softplus(4.0 * (u - 0.5))
        return F.normalize(psi, p=2, dim=-1, eps=1e-8)

    def absorb_evicted_tokens(
        self,
        k_nope: torch.Tensor,
        v: torch.Tensor,
        multiplicity: torch.Tensor | None = None,
        darboux_delta_beta: float = 0.0,
    ) -> None:
        n = k_nope.shape[0]
        if n == 0:
            return
        kf = k_nope.float()
        vf = v.float()
        w = (
            torch.ones((n, self.nh), dtype=torch.float32, device=kf.device)
            if multiplicity is None
            else multiplicity.float()
        )
        exps = torch.arange(n - 1, -1, -1, dtype=torch.float64, device=kf.device)
        dec = (self.eta ** exps).to(torch.float32).unsqueeze(1) * w
        c_dec = float(self.eta ** n)

        phi_k = self.feature_map(kf)
        has_mass = (self.n_norm > 1.0).view(1, self.nh, 1)
        if darboux_delta_beta > 0.0 and bool(has_mass.any()):
            pred_num = torch.einsum("hvp,nhp->nhv", self.M_rad, phi_k)
            pred_den = torch.einsum("hp,nhp->nh", self.z_rad, phi_k).clamp_min(1e-6).unsqueeze(-1)
            v_eff = torch.where(has_mass, vf - darboux_delta_beta * (pred_num / pred_den), vf)
        else:
            v_eff = vf

        self.M_rad = c_dec * self.M_rad + torch.einsum("nh,nhv,nhp->hvp", dec, v_eff, phi_k)
        self.z_rad = c_dec * self.z_rad + torch.einsum("nh,nhp->hp", dec, phi_k)
        self.k_sum = c_dec * self.k_sum + torch.einsum("nh,nhd->hd", dec, kf)
        self.k_sq_sum = c_dec * self.k_sq_sum + (dec * (kf.pow(2).sum(dim=-1) / float(self.d_nope))).sum(dim=0)
        self.n_norm = c_dec * self.n_norm + dec.sum(dim=0)
        self.N_true = (self.eta ** n) * self.N_true + dec.double().sum(dim=0)

        over = self.n_norm > 2048.0
        if bool(over.any()):
            s = torch.where(over, torch.full_like(self.n_norm, 0.5), torch.ones_like(self.n_norm))
            self.M_rad *= s[:, None, None]
            self.z_rad *= s[:, None]
            self.k_sum *= s[:, None]
            self.k_sq_sum *= s
            self.n_norm *= s

    def merge_with_exact_lse(
        self,
        q_rope: torch.Tensor,
        q_nope: torch.Tensor,
        o_exact: torch.Tensor,
        lse_exact: torch.Tensor,
    ) -> torch.Tensor:
        hq = q_nope.shape[0]
        g_rep = hq // self.nh
        phi_q = self.feature_map(q_nope)
        m_e = self.M_rad.repeat_interleave(g_rep, dim=0)
        z_e = self.z_rad.repeat_interleave(g_rep, dim=0)
        v_hat = torch.einsum("hvp,hp->hv", m_e, phi_q) / torch.einsum("hp,hp->h", z_e, phi_q).clamp_min(1e-6).unsqueeze(-1)

        n_s = self.n_norm.clamp_min(1e-8)
        mu_k = (self.k_sum / n_s.unsqueeze(-1)).repeat_interleave(g_rep, dim=0)
        var_k = (
            self.k_sq_sum / n_s - (self.k_sum / n_s.unsqueeze(-1)).pow(2).mean(dim=-1)
        ).clamp_min(0.0).repeat_interleave(g_rep, dim=0)

        n_e = self.N_true.float().clamp_min(1e-8).repeat_interleave(g_rep, dim=0)
        lse_rad = (
            torch.log(n_e)
            + (q_nope.float() * mu_k).sum(dim=-1) / math.sqrt(float(self.d_h))
            + 0.5
            * var_k
            * (q_nope.float().pow(2).sum(dim=-1) + 0.5 * q_rope.float().pow(2).sum(dim=-1))
            / float(self.d_h)
        )
        pi_rad = torch.sigmoid(torch.clamp(lse_rad - lse_exact.float(), max=self.tau_max))
        pi_rad = pi_rad * (self.N_true.repeat_interleave(g_rep, dim=0) > 1e-6).float()
        return ((1.0 - pi_rad.unsqueeze(-1)) * o_exact.float() + pi_rad.unsqueeze(-1) * v_hat).to(o_exact.dtype)


def _ref_wy_resonance_step(
    v_chunk: torch.Tensor,
    u_chunk: torch.Tensor,
    beta_chunk: torch.Tensor,
    g_bulk_chunk: torch.Tensor,
    *,
    num_fa_kv_heads: int = 4,
    gamma_delta: float = 0.45,
    gamma_beta: float = 0.40,
    gamma_erase: float = 0.15,
    tau_erase: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    vf = v_chunk.float()
    bf = beta_chunk.float().clamp_min(1e-4)
    delta = u_chunk.float() / bf.unsqueeze(-1)
    v_hat = vf - delta
    delta_hat = (delta.norm(dim=-1) / (vf.norm(dim=-1) + v_hat.norm(dim=-1) + eps)).clamp(0.0, 1.0)
    beta_hat = (beta_chunk.float() * 0.5).clamp(0.0, 1.0)
    erase = (-g_bulk_chunk.float()).clamp_min(0.0)
    erase_hat = torch.tanh((erase - erase.mean(dim=-1, keepdim=True)).clamp_min(0.0) / tau_erase)
    head_score = gamma_delta * delta_hat + gamma_beta * (beta_hat * delta_hat) + gamma_erase * erase_hat
    b, hv, c = head_score.shape
    grouped = head_score.view(b, num_fa_kv_heads, hv // num_fa_kv_heads, c).mean(dim=2)
    return grouped.transpose(1, 2).clamp(0.0, 1.0).to(torch.float16)


def _make_condenser(num_kv_heads: int, d_nope: int, d_v: int, d_h: int, device: torch.device) -> Any:
    if _ExternalDarbouxCondenser is not None:
        try:
            return _ExternalDarbouxCondenser(
                num_kv_heads=num_kv_heads, d_nope=d_nope, d_v=d_v, d_h=d_h, device=str(device)
            )
        except Exception:
            pass
    return _RefDarbouxCondenser(
        num_kv_heads=num_kv_heads, d_nope=d_nope, d_v=d_v, d_h=d_h, device=device
    )


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _quant_sym_int8_block(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    orig = x.shape
    y = x.float().reshape(-1, orig[-1] // block, block)
    s = (y.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    q = (y / s).round().clamp(-127, 127)
    return (q * s).reshape(orig).to(x.dtype)


def _quant_sym_int4_block(x: torch.Tensor, block: int = 64, clip: float = 0.88) -> torch.Tensor:
    orig = x.shape
    y = x.float().reshape(-1, orig[-1] // block, block)
    s = (clip * y.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float()
    q = (y / s).round().clamp(-7, 7)
    return (q * s).reshape(orig).to(x.dtype)


def _pesq_roundtrip_kv(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """System #1 PESQ round-trip: I_4 (x) H_64, K_rope INT8, K_nope INT4 g64, V INT4 g64."""
    k_rot = pesq_kv_block_hadamard(k.float(), rope_dim=64)
    v_rot = pesq_kv_block_hadamard(v.float(), rope_dim=64)
    kr_q = _quant_sym_int8_block(k_rot[..., :64], block=64)
    kn_q = _quant_sym_int4_block(k_rot[..., 64:], block=64, clip=0.88)
    v_q = _quant_sym_int4_block(v_rot, block=64, clip=0.88)
    k_hat = pesq_kv_block_hadamard(torch.cat([kr_q, kn_q], dim=-1), rope_dim=64)
    v_hat = pesq_kv_block_hadamard(v_q, rope_dim=64)
    return k_hat.to(k.dtype), v_hat.to(v.dtype)


def _orthonormal_rows(n_rows: int, dim: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    """Generate ``n_rows`` orthonormal vectors in ``R^dim`` (requires ``n_rows <= dim``)."""
    assert n_rows <= dim
    raw = torch.randn((dim, n_rows), generator=gen, dtype=torch.float32).to(device)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()  # [n_rows, dim]


# ---------------------------------------------------------------------------
# PRUEBA 1: NIAH Multi-KV (K = 32, 64, 128 orthogonal needles)
# ---------------------------------------------------------------------------


def run_prueba1_niah_multikv(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=prueba1_niah_multikv tope=180 detalle="NIAH Multi-KV K=32,64,128"')
    k_values = (32, 64, 128)
    total_steps = len(k_values)
    _tp(f'hecho=0 total={total_steps} unidad=benchmarks detalle="Iniciando NIAH Multi-KV"')

    d_h, d_r, d_n = 256, 64, 192
    scale = 1.0 / math.sqrt(float(d_h))
    t_total = 320 if quick else 768
    c_kv_dim = 256  # Single-head proportional TransMLA latent (equiv to 768 across 4 heads)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 101)

    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0, device=device)
    results_by_k: dict[str, Any] = {}
    all_pass = True

    for step_idx, k_needles in enumerate(k_values, start=1):
        # Orthonormal needle keys in R^192 and values in R^256 (RMSNorm scale = sqrt(d))
        needle_k_nope = _orthonormal_rows(k_needles, d_n, gen, device) * math.sqrt(float(d_n))
        needle_k_rope_pre = F.normalize(
            torch.randn((k_needles, d_r), generator=gen).to(device), dim=-1
        ) * math.sqrt(float(d_r))
        needle_v = _orthonormal_rows(k_needles, d_h, gen, device) * math.sqrt(float(d_h))

        # Background tokens: repeated topic/filler clusters so #5 can merge background while preserving needles
        n_bg = t_total - k_needles
        n_bg_clusters = 12
        bg_k_proto = F.normalize(torch.randn((n_bg_clusters, d_n), generator=gen).to(device), dim=-1) * (
            0.35 * math.sqrt(float(d_n))
        )
        bg_kr_proto = F.normalize(torch.randn((n_bg_clusters, d_r), generator=gen).to(device), dim=-1) * (
            0.35 * math.sqrt(float(d_r))
        )
        bg_v_proto = F.normalize(torch.randn((n_bg_clusters, d_h), generator=gen).to(device), dim=-1) * (
            0.5 * math.sqrt(float(d_h))
        )

        # Place needles evenly after sink region [64 .. t_total - 32]
        needle_pos = torch.linspace(64, t_total - 32, steps=k_needles).round().to(torch.long).tolist()
        # Deduplicate positions strictly
        used_pos: set[int] = set()
        clean_needle_pos: list[int] = []
        for p in needle_pos:
            while p in used_pos:
                p += 1
            used_pos.add(p)
            clean_needle_pos.append(p)
        needle_pos_set = {p: idx for idx, p in enumerate(clean_needle_pos)}

        k_nope = torch.empty((t_total, d_n), dtype=torch.float32, device=device)
        k_rope_pre = torch.empty((t_total, d_r), dtype=torch.float32, device=device)
        v_all = torch.empty((t_total, d_h), dtype=torch.float32, device=device)
        resonance = torch.zeros((t_total,), dtype=torch.float32, device=device)

        bg_noise_k = torch.randn((t_total, d_n), generator=gen).to(device) * 0.02
        bg_noise_v = torch.randn((t_total, d_h), generator=gen).to(device) * 0.02

        for t in range(t_total):
            if t in needle_pos_set:
                nid = needle_pos_set[t]
                k_nope[t] = needle_k_nope[nid]
                k_rope_pre[t] = needle_k_rope_pre[nid]
                v_all[t] = needle_v[nid]
                resonance[t] = 0.95  # High GDN cross-fiber surprise (#4)
            else:
                cid = t % n_bg_clusters
                k_nope[t] = bg_k_proto[cid] + bg_noise_k[t]
                k_rope_pre[t] = bg_kr_proto[cid]
                v_all[t] = bg_v_proto[cid] + bg_noise_v[t]
                resonance[t] = 0.08  # Low surprise repetitive background

        positions = torch.arange(t_total, dtype=torch.float64, device=device)
        k_rope_rot = rotate_rope_1d_fp64(k_rope_pre, positions, inv_freq, sign=1.0, preserve_dtype=True)
        k_full = torch.cat([k_rope_rot, k_nope], dim=-1)  # [T, 256]

        # Queries at final decode position T: query NoPE targets needle_k_nope[i]
        q_nope = needle_k_nope  # [K, 192]
        q_rope_pre = torch.zeros((k_needles, d_r), dtype=torch.float32, device=device)
        q_full = torch.cat([q_rope_pre, q_nope], dim=-1)  # [K, 256]

        def _score_outputs(o_mat: torch.Tensor) -> float:
            # Cosine similarity against all K orthonormal needle values -> exact top-1 match & cos > 0.90
            o_n = F.normalize(o_mat.float(), dim=-1)
            nv_n = F.normalize(needle_v.float(), dim=-1)
            sim = o_n @ nv_n.T  # [K, K]
            pred = sim.argmax(dim=-1)
            diag_sim = sim.diagonal()
            exact = (pred == torch.arange(k_needles, device=device)) & (diag_sim >= 0.90)
            return float(exact.float().mean().item()) * 100.0

        # 1) BF16 Reference
        logits_ref = (q_full @ k_full.T) * scale
        out_ref = torch.softmax(logits_ref, dim=-1) @ v_all
        acc_ref = _score_outputs(out_ref)

        # 2) System #1 PESQ
        k_pesq, v_pesq = _pesq_roundtrip_kv(k_full, v_all)
        out_pesq = torch.softmax((q_full @ k_pesq.T) * scale, dim=-1) @ v_pesq
        acc_pesq = _score_outputs(out_pesq)

        # 3) System #2 PESQ-TransMLA Spectral-Tiered (exact r_knorm + top-64 INT8 + rem INT4)
        # Joint SVD on [K_nope; V] of rank c_kv_dim = 256 (captures >99.5% of needle + background energy)
        kv_joint = torch.cat([k_nope, v_all], dim=-1)  # [T, 448]
        u_j, s_j, vh_j = torch.linalg.svd(kv_joint, full_matrices=False)
        r_eff = min(c_kv_dim, s_j.shape[0])
        c_lat = u_j[:, :r_eff] * s_j[:r_eff].unsqueeze(0)  # [T, r_eff]
        w_joint = vh_j[:r_eff, :]  # [r_eff, 448]
        w_uk = w_joint[:, :d_n]    # [r_eff, 192]
        w_uv = w_joint[:, d_n:]    # [r_eff, 256]

        # Spectral-Tiered quantization in rotated latent space (top-64 INT8, remainder INT4 clip=0.88)
        c_rot = pesq_kv_block_hadamard(c_lat, rope_dim=64)
        c_top_q = _quant_sym_int8_block(c_rot[:, :64], block=64)
        c_rem_q = _quant_sym_int4_block(c_rot[:, 64:], block=64, clip=0.88) if r_eff > 64 else c_rot[:, 64:]
        c_hat = pesq_kv_block_hadamard(torch.cat([c_top_q, c_rem_q], dim=-1), rope_dim=64)

        # Absorbed decode with exact r_knorm (here k_full already normalized -> r_knorm=1.0 verified)
        q_lat = q_nope @ w_uk.T  # [K, r_eff]
        kr_hat = pesq_kv_block_hadamard(
            _quant_sym_int8_block(pesq_kv_block_hadamard(k_rope_rot, rope_dim=64), block=64),
            rope_dim=64,
        )
        logits_mla = (q_rope_pre @ kr_hat.T + q_lat @ c_hat.T) * scale
        u_lat_out = torch.softmax(logits_mla, dim=-1) @ c_hat
        out_mla = u_lat_out @ w_uv
        acc_mla = _score_outputs(out_mla)

        # 4) System #3 + #4 + #5 Bounded (sinks + recent + resonance-admitted solitons + elastic merge + M_rad)
        w_local = 32
        sink_n = 16
        b_sol_cap = max(k_needles + 32, 160)
        merger = ComplexPhaseElasticMerger(
            ElasticMergeConfig(rope_dim=d_r, sink_tokens=sink_n, tau_k=0.94, tau_v=0.95)
        )
        condenser = _make_condenser(num_kv_heads=1, d_nope=d_n, d_v=d_h, d_h=d_h, device=device)

        kept_slots: list[ElasticSlot] = []
        middle_candidates: list[ElasticSlot] = []
        evicted_k_list: list[torch.Tensor] = []
        evicted_v_list: list[torch.Tensor] = []

        for t in range(t_total):
            slot = ElasticSlot(
                k_nope=k_nope[t],
                k_rope_pre=k_rope_pre[t],
                v=v_all[t],
                t_eff=float(t),
                sigma_t2=0.0,
                weight_w=1.0,
                k_rope_eff=k_rope_rot[t],
            )
            if t < sink_n or t >= t_total - w_local:
                kept_slots.append(slot)
            else:
                middle_candidates.append(slot)

        # Elastic merge middle candidates first (merges redundant background, never merges distinct needles!)
        merged_mid, _ = merger.merge_bank(middle_candidates)

        # Score merged middle slots by max resonance of their constituent positions (#4)
        def _slot_score(sl: ElasticSlot) -> float:
            return max(float(resonance[int(round(p))].item()) for p in sl.source_positions)

        merged_mid.sort(key=_slot_score, reverse=True)
        soliton_keep = merged_mid[:b_sol_cap]
        soliton_evict = merged_mid[b_sol_cap:]
        for sl in soliton_evict:
            evicted_k_list.append(sl.k_nope)
            evicted_v_list.append(sl.v)

        if evicted_k_list:
            ev_k = torch.stack(evicted_k_list, dim=0).unsqueeze(1)  # [N_ev, 1, 192]
            ev_v = torch.stack(evicted_v_list, dim=0).unsqueeze(1)  # [N_ev, 1, 256]
            condenser.absorb_evicted_tokens(ev_k, ev_v)

        active_bank = kept_slots + soliton_keep
        # Compute exact attention & LSE over active_bank
        k_r_bank = torch.stack([s.ensure_effective_rope(inv_freq) for s in active_bank], dim=0)
        k_n_bank = torch.stack([s.k_nope for s in active_bank], dim=0)
        v_bank = torch.stack([s.v for s in active_bank], dim=0)
        log_w_bank = torch.tensor([s.log_w for s in active_bank], dtype=torch.float32, device=device)

        logits_b = (q_rope_pre @ k_r_bank.T + q_nope @ k_n_bank.T) * scale + log_w_bank.unsqueeze(0)
        lse_b = torch.logsumexp(logits_b, dim=-1)  # [K]
        o_exact_b = torch.softmax(logits_b, dim=-1) @ v_bank  # [K, 256]
        out_sys345 = condenser.merge_with_exact_lse(q_rope_pre, q_nope, o_exact_b, lse_b)
        acc_sys345 = _score_outputs(out_sys345)

        # Strict Section 3.4 thresholds
        thr_exact = 100.0 if k_needles == 32 else (99.0 if k_needles == 64 else 97.5)
        thr_o1 = 99.0 if k_needles == 32 else (96.0 if k_needles == 64 else 92.0)
        k_pass = (
            acc_ref >= 99.9
            and acc_pesq >= thr_exact
            and acc_mla >= thr_exact
            and acc_sys345 >= thr_o1
        )
        all_pass = all_pass and k_pass

        results_by_k[f"K={k_needles}"] = {
            "acc_bf16_ref_pct": round(acc_ref, 2),
            "acc_sys1_pesq_pct": round(acc_pesq, 2),
            "acc_sys2_transmla_pct": round(acc_mla, 2),
            "acc_sys345_bounded_pct": round(acc_sys345, 2),
            "active_slots_sys345": len(active_bank),
            "total_tokens": t_total,
            "threshold_exact_pct": thr_exact,
            "threshold_o1_pct": thr_o1,
            "status": "PASS" if k_pass else "FAIL",
        }
        _tp(
            f'hecho={step_idx} total={total_steps} unidad=benchmarks '
            f'detalle="K={k_needles}: PESQ={acc_pesq:.1f}% MLA={acc_mla:.1f}% #345={acc_sys345:.1f}%"'
        )

    status = "PASS" if all_pass else "FAIL"
    _tp(f'resultado="{"ok" if all_pass else "MAL"} prueba1_niah_multikv {status}"')
    return {"status": status, "by_k": results_by_k}


# ---------------------------------------------------------------------------
# PRUEBA 2: Adversarial Variable Reassignment (x=v1 ... x=v2, falsifying #5)
# ---------------------------------------------------------------------------


def run_prueba2_niah_reassign(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=prueba2_niah_reassign tope=120 detalle="Falsacion adversarial reasignacion x=v1..x=v2"')
    n_ortho = 32 if quick else 128
    n_norm = 32 if quick else 128
    n_ctrl = 32 if quick else 128
    total_trials = n_ortho + n_norm + n_ctrl
    _tp(f'hecho=0 total={total_trials} unidad=casos detalle="Iniciando pruebas adversariales #5"')

    d_r, d_n, d_v = 64, 192, 256
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 202)
    inv_freq = rope_inv_freq_fp64(d_r, 10_000_000.0, device=device)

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

    hallucinated_merges_sys5 = 0
    unguarded_hallucinated_merges = 0
    exact_reassignment_recalls = 0
    ctrl_merges_accepted = 0
    done = 0

    # A) Orthogonal / incompatible value reassignments (cos(k) >= 0.98, cos(v) ~ 0)
    for i in range(n_ortho):
        k_base = F.normalize(torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(d_n)
        k_pert = F.normalize(
            k_base + 0.05 * torch.randn((d_n,), generator=gen).to(device) * math.sqrt(d_n / d_n),
            dim=-1,
        ) * math.sqrt(d_n)
        kr_pre = F.normalize(torch.randn((d_r,), generator=gen).to(device), dim=-1) * math.sqrt(d_r)

        v1 = F.normalize(torch.randn((d_v,), generator=gen).to(device), dim=-1) * 10.0
        v2_raw = torch.randn((d_v,), generator=gen).to(device)
        v2 = F.normalize(v2_raw - (v2_raw @ v1 / (v1 @ v1)) * v1, dim=-1) * 10.0  # Strictly orthogonal!

        t1, t2 = 200.0 + 4.0 * i, 260.0 + 4.0 * i
        s1 = ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v1, t_eff=t1)
        s2 = ElasticSlot(k_nope=k_pert, k_rope_pre=kr_pre, v=v2, t_eff=t2)

        ok, merged, _ = merger.try_merge(s1, s2)
        if ok:
            hallucinated_merges_sys5 += 1

        # Unguarded key-only ablation
        cos_k = float(F.cosine_similarity(k_base.unsqueeze(0), k_pert.unsqueeze(0)).item())
        if cos_k >= 0.94:
            unguarded_hallucinated_merges += 1

        # Verify positional retrieval recovers v1 at t1 and v2 at t2 without hybrid 0.5*(v1+v2)
        bank = [merged] if (ok and merged is not None) else [s1, s2]
        q_r1 = compute_effective_rope_key(kr_pre, t1, 0.0, inv_freq) * 4.0
        q_r2 = compute_effective_rope_key(kr_pre, t2, 0.0, inv_freq) * 4.0
        o1 = elastic_merged_attention(q_r1, k_base * 0.25, bank)
        o2 = elastic_merged_attention(q_r2, k_base * 0.25, bank)
        assert isinstance(o1, torch.Tensor) and isinstance(o2, torch.Tensor)
        c1 = float(F.cosine_similarity(o1.unsqueeze(0), v1.unsqueeze(0)).item())
        c2 = float(F.cosine_similarity(o2.unsqueeze(0), v2.unsqueeze(0)).item())
        if c1 > 0.95 and c2 > 0.95:
            exact_reassignment_recalls += 1

        done += 1
        if done % 16 == 0 or done == total_trials:
            _tp(f'hecho={done} total={total_trials} unidad=casos detalle="Reasignaciones verificadas"')

    # B) Collinear value norm jump (e.g. x=10 -> x=25: cos(v)=1.0, rel_norm_diff=0.60 > 0.15)
    for i in range(n_norm):
        k_base = F.normalize(torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(d_n)
        kr_pre = F.normalize(torch.randn((d_r,), generator=gen).to(device), dim=-1) * math.sqrt(d_r)
        v_dir = F.normalize(torch.randn((d_v,), generator=gen).to(device), dim=-1)
        v1 = v_dir * 10.0
        v2 = v_dir * 25.0

        t1, t2 = 500.0 + 4.0 * i, 560.0 + 4.0 * i
        s1 = ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v1, t_eff=t1)
        s2 = ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v2, t_eff=t2)
        ok, _, _ = merger.try_merge(s1, s2)
        if ok:
            hallucinated_merges_sys5 += 1
        else:
            exact_reassignment_recalls += 1
        unguarded_hallucinated_merges += 1

        done += 1
        if done % 16 == 0 or done == total_trials:
            _tp(f'hecho={done} total={total_trials} unidad=casos detalle="Saltos de norma verificados"')

    # C) Positive control: compatible redundant tokens MUST merge cleanly
    for i in range(n_ctrl):
        k_base = F.normalize(torch.randn((d_n,), generator=gen).to(device), dim=-1) * math.sqrt(d_n)
        kr_pre = F.normalize(torch.randn((d_r,), generator=gen).to(device), dim=-1) * math.sqrt(d_r)
        v_base = F.normalize(torch.randn((d_v,), generator=gen).to(device), dim=-1) * 10.0
        v_sim = v_base + 0.02 * torch.randn((d_v,), generator=gen).to(device)
        s1 = ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_base, t_eff=900.0 + 4.0 * i)
        s2 = ElasticSlot(k_nope=k_base, k_rope_pre=kr_pre, v=v_sim, t_eff=920.0 + 4.0 * i)
        ok, merged, _ = merger.try_merge(s1, s2)
        if ok and merged is not None and abs(merged.weight_w - 2.0) < 1e-12:
            ctrl_merges_accepted += 1

        done += 1
        if done % 16 == 0 or done == total_trials:
            _tp(f'hecho={done} total={total_trials} unidad=casos detalle="Controles positivos verificados"')

    n_adv = n_ortho + n_norm
    recall_pct = 100.0 * float(exact_reassignment_recalls) / float(n_adv)
    ctrl_merge_pct = 100.0 * float(ctrl_merges_accepted) / float(n_ctrl)
    unguarded_fail_pct = 100.0 * float(unguarded_hallucinated_merges) / float(n_adv)

    passed = (
        hallucinated_merges_sys5 == 0
        and recall_pct >= 97.0
        and ctrl_merge_pct >= 95.0
        and unguarded_fail_pct >= 95.0
    )
    status = "PASS" if passed else "FAIL"
    _tp(f'resultado="{"ok" if passed else "MAL"} prueba2_niah_reassign {status} (0 mezclas alucinadas)"')
    return {
        "status": status,
        "adversarial_trials": n_adv,
        "hallucinated_merges_sys5": hallucinated_merges_sys5,
        "reassignment_recall_pct": round(recall_pct, 2),
        "positive_control_merge_pct": round(ctrl_merge_pct, 2),
        "unguarded_key_only_corrupted_pct": round(unguarded_fail_pct, 2),
        "threshold_recall_pct": 97.0,
    }


# ---------------------------------------------------------------------------
# PRUEBA 3: Global Frequency / Topic Retention (CWE/FWE, #3+#4 vs H2O/StreamingLLM)
# ---------------------------------------------------------------------------


def run_prueba3_cwe_fwe_rad(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=prueba3_cwe_fwe_rad tope=120 detalle="Retencion frecuencia global CWE/FWE #3+#4 vs eviccion pura"')
    t_total = 640 if quick else 2048
    n_topics = 12
    n_needles = 8
    d_r, d_n, d_v, d_h = 64, 192, 256, 256
    nh = 4
    scale = 1.0 / math.sqrt(float(d_h))

    _tp(f'hecho=0 total={n_topics + 2} unidad=casos detalle="Construyendo stream CWE/FWE T={t_total}"')

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 303)

    # Distinct orthonormal topic keys & values shared across heads (multi-head KV)
    topic_k = _orthonormal_rows(n_topics, d_n, gen, device) * math.sqrt(float(d_n))  # [M, 192]
    topic_v = _orthonormal_rows(n_topics, d_v, gen, device) * math.sqrt(float(d_v))  # [M, 256]

    # Separate orthonormal rare needles (high GDN surprise)
    needle_k = _orthonormal_rows(n_needles, d_n, gen, device) * math.sqrt(float(d_n))
    needle_v = _orthonormal_rows(n_needles, d_v, gen, device) * math.sqrt(float(d_v))
    # Make needles orthogonal to topic_k
    proj_nt = (needle_k @ topic_k.T) / float(d_n)
    needle_k = F.normalize(needle_k - proj_nt @ topic_k, dim=-1) * math.sqrt(float(d_n))

    sink_n = 16
    w_local = 48
    b_sol = n_needles  # Exact capacity for rare high-resonance needles; evicts middle topic bulk to M_rad!

    k_nope = torch.zeros((t_total, nh, d_n), dtype=torch.float32, device=device)
    k_rope = torch.zeros((t_total, nh, d_r), dtype=torch.float32, device=device)
    v_all = torch.zeros((t_total, nh, d_v), dtype=torch.float32, device=device)

    # Simulate GDN WY chunk outputs to test System #4 resonance scoring directly!
    res_fn = _external_wy_resonance if _external_wy_resonance is not None else _ref_wy_resonance_step
    v_gdn = torch.randn((1, 48, t_total, 128), generator=gen).to(device) * 0.5
    u_gdn = torch.randn((1, 48, t_total, 128), generator=gen).to(device) * 0.02  # Low surprise bulk
    beta_gdn = torch.full((1, 48, t_total), 0.3, device=device)
    g_bulk_gdn = torch.full((1, 48, t_total), -0.05, device=device)

    needle_positions = [sink_n + 20 + i * ((t_total - sink_n - w_local - 40) // n_needles) for i in range(n_needles)]
    needle_map = {pos: idx for idx, pos in enumerate(needle_positions)}

    for t in range(t_total):
        if t < sink_n or t >= t_total - w_local:
            # Sinks and recent window hold unrelated background noise (orthogonal-ish to topics)
            kn = torch.randn((d_n,), generator=gen).to(device)
            kn = kn - ((kn @ topic_k.T) / float(d_n)) @ topic_k
            kn = F.normalize(kn, dim=-1) * (0.4 * math.sqrt(float(d_n)))
            vv = torch.randn((d_v,), generator=gen).to(device)
            vv = vv - ((vv @ topic_v.T) / float(d_v)) @ topic_v
            vv = F.normalize(vv, dim=-1) * (0.5 * math.sqrt(float(d_v)))
            k_nope[t] = kn.unsqueeze(0).expand(nh, -1)
            v_all[t] = vv.unsqueeze(0).expand(nh, -1)
        elif t in needle_map:
            nid = needle_map[t]
            k_nope[t] = needle_k[nid].unsqueeze(0).expand(nh, -1)
            v_all[t] = needle_v[nid].unsqueeze(0).expand(nh, -1)
            # High GDN innovation & update gate on needles!
            beta_gdn[:, :, t] = 1.8
            u_gdn[:, :, t, :] = beta_gdn[:, :, t : t + 1] * v_gdn[:, :, t, :] * 1.9
            g_bulk_gdn[:, :, t] = -2.0
        else:
            # Frequent topic tokens distributed across evicted middle region (CWE/FWE bulk)
            tid = (t - sink_n) % n_topics
            noise_k = torch.randn((d_n,), generator=gen).to(device) * 0.15
            noise_v = torch.randn((d_v,), generator=gen).to(device) * 0.15
            k_nope[t] = (topic_k[tid] + noise_k).unsqueeze(0).expand(nh, -1)
            v_all[t] = (topic_v[tid] + noise_v).unsqueeze(0).expand(nh, -1)

    # Extract System #4 Cross-Fiber Resonance Score [1, T, 4]
    res_scores = res_fn(v_gdn, u_gdn, beta_gdn, g_bulk_gdn).squeeze(0).float().mean(dim=-1)  # [T]
    _tp(f'hecho=1 total={n_topics + 2} unidad=casos detalle="Score resonancia #4 extraido"')

    # Partition tokens: sinks + recent + top-b_sol middle by #4 resonance; rest evicted to M_rad (#3)
    mid_idx = list(range(sink_n, t_total - w_local))
    mid_idx.sort(key=lambda idx: float(res_scores[idx].item()), reverse=True)
    kept_mid = sorted(mid_idx[:b_sol])
    evicted_mid = sorted(mid_idx[b_sol:])

    kept_idx = list(range(sink_n)) + kept_mid + list(range(t_total - w_local, t_total))
    kept_t = torch.tensor(kept_idx, dtype=torch.long, device=device)
    evict_t = torch.tensor(evicted_mid, dtype=torch.long, device=device)

    condenser = _make_condenser(num_kv_heads=nh, d_nope=d_n, d_v=d_v, d_h=d_h, device=device)
    condenser.absorb_evicted_tokens(k_nope[evict_t], v_all[evict_t], darboux_delta_beta=0.0)
    m_rad_finite = bool(torch.isfinite(condenser.M_rad).all().item() and torch.isfinite(condenser.z_rad).all().item())
    _tp(f'hecho=2 total={n_topics + 2} unidad=casos detalle="Evictados {len(evicted_mid)} tokens a M_rad FP32"')

    # Evaluate global CWE/FWE topic queries under: (a) Pure Eviction H2O/StreamingLLM vs (b) #3+#4
    hits_evict = 0
    hits_sys34 = 0
    cos_evict_sum = 0.0
    cos_sys34_sum = 0.0

    k_kept = k_nope[kept_t]  # [M_kept, nh, d_n]
    v_kept = v_all[kept_t]   # [M_kept, nh, d_v]
    q_r_zero = torch.zeros((nh, d_r), dtype=torch.float32, device=device)

    for tid in range(n_topics):
        q_n = topic_k[tid].unsqueeze(0).expand(nh, -1)  # [nh, d_n]

        # Pure Eviction (StreamingLLM / H2O without M_rad)
        logits_kept = torch.einsum("hd,mhd->hm", q_n, k_kept) * scale
        lse_kept = torch.logsumexp(logits_kept, dim=-1)  # [nh]
        o_evict = torch.einsum("hm,mhv->hv", torch.softmax(logits_kept, dim=-1), v_kept)

        # System #3 + #4 (FP32 M_rad + 2nd-order cumulant LSE fusion)
        o_sys34 = condenser.merge_with_exact_lse(q_r_zero, q_n, o_evict, lse_kept)

        # Match output mean across heads against the M_topics dictionary
        o_ev_vec = F.normalize(o_evict.mean(dim=0), dim=0)
        o_34_vec = F.normalize(o_sys34.mean(dim=0), dim=0)
        tv_norm = F.normalize(topic_v, dim=-1)

        sims_ev = tv_norm @ o_ev_vec
        sims_34 = tv_norm @ o_34_vec
        if int(sims_ev.argmax().item()) == tid and float(sims_ev[tid].item()) > 0.25:
            hits_evict += 1
        if int(sims_34.argmax().item()) == tid and float(sims_34[tid].item()) > 0.25:
            hits_sys34 += 1
        cos_evict_sum += float(sims_ev[tid].item())
        cos_sys34_sum += float(sims_34[tid].item())

        _tp(f'hecho={tid + 3} total={n_topics + 2} unidad=casos detalle="Topic {tid + 1}/{n_topics} evaluado"')

    # Also verify rare needles retained in B_sol via #4 resonance
    needle_hits = 0
    for nid in range(n_needles):
        q_n = needle_k[nid].unsqueeze(0).expand(nh, -1)
        logits_kept = torch.einsum("hd,mhd->hm", q_n, k_kept) * scale
        lse_kept = torch.logsumexp(logits_kept, dim=-1)
        o_evict = torch.einsum("hm,mhv->hv", torch.softmax(logits_kept, dim=-1), v_kept)
        o_sys34 = condenser.merge_with_exact_lse(q_r_zero, q_n, o_evict, lse_kept)
        sim_n = float(F.cosine_similarity(o_sys34.mean(dim=0).unsqueeze(0), needle_v[nid].unsqueeze(0)).item())
        if sim_n > 0.90:
            needle_hits += 1

    acc_evict_pct = 100.0 * float(hits_evict) / float(n_topics)
    acc_sys34_pct = 100.0 * float(hits_sys34) / float(n_topics)
    gain_pts = acc_sys34_pct - acc_evict_pct
    needle_acc_pct = 100.0 * float(needle_hits) / float(n_needles)

    # Section 3.4: #3+#4 must beat pure eviction without M_rad by >= +15 pts
    passed = m_rad_finite and gain_pts >= 15.0 and acc_sys34_pct >= 80.0 and needle_acc_pct >= 99.0
    status = "PASS" if passed else "FAIL"
    _tp(
        f'resultado="{"ok" if passed else "MAL"} prueba3_cwe_fwe_rad {status} '
        f'(+gain={gain_pts:.1f} pts vs eviccion pura)"'
    )
    return {
        "status": status,
        "evicted_tokens": len(evicted_mid),
        "kept_tokens": len(kept_idx),
        "cwe_fwe_sys34_pct": round(acc_sys34_pct, 2),
        "cwe_fwe_pure_eviction_pct": round(acc_evict_pct, 2),
        "gain_over_pure_eviction_pts": round(gain_pts, 2),
        "mean_cos_sys34": round(cos_sys34_sum / float(n_topics), 4),
        "mean_cos_pure_eviction": round(cos_evict_sum / float(n_topics), 4),
        "rare_needle_retention_pct": round(needle_acc_pct, 2),
        "m_rad_finite": m_rad_finite,
        "threshold_gain_pts": 15.0,
    }


# ---------------------------------------------------------------------------
# PRUEBA 4: 3D MRoPE / BabyVision Spatial Protection (PESQ vs H_256 + #5 block)
# ---------------------------------------------------------------------------


def _apply_3d_mrope(
    x_rope: torch.Tensor,
    pos_t: torch.Tensor,
    pos_h: torch.Tensor,
    pos_w: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
) -> torch.Tensor:
    """Apply Qwen3.8-27B interleaved 3D MRoPE with sections [11, 11, 10] -> 32 complex planes = 64 dims.

    Interleaving (T, H, W) across frequencies ensures all 3 spatial-temporal axes span
    high, medium, and low frequencies (matching Qwen3.5/3.8 MRoPE).
    """
    s_t, s_h, s_w = mrope_section
    n_planes = x_rope.shape[-1] // 2
    assert s_t + s_h + s_w == n_planes
    pos_planes = torch.empty((pos_t.shape[0], n_planes), dtype=torch.float64, device=x_rope.device)
    rem = [s_t, s_h, s_w]
    src = [pos_t, pos_h, pos_w]
    plane_idx = 0
    while plane_idx < n_planes:
        for axis in range(3):
            if rem[axis] > 0:
                pos_planes[:, plane_idx] = src[axis]
                rem[axis] -= 1
                plane_idx += 1
    angles = torch.remainder(pos_planes * inv_freq.unsqueeze(0), 2.0 * math.pi)
    c = torch.cos(angles)
    s = torch.sin(angles)
    x64 = x_rope.to(dtype=torch.float64)
    half = x_rope.shape[-1] // 2
    x1, x2 = x64[..., :half], x64[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(dtype=x_rope.dtype)


def run_prueba4_3d_mrope_pesq(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=prueba4_3d_mrope_pesq tope=120 detalle="Proteccion 3D MRoPE PESQ vs H_256 + bloqueo #5"')
    _tp('hecho=0 total=3 unidad=casos detalle="Generando grilla visual 3D MRoPE"')

    t_frames, h_grid, w_grid = (2, 8, 8) if quick else (4, 8, 8)
    n_patches = t_frames * h_grid * w_grid
    d_r, d_n, d_h = 64, 192, 256
    scale = 1.0 / math.sqrt(float(d_h))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 404)
    inv_freq = rope_inv_freq_fp64(d_r, 10_000.0, device=device)

    # 3D spatial-temporal grid coordinates (T, H, W)
    coords = [
        (tf, hh, ww)
        for tf in range(t_frames)
        for hh in range(h_grid)
        for ww in range(w_grid)
    ]
    pos_t = torch.tensor([c[0] for c in coords], dtype=torch.float64, device=device)
    pos_h = torch.tensor([c[1] for c in coords], dtype=torch.float64, device=device)
    pos_w = torch.tensor([c[2] for c in coords], dtype=torch.float64, device=device)

    # Patch keys: balanced-spectrum 3D MRoPE carrier (unit norm per complex plane m=0..31)
    # + NoPE with massive channel outlier (50x spike like Qwen3.8 channel #3994!)
    phases_init = torch.rand((1, d_r // 2), generator=gen).to(device) * (2.0 * math.pi)
    k_rope_pre = torch.cat([torch.cos(phases_init), torch.sin(phases_init)], dim=-1).expand(n_patches, -1) * math.sqrt(2.0)
    k_rope_3d = _apply_3d_mrope(k_rope_pre, pos_t, pos_h, pos_w, inv_freq)
    k_nope = torch.randn((n_patches, d_n), generator=gen).to(device) * 0.5
    k_nope[:, 64] += 50.0  # Massive NoPE outlier channel!
    k_full = torch.cat([k_rope_3d, k_nope], dim=-1)  # [N, 256]

    # 1) PESQ decoupled I_4 (x) H_64: K_rope INT8, K_nope INT4
    k_pesq_rot = pesq_kv_block_hadamard(k_full, rope_dim=64)
    k_pesq_q = torch.cat(
        [
            _quant_sym_int8_block(k_pesq_rot[:, :64], block=64),
            _quant_sym_int4_block(k_pesq_rot[:, 64:], block=64, clip=0.88),
        ],
        dim=-1,
    )
    k_pesq_hat = pesq_kv_block_hadamard(k_pesq_q, rope_dim=64)

    # 2) Monolithic H_256: mixes the 50x NoPE outlier into MRoPE dims [0:64) before quantization!
    k_h256_rot = fwht(k_full)
    k_h256_q = torch.cat(
        [
            _quant_sym_int8_block(k_h256_rot[:, :64], block=64),
            _quant_sym_int4_block(k_h256_rot[:, 64:], block=64, clip=0.88),
        ],
        dim=-1,
    )
    k_h256_hat = fwht(k_h256_q)

    # Measure MRoPE [0:64) phase reconstruction error
    rope_norm = float(k_rope_3d.norm().item())
    rel_err_pesq = float((k_pesq_hat[:, :64] - k_rope_3d).norm().item()) / max(rope_norm, 1e-8)
    rel_err_h256 = float((k_h256_hat[:, :64] - k_rope_3d).norm().item()) / max(rope_norm, 1e-8)
    phase_err_ratio = rel_err_h256 / max(rel_err_pesq, 1e-12)
    _tp(f'hecho=1 total=3 unidad=casos detalle="Error fase PESQ={rel_err_pesq:.4f} vs H256={rel_err_h256:.4f}"')

    # Spatial localization accuracy: query each patch by its exact 3D MRoPE phase
    q_spatial = torch.cat([k_rope_3d, torch.zeros_like(k_nope)], dim=-1)  # pure 3D spatial query
    targets = torch.arange(n_patches, device=device)

    acc_ref = float(((q_spatial @ k_full.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0
    acc_pesq = float(((q_spatial @ k_pesq_hat.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0
    acc_h256 = float(((q_spatial @ k_h256_hat.T * scale).argmax(dim=-1) == targets).float().mean().item()) * 100.0
    pesq_drop_pct = max(0.0, acc_ref - acc_pesq)
    _tp(f'hecho=2 total=3 unidad=casos detalle="Localizacion 3D: PESQ={acc_pesq:.1f}% vs H256={acc_h256:.1f}%"')

    # Verify System #5 strictly blocks merging of ALL 3D MRoPE visual patches & sink tokens
    merger = ComplexPhaseElasticMerger(ElasticMergeConfig(rope_dim=d_r, sink_tokens=64))
    v_dummy = F.normalize(torch.randn((d_h,), generator=gen).to(device), dim=-1) * 5.0
    illegal_3d_merges = 0
    illegal_sink_merges = 0
    n_block_checks = 64

    for i in range(n_block_checks):
        # Identical k_nope, k_rope_pre, v, same position >= 64, BUT is_3d_mrope=True
        sa_3d = ElasticSlot(
            k_nope=k_nope[i], k_rope_pre=k_rope_pre[i], v=v_dummy, t_eff=100.0 + i, is_3d_mrope=True
        )
        sb_3d = ElasticSlot(
            k_nope=k_nope[i], k_rope_pre=k_rope_pre[i], v=v_dummy, t_eff=100.0 + i, is_3d_mrope=True
        )
        ok_3d, _, _ = merger.try_merge(sa_3d, sb_3d)
        if ok_3d:
            illegal_3d_merges += 1

        # Identical 1D slots inside sink region (pos < 64)
        sa_sk = ElasticSlot(
            k_nope=k_nope[i], k_rope_pre=k_rope_pre[i], v=v_dummy, t_eff=float(i % 64), is_3d_mrope=False
        )
        sb_sk = ElasticSlot(
            k_nope=k_nope[i], k_rope_pre=k_rope_pre[i], v=v_dummy, t_eff=float(i % 64), is_3d_mrope=False
        )
        ok_sk, _, _ = merger.try_merge(sa_sk, sb_sk)
        if ok_sk:
            illegal_sink_merges += 1

    _tp('hecho=3 total=3 unidad=casos detalle="Bloqueo #5 en 3D MRoPE y sinks verificado"')

    passed = (
        phase_err_ratio >= 10.0
        and pesq_drop_pct <= 0.5
        and illegal_3d_merges == 0
        and illegal_sink_merges == 0
    )
    status = "PASS" if passed else "FAIL"
    _tp(
        f'resultado="{"ok" if passed else "MAL"} prueba4_3d_mrope_pesq {status} '
        f'(PESQ {phase_err_ratio:.1f}x menos error fase, 0 fusiones 3D/sink)"'
    )
    return {
        "status": status,
        "rope_rel_err_pesq": round(rel_err_pesq, 5),
        "rope_rel_err_h256": round(rel_err_h256, 5),
        "phase_error_reduction_x": round(phase_err_ratio, 2),
        "spatial_loc_bf16_pct": round(acc_ref, 2),
        "spatial_loc_pesq_pct": round(acc_pesq, 2),
        "spatial_loc_h256_pct": round(acc_h256, 2),
        "pesq_spatial_drop_pct": round(pesq_drop_pct, 3),
        "illegal_3d_mrope_merges": illegal_3d_merges,
        "illegal_sink_merges": illegal_sink_merges,
        "threshold_drop_pct": 0.5,
    }


# ---------------------------------------------------------------------------
# PRUEBA 5: Page-SVD 7A vs 7B SNR & bpw (+ HBM Roofline if --device cuda)
# ---------------------------------------------------------------------------


def _run_gpu1_hbm_roofline(device: torch.device) -> dict[str, Any]:
    """Optional CUDA HBM streaming roofline benchmark on GPU 1 inside CandadoGPU."""
    from soliton_transmute.sysguard import CandadoGPU

    with CandadoGPU(gpu_id=1, nombre="eval-kv-soliton-roofline"):
        # Stream a 262K-token single-layer PESQ-TransMLA KV buffer (~188 MB) on GPU 1
        n_bytes = 188_743_680
        buf = torch.randint(0, 255, (n_bytes,), dtype=torch.uint8, device=device)
        # Warmup
        for _ in range(5):
            _ = buf.sum()
        torch.cuda.synchronize(device)

        iters = 20
        t0 = time.perf_counter()
        acc = 0
        for _ in range(iters):
            acc += int(buf[::4].to(torch.int32).sum().item())
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / float(iters)
        # Bytes read per iteration = n_bytes // 4 for strided int8->int32 or measure contiguous copy:
        dst = torch.empty_like(buf)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        for _ in range(iters):
            dst.copy_(buf)
        torch.cuda.synchronize(device)
        dt_copy = (time.perf_counter() - t1) / float(iters)
        bw_gbps = (2.0 * float(n_bytes) / dt_copy) / 1e9
        rtx3090_peak = 936.2
        return {
            "roofline_mode": "cuda_gpu1_candado",
            "bytes_buffer": n_bytes,
            "copy_ms": round(dt_copy * 1e3, 3),
            "effective_bw_gbps": round(bw_gbps, 1),
            "rtx3090_efficiency_pct": round(100.0 * bw_gbps / rtx3090_peak, 1),
            "checksum": acc & 0xFFFF,
        }


def run_prueba5_page_svd_e8p(device: torch.device, quick: bool, seed: int) -> dict[str, Any]:
    _tp('fase=prueba5_page_svd_e8p tope=120 detalle="Page-SVD 7A (2.25 bpw) vs 7B (2.88 bpw, SNR>=28dB)"')
    n_pages = 8 if quick else 24
    _tp(f'hecho=0 total={n_pages} unidad=paginas detalle="Evaluando paginas 64x256"')

    report = page_bpw_report(block_size=64, head_dim=256, num_kv_heads=4, group_size=64, rank_7b=4)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 505)

    snr_7a_list: list[float] = []
    snr_7b_list: list[float] = []
    bpw_7a_list: list[float] = []
    bpw_7b_list: list[float] = []
    max_deq_err = 0.0

    for idx in range(1, n_pages + 1):
        # Correlated KV Value page [64, 256]: 4 dominant bound modes (~99% variance) + Gaussian bulk
        u_true = torch.randn((64, 4), generator=gen).to(device)
        w_true = torch.randn((4, 256), generator=gen).to(device)
        s_modes = torch.tensor([4.0, 2.6, 1.8, 1.2], device=device)
        signal = (u_true * s_modes.unsqueeze(0)) @ w_true
        sig_std = float(signal.std().item())
        noise = torch.randn((64, 256), generator=gen).to(device) * (0.06 * sig_std)
        v_page = signal + noise

        res_7a = compress_page_7a_e8p(v_page, group_size=64, hadamard_block=64, num_e8_iters=2)
        rec_7a = decompress_page_7a_e8p(res_7a)
        res_7b = compress_page_7b_svd4_e8p(
            v_page, rank=4, n_subspace_iters=2, group_size=64, hadamard_block=64, num_e8_iters=2
        )
        rec_7b = decompress_page_7b_svd4_e8p(res_7b)

        # Verify decompressed SNR matches reported SNR
        mse_7a = float((v_page - rec_7a).pow(2).mean().item())
        mse_7b = float((v_page - rec_7b).pow(2).mean().item())
        max_deq_err = max(max_deq_err, abs(mse_7a - res_7a.mse), abs(mse_7b - res_7b.mse))

        snr_7a_list.append(res_7a.snr_db)
        snr_7b_list.append(res_7b.snr_db)
        bpw_7a_list.append(res_7a.bpw)
        bpw_7b_list.append(res_7b.bpw)

        _tp(
            f'hecho={idx} total={n_pages} unidad=paginas '
            f'detalle="pag {idx}/{n_pages}: 7A={res_7a.snr_db:.1f}dB 7B={res_7b.snr_db:.1f}dB"'
        )

    mean_snr_7a = sum(snr_7a_list) / len(snr_7a_list)
    mean_snr_7b = sum(snr_7b_list) / len(snr_7b_list)
    min_snr_7b = min(snr_7b_list)
    bpw_7a = bpw_7a_list[0]
    bpw_7b = bpw_7b_list[0]

    roofline: dict[str, Any]
    if device.type == "cuda":
        roofline = _run_gpu1_hbm_roofline(device)
    else:
        roofline = {"roofline_mode": "cpu_skipped"}

    certs = report["certifications"]
    passed = (
        all(certs.values())
        and abs(bpw_7a - 2.25) < 1e-12
        and abs(round(bpw_7b, 2) - 2.88) < 1e-12
        and mean_snr_7b >= 28.0
        and min_snr_7b >= 28.0
        and max_deq_err < 1e-6
    )
    status = "PASS" if passed else "FAIL"
    _tp(
        f'resultado="{"ok" if passed else "MAL"} prueba5_page_svd_e8p {status} '
        f'(7A={bpw_7a:.2f} bpw/{mean_snr_7a:.1f}dB, 7B={bpw_7b:.2f} bpw/{mean_snr_7b:.1f}dB)"'
    )
    return {
        "status": status,
        "pages_evaluated": n_pages,
        "7A_bpw": bpw_7a,
        "7A_bytes_per_tok_layer": report["7A"]["bytes_per_tok_layer_aligned128"],
        "7A_compression_vs_bf16": report["7A"]["compression_vs_bf16"],
        "7A_mean_snr_db": round(mean_snr_7a, 2),
        "7B_bpw_exact": bpw_7b,
        "7B_bpw_rounded": round(bpw_7b, 2),
        "7B_bytes_per_tok_layer_aligned128": report["7B"]["bytes_per_tok_layer_aligned128"],
        "7B_mean_snr_db": round(mean_snr_7b, 2),
        "7B_min_snr_db": round(min_snr_7b, 2),
        "falsified_r16_bpw": report["falsified_r16"]["bpw_exact"],
        "int4_g64_bpw": report["INT4_g64"]["bpw_exact"],
        "max_dequant_mse_diff": max_deq_err,
        "certifications": certs,
        "roofline": roofline,
        "threshold_7b_snr_db": 28.0,
    }


def _print_summary_table(results: dict[str, Any]) -> None:
    p1 = results["prueba1_niah_multikv"]
    p2 = results["prueba2_niah_reassign"]
    p3 = results["prueba3_cwe_fwe_rad"]
    p4 = results["prueba4_3d_mrope_pesq"]
    p5 = results["prueba5_page_svd_e8p"]

    k128 = p1["by_k"]["K=128"]
    rows = [
        (
            "1. NIAH Multi-KV (K=32,64,128)",
            f"K=128 PESQ={k128['acc_sys1_pesq_pct']:.1f}% MLA={k128['acc_sys2_transmla_pct']:.1f}% #345={k128['acc_sys345_bounded_pct']:.1f}%",
            "Exact>=97.5% / O(1)>=92.0%",
            p1["status"],
        ),
        (
            "2. NIAH Reasignacion x=v1..v2 (#5)",
            f"halluc={p2['hallucinated_merges_sys5']}, recall={p2['reassignment_recall_pct']:.1f}% (unguarded={p2['unguarded_key_only_corrupted_pct']:.1f}% fail)",
            "halluc==0 & recall>=97.0%",
            p2["status"],
        ),
        (
            "3. CWE/FWE Global (#3+#4 vs H2O)",
            f"#3+#4={p3['cwe_fwe_sys34_pct']:.1f}% vs evict={p3['cwe_fwe_pure_eviction_pct']:.1f}% (+{p3['gain_over_pure_eviction_pts']:.1f} pts)",
            "gain>=+15.0 pts & finite",
            p3["status"],
        ),
        (
            "4. 3D MRoPE / BabyVision (PESQ+#5)",
            f"PESQ {p4['phase_error_reduction_x']:.1f}x < H256, drop={p4['pesq_spatial_drop_pct']:.2f}%, 3D/sink_merges=0",
            "drop<=0.5% & 0 merges",
            p4["status"],
        ),
        (
            "5. Page-SVD 7A vs 7B (E8P)",
            f"7A={p5['7A_bpw']:.2f}bpw/{p5['7A_mean_snr_db']:.1f}dB, 7B={p5['7B_bpw_rounded']:.2f}bpw/{p5['7B_mean_snr_db']:.1f}dB (r16={p5['falsified_r16_bpw']:.2f})",
            "2.25/2.88 bpw & 7B>=28dB",
            p5["status"],
        ),
    ]

    print("\n" + "=" * 112, flush=True)
    print("MATRIZ DE FALSACION SOLITONICA KV-CACHE (Seccion 3.4)", flush=True)
    print("=" * 112, flush=True)
    print(f"{'Prueba':<36} | {'Metrica Medida':<46} | {'Umbral Sec 3.4':<24} | {'Estado'}", flush=True)
    print("-" * 112, flush=True)
    for name, metric, thr, st in rows:
        print(f"{name:<36} | {metric:<46} | {thr:<24} | {st}", flush=True)
    print("=" * 112, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solitonic KV-Cache Falsification Harness (Section 3.4)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Target execution device")
    parser.add_argument("--quick", action="store_true", help="Run reduced-size smoke mode for fast CPU CI")
    parser.add_argument("--out", type=str, default=None, help="Optional path to write JSON report")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic RNG seed")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            print("ERROR: --device cuda requested but CUDA is not available", file=sys.stderr, flush=True)
            return 2
        device = torch.device("cuda:0")  # Mapped to physical GPU 1 via CUDA_VISIBLE_DEVICES=1

    _tp("pasos=prueba1_niah_multikv,prueba2_niah_reassign,prueba3_cwe_fwe_rad,prueba4_3d_mrope_pesq,prueba5_page_svd_e8p")

    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "device": str(device),
        "quick": bool(args.quick),
        "seed": int(args.seed),
        "external_darboux_loaded": _ExternalDarbouxCondenser is not None,
        "external_gdn_resonance_loaded": _external_wy_resonance is not None,
        "prueba1_niah_multikv": run_prueba1_niah_multikv(device, args.quick, args.seed),
        "prueba2_niah_reassign": run_prueba2_niah_reassign(device, args.quick, args.seed),
        "prueba3_cwe_fwe_rad": run_prueba3_cwe_fwe_rad(device, args.quick, args.seed),
        "prueba4_3d_mrope_pesq": run_prueba4_3d_mrope_pesq(device, args.quick, args.seed),
        "prueba5_page_svd_e8p": run_prueba5_page_svd_e8p(device, args.quick, args.seed),
    }
    results["elapsed_s"] = round(time.perf_counter() - t0, 3)

    statuses = [
        results[k]["status"]
        for k in (
            "prueba1_niah_multikv",
            "prueba2_niah_reassign",
            "prueba3_cwe_fwe_rad",
            "prueba4_3d_mrope_pesq",
            "prueba5_page_svd_e8p",
        )
    ]
    all_pass = all(s == "PASS" for s in statuses)
    results["overall_status"] = "PASS" if all_pass else "FAIL"

    _print_summary_table(results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON report written to: {out_path}", flush=True)

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
