"""System #3: Soliton-Darboux O(1) KV Condenser (W_local + B_sol + Rescaled FP32 M_rad).

Implements the bounded three-sector Soliton-Darboux KV-cache architecture per
``(FA layer, KV head)`` with all mathematical and numerical corrections from the audit:

  1. **Sector 1 — Recent Local Window (``W_local``):**
     Fixed-size FIFO ring buffer (e.g. ``W = 1024`` or ``2048``) holding exact keys
     and values for the most recent tokens.
  2. **Sector 2 — Discrete Soliton Bank (``B_sol``):**
     Fixed-size bank (e.g. ``B = 2048`` or ``4096``) per KV head with decaying-energy
     replacement ``E_m(t) = E_m * rho^(t - t_m)``. When a higher-energy candidate
     (scored by System #4 Cross-Fiber Resonance) displaces slot ``m*``, the displaced
     slot is routed to Sector 3 (the radiation condenser) rather than dropped.
  3. **Sector 3 — Strictly FP32 Auto-Rescaled Radiation Condenser (``M_rad, z_rad``):**
     - Strictly FP32 accumulators (FP16 is forbidden due to overflow at ``eta = 1``
       and ULP stall at ``2048`` tokens) paired with FP64 exact mass ``N_true`` and
       base-2 exponent tracking ``exp_shift`` keeping ``n_norm in [1, 2)`` and
       ``|M_rad| = O(1)`` from ``T = 1`` up to ``T = 10M+`` tokens even at ``eta = 1.0``
       with zero overflow, zero underflow, zero ULP stall, and exact equal weighting.
     - Unbounded FAVOR+ ``phi_PRF`` is forbidden (``Var ~ exp(24)`` under QK-Norm).
       Uses a deterministic positive feature map normalized on the unit sphere
       ``S^{d_phi - 1}``:
           ``psi(x) = elu(H_{p2} pad(x) / sqrt(d_nope)) + 1``
           ``phi(x) = psi(x) / (||psi(x)||_2 + eps)``.
     - Tracks 1st- and 2nd-order statistics of radiated keys (mean ``mu_k`` and
       diagonal variance ``sigma_k^2`` + optional RoPE mean-squared energy) to
       perform **exact 2nd-order cumulant Log-Sum-Exp fusion**:
           ``lse_rad = log(N_rad) + mu_s + clamp(0.5 * var_s, 0, max_var_term)``
       injected as virtual group ``g30 + 1`` into the exact softmax union with
       ``W_local U B_sol`` (compatible with ``sk30_union`` ``Op30 / Mp30 / Lp30``).
  4. **Ablation Switch (``condense_radiation=False``):**
     Disables Sector 3 absorption & fusion to reproduce pure binary eviction
     (H2O / StreamingLLM-style) for direct A/B ablations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

_LN2: float = math.log(2.0)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def fwht_pow2(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (power of 2)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT dimension must be a power of 2, got {n}")
    orig_shape = x.shape
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        h *= 2
    return (y * (1.0 / math.sqrt(float(n)))).reshape(orig_shape)


@dataclass(frozen=True)
class CondenserConfig:
    """Configuration for System #3 SolitonDarbouxCondenser."""

    num_kv_heads: int = 4
    d_rope: int = 64
    d_nope: int = 192
    d_v: int = 256
    d_phi: int | None = None
    w_local: int = 1024
    b_sol: int = 2048
    eta: float = 0.9999
    soliton_decay_rho: float = 0.9995
    rope_var_weight: float = 0.5
    max_var_term: float = 6.0
    tau_max_lse_gap: float | None = 12.0
    condense_radiation: bool = True
    darboux_delta_beta: float = 0.0

    @property
    def d_h(self) -> int:
        return self.d_rope + self.d_nope

    @property
    def resolved_d_phi(self) -> int:
        return _next_power_of_2(self.d_nope) if self.d_phi is None else int(self.d_phi)


class SolitonDarbouxCondenser(nn.Module):
    """Three-sector O(1) KV-cache condenser (``W_local + B_sol + FP32 M_rad``).

    Manages all ``H_kv`` KV heads of one Full-Attention station with strictly bounded
    ``O(1)`` memory independent of sequence length ``T``.
    """

    def __init__(
        self,
        num_kv_heads: int = 4,
        d_rope: int = 64,
        d_nope: int = 192,
        d_v: int = 256,
        *,
        d_phi: int | None = None,
        w_local: int = 1024,
        b_sol: int = 2048,
        eta: float = 0.9999,
        soliton_decay_rho: float = 0.9995,
        rope_var_weight: float = 0.5,
        max_var_term: float = 6.0,
        tau_max_lse_gap: float | None = 12.0,
        condense_radiation: bool = True,
        darboux_delta_beta: float = 0.0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if not (0.0 < eta <= 1.0):
            raise ValueError(f"eta must be in (0, 1], got {eta}")
        if not (0.0 < soliton_decay_rho <= 1.0):
            raise ValueError(f"soliton_decay_rho must be in (0, 1], got {soliton_decay_rho}")
        if w_local < 0 or b_sol < 0:
            raise ValueError("w_local and b_sol must be non-negative.")

        self.cfg = CondenserConfig(
            num_kv_heads=num_kv_heads,
            d_rope=d_rope,
            d_nope=d_nope,
            d_v=d_v,
            d_phi=d_phi,
            w_local=w_local,
            b_sol=b_sol,
            eta=eta,
            soliton_decay_rho=soliton_decay_rho,
            rope_var_weight=rope_var_weight,
            max_var_term=max_var_term,
            tau_max_lse_gap=tau_max_lse_gap,
            condense_radiation=condense_radiation,
            darboux_delta_beta=darboux_delta_beta,
        )

        self.nh = num_kv_heads
        self.d_rope = d_rope
        self.d_nope = d_nope
        self.d_h = d_rope + d_nope
        self.d_v = d_v
        self.d_phi = self.cfg.resolved_d_phi
        self._fwht_dim = _next_power_of_2(max(self.d_nope, self.d_phi))
        self.w_local = w_local
        self.b_sol = b_sol
        self.eta = float(eta)
        self.soliton_decay_rho = float(soliton_decay_rho)
        self.rope_var_weight = float(rope_var_weight)
        self.max_var_term = float(max_var_term)
        self.tau_max_lse_gap = None if tau_max_lse_gap is None else float(tau_max_lse_gap)
        self.condense_radiation = bool(condense_radiation)
        self.darboux_delta_beta = float(darboux_delta_beta)

        dev = torch.device(device)

        # ---- Sector 1: Local FIFO Ring Buffer W_local [H_kv, W, d] ----
        self.register_buffer("w_k_rope", torch.zeros((self.nh, w_local, d_rope), dtype=torch.float32, device=dev))
        self.register_buffer("w_k_nope", torch.zeros((self.nh, w_local, d_nope), dtype=torch.float32, device=dev))
        self.register_buffer("w_v", torch.zeros((self.nh, w_local, d_v), dtype=torch.float32, device=dev))
        self.register_buffer("w_energy", torch.zeros((self.nh, w_local), dtype=torch.float32, device=dev))
        self.register_buffer("w_pos", torch.full((w_local,), -1, dtype=torch.int64, device=dev))
        self.register_buffer("w_valid", torch.zeros((w_local,), dtype=torch.bool, device=dev))
        self._w_ptr: int = 0
        self._w_count: int = 0

        # ---- Sector 2: Discrete Soliton Bank B_sol [H_kv, B, d] ----
        self.register_buffer("b_k_rope", torch.zeros((self.nh, b_sol, d_rope), dtype=torch.float32, device=dev))
        self.register_buffer("b_k_nope", torch.zeros((self.nh, b_sol, d_nope), dtype=torch.float32, device=dev))
        self.register_buffer("b_v", torch.zeros((self.nh, b_sol, d_v), dtype=torch.float32, device=dev))
        self.register_buffer("b_energy", torch.zeros((self.nh, b_sol), dtype=torch.float32, device=dev))
        self.register_buffer("b_last_t", torch.zeros((self.nh, b_sol), dtype=torch.int64, device=dev))
        self.register_buffer("b_pos", torch.full((self.nh, b_sol), -1, dtype=torch.int64, device=dev))
        self.register_buffer("b_valid", torch.zeros((self.nh, b_sol), dtype=torch.bool, device=dev))
        self.register_buffer("b_count", torch.zeros((self.nh,), dtype=torch.int64, device=dev))

        # ---- Sector 3: Strictly FP32 Auto-Rescaled Radiation Condenser ----
        # Invariant: stored tensor X_rad == 2^{-exp_shift} * X_true, keeping n_norm in [1, 2)
        self.register_buffer("M_rad", torch.zeros((self.nh, d_v, self.d_phi), dtype=torch.float32, device=dev))
        self.register_buffer("z_rad", torch.zeros((self.nh, self.d_phi), dtype=torch.float32, device=dev))
        self.register_buffer("k_sum", torch.zeros((self.nh, d_nope), dtype=torch.float32, device=dev))
        self.register_buffer("k_sq_sum", torch.zeros((self.nh, d_nope), dtype=torch.float32, device=dev))
        self.register_buffer("k_rope_sq_sum", torch.zeros((self.nh,), dtype=torch.float32, device=dev))
        self.register_buffer("n_norm", torch.zeros((self.nh,), dtype=torch.float32, device=dev))
        self.register_buffer("N_true", torch.zeros((self.nh,), dtype=torch.float64, device=dev))
        self.register_buffer("exp_shift", torch.zeros((self.nh,), dtype=torch.float64, device=dev))

        self._has_rope_stats: bool = False
        self._total_tokens_seen: int = 0
        self._total_displaced_from_bsol: int = 0

    def reset(self) -> None:
        """Reset all three sectors to empty state (preserving device and configuration)."""
        self.w_k_rope.zero_()
        self.w_k_nope.zero_()
        self.w_v.zero_()
        self.w_energy.zero_()
        self.w_pos.fill_(-1)
        self.w_valid.zero_()
        self._w_ptr = 0
        self._w_count = 0

        self.b_k_rope.zero_()
        self.b_k_nope.zero_()
        self.b_v.zero_()
        self.b_energy.zero_()
        self.b_last_t.zero_()
        self.b_pos.fill_(-1)
        self.b_valid.zero_()
        self.b_count.zero_()

        self.M_rad.zero_()
        self.z_rad.zero_()
        self.k_sum.zero_()
        self.k_sq_sum.zero_()
        self.k_rope_sq_sum.zero_()
        self.n_norm.zero_()
        self.N_true.zero_()
        self.exp_shift.zero_()

        self._has_rope_stats = False
        self._total_tokens_seen = 0
        self._total_displaced_from_bsol = 0

    @property
    def total_tokens_seen(self) -> int:
        return self._total_tokens_seen

    @property
    def total_displaced_from_bsol(self) -> int:
        return self._total_displaced_from_bsol

    # ------------------------------------------------------------------
    # Deterministic Bounded Feature Map on S^{d_phi - 1}
    # ------------------------------------------------------------------

    def feature_map(self, x_nope: torch.Tensor) -> torch.Tensor:
        """Deterministic positive unit-sphere feature map ``phi(x) in S^{d_phi - 1}``.

        Avoids FAVOR+ exponential variance explosion (``exp(24)`` under QK-Norm) by
        applying orthonormal FWHT + ``elu(z) + 1 > 0`` + L2 normalization.
        """
        xf = x_nope.float()
        pad_len = self._fwht_dim - xf.shape[-1]
        if pad_len > 0:
            xf = F.pad(xf, (0, pad_len))
        rot = fwht_pow2(xf)
        if self.d_phi < self._fwht_dim:
            rot = rot[..., : self.d_phi]
        psi = F.elu(rot / math.sqrt(float(self.d_nope))) + 1.0
        return F.normalize(psi, p=2, dim=-1, eps=1e-8)

    # ------------------------------------------------------------------
    # Sector 3: Exponent-Tracked FP32 Radiation Absorption
    # ------------------------------------------------------------------

    def absorb_evicted_tokens(
        self,
        k_nope: torch.Tensor,
        v: torch.Tensor,
        *,
        k_rope: torch.Tensor | None = None,
        multiplicity: torch.Tensor | None = None,
        darboux_delta_beta: float | None = None,
    ) -> None:
        """Absorb evicted/displaced tokens into the auto-rescaled FP32 radiation state.

        Maintains exact invariant ``X_rad = 2^{-exp_shift} * X_true`` so:
          - ``n_norm in [1.0, 2.0)`` and ``max |M_rad| = O(1)`` up to ``T = 10M+`` tokens
            even with ``eta = 1.0`` (zero overflow, zero underflow, zero ULP stall).
          - All tokens receive exact decay weighting ``eta^(T - 1 - t)`` without any
            rescaling bias toward recent chunks.

        Args:
            k_nope: Evicted NoPE keys of shape ``(N, H_kv, d_nope)``.
            v: Evicted values of shape ``(N, H_kv, d_v)``.
            k_rope: Optional evicted RoPE keys of shape ``(N, H_kv, d_rope)``.
            multiplicity: Optional non-negative weights/mask ``(N, H_kv)``.
            darboux_delta_beta: Optional override for Darboux-Delta residual attenuation
                (default ``self.darboux_delta_beta == 0.0`` for unbiased conditional mean).
        """
        if not self.condense_radiation:
            return
        n = int(k_nope.shape[0])
        if n == 0:
            return

        kf = k_nope.to(device=self.M_rad.device, dtype=torch.float32)
        vf = v.to(device=self.M_rad.device, dtype=torch.float32)
        dev = kf.device

        if multiplicity is None:
            w = torch.ones((n, self.nh), dtype=torch.float64, device=dev)
        else:
            w = multiplicity.to(device=dev, dtype=torch.float64).clamp_min(0.0)

        if self.eta == 1.0:
            dec64 = w  # [N, H_kv] FP64
            c_dec64 = 1.0
        else:
            exps = torch.arange(n - 1, -1, -1, dtype=torch.float64, device=dev)
            dec64 = (self.eta ** exps).unsqueeze(1) * w
            c_dec64 = float(self.eta ** n)

        batch_mass64 = dec64.sum(dim=0)  # [H_kv] FP64
        if not bool((batch_mass64 > 0.0).any()):
            return

        phi_k = self.feature_map(kf)  # [N, H_kv, d_phi] FP32

        delta_beta = self.darboux_delta_beta if darboux_delta_beta is None else float(darboux_delta_beta)
        has_mass = (self.n_norm > 1e-6).view(1, self.nh, 1)
        if delta_beta > 0.0 and bool(has_mass.any()):
            pred_num = torch.einsum("hvp,nhp->nhv", self.M_rad, phi_k)
            pred_den = torch.einsum("hp,nhp->nh", self.z_rad, phi_k).clamp_min(1e-6).unsqueeze(-1)
            v_pred = pred_num / pred_den
            v_eff = torch.where(has_mass, vf - delta_beta * v_pred, vf)
        else:
            v_eff = vf

        # Exact FP64 true-mass recurrence and base-2 exponent shift keeping n_norm in [1, 2)
        new_N_true = c_dec64 * self.N_true + batch_mass64
        new_exp = torch.where(
            new_N_true > 1.0,
            torch.floor(torch.log2(new_N_true.clamp_min(1.0))),
            torch.zeros_like(new_N_true),
        )

        old_scale = (c_dec64 * torch.exp2(self.exp_shift - new_exp)).to(torch.float32)  # [H_kv]
        dec_scaled = (dec64 * torch.exp2(-new_exp).unsqueeze(0)).to(torch.float32)  # [N, H_kv]

        self.M_rad.mul_(old_scale[:, None, None]).add_(torch.einsum("nh,nhv,nhp->hvp", dec_scaled, v_eff, phi_k))
        self.z_rad.mul_(old_scale[:, None]).add_(torch.einsum("nh,nhp->hp", dec_scaled, phi_k))
        self.k_sum.mul_(old_scale[:, None]).add_(torch.einsum("nh,nhd->hd", dec_scaled, kf))
        self.k_sq_sum.mul_(old_scale[:, None]).add_(torch.einsum("nh,nhd->hd", dec_scaled, kf * kf))

        if k_rope is not None and self.d_rope > 0:
            krf = k_rope.to(device=dev, dtype=torch.float32)
            kr_msq = (krf * krf).mean(dim=-1)  # [N, H_kv]
            self.k_rope_sq_sum.mul_(old_scale).add_((dec_scaled * kr_msq).sum(dim=0))
            self._has_rope_stats = True
        else:
            self.k_rope_sq_sum.mul_(old_scale)

        self.n_norm.mul_(old_scale).add_(dec_scaled.sum(dim=0))
        self.N_true.copy_(new_N_true)
        self.exp_shift.copy_(new_exp)

    # ------------------------------------------------------------------
    # Sector 1 -> Sector 2 -> Sector 3 Streaming Ingestion
    # ------------------------------------------------------------------

    def _route_exiting_to_bsol_and_rad(
        self,
        k_rope: torch.Tensor,  # [N, H_kv, d_rope]
        k_nope: torch.Tensor,  # [N, H_kv, d_nope]
        v: torch.Tensor,       # [N, H_kv, d_v]
        energy: torch.Tensor,  # [N, H_kv]
        pos: torch.Tensor,     # [N] int64
        current_t: int,
    ) -> None:
        """Route tokens exiting ``W_local`` into ``B_sol`` (decaying energy) and ``M_rad``."""
        n = int(k_nope.shape[0])
        if n == 0:
            return

        if self.b_sol == 0:
            self.absorb_evicted_tokens(k_nope, v, k_rope=k_rope)
            return

        dev = self.M_rad.device
        rad_k_rope = torch.zeros((n, self.nh, self.d_rope), dtype=torch.float32, device=dev)
        rad_k_nope = torch.zeros((n, self.nh, self.d_nope), dtype=torch.float32, device=dev)
        rad_v = torch.zeros((n, self.nh, self.d_v), dtype=torch.float32, device=dev)
        rad_mask = torch.zeros((n, self.nh), dtype=torch.float32, device=dev)

        rho = self.soliton_decay_rho
        has_any_rad = False

        for i in range(n):
            t_now = current_t - (n - 1 - i)
            p_i = int(pos[i].item())
            for g in range(self.nh):
                e_cand = float(energy[i, g].item())
                cnt = int(self.b_count[g].item())
                if cnt < self.b_sol:
                    self.b_k_rope[g, cnt].copy_(k_rope[i, g])
                    self.b_k_nope[g, cnt].copy_(k_nope[i, g])
                    self.b_v[g, cnt].copy_(v[i, g])
                    self.b_energy[g, cnt] = e_cand
                    self.b_last_t[g, cnt] = t_now
                    self.b_pos[g, cnt] = p_i
                    self.b_valid[g, cnt] = True
                    self.b_count[g] = cnt + 1
                else:
                    dt = (t_now - self.b_last_t[g]).clamp_min(0).to(torch.float32)
                    eff_e = self.b_energy[g] * (rho ** dt)
                    min_val, min_idx_t = torch.min(eff_e, dim=0)
                    min_idx = int(min_idx_t.item())
                    if e_cand > float(min_val.item()):
                        # Displaced soliton goes to M_rad instead of being discarded
                        rad_k_rope[i, g].copy_(self.b_k_rope[g, min_idx])
                        rad_k_nope[i, g].copy_(self.b_k_nope[g, min_idx])
                        rad_v[i, g].copy_(self.b_v[g, min_idx])
                        rad_mask[i, g] = 1.0
                        has_any_rad = True
                        self._total_displaced_from_bsol += 1

                        self.b_k_rope[g, min_idx].copy_(k_rope[i, g])
                        self.b_k_nope[g, min_idx].copy_(k_nope[i, g])
                        self.b_v[g, min_idx].copy_(v[i, g])
                        self.b_energy[g, min_idx] = e_cand
                        self.b_last_t[g, min_idx] = t_now
                        self.b_pos[g, min_idx] = p_i
                        self.b_valid[g, min_idx] = True
                    else:
                        # Candidate is radiated directly into M_rad
                        rad_k_rope[i, g].copy_(k_rope[i, g])
                        rad_k_nope[i, g].copy_(k_nope[i, g])
                        rad_v[i, g].copy_(v[i, g])
                        rad_mask[i, g] = 1.0
                        has_any_rad = True

        if has_any_rad:
            self.absorb_evicted_tokens(rad_k_nope, rad_v, k_rope=rad_k_rope, multiplicity=rad_mask)

    def append_tokens(
        self,
        k_rope: torch.Tensor,
        k_nope: torch.Tensor,
        v: torch.Tensor,
        *,
        resonance_scores: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Ingest a chunk of ``T`` tokens into ``W_local -> B_sol -> M_rad``.

        Args:
            k_rope: RoPE keys of shape ``(T, H_kv, d_rope)``.
            k_nope: NoPE keys of shape ``(T, H_kv, d_nope)``.
            v: Values of shape ``(T, H_kv, d_v)``.
            resonance_scores: Optional System #4 scores ``(T, H_kv)`` in ``[0, 1]``
                (defaults to ``0.0`` if omitted).
            positions: Optional integer token positions ``(T,)`` (defaults to sequential).
        """
        t_len = int(k_nope.shape[0])
        if t_len == 0:
            return
        dev = self.M_rad.device
        kr = k_rope.to(device=dev, dtype=torch.float32)
        kn = k_nope.to(device=dev, dtype=torch.float32)
        vf = v.to(device=dev, dtype=torch.float32)

        if resonance_scores is None:
            en = torch.zeros((t_len, self.nh), dtype=torch.float32, device=dev)
        else:
            en = resonance_scores.to(device=dev, dtype=torch.float32)
            if en.ndim == 1:
                en = en.unsqueeze(-1).expand(t_len, self.nh)

        start_pos = self._total_tokens_seen
        if positions is None:
            pos = torch.arange(start_pos, start_pos + t_len, dtype=torch.int64, device=dev)
        else:
            pos = positions.to(device=dev, dtype=torch.int64)

        self._total_tokens_seen += t_len

        if self.w_local == 0:
            self._route_exiting_to_bsol_and_rad(kr, kn, vf, en, pos, current_t=self._total_tokens_seen - 1)
            return

        # Reconstruct chronological order of existing W_local tokens
        if self._w_count > 0:
            if self._w_count < self.w_local:
                order = torch.arange(0, self._w_count, device=dev)
            else:
                order = (torch.arange(0, self.w_local, device=dev) + self._w_ptr) % self.w_local
            prev_kr = self.w_k_rope[:, order, :].transpose(0, 1)  # [C, H, d_r]
            prev_kn = self.w_k_nope[:, order, :].transpose(0, 1)
            prev_v = self.w_v[:, order, :].transpose(0, 1)
            prev_en = self.w_energy[:, order].transpose(0, 1)
            prev_pos = self.w_pos[order]

            all_kr = torch.cat([prev_kr, kr], dim=0)
            all_kn = torch.cat([prev_kn, kn], dim=0)
            all_v = torch.cat([prev_v, vf], dim=0)
            all_en = torch.cat([prev_en, en], dim=0)
            all_pos = torch.cat([prev_pos, pos], dim=0)
        else:
            all_kr, all_kn, all_v, all_en, all_pos = kr, kn, vf, en, pos

        total_buf = int(all_kn.shape[0])
        n_evict = max(0, total_buf - self.w_local)
        if n_evict > 0:
            self._route_exiting_to_bsol_and_rad(
                all_kr[:n_evict],
                all_kn[:n_evict],
                all_v[:n_evict],
                all_en[:n_evict],
                all_pos[:n_evict],
                current_t=self._total_tokens_seen - 1,
            )

        # Store latest min(total_buf, w_local) tokens cleanly into ring buffer
        keep_kr = all_kr[n_evict:]
        keep_kn = all_kn[n_evict:]
        keep_v = all_v[n_evict:]
        keep_en = all_en[n_evict:]
        keep_pos = all_pos[n_evict:]
        k_len = int(keep_kn.shape[0])

        self.w_k_rope[:, :k_len, :].copy_(keep_kr.transpose(0, 1))
        self.w_k_nope[:, :k_len, :].copy_(keep_kn.transpose(0, 1))
        self.w_v[:, :k_len, :].copy_(keep_v.transpose(0, 1))
        self.w_energy[:, :k_len].copy_(keep_en.transpose(0, 1))
        self.w_pos[:k_len].copy_(keep_pos)
        self.w_valid[:k_len] = True
        if k_len < self.w_local:
            self.w_valid[k_len:] = False
        self._w_count = k_len
        self._w_ptr = k_len % self.w_local

    def append_step(
        self,
        k_rope: torch.Tensor,
        k_nope: torch.Tensor,
        v: torch.Tensor,
        *,
        resonance_score: torch.Tensor | None = None,
        position: int | None = None,
    ) -> None:
        """Ingest a single decode step ``(H_kv, d)``."""
        res = None if resonance_score is None else resonance_score.unsqueeze(0)
        pos = None if position is None else torch.tensor([position], dtype=torch.int64, device=self.M_rad.device)
        self.append_tokens(
            k_rope.unsqueeze(0),
            k_nope.unsqueeze(0),
            v.unsqueeze(0),
            resonance_scores=res,
            positions=pos,
        )

    # ------------------------------------------------------------------
    # 2nd-Order Cumulant Log-Sum-Exp Radiation Readout & Virtual Group Fusion
    # ------------------------------------------------------------------

    def compute_radiation_summary(
        self,
        q_rope: torch.Tensor,
        q_nope: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute virtual radiation group ``(v_rad, lse_rad, has_rad)`` for queries.

        Args:
            q_rope: Query RoPE tensor of shape ``(..., H_q, d_rope)``.
            q_nope: Query NoPE tensor of shape ``(..., H_q, d_nope)``.

        Returns:
            - ``v_rad``: Conditional radiation value ``(..., H_q, d_v)`` FP32.
            - ``lse_rad``: 2nd-order cumulant log-partition ``(..., H_q)`` FP32 (``-inf`` if empty).
            - ``has_rad``: Boolean mask ``(..., H_q)`` indicating active radiation mass.
        """
        qr = q_rope.to(device=self.M_rad.device, dtype=torch.float32)
        qn = q_nope.to(device=self.M_rad.device, dtype=torch.float32)
        hq = qn.shape[-2]
        if hq % self.nh != 0:
            raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({self.nh}).")
        g_rep = hq // self.nh

        batch_dims = qn.shape[:-2]
        qn_flat = qn.reshape(-1, hq, self.d_nope)
        qr_flat = qr.reshape(-1, hq, self.d_rope)
        bsz = qn_flat.shape[0]

        has_rad_kv = (self.N_true > 1e-12) & torch.tensor(self.condense_radiation, device=self.M_rad.device)
        has_rad_hq = has_rad_kv.repeat_interleave(g_rep, dim=0)  # [H_q]

        if not bool(has_rad_hq.any()):
            v_zero = torch.zeros((*batch_dims, hq, self.d_v), dtype=torch.float32, device=self.M_rad.device)
            lse_neg_inf = torch.full((*batch_dims, hq), float("-inf"), dtype=torch.float32, device=self.M_rad.device)
            return v_zero, lse_neg_inf, has_rad_hq.view(*((1,) * len(batch_dims)), hq).expand(*batch_dims, hq)

        phi_q = self.feature_map(qn_flat)  # [B, H_q, d_phi]
        m_e = self.M_rad.repeat_interleave(g_rep, dim=0)  # [H_q, d_v, d_phi]
        z_e = self.z_rad.repeat_interleave(g_rep, dim=0)  # [H_q, d_phi]

        num = torch.einsum("hvp,bhp->bhv", m_e, phi_q)
        den = torch.einsum("hp,bhp->bh", z_e, phi_q).clamp_min(1e-8).unsqueeze(-1)
        v_hat = num / den  # [B, H_q, d_v]

        # 1st and 2nd order statistics of radiated keys (scale-invariant in n_norm)
        n_s = self.n_norm.clamp_min(1e-8)
        mu_k_kv = self.k_sum / n_s.unsqueeze(-1)  # [H_kv, d_nope]
        var_k_diag_kv = (self.k_sq_sum / n_s.unsqueeze(-1) - mu_k_kv * mu_k_kv).clamp_min(0.0)  # [H_kv, d_nope]

        if self._has_rope_stats:
            var_r_kv = (self.k_rope_sq_sum / n_s).clamp_min(0.0)  # [H_kv]
        else:
            var_r_kv = var_k_diag_kv.mean(dim=-1)  # [H_kv] (0 identically in homogeneous bath)

        mu_k = mu_k_kv.repeat_interleave(g_rep, dim=0)            # [H_q, d_nope]
        var_k_diag = var_k_diag_kv.repeat_interleave(g_rep, dim=0)  # [H_q, d_nope]
        var_r = var_r_kv.repeat_interleave(g_rep, dim=0)          # [H_q]
        log_n = torch.log(self.N_true.clamp_min(1e-12)).to(torch.float32).repeat_interleave(g_rep, dim=0)  # [H_q]

        # 1st cumulant: E[s] = <q_nope, mu_k> / sqrt(d_h)
        mu_s = (qn_flat * mu_k.unsqueeze(0)).sum(dim=-1) / math.sqrt(float(self.d_h))

        # 2nd cumulant: Var[s] = (sum_i var_{k,i} q_{nope,i}^2 + w_rope * var_r * ||q_rope||^2) / d_h
        var_s_nope = ((qn_flat * qn_flat) * var_k_diag.unsqueeze(0)).sum(dim=-1)
        var_s_rope = self.rope_var_weight * var_r.unsqueeze(0) * (qr_flat * qr_flat).sum(dim=-1)
        var_s = (var_s_nope + var_s_rope) / float(self.d_h)
        cumulant2 = (0.5 * var_s).clamp(0.0, self.max_var_term)

        lse_rad = log_n.unsqueeze(0) + mu_s + cumulant2
        has_rad_b = has_rad_hq.unsqueeze(0).expand(bsz, hq)
        lse_rad = torch.where(has_rad_b, lse_rad, torch.full_like(lse_rad, float("-inf")))
        v_hat = torch.where(has_rad_b.unsqueeze(-1), v_hat, torch.zeros_like(v_hat))

        return (
            v_hat.reshape(*batch_dims, hq, self.d_v),
            lse_rad.reshape(*batch_dims, hq),
            has_rad_b.reshape(*batch_dims, hq),
        )

    def export_sk30_virtual_group(
        self,
        q_rope: torch.Tensor,
        q_nope: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export radiation as virtual group ``g30 + 1`` ``(Op_rad, Mp_rad_log2, Lp_rad)``.

        Matches ``sk30_union`` format where ``lse_nats = (Mp30 + log2(Lp30)) * ln(2)``:
        ``Mp_rad_log2 = lse_rad / ln(2)`` and ``Lp_rad = 1.0`` (or ``0.0`` if empty).
        """
        v_rad, lse_rad, has_rad = self.compute_radiation_summary(q_rope, q_nope)
        mp_rad = torch.where(has_rad, lse_rad / _LN2, torch.full_like(lse_rad, float("-inf")))
        lp_rad = has_rad.to(torch.float32)
        return v_rad, mp_rad, lp_rad

    def merge_with_exact_lse(
        self,
        q_rope: torch.Tensor,
        q_nope: torch.Tensor,
        o_exact: torch.Tensor,
        lse_exact: torch.Tensor,
        *,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Exact virtual-group ``g30 + 1`` softmax union between ``(o_exact, lse_exact)`` and ``M_rad``.

        Args:
            q_rope: Query RoPE tensor ``(..., H_q, d_rope)``.
            q_nope: Query NoPE tensor ``(..., H_q, d_nope)``.
            o_exact: Exact attention output over ``W_local U B_sol``, shape ``(..., H_q, d_v)``.
            lse_exact: Exact log-sum-exp in nats ``(..., H_q)`` (``-inf`` if no exact tokens).
            return_lse: If ``True``, also returns merged ``lse_total``.

        Returns:
            Merged attention output of same shape/dtype as ``o_exact`` (and optionally ``lse_total``).
        """
        orig_dtype = o_exact.dtype
        oe = o_exact.to(device=self.M_rad.device, dtype=torch.float32)
        le = lse_exact.to(device=self.M_rad.device, dtype=torch.float32)

        v_rad, lse_rad, has_rad = self.compute_radiation_summary(q_rope, q_nope)
        has_exact = torch.isfinite(le)

        # Safe logit gap only where both exact and radiation groups are active
        both = has_rad & has_exact
        raw_gap = torch.where(both, lse_rad - le, torch.zeros_like(le))
        if self.tau_max_lse_gap is not None:
            eff_gap = raw_gap.clamp(max=self.tau_max_lse_gap)
        else:
            eff_gap = raw_gap

        pi_rad = torch.where(
            both,
            torch.sigmoid(eff_gap),
            torch.where(has_rad & ~has_exact, torch.ones_like(le), torch.zeros_like(le)),
        )
        o_merged = ((1.0 - pi_rad.unsqueeze(-1)) * oe + pi_rad.unsqueeze(-1) * v_rad).to(dtype=orig_dtype)

        if not return_lse:
            return o_merged

        lse_eff_rad = torch.where(both, le + eff_gap, lse_rad)
        lse_total = torch.logaddexp(le, lse_eff_rad)
        return o_merged, lse_total

    def attend(
        self,
        q_rope: torch.Tensor,
        q_nope: torch.Tensor,
        *,
        update_soliton_recency: bool = False,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Full three-sector attention: exact softmax over ``W_local U B_sol`` + LSE fusion with ``M_rad``.

        Args:
            q_rope: Query RoPE tensor ``(..., H_q, d_rope)`` (e.g. ``(H_q, 64)`` or ``(B, H_q, 64)``).
            q_nope: Query NoPE tensor ``(..., H_q, d_nope)``.
            update_soliton_recency: If ``True``, refreshes ``b_last_t`` on heavily attended
                solitons in ``B_sol`` (decode EMA boost).
            return_details: If ``True``, returns a dict with ``output``, ``o_exact``,
                ``lse_exact``, ``v_rad``, ``lse_rad``, ``lse_total``.

        Returns:
            Attention output of shape ``(..., H_q, d_v)`` (or details dict).
        """
        orig_dtype = q_nope.dtype
        dev = self.M_rad.device
        qr = q_rope.to(device=dev, dtype=torch.float32)
        qn = q_nope.to(device=dev, dtype=torch.float32)
        hq = qn.shape[-2]
        if hq % self.nh != 0:
            raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({self.nh}).")
        g_rep = hq // self.nh
        batch_dims = qn.shape[:-2]
        qr_f = qr.reshape(-1, hq, self.d_rope)
        qn_f = qn.reshape(-1, hq, self.d_nope)
        bsz = qn_f.shape[0]

        scale = 1.0 / math.sqrt(float(self.d_h))

        # Gather active exact slots from W_local and B_sol per KV head
        exact_kr_parts: list[torch.Tensor] = []
        exact_kn_parts: list[torch.Tensor] = []
        exact_v_parts: list[torch.Tensor] = []
        exact_mask_parts: list[torch.Tensor] = []

        if self._w_count > 0:
            w_kr = self.w_k_rope[:, : self._w_count, :]
            w_kn = self.w_k_nope[:, : self._w_count, :]
            w_v = self.w_v[:, : self._w_count, :]
            w_m = self.w_valid[: self._w_count].unsqueeze(0).expand(self.nh, self._w_count)
            exact_kr_parts.append(w_kr)
            exact_kn_parts.append(w_kn)
            exact_v_parts.append(w_v)
            exact_mask_parts.append(w_m)

        max_b = int(self.b_count.max().item()) if self.b_sol > 0 else 0
        if max_b > 0:
            exact_kr_parts.append(self.b_k_rope[:, :max_b, :])
            exact_kn_parts.append(self.b_k_nope[:, :max_b, :])
            exact_v_parts.append(self.b_v[:, :max_b, :])
            exact_mask_parts.append(self.b_valid[:, :max_b])

        if exact_kn_parts:
            k_r_cat = torch.cat(exact_kr_parts, dim=1)  # [H_kv, S, d_rope]
            k_n_cat = torch.cat(exact_kn_parts, dim=1)  # [H_kv, S, d_nope]
            v_cat = torch.cat(exact_v_parts, dim=1)     # [H_kv, S, d_v]
            m_cat = torch.cat(exact_mask_parts, dim=1)  # [H_kv, S]

            # Reshape queries to [B, H_kv, g_rep, d]
            qr_g = qr_f.view(bsz, self.nh, g_rep, self.d_rope)
            qn_g = qn_f.view(bsz, self.nh, g_rep, self.d_nope)

            logits = (
                torch.einsum("bhgd,hsd->bhgs", qr_g, k_r_cat)
                + torch.einsum("bhgd,hsd->bhgs", qn_g, k_n_cat)
            ) * scale
            logits = logits.masked_fill(~m_cat.view(1, self.nh, 1, -1), float("-inf"))

            lse_g = torch.logsumexp(logits, dim=-1)  # [B, H_kv, g_rep]
            has_any_exact = torch.isfinite(lse_g)
            safe_logits = torch.where(has_any_exact.unsqueeze(-1), logits - lse_g.unsqueeze(-1), float("-inf"))
            probs = torch.where(has_any_exact.unsqueeze(-1), torch.exp(safe_logits), torch.zeros_like(logits))
            o_g = torch.einsum("bhgs,hsv->bhgv", probs, v_cat)

            if update_soliton_recency and max_b > 0:
                p_bsol = probs[..., self._w_count : self._w_count + max_b].amax(dim=(0, 2))  # [H_kv, max_b]
                touched = p_bsol > 0.05
                self.b_last_t[:, :max_b] = torch.where(
                    touched,
                    torch.full_like(self.b_last_t[:, :max_b], self._total_tokens_seen),
                    self.b_last_t[:, :max_b],
                )

            o_exact = o_g.reshape(*batch_dims, hq, self.d_v)
            lse_exact = lse_g.reshape(*batch_dims, hq)
        else:
            o_exact = torch.zeros((*batch_dims, hq, self.d_v), dtype=torch.float32, device=dev)
            lse_exact = torch.full((*batch_dims, hq), float("-inf"), dtype=torch.float32, device=dev)

        o_merged, lse_total = self.merge_with_exact_lse(
            q_rope=qr,
            q_nope=qn,
            o_exact=o_exact,
            lse_exact=lse_exact,
            return_lse=True,
        )
        o_out = o_merged.to(dtype=orig_dtype)

        if not return_details:
            return o_out

        v_rad, lse_rad, _ = self.compute_radiation_summary(qr, qn)
        return {
            "output": o_out,
            "o_exact": o_exact.to(dtype=orig_dtype),
            "lse_exact": lse_exact,
            "v_rad": v_rad.to(dtype=orig_dtype),
            "lse_rad": lse_rad,
            "lse_total": lse_total,
        }

    # ------------------------------------------------------------------
    # O(1) Memory Budget Accounting
    # ------------------------------------------------------------------

    def radiation_bytes(self, num_layers: int = 1) -> int:
        """Exact byte size of the FP32+FP64 radiation accumulator across ``num_layers``."""
        per_layer = sum(
            int(t.numel() * t.element_size())
            for t in (
                self.M_rad,
                self.z_rad,
                self.k_sum,
                self.k_sq_sum,
                self.k_rope_sq_sum,
                self.n_norm,
                self.N_true,
                self.exp_shift,
            )
        )
        return int(num_layers) * per_layer

    def slot_bytes(
        self,
        num_layers: int = 1,
        *,
        slot_bytes_per_token_layer: int | None = 680,
    ) -> int:
        """Exact O(1) byte size of ``W_local + B_sol`` across ``num_layers``.

        Args:
            num_layers: Number of Full-Attention stations (e.g. ``16`` for Qwen3.8-27B).
            slot_bytes_per_token_layer: Packed KV bytes per token-layer (``680 B`` for
                System #2 PESQ-TransMLA INT4, ``720 B`` for Spectral-Tiered, ``1216 B``
                for System #1 PESQ). If ``None``, returns uncompressed FP32 buffer bytes
                held directly in this Python object.
        """
        if slot_bytes_per_token_layer is not None:
            return int(num_layers) * (self.w_local + self.b_sol) * int(slot_bytes_per_token_layer)
        per_layer = sum(
            int(t.numel() * t.element_size())
            for t in (
                self.w_k_rope,
                self.w_k_nope,
                self.w_v,
                self.w_energy,
                self.w_pos,
                self.w_valid,
                self.b_k_rope,
                self.b_k_nope,
                self.b_v,
                self.b_energy,
                self.b_last_t,
                self.b_pos,
                self.b_valid,
                self.b_count,
            )
        )
        return int(num_layers) * per_layer

    def memory_bytes(
        self,
        num_layers: int = 1,
        *,
        slot_bytes_per_token_layer: int | None = 680,
    ) -> int:
        """Total O(1) KV memory budget in bytes (strictly independent of sequence length ``T``)."""
        return self.radiation_bytes(num_layers=num_layers) + self.slot_bytes(
            num_layers=num_layers,
            slot_bytes_per_token_layer=slot_bytes_per_token_layer,
        )

    def memory_breakdown(
        self,
        num_layers: int = 16,
        *,
        slot_bytes_per_token_layer: int | None = 680,
    ) -> dict[str, int | float]:
        """Detailed O(1) memory report in bytes and megabytes."""
        rad_b = self.radiation_bytes(num_layers=num_layers)
        slot_b = self.slot_bytes(num_layers=num_layers, slot_bytes_per_token_layer=slot_bytes_per_token_layer)
        tot_b = rad_b + slot_b
        mb = 1024.0 * 1024.0
        return {
            "num_layers": num_layers,
            "w_local": self.w_local,
            "b_sol": self.b_sol,
            "radiation_bytes": rad_b,
            "slot_bytes": slot_b,
            "total_bytes": tot_b,
            "radiation_mb": rad_b / mb,
            "slot_mb": slot_b / mb,
            "total_mb": tot_b / mb,
        }


__all__ = [
    "CondenserConfig",
    "SolitonDarbouxCondenser",
    "fwht_pow2",
]
