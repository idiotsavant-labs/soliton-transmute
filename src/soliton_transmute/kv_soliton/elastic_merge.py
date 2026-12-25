"""System #5: Pre-RoPE Complex-Phase Elastic Merging in C^{d_r/2} with Quadruple Guard.

Implements mathematically safe soliton KV-cache merging in the co-moving Pre-RoPE
complex frame, following Sections 1 (Point 4) and 2.5 of
``docs/kv_cache_solitonica_revision_y_codigo.md``:

1. **Co-moving Pre-RoPE Complex Merging (FP64 phase & centroid):**
   Given two slots ``(a, b)`` with multiplicities ``(w_a, w_b)``, positions ``(t_a, t_b)``,
   and temporal variances ``(sigma_a^2, sigma_b^2)``:
   - Total multiplicity: ``w_ab = w_a + w_b`` (contributes ``+log(w_ab)`` to the logit).
   - Temporal centroid (FP64): ``t_ab = (w_a * t_a + w_b * t_b) / w_ab``.
   - Temporal variance (FP64):
     ``sigma_ab^2 = (w_a * ((t_a - t_ab)^2 + sigma_a^2) + w_b * ((t_b - t_ab)^2 + sigma_b^2)) / w_ab``.
   - Pre-RoPE complex average in ``C^{d_r/2}`` (FP64) followed by FP64 modular RoPE
     ``(t_ab * omega_m) mod (2*pi)`` and exact Gaussian spectral damping
     ``exp(-0.5 * sigma_ab^2 * omega_m^2)`` baked into ``k_rope_eff``.

2. **Mandatory Quadruple Guard (rejects merge and preserves both exact slots if any fails):**
   - Guard 1 (Key similarity): ``cos(k_a^NoPE, k_b^NoPE) >= tau_k`` (default ``0.94``).
   - Guard 2 (Anti-value-corruption): ``cos(v_a, v_b) >= tau_v`` (default ``0.95``) AND
     relative norm difference ``| ||v_a|| - ||v_b|| | / (max(||v_a||, ||v_b||) + eps) <= 0.15``.
   - Guard 3 (Temporal proximity): ``|t_a - t_b| <= max_dt`` (default ``4096``) AND
     ``sqrt(sigma_ab^2) <= max_sigma_t`` (default ``2048``).
   - Guard 4 (Structural exclusions): strictly forbids merging sink tokens
     (``pos < sink_tokens``), 3D MRoPE multimodal patches (``is_3d_mrope=True``), and
     pinned high-surprise anchors (``is_pinned=True``).

3. **TransMLA Direct Variant:**
   Merges latent slots ``(c_kv, k_rope_pre, r_knorm)`` directly in the shared latent
   subspace (verifying ``cos(c_a, c_b) >= tau_c``, relative norm difference, and
   ``r_knorm`` compatibility), guaranteeing simultaneous protection of ``K_nope`` and ``V``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

_TWO_PI: float = 2.0 * math.pi


def rope_inv_freq_fp64(
    rope_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute exact RoPE inverse frequencies ``omega_m = theta^(-2m / d_r)`` in FP64."""
    if rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a positive even integer, got {rope_dim}")
    idx = torch.arange(0, rope_dim, 2, dtype=torch.float64, device=device)
    return 1.0 / (float(rope_theta) ** (idx / float(rope_dim)))


def rotate_rope_1d_fp64(
    x_rope: torch.Tensor,
    pos: float | torch.Tensor,
    inv_freq_fp64: torch.Tensor,
    *,
    sign: float = 1.0,
    preserve_dtype: bool = True,
) -> torch.Tensor:
    """Apply exact NeoX 1D RoPE rotation in ``C^{d_r/2}`` using FP64 modular phase wrapping.

    Eliminates FP32 ULP phase drift at long contexts (e.g., ``T = 262,144`` where FP32
    has only 5 fractional bits for ``omega_0 = 1.0 rad/tok``).

    Parameters
    ----------
    x_rope:
        Tensor of shape ``[..., d_r]`` where first half is Re(z) and second half is Im(z).
    pos:
        Scalar float position (FP64) or tensor broadcastable with ``x_rope.shape[:-1]``.
    inv_freq_fp64:
        1D FP64 tensor of shape ``[d_r // 2]``.
    sign:
        ``+1.0`` for forward RoPE (pre-RoPE -> rotated), ``-1.0`` for inverse co-moving
        de-rotation (rotated -> pre-RoPE).
    preserve_dtype:
        If ``True``, casts output back to ``x_rope.dtype``; otherwise keeps ``float64``.
    """
    out_dtype = x_rope.dtype if preserve_dtype else torch.float64
    half = x_rope.shape[-1] // 2
    if inv_freq_fp64.shape != (half,):
        raise ValueError(f"inv_freq_fp64 shape {tuple(inv_freq_fp64.shape)} != ({half},)")

    freq = inv_freq_fp64.to(device=x_rope.device, dtype=torch.float64)
    if isinstance(pos, torch.Tensor):
        pos64 = pos.to(device=x_rope.device, dtype=torch.float64).unsqueeze(-1)
        angles = torch.remainder(float(sign) * pos64 * freq, _TWO_PI)
    else:
        angles = torch.remainder(float(sign) * float(pos) * freq, _TWO_PI)

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    x64 = x_rope.to(dtype=torch.float64)
    x1 = x64[..., :half]
    x2 = x64[..., half:]
    rot = torch.cat((x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a), dim=-1)
    return rot.to(dtype=out_dtype)


def gaussian_spectral_damping(
    sigma_t2: float | torch.Tensor,
    inv_freq_fp64: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute exact Gaussian low-pass envelope ``exp(-0.5 * sigma_t2 * omega_m^2)``.

    Returns shape ``[..., d_r]`` (duplicated across Re/Im halves for NeoX layout).
    """
    freq_sq = inv_freq_fp64.to(dtype=torch.float64).pow(2)
    if isinstance(sigma_t2, torch.Tensor):
        var64 = sigma_t2.to(device=inv_freq_fp64.device, dtype=torch.float64).clamp_min(0.0).unsqueeze(-1)
        env_half = torch.exp(-0.5 * var64 * freq_sq)
        return torch.cat((env_half, env_half), dim=-1).to(dtype=dtype)
    var64_f = max(float(sigma_t2), 0.0)
    env_half = torch.exp(-0.5 * var64_f * freq_sq)
    return torch.cat((env_half, env_half), dim=-1).to(dtype=dtype)


def compute_effective_rope_key(
    k_rope_pre: torch.Tensor,
    t_eff: float,
    sigma_t2: float,
    inv_freq_fp64: torch.Tensor,
) -> torch.Tensor:
    """Rotate pre-RoPE key to FP64 centroid ``t_eff`` and bake Gaussian spectral damping."""
    rot64 = rotate_rope_1d_fp64(k_rope_pre, t_eff, inv_freq_fp64, sign=1.0, preserve_dtype=False)
    env64 = gaussian_spectral_damping(sigma_t2, inv_freq_fp64.to(device=k_rope_pre.device), dtype=torch.float64)
    return (rot64 * env64).to(dtype=k_rope_pre.dtype)


@dataclass(frozen=True)
class ElasticMergeConfig:
    """Configuration and strict Quadruple Guard thresholds for System #5."""

    rope_dim: int = 64
    rope_theta: float = 10_000_000.0
    tau_k: float = 0.94
    tau_v: float = 0.95
    max_rel_v_norm_diff: float = 0.15
    tau_c: float = 0.96
    max_rel_c_norm_diff: float = 0.15
    max_rel_r_diff: float = 0.10
    max_dt: float = 4096.0
    max_sigma_t: float = 2048.0
    sink_tokens: int = 64
    eps: float = 1e-8


@dataclass
class ElasticSlot:
    """Standard Pre-RoPE KV slot supporting elastic merging and multiplicity tracking.

    Tensors may be single-head (``[d_nope]``, ``[d_rope]``, ``[d_v]``) or multi-head
    (``[H_kv, d_nope]``, ``[H_kv, d_rope]``, ``[H_kv, d_v]``).
    """

    k_nope: torch.Tensor
    k_rope_pre: torch.Tensor
    v: torch.Tensor
    t_eff: float
    sigma_t2: float = 0.0
    weight_w: float = 1.0
    is_3d_mrope: bool = False
    is_pinned: bool = False
    k_rope_eff: torch.Tensor | None = None
    source_positions: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.t_eff = float(self.t_eff)
        self.sigma_t2 = max(float(self.sigma_t2), 0.0)
        self.weight_w = float(self.weight_w)
        if self.weight_w <= 0.0:
            raise ValueError(f"weight_w must be positive, got {self.weight_w}")
        if not self.source_positions:
            self.source_positions = (self.t_eff,)

    @property
    def log_w(self) -> float:
        """Exact multiplicity logit bias ``log(w)``."""
        return math.log(self.weight_w)

    @property
    def sigma_t(self) -> float:
        return math.sqrt(max(self.sigma_t2, 0.0))

    def ensure_effective_rope(self, inv_freq_fp64: torch.Tensor) -> torch.Tensor:
        """Return (and cache) the rotated + Gaussian-damped ``k_rope_eff``."""
        if self.k_rope_eff is None:
            self.k_rope_eff = compute_effective_rope_key(
                self.k_rope_pre, self.t_eff, self.sigma_t2, inv_freq_fp64
            )
        return self.k_rope_eff


@dataclass
class TransMLAElasticSlot:
    """Pre-RoPE elastic slot for absorbed ``PESQ-TransMLA`` caches ``(c_kv, k_rope_pre, r_knorm)``."""

    c_kv: torch.Tensor          # [c_kv]
    k_rope_pre: torch.Tensor    # [H_kv, d_rope] or [d_rope]
    r_knorm: torch.Tensor       # [H_kv] or scalar tensor
    t_eff: float
    sigma_t2: float = 0.0
    weight_w: float = 1.0
    is_3d_mrope: bool = False
    is_pinned: bool = False
    k_rope_eff: torch.Tensor | None = None
    source_positions: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.t_eff = float(self.t_eff)
        self.sigma_t2 = max(float(self.sigma_t2), 0.0)
        self.weight_w = float(self.weight_w)
        if self.weight_w <= 0.0:
            raise ValueError(f"weight_w must be positive, got {self.weight_w}")
        if not self.source_positions:
            self.source_positions = (self.t_eff,)

    @property
    def log_w(self) -> float:
        return math.log(self.weight_w)

    def ensure_effective_rope(self, inv_freq_fp64: torch.Tensor) -> torch.Tensor:
        if self.k_rope_eff is None:
            self.k_rope_eff = compute_effective_rope_key(
                self.k_rope_pre, self.t_eff, self.sigma_t2, inv_freq_fp64
            )
        return self.k_rope_eff


@dataclass(frozen=True)
class MergeDecision:
    """Audit record returned by every Quadruple Guard evaluation."""

    accepted: bool
    reason: str
    cos_k: float = float("nan")
    cos_v: float = float("nan")
    rel_v_norm_diff: float = float("nan")
    dt: float = float("nan")
    sigma_t_merged: float = float("nan")
    rel_r_diff: float = float("nan")


@dataclass
class MergeBankStats:
    """Telemetry collected when compressing a KV bank with ``ComplexPhaseElasticMerger``."""

    input_slots: int
    output_slots: int
    merges_accepted: int
    merges_rejected: int
    rejections_by_reason: dict[str, int] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        return float(self.input_slots) / float(max(self.output_slots, 1))


def _min_head_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    """Worst-case (minimum) cosine similarity across heads (or scalar for 1D vectors)."""
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    if a64.ndim == 1:
        a64 = a64.unsqueeze(0)
        b64 = b64.unsqueeze(0)
    else:
        a64 = a64.reshape(-1, a64.shape[-1])
        b64 = b64.reshape(-1, b64.shape[-1])
    dot = (a64 * b64).sum(dim=-1)
    na = a64.norm(dim=-1)
    nb = b64.norm(dim=-1)
    cos = dot / (na * nb + eps)
    return float(cos.min().item())


def _max_head_rel_norm_diff(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    """Worst-case (maximum) relative L2-norm difference across heads."""
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    if a64.ndim == 1:
        a64 = a64.unsqueeze(0)
        b64 = b64.unsqueeze(0)
    else:
        a64 = a64.reshape(-1, a64.shape[-1])
        b64 = b64.reshape(-1, b64.shape[-1])
    na = a64.norm(dim=-1)
    nb = b64.norm(dim=-1)
    rel = (na - nb).abs() / (torch.maximum(na, nb) + eps)
    return float(rel.max().item())


class ComplexPhaseElasticMerger:
    """System #5 Pre-RoPE Complex-Phase Elastic Merger with mandatory Quadruple Guard.

    Guarantees:
    - Exact conservation of softmax attention at ``dt = 0`` for identical solitons
      (``rel_err < 1e-12`` in FP64, ``< 1e-5`` in FP32) via ``+log(w_a + w_b)``.
    - Zero value corruption on variable reassignments (``x = v1 ... x = v2``) via
      the value collinearity + relative norm guard.
    - Absolute protection of sink tokens (``pos < sink_tokens``) and 3D MRoPE visual
      patches (``is_3d_mrope=True``).
    - Smooth Gaussian spectral low-pass damping ``exp(-0.5 * sigma_t^2 * omega_m^2)``
      in the co-moving Pre-RoPE frame, preventing destructive phase cancellation at
      ``omega_m * dt ~ pi``.
    """

    def __init__(self, config: ElasticMergeConfig | None = None) -> None:
        self.config = config if config is not None else ElasticMergeConfig()
        self._inv_freq_cache: dict[torch.device, torch.Tensor] = {}

    def inv_freq(self, device: torch.device | str | None = None) -> torch.Tensor:
        dev = torch.device("cpu") if device is None else torch.device(device)
        cached = self._inv_freq_cache.get(dev)
        if cached is None:
            cached = rope_inv_freq_fp64(self.config.rope_dim, self.config.rope_theta, device=dev)
            self._inv_freq_cache[dev] = cached
        return cached

    def check_quadruple_guard(self, slot_a: ElasticSlot, slot_b: ElasticSlot) -> MergeDecision:
        """Evaluate all 4 mandatory guards on a pair of standard ``ElasticSlot``s."""
        cfg = self.config

        # Guard 4: Structural exclusions (3D MRoPE, pinned anchors, sink tokens)
        if slot_a.is_3d_mrope or slot_b.is_3d_mrope:
            return MergeDecision(accepted=False, reason="guard4_3d_mrope_excluded")
        if slot_a.is_pinned or slot_b.is_pinned:
            return MergeDecision(accepted=False, reason="guard4_pinned_anchor")
        if slot_a.t_eff < float(cfg.sink_tokens) or slot_b.t_eff < float(cfg.sink_tokens):
            return MergeDecision(accepted=False, reason="guard4_sink_excluded")

        # Guard 3: Temporal proximity and bounded merged temporal dispersion
        dt = abs(slot_b.t_eff - slot_a.t_eff)
        if dt > cfg.max_dt:
            return MergeDecision(accepted=False, reason="guard3_dt_exceeds_max", dt=dt)

        w_a = float(slot_a.weight_w)
        w_b = float(slot_b.weight_w)
        w_ab = w_a + w_b
        t_ab = (w_a * slot_a.t_eff + w_b * slot_b.t_eff) / w_ab
        sigma_t2_ab = (
            w_a * ((slot_a.t_eff - t_ab) ** 2 + slot_a.sigma_t2)
            + w_b * ((slot_b.t_eff - t_ab) ** 2 + slot_b.sigma_t2)
        ) / w_ab
        sigma_t_ab = math.sqrt(max(sigma_t2_ab, 0.0))
        if sigma_t_ab > cfg.max_sigma_t:
            return MergeDecision(
                accepted=False,
                reason="guard3_sigma_t_exceeds_max",
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )

        # Guard 1: Key NoPE cosine similarity
        cos_k = _min_head_cosine(slot_a.k_nope, slot_b.k_nope, eps=cfg.eps)
        if cos_k < cfg.tau_k:
            return MergeDecision(
                accepted=False,
                reason="guard1_key_cosine_low",
                cos_k=cos_k,
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )

        # Guard 2: Anti-value-corruption (cosine collinearity + relative norm bound)
        cos_v = _min_head_cosine(slot_a.v, slot_b.v, eps=cfg.eps)
        rel_v_norm = _max_head_rel_norm_diff(slot_a.v, slot_b.v, eps=cfg.eps)
        if cos_v < cfg.tau_v:
            return MergeDecision(
                accepted=False,
                reason="guard2_value_cosine_low",
                cos_k=cos_k,
                cos_v=cos_v,
                rel_v_norm_diff=rel_v_norm,
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )
        if rel_v_norm > cfg.max_rel_v_norm_diff:
            return MergeDecision(
                accepted=False,
                reason="guard2_value_norm_mismatch",
                cos_k=cos_k,
                cos_v=cos_v,
                rel_v_norm_diff=rel_v_norm,
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )

        return MergeDecision(
            accepted=True,
            reason="accepted",
            cos_k=cos_k,
            cos_v=cos_v,
            rel_v_norm_diff=rel_v_norm,
            dt=dt,
            sigma_t_merged=sigma_t_ab,
        )

    def try_merge(
        self,
        slot_a: ElasticSlot,
        slot_b: ElasticSlot,
    ) -> tuple[bool, ElasticSlot | None, MergeDecision]:
        """Attempt to merge ``(slot_a, slot_b)`` in the Pre-RoPE co-moving frame.

        Returns ``(True, merged_slot, decision)`` if all 4 guards pass; otherwise returns
        ``(False, None, decision)`` so the caller retains BOTH original slots intact.
        """
        decision = self.check_quadruple_guard(slot_a, slot_b)
        if not decision.accepted:
            return False, None, decision

        w_a = float(slot_a.weight_w)
        w_b = float(slot_b.weight_w)
        w_ab = w_a + w_b
        alpha_a = w_a / w_ab
        alpha_b = w_b / w_ab

        # Exact FP64 temporal centroid and variance
        t_ab = alpha_a * slot_a.t_eff + alpha_b * slot_b.t_eff
        sigma_t2_ab = (
            alpha_a * ((slot_a.t_eff - t_ab) ** 2 + slot_a.sigma_t2)
            + alpha_b * ((slot_b.t_eff - t_ab) ** 2 + slot_b.sigma_t2)
        )
        sigma_t2_ab = max(sigma_t2_ab, 0.0)

        # Co-moving Pre-RoPE complex average in FP64 -> preserve input tensor dtype
        k_nope_ab = (
            alpha_a * slot_a.k_nope.to(torch.float64) + alpha_b * slot_b.k_nope.to(torch.float64)
        ).to(dtype=slot_a.k_nope.dtype)
        k_rope_pre_ab = (
            alpha_a * slot_a.k_rope_pre.to(torch.float64) + alpha_b * slot_b.k_rope_pre.to(torch.float64)
        ).to(dtype=slot_a.k_rope_pre.dtype)
        v_ab = (
            alpha_a * slot_a.v.to(torch.float64) + alpha_b * slot_b.v.to(torch.float64)
        ).to(dtype=slot_a.v.dtype)

        inv_freq = self.inv_freq(k_rope_pre_ab.device)
        k_rope_eff_ab = compute_effective_rope_key(k_rope_pre_ab, t_ab, sigma_t2_ab, inv_freq)

        merged = ElasticSlot(
            k_nope=k_nope_ab,
            k_rope_pre=k_rope_pre_ab,
            v=v_ab,
            t_eff=t_ab,
            sigma_t2=sigma_t2_ab,
            weight_w=w_ab,
            is_3d_mrope=False,
            is_pinned=False,
            k_rope_eff=k_rope_eff_ab,
            source_positions=slot_a.source_positions + slot_b.source_positions,
        )
        return True, merged, decision

    def check_transmla_guard(
        self,
        slot_a: TransMLAElasticSlot,
        slot_b: TransMLAElasticSlot,
    ) -> MergeDecision:
        """Evaluate the Quadruple Guard directly in the absorbed ``PESQ-TransMLA`` latent space."""
        cfg = self.config

        # Guard 4: Structural exclusions
        if slot_a.is_3d_mrope or slot_b.is_3d_mrope:
            return MergeDecision(accepted=False, reason="guard4_3d_mrope_excluded")
        if slot_a.is_pinned or slot_b.is_pinned:
            return MergeDecision(accepted=False, reason="guard4_pinned_anchor")
        if slot_a.t_eff < float(cfg.sink_tokens) or slot_b.t_eff < float(cfg.sink_tokens):
            return MergeDecision(accepted=False, reason="guard4_sink_excluded")

        # Guard 3: Temporal proximity & dispersion
        dt = abs(slot_b.t_eff - slot_a.t_eff)
        if dt > cfg.max_dt:
            return MergeDecision(accepted=False, reason="guard3_dt_exceeds_max", dt=dt)

        w_a = float(slot_a.weight_w)
        w_b = float(slot_b.weight_w)
        w_ab = w_a + w_b
        t_ab = (w_a * slot_a.t_eff + w_b * slot_b.t_eff) / w_ab
        sigma_t2_ab = (
            w_a * ((slot_a.t_eff - t_ab) ** 2 + slot_a.sigma_t2)
            + w_b * ((slot_b.t_eff - t_ab) ** 2 + slot_b.sigma_t2)
        ) / w_ab
        sigma_t_ab = math.sqrt(max(sigma_t2_ab, 0.0))
        if sigma_t_ab > cfg.max_sigma_t:
            return MergeDecision(
                accepted=False,
                reason="guard3_sigma_t_exceeds_max",
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )

        # Guards 1 & 2 unified in shared latent c_kv = W_dkv x (simultaneously guards K_nope & V)
        cos_c = _min_head_cosine(slot_a.c_kv, slot_b.c_kv, eps=cfg.eps)
        rel_c_norm = _max_head_rel_norm_diff(slot_a.c_kv, slot_b.c_kv, eps=cfg.eps)
        ra64 = slot_a.r_knorm.to(torch.float64)
        rb64 = slot_b.r_knorm.to(torch.float64)
        rel_r = float(((ra64 - rb64).abs() / (torch.maximum(ra64.abs(), rb64.abs()) + cfg.eps)).max().item())

        if cos_c < cfg.tau_c:
            return MergeDecision(
                accepted=False,
                reason="guard12_latent_cosine_low",
                cos_k=cos_c,
                cos_v=cos_c,
                rel_v_norm_diff=rel_c_norm,
                rel_r_diff=rel_r,
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )
        if rel_c_norm > cfg.max_rel_c_norm_diff:
            return MergeDecision(
                accepted=False,
                reason="guard2_latent_norm_mismatch",
                cos_k=cos_c,
                cos_v=cos_c,
                rel_v_norm_diff=rel_c_norm,
                rel_r_diff=rel_r,
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )
        if rel_r > cfg.max_rel_r_diff:
            return MergeDecision(
                accepted=False,
                reason="guard2_r_knorm_mismatch",
                cos_k=cos_c,
                cos_v=cos_c,
                rel_v_norm_diff=rel_c_norm,
                rel_r_diff=rel_r,
                dt=dt,
                sigma_t_merged=sigma_t_ab,
            )

        return MergeDecision(
            accepted=True,
            reason="accepted",
            cos_k=cos_c,
            cos_v=cos_c,
            rel_v_norm_diff=rel_c_norm,
            rel_r_diff=rel_r,
            dt=dt,
            sigma_t_merged=sigma_t_ab,
        )

    def try_merge_transmla(
        self,
        slot_a: TransMLAElasticSlot,
        slot_b: TransMLAElasticSlot,
    ) -> tuple[bool, TransMLAElasticSlot | None, MergeDecision]:
        """Attempt to merge two ``TransMLAElasticSlot``s in the Pre-RoPE co-moving frame."""
        decision = self.check_transmla_guard(slot_a, slot_b)
        if not decision.accepted:
            return False, None, decision

        w_a = float(slot_a.weight_w)
        w_b = float(slot_b.weight_w)
        w_ab = w_a + w_b
        alpha_a = w_a / w_ab
        alpha_b = w_b / w_ab

        t_ab = alpha_a * slot_a.t_eff + alpha_b * slot_b.t_eff
        sigma_t2_ab = max(
            alpha_a * ((slot_a.t_eff - t_ab) ** 2 + slot_a.sigma_t2)
            + alpha_b * ((slot_b.t_eff - t_ab) ** 2 + slot_b.sigma_t2),
            0.0,
        )

        c_ab = (
            alpha_a * slot_a.c_kv.to(torch.float64) + alpha_b * slot_b.c_kv.to(torch.float64)
        ).to(dtype=slot_a.c_kv.dtype)
        kr_pre_ab = (
            alpha_a * slot_a.k_rope_pre.to(torch.float64) + alpha_b * slot_b.k_rope_pre.to(torch.float64)
        ).to(dtype=slot_a.k_rope_pre.dtype)
        r_ab = (
            alpha_a * slot_a.r_knorm.to(torch.float64) + alpha_b * slot_b.r_knorm.to(torch.float64)
        ).to(dtype=slot_a.r_knorm.dtype)

        inv_freq = self.inv_freq(kr_pre_ab.device)
        kr_eff_ab = compute_effective_rope_key(kr_pre_ab, t_ab, sigma_t2_ab, inv_freq)

        merged = TransMLAElasticSlot(
            c_kv=c_ab,
            k_rope_pre=kr_pre_ab,
            r_knorm=r_ab,
            t_eff=t_ab,
            sigma_t2=sigma_t2_ab,
            weight_w=w_ab,
            is_3d_mrope=False,
            is_pinned=False,
            k_rope_eff=kr_eff_ab,
            source_positions=slot_a.source_positions + slot_b.source_positions,
        )
        return True, merged, decision

    def merge_bank(
        self,
        slots: Sequence[ElasticSlot],
        *,
        existing_bank: Sequence[ElasticSlot] | None = None,
    ) -> tuple[list[ElasticSlot], MergeBankStats]:
        """Stream a sequence of candidate ``ElasticSlot``s into a merged soliton bank.

        For each incoming slot, finds the highest-``k_nope`` cosine partner in the bank
        and applies the Quadruple Guard. If rejected (or no compatible partner exists),
        the incoming slot is appended untouched so zero information is corrupted.
        """
        bank: list[ElasticSlot] = list(existing_bank) if existing_bank is not None else []
        inv_freq_dev: torch.Tensor | None = None

        merges_accepted = 0
        merges_rejected = 0
        rejections_by_reason: dict[str, int] = {}

        # Normalized flattened k_nope cache for fast candidate lookup
        bank_k_norm: list[torch.Tensor] = [
            F.normalize(s.k_nope.to(torch.float64).reshape(-1), p=2, dim=0, eps=self.config.eps)
            for s in bank
        ]

        for slot in slots:
            if inv_freq_dev is None:
                inv_freq_dev = self.inv_freq(slot.k_rope_pre.device)
            slot.ensure_effective_rope(inv_freq_dev)

            k_vec = F.normalize(slot.k_nope.to(torch.float64).reshape(-1), p=2, dim=0, eps=self.config.eps)

            # Fast pre-filter for structural exclusions before scanning bank
            if slot.is_3d_mrope:
                merges_rejected += 1
                rejections_by_reason["guard4_3d_mrope_excluded"] = (
                    rejections_by_reason.get("guard4_3d_mrope_excluded", 0) + 1
                )
                bank.append(slot)
                bank_k_norm.append(k_vec)
                continue
            if slot.is_pinned:
                merges_rejected += 1
                rejections_by_reason["guard4_pinned_anchor"] = (
                    rejections_by_reason.get("guard4_pinned_anchor", 0) + 1
                )
                bank.append(slot)
                bank_k_norm.append(k_vec)
                continue
            if slot.t_eff < float(self.config.sink_tokens):
                merges_rejected += 1
                rejections_by_reason["guard4_sink_excluded"] = (
                    rejections_by_reason.get("guard4_sink_excluded", 0) + 1
                )
                bank.append(slot)
                bank_k_norm.append(k_vec)
                continue

            if not bank:
                bank.append(slot)
                bank_k_norm.append(k_vec)
                continue

            # Candidate lookup: sort top key-similar bank entries within temporal window
            sims = torch.mv(torch.stack(bank_k_norm, dim=0), k_vec)
            cand_indices = torch.nonzero(sims >= (self.config.tau_k - 0.05), as_tuple=False).reshape(-1)

            if cand_indices.numel() == 0:
                bank.append(slot)
                bank_k_norm.append(k_vec)
                continue

            # Order candidates by descending key similarity
            order = torch.argsort(sims[cand_indices], descending=True)
            merged_into_bank = False
            last_reject_reason: str | None = None

            for ord_idx in order.tolist():
                b_idx = int(cand_indices[ord_idx].item())
                ok, merged_slot, decision = self.try_merge(bank[b_idx], slot)
                if ok and merged_slot is not None:
                    bank[b_idx] = merged_slot
                    bank_k_norm[b_idx] = F.normalize(
                        merged_slot.k_nope.to(torch.float64).reshape(-1),
                        p=2,
                        dim=0,
                        eps=self.config.eps,
                    )
                    merges_accepted += 1
                    merged_into_bank = True
                    break
                last_reject_reason = decision.reason

            if not merged_into_bank:
                merges_rejected += 1
                reason_key = last_reject_reason or "rejected"
                rejections_by_reason[reason_key] = rejections_by_reason.get(reason_key, 0) + 1
                bank.append(slot)
                bank_k_norm.append(k_vec)

        stats = MergeBankStats(
            input_slots=len(slots) + (len(existing_bank) if existing_bank is not None else 0),
            output_slots=len(bank),
            merges_accepted=merges_accepted,
            merges_rejected=merges_rejected,
            rejections_by_reason=rejections_by_reason,
        )
        return bank, stats


def elastic_merge_transmla_slots(
    c_a: torch.Tensor,
    kr_a_eff: torch.Tensor,
    r_a: torch.Tensor,
    t_a: float,
    var_a: float,
    w_a: float,
    flags_a: int,
    c_b: torch.Tensor,
    kr_b_eff: torch.Tensor,
    r_b: torch.Tensor,
    t_b: float,
    var_b: float,
    w_b: float,
    flags_b: int,
    *,
    rope_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    tau_c: float = 0.96,
    max_rel_norm_diff: float = 0.15,
    max_rel_r_diff: float = 0.10,
    max_dt: float = 4096.0,
    max_sigma_t: float = 2048.0,
    sink_tokens: int = 64,
) -> tuple[bool, dict[str, Any]]:
    """Direct functional API for merging already-rotated ``PESQ-TransMLA`` slots.

    Follows Section 2.5.3 of ``kv_cache_solitonica_revision_y_codigo.md``:
    ``flags`` bit 0 = ``is_1d_text`` (0 means 3D MRoPE -> blocked),
    ``flags`` bit 1 = ``is_pinned`` (1 means pinned anchor -> blocked).
    De-rotates ``kr_eff`` to the co-moving Pre-RoPE frame in FP64 (undoing previous
    Gaussian envelope), averages in Pre-RoPE space, and re-rotates to ``t_ab`` with
    the new Gaussian spectral damping envelope.
    """
    is_3d_a = (flags_a & 1) == 0
    is_3d_b = (flags_b & 1) == 0
    is_pinned_a = (flags_a & 2) != 0
    is_pinned_b = (flags_b & 2) != 0

    inv_freq = rope_inv_freq_fp64(rope_dim, rope_theta, device=c_a.device)
    env_a = gaussian_spectral_damping(var_a, inv_freq, dtype=torch.float64).clamp_min(1e-4)
    env_b = gaussian_spectral_damping(var_b, inv_freq, dtype=torch.float64).clamp_min(1e-4)

    ka_pre = rotate_rope_1d_fp64(
        kr_a_eff.to(torch.float64) / env_a, t_a, inv_freq, sign=-1.0, preserve_dtype=False
    ).to(dtype=kr_a_eff.dtype)
    kb_pre = rotate_rope_1d_fp64(
        kr_b_eff.to(torch.float64) / env_b, t_b, inv_freq, sign=-1.0, preserve_dtype=False
    ).to(dtype=kr_b_eff.dtype)

    merger = ComplexPhaseElasticMerger(
        ElasticMergeConfig(
            rope_dim=rope_dim,
            rope_theta=rope_theta,
            tau_c=tau_c,
            max_rel_c_norm_diff=max_rel_norm_diff,
            max_rel_r_diff=max_rel_r_diff,
            max_dt=max_dt,
            max_sigma_t=max_sigma_t,
            sink_tokens=sink_tokens,
        )
    )
    slot_a = TransMLAElasticSlot(
        c_kv=c_a, k_rope_pre=ka_pre, r_knorm=r_a, t_eff=t_a, sigma_t2=var_a,
        weight_w=w_a, is_3d_mrope=is_3d_a, is_pinned=is_pinned_a, k_rope_eff=kr_a_eff,
    )
    slot_b = TransMLAElasticSlot(
        c_kv=c_b, k_rope_pre=kb_pre, r_knorm=r_b, t_eff=t_b, sigma_t2=var_b,
        weight_w=w_b, is_3d_mrope=is_3d_b, is_pinned=is_pinned_b, k_rope_eff=kr_b_eff,
    )
    ok, merged, decision = merger.try_merge_transmla(slot_a, slot_b)
    if not ok or merged is None:
        return False, {"reason": decision.reason}

    return True, {
        "c_rot": merged.c_kv,
        "kr_eff": merged.k_rope_eff,
        "kr_pre": merged.k_rope_pre,
        "r_knorm": merged.r_knorm,
        "t_centroid": merged.t_eff,
        "var_t": merged.sigma_t2,
        "w_mass": merged.weight_w,
        "log_w": merged.log_w,
        "flags": flags_a & flags_b,
    }


def elastic_merged_attention(
    q_rope: torch.Tensor,
    q_nope: torch.Tensor,
    merged_bank: Sequence[ElasticSlot],
    *,
    scale: float | None = None,
    rope_theta: float = 10_000_000.0,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact scaled dot-product attention over a merged ``ElasticSlot`` bank.

    Adds the exact multiplicity term ``+ log(w_j)`` to every slot's attention logit:
    ``logit_j = (<q_rope, k_rope_eff_j> + <q_nope, k_nope_j>) * scale + log(w_j)``.

    Supported query shapes:
    - Single-head: ``q_rope: [Q, d_r]`` (or ``[d_r]``), ``q_nope: [Q, d_n]`` (or ``[d_n]``),
      with slot tensors ``[d_r]``, ``[d_n]``, ``[d_v]``.
    - Multi-head / GQA: ``q_rope: [H_q, Q, d_r]`` (or ``[H_q, d_r]``),
      ``q_nope: [H_q, Q, d_n]`` (or ``[H_q, d_n]``), with slot tensors
      ``[H_kv, d_r]``, ``[H_kv, d_n]``, ``[H_kv, d_v]`` where ``H_q % H_kv == 0``.

    Preserves ``float64`` end-to-end when inputs are ``float64``.
    """
    if len(merged_bank) == 0:
        raise ValueError("merged_bank must contain at least one ElasticSlot")

    rope_dim = int(q_rope.shape[-1])
    nope_dim = int(q_nope.shape[-1])
    d_h = rope_dim + nope_dim
    eff_scale = (1.0 / math.sqrt(float(d_h))) if scale is None else float(scale)

    comp_dtype = torch.float64 if q_rope.dtype == torch.float64 else torch.float32
    device = q_rope.device
    inv_freq = rope_inv_freq_fp64(rope_dim, rope_theta, device=device)

    k_rope_list = [s.ensure_effective_rope(inv_freq).to(device=device, dtype=comp_dtype) for s in merged_bank]
    k_nope_list = [s.k_nope.to(device=device, dtype=comp_dtype) for s in merged_bank]
    v_list = [s.v.to(device=device, dtype=comp_dtype) for s in merged_bank]
    log_w = torch.tensor([s.log_w for s in merged_bank], dtype=comp_dtype, device=device)  # [M]

    k_rope_mat = torch.stack(k_rope_list, dim=0)  # [M, d_r] or [M, H_kv, d_r]
    k_nope_mat = torch.stack(k_nope_list, dim=0)  # [M, d_n] or [M, H_kv, d_n]
    v_mat = torch.stack(v_list, dim=0)            # [M, d_v] or [M, H_kv, d_v]

    qr = q_rope.to(dtype=comp_dtype)
    qn = q_nope.to(dtype=comp_dtype)

    if k_rope_mat.ndim == 2:
        # Single-head mode
        squeeze_q = qr.ndim == 1
        if squeeze_q:
            qr = qr.unsqueeze(0)
            qn = qn.unsqueeze(0)
        logits = (qr @ k_rope_mat.T + qn @ k_nope_mat.T) * eff_scale + log_w.unsqueeze(0)
        probs = torch.softmax(logits, dim=-1)
        out = probs @ v_mat
        if squeeze_q:
            out = out.squeeze(0)
            probs = probs.squeeze(0)
    elif k_rope_mat.ndim == 3:
        # Multi-head / GQA mode: slot tensors [M, H_kv, d]
        squeeze_q = qr.ndim == 2
        if squeeze_q:
            qr = qr.unsqueeze(1)  # [H_q, 1, d_r]
            qn = qn.unsqueeze(1)  # [H_q, 1, d_n]
        h_q = qr.shape[0]
        h_kv = k_rope_mat.shape[1]
        if h_q % h_kv != 0:
            raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
        g_rep = h_q // h_kv
        kr_exp = k_rope_mat.transpose(0, 1).repeat_interleave(g_rep, dim=0)  # [H_q, M, d_r]
        kn_exp = k_nope_mat.transpose(0, 1).repeat_interleave(g_rep, dim=0)  # [H_q, M, d_n]
        v_exp = v_mat.transpose(0, 1).repeat_interleave(g_rep, dim=0)        # [H_q, M, d_v]

        logits = (
            torch.einsum("hqd,hmd->hqm", qr, kr_exp) + torch.einsum("hqd,hmd->hqm", qn, kn_exp)
        ) * eff_scale + log_w.view(1, 1, -1)
        probs = torch.softmax(logits, dim=-1)
        out = torch.einsum("hqm,hmv->hqv", probs, v_exp)
        if squeeze_q:
            out = out.squeeze(1)
            probs = probs.squeeze(1)
    else:
        raise ValueError(f"Unsupported slot tensor rank {k_rope_mat.ndim}; expected 2 or 3")

    out = out.to(dtype=q_rope.dtype)
    if return_weights:
        return out, probs.to(dtype=q_rope.dtype)
    return out


def reference_unmerged_attention(
    q_rope: torch.Tensor,
    q_nope: torch.Tensor,
    k_rope_pre: torch.Tensor,
    k_nope: torch.Tensor,
    v: torch.Tensor,
    positions: Sequence[float] | torch.Tensor,
    *,
    scale: float | None = None,
    rope_theta: float = 10_000_000.0,
) -> torch.Tensor:
    """Reference exact softmax attention on unmerged Pre-RoPE keys rotated in FP64."""
    rope_dim = int(q_rope.shape[-1])
    inv_freq = rope_inv_freq_fp64(rope_dim, rope_theta, device=k_rope_pre.device)
    if isinstance(positions, torch.Tensor):
        pos_list = [float(p) for p in positions.reshape(-1).tolist()]
    else:
        pos_list = [float(p) for p in positions]
    n_tok = k_rope_pre.shape[0]
    if len(pos_list) != n_tok:
        raise ValueError(f"Expected {n_tok} positions, got {len(pos_list)}")

    slots = [
        ElasticSlot(
            k_nope=k_nope[i],
            k_rope_pre=k_rope_pre[i],
            v=v[i],
            t_eff=pos_list[i],
            sigma_t2=0.0,
            weight_w=1.0,
            k_rope_eff=compute_effective_rope_key(k_rope_pre[i], pos_list[i], 0.0, inv_freq),
        )
        for i in range(n_tok)
    ]
    out = elastic_merged_attention(
        q_rope, q_nope, slots, scale=scale, rope_theta=rope_theta, return_weights=False
    )
    assert isinstance(out, torch.Tensor)
    return out
