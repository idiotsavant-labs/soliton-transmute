"""Dual-profile streaming safetensors exporter for ``idiotSavant v3 Solitonico``.

Implements the exact Zone 1-4 sensitivity map and verified parameter/size budgets from
``arq_sinergica.md`` (Sections 3.1, 5.2, 5.4, 17.3, A.1, A.2):

Profiles supported:
- ``"tp2_w4a8_soliton"``        (~18.72 GB: ``in_proj_a/b`` W8/FP16 + ``w_qk_rope`` W8
                                 + ``L63`` reinforced + W4A8 bulk + BF16 vocab/vision)
- ``"single_gpu_equilibrado"``  (~12.85 GB text-only @ 248k: Zone 1 FP32/FP16/W8,
                                 30 deep FFNs ``W2_E8+SVD32``, 30 FFNs ``W3_LLOYD``, ``PESQ``)
- ``"single_gpu_ultracompacto"`` (~9.45 GB @ 65k pruned vocab / ~10.91 GB @ 248k vocab)

Features:
- Exact zero-error Qwen3.8-27B architectural budget calculator (``27,781,427,952`` total,
  ``26,895,998,464`` text backbone).
- Streaming layer-by-layer quantizer and sharded ``.safetensors`` writer + JSON manifest
  with ``sysguard`` disk/RAM checks and linear ``@@TP`` progress reporting.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
from safetensors.torch import save_file

from soliton_transmute import sysguard
from soliton_transmute.quant_v3.e8_svd import (
    pesq_split_and_quantize,
    quantize_bound_state_e8_svd,
    quantize_lloyd_max_3bit,
)
from soliton_transmute.quant_v3.ra_gptq import ra_gptq_quantize

VALID_PROFILES = (
    "tp2_w4a8_soliton",
    "single_gpu_equilibrado",
    "single_gpu_ultracompacto",
)


@dataclass(frozen=True)
class Qwen38ArchSpec:
    """Exact Qwen3.8-27B (``Qwen3_5ForConditionalGeneration``) parameter specification.

    Verified to ``Delta_params == 0`` against ``arq_sinergica.md`` Section 3.1:
    - Text backbone (248,320 vocab): ``26,895,998,464`` params
    - Vision encoder:                ``460,730,096`` params
    - MTP head:                      ``424,699,392`` params
    - Total:                         ``27,781,427,952`` params
    """

    num_layers: int = 64
    full_attention_interval: int = 4
    hidden_size: int = 5120
    intermediate_size: int = 17408
    vocab_size: int = 248_320
    vocab_size_pruned: int = 65_536

    # GDN (48 layers: l % 4 != 3)
    gdn_num_k_heads: int = 16
    gdn_num_v_heads: int = 48
    gdn_head_k_dim: int = 128
    gdn_head_v_dim: int = 128
    gdn_conv_kernel: int = 4

    # Full Attention (16 layers: l % 4 == 3)
    fa_num_q_heads: int = 24
    fa_num_kv_heads: int = 4
    fa_head_dim: int = 256
    fa_rope_dim: int = 64
    fa_has_q_gate: bool = True

    # Auxiliary modules
    vision_params: int = 460_730_096
    mtp_params: int = 424_699_392

    @property
    def gdn_qkv_dim(self) -> int:
        return 2 * self.gdn_num_k_heads * self.gdn_head_k_dim + self.gdn_num_v_heads * self.gdn_head_v_dim

    @property
    def gdn_v_dim(self) -> int:
        return self.gdn_num_v_heads * self.gdn_head_v_dim

    @property
    def fa_q_proj_out(self) -> int:
        return self.fa_num_q_heads * (2 if self.fa_has_q_gate else 1) * self.fa_head_dim

    @property
    def fa_kv_proj_out(self) -> int:
        return self.fa_num_kv_heads * self.fa_head_dim

    @property
    def fa_rope_rows(self) -> int:
        return (self.fa_num_q_heads + self.fa_num_kv_heads) * self.fa_rope_dim

    @property
    def fa_nope_qkvg_rows(self) -> int:
        return (self.fa_q_proj_out + 2 * self.fa_kv_proj_out) - self.fa_rope_rows

    def is_full_attn(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.full_attention_interval == 0


@dataclass(frozen=True)
class TensorPlanItem:
    """Quantization plan entry for one logical model tensor."""

    name: str
    layer_idx: int | None
    zone: int  # 1, 2, 3, or 4
    scheme: str
    shape: tuple[int, ...]
    num_params: int
    est_bytes: int


@dataclass(frozen=True)
class ProfileBudget:
    """Exact storage & parameter budget for an ``idiotSavant v3`` export profile."""

    profile: str
    vocab_size: int
    include_vision: bool
    include_mtp: bool
    total_params: int
    total_bytes: int
    total_gb: float  # Decimal GB (1e9), matching arq_sinergica.md Tables 5.4 & 17.3
    total_gib: float  # Binary GiB (2^30)
    effective_bpw: float
    bytes_by_zone: dict[int, int]
    gb_by_zone: dict[int, float]
    params_by_zone: dict[int, int]
    num_plan_items: int


def _estimate_tensor_bytes(shape: tuple[int, ...], scheme: str) -> int:
    """Compute exact byte footprint for a tensor under a given quantization scheme."""
    numel = 1
    for s in shape:
        numel *= s

    if scheme == "FP32":
        return numel * 4
    if scheme in ("W16_FP16", "BF16", "FP16"):
        return numel * 2
    if scheme == "W8_SYM_PC":
        rows = shape[0] if len(shape) >= 2 else 1
        return numel + rows * 2  # int8 weights + fp16 per-channel scale
    if scheme == "W6_SYM_G64":
        return int(round(numel * (6.25 / 8.0)))
    if scheme == "W4_SYM_G32":
        return int(round(numel * (4.50 / 8.0)))
    if scheme == "W4_SYM_G64":
        return int(round(numel * (4.25 / 8.0)))
    if scheme == "W4_SYM_G128":
        return int(round(numel * (4.125 / 8.0)))
    if scheme == "W3_LLOYD_G64":
        return int(round(numel * (3.25 / 8.0)))
    if scheme == "W2_E8_G64":
        return int(round(numel * (2.25 / 8.0)))
    if scheme.startswith("W2_E8_SVD"):
        # Format: W2_E8_SVD{rank}_G64
        rank_str = scheme.split("SVD")[1].split("_")[0]
        rank = int(rank_str)
        bulk = int(round(numel * (2.25 / 8.0)))
        if len(shape) == 2:
            svd_bytes = rank * (shape[0] + shape[1]) * 2  # FP16 B_r + A_r
        else:
            svd_bytes = 0
        return bulk + svd_bytes
    raise ValueError(f"Unknown quantization scheme: {scheme}")


def _classify_ffn_layers(num_layers: int, full_attention_interval: int) -> dict[str, set[int]]:
    """Partition the 64 FFN layers into the exact 4 strata of Section A.2.1.

    For ``num_layers=64, interval=4``:
    - ``boundary`` (4 layers): ``{0, 1, 62, 63}``
    - ``full_attn_mid`` (15 layers): Full-Attn layers excluding boundary (``{3, 7, ..., 59}``)
    - ``deep_gdn`` (30 layers): Deep interior GDN layers (``l in 12..50`` excl. Full-Attn,
      plus closest interior GDN layers to hit exact 30)
    - ``exterior_and_preregen`` (15 layers): Remaining GDN layers protecting boundary/RoPE entry.
    """
    boundary = {0, 1, max(0, num_layers - 2), max(0, num_layers - 1)}
    boundary = {l for l in boundary if 0 <= l < num_layers}

    fa_mid = {
        l for l in range(num_layers) if ((l + 1) % full_attention_interval == 0) and l not in boundary
    }
    remaining_gdn = [
        l for l in range(num_layers) if l not in boundary and l not in fa_mid
    ]

    # Pick exact 30 deepest interior GDN layers (for 64-layer model, 45 remaining GDN -> 30 deep + 15 ext/preregen)
    n_deep = round(len(remaining_gdn) * (30.0 / 45.0)) if remaining_gdn else 0
    # Prefer interior GDN layers that are NOT immediately pre-regenerator (l % 4 == 2) first,
    # then deepest pre-regenerators around the middle of the network.
    mid_point = (num_layers - 1) / 2.0
    sorted_gdn = sorted(
        remaining_gdn,
        key=lambda l: (1 if (l + 2) % full_attention_interval == 0 else 0, abs(l - mid_point)),
    )
    deep_gdn = set(sorted_gdn[:n_deep])
    ext_preregen = set(sorted_gdn[n_deep:])

    return {
        "boundary": boundary,
        "full_attn_mid": fa_mid,
        "exterior_and_preregen": ext_preregen,
        "deep_gdn": deep_gdn,
    }


def build_quant_plan(
    profile: str,
    arch: Qwen38ArchSpec | None = None,
    *,
    vocab_size: int | None = None,
    include_vision: bool | None = None,
    include_mtp: bool = False,
) -> list[TensorPlanItem]:
    """Generate the exact tensor-by-tensor Zone 1-4 quantization plan for a profile."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Expected one of {VALID_PROFILES}")

    spec = arch or Qwen38ArchSpec()
    if vocab_size is None:
        v_size = spec.vocab_size_pruned if profile == "single_gpu_ultracompacto" else spec.vocab_size
    else:
        v_size = vocab_size

    if include_vision is None:
        inc_vis = profile == "tp2_w4a8_soliton"
    else:
        inc_vis = include_vision

    ffn_strata = _classify_ffn_layers(spec.num_layers, spec.full_attention_interval)
    gdn_boundary = {0, 1, max(0, spec.num_layers - 2)}
    last_layer = spec.num_layers - 1

    # UltraCompacto extends W2_E8_SVD16 to 34 deep FFNs (4 extra interior pre-regen layers)
    ultra_deep_ffns = set(ffn_strata["deep_gdn"])
    if profile == "single_gpu_ultracompacto" and len(ffn_strata["exterior_and_preregen"]) >= 4:
        mid_pt = (spec.num_layers - 1) / 2.0
        extra_4 = sorted(ffn_strata["exterior_and_preregen"], key=lambda l: abs(l - mid_pt))[:4]
        ultra_deep_ffns.update(extra_4)

    plan: list[TensorPlanItem] = []

    def _add(name: str, layer_idx: int | None, zone: int, scheme: str, shape: tuple[int, ...]) -> None:
        numel = 1
        for s in shape:
            numel *= s
        plan.append(
            TensorPlanItem(
                name=name,
                layer_idx=layer_idx,
                zone=zone,
                scheme=scheme,
                shape=shape,
                num_params=numel,
                est_bytes=_estimate_tensor_bytes(shape, scheme),
            )
        )

    # Zone 4: Embeddings + LM Head
    if profile == "tp2_w4a8_soliton":
        vocab_scheme = "BF16"
    elif profile == "single_gpu_equilibrado":
        vocab_scheme = "W8_SYM_PC"
    else:
        vocab_scheme = "W6_SYM_G64"

    _add("model.language_model.embed_tokens.weight", None, 4, vocab_scheme, (v_size, spec.hidden_size))
    _add("lm_head.weight", None, 4, vocab_scheme, (v_size, spec.hidden_size))

    # Zone 1: Final RMSNorm
    _add("model.language_model.norm.weight", None, 1, "FP32", (spec.hidden_size,))

    # Layers 0 .. num_layers - 1
    for l in range(spec.num_layers):
        prefix = f"model.language_model.layers.{l}"
        # Zone 1: Layer norms (always FP32)
        _add(f"{prefix}.input_layernorm.weight", l, 1, "FP32", (spec.hidden_size,))
        _add(f"{prefix}.post_attention_layernorm.weight", l, 1, "FP32", (spec.hidden_size,))

        if spec.is_full_attn(l):
            # Full Attention (16 layers: 3, 7, ..., 63)
            _add(f"{prefix}.self_attn.q_norm.weight", l, 1, "FP32", (spec.fa_head_dim,))
            _add(f"{prefix}.self_attn.k_norm.weight", l, 1, "FP32", (spec.fa_head_dim,))

            # Zone 1: PESQ RoPE subspace (W8_SYM_PC across ALL profiles)
            _add(f"{prefix}.self_attn.w_qk_rope.weight", l, 1, "W8_SYM_PC", (spec.fa_rope_rows, spec.hidden_size))

            # Zone 2: NoPE + Gate + V and O_proj
            if l == last_layer:
                if profile == "tp2_w4a8_soliton":
                    nope_scheme = "W4_SYM_G64"
                    o_scheme = "W8_SYM_PC"
                else:
                    nope_scheme = "W8_SYM_PC"
                    o_scheme = "W8_SYM_PC"
            elif profile == "single_gpu_ultracompacto":
                nope_scheme = "W3_LLOYD_G64"
                o_scheme = "W3_LLOYD_G64"
            else:
                nope_scheme = "W4_SYM_G64"
                o_scheme = "W4_SYM_G64"

            _add(
                f"{prefix}.self_attn.w_qkvg_nope.weight",
                l,
                2,
                nope_scheme,
                (spec.fa_nope_qkvg_rows, spec.hidden_size),
            )
            _add(
                f"{prefix}.self_attn.o_proj.weight",
                l,
                2,
                o_scheme,
                (spec.hidden_size, spec.fa_num_q_heads * spec.fa_head_dim),
            )
        else:
            # Gated DeltaNet (48 layers)
            # Zone 1: Lyapunov scalars, conv1d, norm (FP32) + in_proj_a/b (W8/FP16)
            _add(f"{prefix}.linear_attn.A_log", l, 1, "FP32", (spec.gdn_num_v_heads,))
            _add(f"{prefix}.linear_attn.dt_bias", l, 1, "FP32", (spec.gdn_num_v_heads,))
            _add(f"{prefix}.linear_attn.norm.weight", l, 1, "FP32", (spec.gdn_head_v_dim,))
            _add(
                f"{prefix}.linear_attn.conv1d.weight",
                l,
                1,
                "FP32",
                (spec.gdn_qkv_dim, 1, spec.gdn_conv_kernel),
            )
            ab_scheme = "W8_SYM_PC" if profile == "tp2_w4a8_soliton" else "W16_FP16"
            _add(f"{prefix}.linear_attn.in_proj_a.weight", l, 1, ab_scheme, (spec.gdn_num_v_heads, spec.hidden_size))
            _add(f"{prefix}.linear_attn.in_proj_b.weight", l, 1, ab_scheme, (spec.gdn_num_v_heads, spec.hidden_size))

            # Zone 2: GDN transport projections (in_proj_qkv, in_proj_z, out_proj)
            if profile == "tp2_w4a8_soliton":
                gdn_scheme = "W4_SYM_G64" if l in gdn_boundary else "W4_SYM_G128"
            elif profile == "single_gpu_equilibrado":
                gdn_scheme = "W4_SYM_G32" if l in gdn_boundary else "W4_SYM_G64"
            else:
                gdn_scheme = "W3_LLOYD_G64"

            _add(f"{prefix}.linear_attn.in_proj_qkv.weight", l, 2, gdn_scheme, (spec.gdn_qkv_dim, spec.hidden_size))
            _add(f"{prefix}.linear_attn.in_proj_z.weight", l, 2, gdn_scheme, (spec.gdn_v_dim, spec.hidden_size))
            _add(f"{prefix}.linear_attn.out_proj.weight", l, 2, gdn_scheme, (spec.hidden_size, spec.gdn_v_dim))

        # Zone 3: FFN SwiGLU (gate_proj, up_proj, down_proj)
        if profile == "tp2_w4a8_soliton":
            ffn_scheme = "W4_SYM_G64" if l in ffn_strata["boundary"] else "W4_SYM_G128"
        elif profile == "single_gpu_equilibrado":
            if l in ffn_strata["boundary"]:
                ffn_scheme = "W4_SYM_G32"
            elif l in ffn_strata["deep_gdn"]:
                ffn_scheme = "W2_E8_SVD32_G64"
            else:
                ffn_scheme = "W3_LLOYD_G64"
        else:
            if l in ffn_strata["boundary"]:
                ffn_scheme = "W4_SYM_G64"
            elif l in ultra_deep_ffns:
                ffn_scheme = "W2_E8_G64"
            else:
                ffn_scheme = "W3_LLOYD_G64"

        _add(f"{prefix}.mlp.gate_proj.weight", l, 3, ffn_scheme, (spec.intermediate_size, spec.hidden_size))
        _add(f"{prefix}.mlp.up_proj.weight", l, 3, ffn_scheme, (spec.intermediate_size, spec.hidden_size))
        _add(f"{prefix}.mlp.down_proj.weight", l, 3, ffn_scheme, (spec.hidden_size, spec.intermediate_size))

    # Zone 4: Auxiliary Vision / MTP modules (only if explicitly included)
    if inc_vis:
        vis_scheme = "BF16" if profile == "tp2_w4a8_soliton" else "W4_SYM_G64"
        _add("model.visual.__aggregate__", None, 4, vis_scheme, (spec.vision_params,))
    if include_mtp:
        mtp_scheme = "W4_SYM_G64"
        _add("mtp.__aggregate__", None, 4, mtp_scheme, (spec.mtp_params,))

    return plan


def estimate_profile_budget(
    profile: str,
    arch: Qwen38ArchSpec | None = None,
    *,
    vocab_size: int | None = None,
    include_vision: bool | None = None,
    include_mtp: bool = False,
) -> ProfileBudget:
    """Compute exact parameter count, byte footprint, GB/GiB, and effective bpw for a profile."""
    spec = arch or Qwen38ArchSpec()
    v_size = (
        (spec.vocab_size_pruned if profile == "single_gpu_ultracompacto" else spec.vocab_size)
        if vocab_size is None
        else vocab_size
    )
    inc_vis = (profile == "tp2_w4a8_soliton") if include_vision is None else include_vision
    plan = build_quant_plan(
        profile,
        spec,
        vocab_size=v_size,
        include_vision=inc_vis,
        include_mtp=include_mtp,
    )

    bytes_by_zone = {1: 0, 2: 0, 3: 0, 4: 0}
    params_by_zone = {1: 0, 2: 0, 3: 0, 4: 0}
    for item in plan:
        bytes_by_zone[item.zone] += item.est_bytes
        params_by_zone[item.zone] += item.num_params

    total_params = sum(params_by_zone.values())
    total_bytes = sum(bytes_by_zone.values())
    total_gb = total_bytes / 1e9
    total_gib = total_bytes / float(1 << 30)
    eff_bpw = (total_bytes * 8.0) / max(1, total_params)

    return ProfileBudget(
        profile=profile,
        vocab_size=v_size,
        include_vision=inc_vis,
        include_mtp=include_mtp,
        total_params=total_params,
        total_bytes=total_bytes,
        total_gb=total_gb,
        total_gib=total_gib,
        effective_bpw=eff_bpw,
        bytes_by_zone=bytes_by_zone,
        gb_by_zone={z: round(b / 1e9, 4) for z, b in bytes_by_zone.items()},
        params_by_zone=params_by_zone,
        num_plan_items=len(plan),
    )


def _quantize_symmetric_simple(
    w: torch.Tensor,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group/per-channel quantization returning ``(q_int8, scales_fp16)``."""
    out_f, in_f = w.shape
    qmax = (1 << (bits - 1)) - 1
    w32 = w.to(torch.float32)
    if group_size <= 0 or group_size >= in_f:
        max_abs = w32.abs().amax(dim=1)
        scale = torch.clamp(max_abs / float(qmax), min=1e-12).to(torch.float16)
        q = torch.clamp(torch.round(w32 / scale.to(torch.float32).unsqueeze(1)), -qmax, qmax).to(torch.int8)
        return q, scale
    if in_f % group_size != 0:
        # Pad-free fallback to largest divisor <= group_size
        eff_g = group_size
        while eff_g > 1 and in_f % eff_g != 0:
            eff_g //= 2
    else:
        eff_g = group_size
    g = w32.reshape(out_f, in_f // eff_g, eff_g)
    max_abs = g.abs().amax(dim=-1)
    scale = torch.clamp(max_abs / float(qmax), min=1e-12).to(torch.float16)
    q = torch.clamp(torch.round(g / scale.to(torch.float32).unsqueeze(-1)), -qmax, qmax).to(torch.int8)
    return q.reshape(out_f, in_f), scale


def _quantize_single_tensor(
    name: str,
    tensor: torch.Tensor,
    scheme: str,
    *,
    hessian: torch.Tensor | None = None,
    notch_channels: list[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize one logical tensor into exportable safetensors dict + manifest metadata."""
    t_cpu = tensor.detach().cpu()
    if scheme == "FP32":
        return {name: t_cpu.to(torch.float32).contiguous()}, {"scheme": "FP32", "shape": list(t_cpu.shape)}
    if scheme == "BF16":
        return {name: t_cpu.to(torch.bfloat16).contiguous()}, {"scheme": "BF16", "shape": list(t_cpu.shape)}
    if scheme in ("W16_FP16", "FP16"):
        return {name: t_cpu.to(torch.float16).contiguous()}, {"scheme": "W16_FP16", "shape": list(t_cpu.shape)}

    if t_cpu.ndim != 2:
        return {name: t_cpu.to(torch.float32).contiguous()}, {"scheme": "FP32_FALLBACK", "shape": list(t_cpu.shape)}

    base = name[:-7] if name.endswith(".weight") else name

    if scheme == "W8_SYM_PC":
        q, s = _quantize_symmetric_simple(t_cpu, bits=8, group_size=0)
        return (
            {f"{base}.qweight": q.contiguous(), f"{base}.scales": s.contiguous()},
            {"scheme": scheme, "bits": 8, "group_size": 0, "shape": list(t_cpu.shape)},
        )

    if scheme in ("W6_SYM_G64", "W4_SYM_G32", "W4_SYM_G64", "W4_SYM_G128"):
        bits = 6 if scheme.startswith("W6") else 4
        gs = int(scheme.split("_G")[1])
        if hessian is not None and hessian.shape == (t_cpu.shape[1], t_cpu.shape[1]):
            res = ra_gptq_quantize(
                t_cpu,
                hessian.detach().cpu(),
                bits=bits,
                group_size=gs,
                notch_channels=notch_channels,
            )
            return (
                {f"{base}.qweight": res.qweight.contiguous(), f"{base}.scales": res.scales.to(torch.float16).contiguous()},
                {
                    "scheme": scheme,
                    "bits": bits,
                    "group_size": res.group_size,
                    "shape": list(t_cpu.shape),
                    "ra_gptq": True,
                    "hessian_loss": res.hessian_loss,
                    "rel_frob_error": res.rel_frob_error,
                },
            )
        q, s = _quantize_symmetric_simple(t_cpu, bits=bits, group_size=gs)
        return (
            {f"{base}.qweight": q.contiguous(), f"{base}.scales": s.contiguous()},
            {"scheme": scheme, "bits": bits, "group_size": gs, "shape": list(t_cpu.shape), "ra_gptq": False},
        )

    if scheme == "W3_LLOYD_G64":
        res_l = quantize_lloyd_max_3bit(t_cpu, group_size=min(64, t_cpu.shape[1]))
        return (
            {f"{base}.qcodes": res_l.qcodes.contiguous(), f"{base}.scales": res_l.scales.contiguous()},
            {
                "scheme": scheme,
                "bits": 3,
                "group_size": res_l.group_size,
                "hadamard_block": res_l.hadamard_block,
                "bpw": res_l.bpw,
                "snr_db": round(res_l.snr_db, 3),
                "shape": list(t_cpu.shape),
            },
        )

    if scheme.startswith("W2_E8"):
        rank = 0
        if "SVD" in scheme:
            rank = int(scheme.split("SVD")[1].split("_")[0])
        rank = min(rank, min(t_cpu.shape) // 2) if rank > 0 else 0
        gs = min(64, t_cpu.shape[1])
        res_e = quantize_bound_state_e8_svd(
            t_cpu,
            cov_x=hessian.detach().cpu() if hessian is not None else None,
            rank=rank,
            group_size=gs,
        )
        out_tensors: dict[str, torch.Tensor] = {
            f"{base}.e8_idx": res_e.cb_idx.contiguous(),
            f"{base}.e8_sign": res_e.sign_bits.contiguous(),
            f"{base}.scales": res_e.scales.contiguous(),
        }
        if res_e.b_r is not None and res_e.a_r is not None:
            out_tensors[f"{base}.svd_b"] = res_e.b_r.contiguous()
            out_tensors[f"{base}.svd_a"] = res_e.a_r.contiguous()
        return (
            out_tensors,
            {
                "scheme": scheme,
                "bits": 2,
                "svd_rank": res_e.rank,
                "group_size": res_e.group_size,
                "hadamard_block": res_e.hadamard_block,
                "bpw": round(res_e.bpw, 4),
                "snr_db": round(res_e.snr_db, 3),
                "shape": list(t_cpu.shape),
            },
        )

    raise ValueError(f"Unsupported scheme '{scheme}' for tensor '{name}'")


@dataclass
class ExportManifest:
    """Summary manifest returned after streaming safetensors export."""

    profile: str
    output_dir: str
    shards: list[str]
    total_exported_bytes: int
    total_exported_tensors: int
    budget_summary: dict[str, Any]
    tensor_metadata: dict[str, dict[str, Any]]
    index_path: str
    manifest_path: str


def export_streaming_safetensors(
    layer_blocks: Iterable[tuple[str, dict[str, torch.Tensor]]],
    output_dir: str | pathlib.Path,
    profile: str,
    *,
    arch: Qwen38ArchSpec | None = None,
    total_blocks: int | None = None,
    max_shard_bytes: int = 4_000_000_000,
    check_sysguard: bool = True,
    min_disk_gb: float = 2.0,
    min_ram_gb: float = 2.0,
    hessians: dict[str, torch.Tensor] | None = None,
    notch_channels_by_layer: dict[int, list[int]] | None = None,
    emit_tp: bool = True,
) -> ExportManifest:
    """Stream layer-by-layer quantization into sharded ``.safetensors`` + manifest JSON.

    Parameters
    ----------
    layer_blocks:
        Iterable yielding ``(block_label, state_dict_for_block)``. Only one block's tensors
        are held in RAM at a time before flushing to disk.
    output_dir:
        Destination directory for sharded ``.safetensors``, ``model.safetensors.index.json``,
        and ``quant_v3_manifest.json``.
    profile:
        One of ``"tp2_w4a8_soliton"``, ``"single_gpu_equilibrado"``, ``"single_gpu_ultracompacto"``.
    arch:
        Architecture spec (defaults to ``Qwen38ArchSpec``; scaled specs work for unit tests).
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile '{profile}'")

    if check_sysguard:
        ok, msg = sysguard.verificar_salud(
            min_disk_gb=min_disk_gb,
            min_ram_gb=min_ram_gb,
            gpu_id=None,
        )
        if not ok:
            raise sysguard.RecursoInsuficienteError(f"Exporter aborted by sysguard: {msg}")

    spec = arch or Qwen38ArchSpec()
    plan = build_quant_plan(profile, spec)
    plan_map = {item.name: item for item in plan}
    budget = estimate_profile_budget(profile, spec)

    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shards_written: list[str] = []
    weight_map: dict[str, str] = {}
    tensor_metadata: dict[str, dict[str, Any]] = {}
    total_exported_bytes = 0
    total_exported_tensors = 0

    def _flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes
        if not shard_tensors:
            return
        shard_idx = len(shards_written) + 1
        fname = f"model-{shard_idx:05d}.safetensors"
        save_file(shard_tensors, str(out_path / fname), metadata={"format": "pt", "profile": profile})
        for k in shard_tensors:
            weight_map[k] = fname
        shards_written.append(fname)
        shard_tensors = {}
        shard_bytes = 0

    if emit_tp:
        print(f'@@TP fase=export_v3 detalle="Exportando perfil {profile}"', flush=True)

    blocks_done = 0
    est_total = total_blocks or (spec.num_layers + 2)

    for block_label, block_dict in layer_blocks:
        # Handle PESQ fusion automatically when raw q_proj/k_proj/v_proj are provided
        consumed: set[str] = set()
        for key in list(block_dict.keys()):
            if key.endswith(".self_attn.q_proj.weight"):
                attn_prefix = key[: -len(".q_proj.weight")]
                k_key = f"{attn_prefix}.k_proj.weight"
                v_key = f"{attn_prefix}.v_proj.weight"
                if k_key in block_dict and v_key in block_dict:
                    pesq_res = pesq_split_and_quantize(
                        block_dict[key].detach().cpu(),
                        block_dict[k_key].detach().cpu(),
                        block_dict[v_key].detach().cpu(),
                        num_q_heads=spec.fa_num_q_heads,
                        num_kv_heads=spec.fa_num_kv_heads,
                        head_dim=spec.fa_head_dim,
                        rope_dim=spec.fa_rope_dim,
                        has_q_gate=spec.fa_has_q_gate,
                        nope_group_size=min(64, spec.hidden_size),
                    )
                    pesq_tensors = {
                        f"{attn_prefix}.w_qk_rope.qweight": pesq_res.w_qk_rope_q.contiguous(),
                        f"{attn_prefix}.w_qk_rope.scales": pesq_res.w_qk_rope_scale.contiguous(),
                        f"{attn_prefix}.w_qkvg_nope.qweight": pesq_res.w_qkvg_nope_q.contiguous(),
                        f"{attn_prefix}.w_qkvg_nope.scales": pesq_res.w_qkvg_nope_scale.contiguous(),
                    }
                    for tk, tv in pesq_tensors.items():
                        nbytes = tv.numel() * tv.element_size()
                        if shard_bytes + nbytes > max_shard_bytes and shard_tensors:
                            _flush_shard()
                        shard_tensors[tk] = tv
                        shard_bytes += nbytes
                        total_exported_bytes += nbytes
                        total_exported_tensors += 1
                    tensor_metadata[f"{attn_prefix}.pesq"] = {
                        "scheme": "PESQ_W8_ROPE_W4_NOPE",
                        "rope_shape": list(pesq_res.w_qk_rope_q.shape),
                        "nope_shape": list(pesq_res.w_qkvg_nope_q.shape),
                        "rope_snr_db": round(pesq_res.rope_snr_db, 3),
                        "nope_snr_db": round(pesq_res.nope_snr_db, 3),
                    }
                    consumed.update({key, k_key, v_key})

        for name, tensor in block_dict.items():
            if name in consumed:
                continue
            plan_item = plan_map.get(name)
            scheme = plan_item.scheme if plan_item is not None else ("FP32" if tensor.ndim < 2 else "W4_SYM_G64")
            layer_idx = plan_item.layer_idx if plan_item is not None else None
            notch = (notch_channels_by_layer or {}).get(layer_idx) if layer_idx is not None else None
            h_mat = (hessians or {}).get(name)

            q_dict, meta = _quantize_single_tensor(
                name,
                tensor,
                scheme,
                hessian=h_mat,
                notch_channels=notch,
            )
            tensor_metadata[name] = meta
            for tk, tv in q_dict.items():
                nbytes = tv.numel() * tv.element_size()
                if shard_bytes + nbytes > max_shard_bytes and shard_tensors:
                    _flush_shard()
                shard_tensors[tk] = tv
                shard_bytes += nbytes
                total_exported_bytes += nbytes
                total_exported_tensors += 1

        blocks_done += 1
        if emit_tp:
            print(
                f'@@TP hecho={blocks_done} total={max(est_total, blocks_done)} unidad=capas '
                f'detalle="{block_label} ({total_exported_bytes / 1e6:.2f} MB)"',
                flush=True,
            )

    _flush_shard()

    index_path = out_path / "model.safetensors.index.json"
    index_data = {
        "metadata": {
            "total_size": total_exported_bytes,
            "profile": profile,
            "quantizer": "idiotSavant_v3_solitonico",
        },
        "weight_map": weight_map,
    }
    index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")

    manifest_path = out_path / "quant_v3_manifest.json"
    manifest = ExportManifest(
        profile=profile,
        output_dir=str(out_path),
        shards=shards_written,
        total_exported_bytes=total_exported_bytes,
        total_exported_tensors=total_exported_tensors,
        budget_summary=asdict(budget),
        tensor_metadata=tensor_metadata,
        index_path=str(index_path),
        manifest_path=str(manifest_path),
    )
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return manifest
