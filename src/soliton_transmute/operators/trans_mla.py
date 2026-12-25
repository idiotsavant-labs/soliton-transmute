"""TransMLA: PESQ-shielded Joint Activation-Aware SVD conversion of Qwen3.5 full attention.

Key properties:
  - Keeps the 25% MRoPE key slice ``K_rope`` (first ``rotary_dim = head_dim * partial_rotary_factor``
    dimensions per KV head) **100% untouched** (``Delta = 0``, PESQ-shielded) in ``W_kr``.
  - Stacks ``[W_{k,nope}; W_v]`` and computes Joint Activation-Aware SVD via damped FP64
    Cholesky ``L_x L_x^T = cov_x + lambda I`` to rank ``c_kv_dim``, producing
    ``(W_dkv, W_uk, W_uv)``.
  - Supports Sliding Window Attention (``swa_window = 2048``) tagging for Zone I layers
    with ``Delta = 0`` weight modification.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from soliton_transmute.operators.solitonic_gdn import damped_cholesky_fp64


class ZeroCenteredRMSNorm(nn.Module):
    """Exact Qwen3.5 RMSNorm: ``rms_norm(x) * (1.0 + weight)`` in FP32."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """NeoX-style half rotation matching Qwen3.5 ``apply_rotary_pos_emb``."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def compute_partial_mrope_cos_sin(
    position_ids: torch.Tensor,
    *,
    rotary_dim: int,
    rope_theta: float = 10000000.0,
    mrope_section: list[int] | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute partial (M)RoPE ``(cos, sin)`` matching ``Qwen3_5TextRotaryEmbedding``.

    Args:
        position_ids: Either ``(B, T)`` for text or ``(3, B, T)`` for multimodal MRoPE.
        rotary_dim: Number of rotated head dimensions (e.g. ``256 * 0.25 = 64``).
        rope_theta: Base RoPE frequency (default ``1e7``).
        mrope_section: Optional 3-tuple summing to ``rotary_dim // 2`` (default ``[11, 11, 10]``).

    Returns:
        ``(cos, sin)`` of shape ``(B, T, rotary_dim)``.
    """
    device = position_ids.device
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / float(rotary_dim))
    )

    if position_ids.ndim == 2:
        freqs = position_ids.float().unsqueeze(-1) * inv_freq  # (B, T, rotary_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    # 3D MRoPE: position_ids shape (3, B, T)
    freqs = position_ids.float().unsqueeze(-1) * inv_freq  # (3, B, T, rotary_dim // 2)
    cos = freqs.cos()
    sin = freqs.sin()
    sec = mrope_section or [rotary_dim // 6, rotary_dim // 6, rotary_dim // 2 - 2 * (rotary_dim // 6)]

    def _recompose(freq: torch.Tensor) -> torch.Tensor:
        freqs_thw = freq[0].clone()
        for dim_idx, offset in enumerate((1, 2), start=1):
            length = sec[dim_idx] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim_idx, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    return _recompose(cos).to(dtype), _recompose(sin).to(dtype)


def apply_partial_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply partial RoPE on the first ``rotary_dim`` dims of ``q, k`` of shape ``(B, H, T, D)``."""
    rotary_dim = cos.shape[-1]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = torch.cat(((q_rot * cos_u) + (rotate_half(q_rot) * sin_u), q_pass), dim=-1)
    k_embed = torch.cat(((k_rot * cos_u) + (rotate_half(k_rot) * sin_u), k_pass), dim=-1)
    return q_embed, k_embed


def _build_causal_swa_mask(
    seq_len: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    swa_window: int | None = None,
) -> torch.Tensor:
    """Build additive causal mask (and optional sliding window mask) of shape ``(1, 1, T, T)``."""
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    allowed = k_idx <= q_idx
    if swa_window is not None and swa_window > 0:
        allowed = allowed & ((q_idx - k_idx) < swa_window)
    mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask.unsqueeze(0).unsqueeze(0)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def qwen_full_attn_reference_forward(
    layer_weights: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 10000000.0,
    mrope_section: list[int] | None = None,
    attn_output_gate: bool = True,
    rms_norm_eps: float = 1e-6,
    position_ids: torch.Tensor | None = None,
    swa_window: int | None = None,
) -> torch.Tensor:
    """Exact reference forward pass of Qwen3.5 ``full_attention`` layer."""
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

    def _zc_rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps) * (1.0 + w)).to(dtype)

    q = _zc_rms(q_raw, q_norm_w).transpose(1, 2)  # (B, H, T, D)
    k = _zc_rms(k_raw, k_norm_w).transpose(1, 2)  # (B, H_kv, T, D)
    v = v_raw.transpose(1, 2)

    if position_ids is None:
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
    cos, sin = compute_partial_mrope_cos_sin(
        position_ids,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        dtype=dtype,
    )
    q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

    n_rep = num_heads // num_kv_heads
    k_rep = _repeat_kv(k, n_rep)
    v_rep = _repeat_kv(v, n_rep)

    mask = _build_causal_swa_mask(seq_len, device=device, dtype=torch.float32, swa_window=swa_window)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * (head_dim**-0.5) + mask
    probs = torch.softmax(scores, dim=-1).to(dtype)
    attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(b, seq_len, num_heads * head_dim)

    if gate is not None:
        attn_out = attn_out * torch.sigmoid(gate)
    return F.linear(attn_out, layer_weights["o_proj.weight"])


class TransMLAAttention(nn.Module):
    """Multi-head Latent Attention converted from Qwen3.5 GQA via PESQ-shielded Joint-ASVD."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        c_kv_dim: int,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 10000000.0,
        mrope_section: list[int] | None = None,
        attn_output_gate: bool = True,
        rms_norm_eps: float = 1e-6,
        swa_window: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rotary_dim = int(round(head_dim * partial_rotary_factor))
        self.nope_dim = head_dim - self.rotary_dim
        self.c_kv_dim = c_kv_dim
        self.rope_theta = rope_theta
        self.mrope_section = mrope_section
        self.attn_output_gate = attn_output_gate
        self.swa_window = swa_window
        self.scaling = head_dim**-0.5

        q_out_dim = num_heads * head_dim * (2 if attn_output_gate else 1)
        self.q_proj = nn.Linear(hidden_size, q_out_dim, bias=False)
        # PESQ-shielded 25% MRoPE key slice (100% untouched from original k_proj)
        self.W_kr = nn.Linear(hidden_size, num_kv_heads * self.rotary_dim, bias=False)
        # Compressed latent KV projection & joint up-projections
        self.W_dkv = nn.Linear(hidden_size, c_kv_dim, bias=False)
        self.W_uk = nn.Linear(c_kv_dim, num_kv_heads * self.nope_dim, bias=False)
        self.W_uv = nn.Linear(c_kv_dim, num_kv_heads * head_dim, bias=False)

        self.q_norm = ZeroCenteredRMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(head_dim, eps=rms_norm_eps)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        return_kv_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        device = hidden_states.device

        q_out = self.q_proj(hidden_states)
        if self.attn_output_gate:
            q_raw, gate = torch.chunk(q_out.view(b, seq_len, self.num_heads, self.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(b, seq_len, self.num_heads * self.head_dim)
        else:
            q_raw = q_out.view(b, seq_len, self.num_heads, self.head_dim)
            gate = None

        # Untouched MRoPE key slice + compressed latent KV
        k_rope_pre = self.W_kr(hidden_states).view(b, seq_len, self.num_kv_heads, self.rotary_dim)
        c_kv = self.W_dkv(hidden_states)  # (B, T, c_kv_dim)
        k_nope_pre = self.W_uk(c_kv).view(b, seq_len, self.num_kv_heads, self.nope_dim)
        v_raw = self.W_uv(c_kv).view(b, seq_len, self.num_kv_heads, self.head_dim)

        k_pre = torch.cat((k_rope_pre, k_nope_pre), dim=-1)
        q = self.q_norm(q_raw).transpose(1, 2)
        k = self.k_norm(k_pre).transpose(1, 2)
        v = v_raw.transpose(1, 2)

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
        cos, sin = compute_partial_mrope_cos_sin(
            position_ids,
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
            mrope_section=self.mrope_section,
            dtype=dtype,
        )
        q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

        n_rep = self.num_heads // self.num_kv_heads
        k_rep = _repeat_kv(k, n_rep)
        v_rep = _repeat_kv(v, n_rep)

        mask = _build_causal_swa_mask(seq_len, device=device, dtype=torch.float32, swa_window=self.swa_window)
        scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * self.scaling + mask
        probs = torch.softmax(scores, dim=-1).to(dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(b, seq_len, self.num_heads * self.head_dim)

        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = self.o_proj(attn_out)

        if return_kv_latent:
            return out, (c_kv, k_rope_pre)
        return out


def transmute_full_attn_to_mla(
    layer_weights: dict[str, torch.Tensor],
    cov_x: torch.Tensor | None,
    recipe: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 10000000.0,
    mrope_section: list[int] | None = None,
    attn_output_gate: bool = True,
    rms_norm_eps: float = 1e-6,
    swa_window: int | None = None,
    calib_x: torch.Tensor | None = None,
) -> tuple[TransMLAAttention, dict[str, Any]]:
    """Transmute Qwen3.5 full-attention weights into ``TransMLAAttention``.

    Performs PESQ-shielded splitting of ``W_k`` into untouched ``W_kr`` (25% MRoPE) and
    ``W_{k,nope}`` (75% NoPE), stacks ``[W_{k,nope}; W_v]``, and computes Joint
    Activation-Aware SVD via Cholesky ``L_x L_x^T = cov_x + lam I`` to rank ``c_kv_dim``.

    Returns:
        ``(mla_module, metrics)`` containing ``retained_energy``, ``kv_compression_ratio``,
        ``cos_y`` and ``mse_y`` (when ``calib_x`` is provided), and ``swa_window``.
    """
    w_k = layer_weights["k_proj.weight"]
    w_v = layer_weights["v_proj.weight"]
    hidden_size = w_k.shape[1]
    device = w_k.device
    dtype = w_k.dtype

    rotary_dim = int(round(head_dim * partial_rotary_factor))
    nope_dim = head_dim - rotary_dim

    # PESQ-shielded split: keep first rotary_dim per KV head 100% untouched
    w_k_3d = w_k.view(num_kv_heads, head_dim, hidden_size)
    w_kr = w_k_3d[:, :rotary_dim, :].reshape(num_kv_heads * rotary_dim, hidden_size).contiguous()
    w_k_nope = w_k_3d[:, rotary_dim:, :].reshape(num_kv_heads * nope_dim, hidden_size).contiguous()

    # Joint stack [W_{k,nope}; W_v]
    w_joint = torch.cat([w_k_nope, w_v], dim=0).to(torch.float64)  # (d_joint, D)
    d_joint = w_joint.shape[0]
    req_c_kv = int(getattr(recipe, "mla_c_kv_dim", 512))
    c_kv_dim = min(req_c_kv, d_joint, hidden_size)
    ridge_scale = float(getattr(recipe, "mla_ridge_scale", 1e-4))

    if cov_x is not None:
        lx = damped_cholesky_fp64(cov_x.to(w_joint.device), ridge_scale=ridge_scale)
        m = w_joint @ lx
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        s2 = s * s
        retained_energy = float((s2[:c_kv_dim].sum() / s2.sum().clamp_min(1e-30)).item())
        sqrt_s = torch.sqrt(s[:c_kv_dim].clamp_min(0.0))

        w_u_joint = u[:, :c_kv_dim] * sqrt_s.unsqueeze(0)  # (d_joint, c_kv)
        rhs = vh[:c_kv_dim, :].transpose(0, 1) * sqrt_s.unsqueeze(0)  # (D, c_kv)
        w_dkv = torch.linalg.solve_triangular(lx.transpose(0, 1), rhs, upper=True).transpose(0, 1)
    else:
        u, s, vh = torch.linalg.svd(w_joint, full_matrices=False)
        s2 = s * s
        retained_energy = float((s2[:c_kv_dim].sum() / s2.sum().clamp_min(1e-30)).item())
        sqrt_s = torch.sqrt(s[:c_kv_dim].clamp_min(0.0))
        w_u_joint = u[:, :c_kv_dim] * sqrt_s.unsqueeze(0)
        w_dkv = sqrt_s.unsqueeze(1) * vh[:c_kv_dim, :]

    k_nope_rows = num_kv_heads * nope_dim
    w_uk = w_u_joint[:k_nope_rows, :].contiguous()
    w_uv = w_u_joint[k_nope_rows:, :].contiguous()

    mla = TransMLAAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        c_kv_dim=c_kv_dim,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        attn_output_gate=attn_output_gate,
        rms_norm_eps=rms_norm_eps,
        swa_window=swa_window,
    ).to(device=device, dtype=dtype)

    with torch.no_grad():
        mla.q_proj.weight.copy_(layer_weights["q_proj.weight"])
        mla.W_kr.weight.copy_(w_kr)
        mla.W_dkv.weight.copy_(w_dkv.to(dtype))
        mla.W_uk.weight.copy_(w_uk.to(dtype))
        mla.W_uv.weight.copy_(w_uv.to(dtype))
        mla.q_norm.weight.copy_(layer_weights["q_norm.weight"].to(mla.q_norm.weight.dtype))
        mla.k_norm.weight.copy_(layer_weights["k_norm.weight"].to(mla.k_norm.weight.dtype))
        mla.o_proj.weight.copy_(layer_weights["o_proj.weight"])

    orig_kv_cache_dim = 2 * num_kv_heads * head_dim
    mla_kv_cache_dim = c_kv_dim + num_kv_heads * rotary_dim
    metrics: dict[str, Any] = {
        "c_kv_dim": c_kv_dim,
        "rotary_dim": rotary_dim,
        "retained_energy": retained_energy,
        "kv_compression_ratio": float(orig_kv_cache_dim) / float(mla_kv_cache_dim),
        "swa_window": swa_window,
        "top_singular_values": [float(v) for v in s[: min(16, s.numel())].tolist()],
    }

    if calib_x is not None:
        with torch.no_grad():
            x_in = calib_x.to(device=device, dtype=dtype)
            if x_in.ndim == 2:
                x_in = x_in.unsqueeze(0)
            y_orig = qwen_full_attn_reference_forward(
                layer_weights,
                x_in,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                partial_rotary_factor=partial_rotary_factor,
                rope_theta=rope_theta,
                mrope_section=mrope_section,
                attn_output_gate=attn_output_gate,
                rms_norm_eps=rms_norm_eps,
                swa_window=swa_window,
            )
            y_mla = mla(x_in)
            y_o_f = y_orig.float().reshape(-1)
            y_m_f = y_mla.float().reshape(-1)
            cos = float(F.cosine_similarity(y_o_f.unsqueeze(0), y_m_f.unsqueeze(0)).item())
            mse = float(F.mse_loss(y_m_f, y_o_f).item())
            metrics["cos_y"] = cos
            metrics["mse_y"] = mse

    return mla, metrics
