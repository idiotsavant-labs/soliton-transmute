"""Drop-in Adapter Representing System #3 Darboux FP32 LSE as Virtual Split-KV Group ``g30 + 1``.

Matches the exact online softmax reduction of ``vllm-IdiotSavant``'s ``sk30_union`` kernel
(``vllm/idiotsavant/kernels/cuda/sk30_decode_1pasada.cu``):

    ``out[...] = sum_{g=0}^{g30} (O_g * L_g * b^(M_g - M_new)) / sum_{g=0}^{g30} (L_g * b^(M_g - M_new))``

with ``M_new = max_g M_g`` and ``L_new = sum_g L_g * b^(M_g - M_new)``, where:
  - ``b = e`` (``mp_in_log2=False``): natural-log ``Mp30`` convention,
    ``L_new = L_a * exp(M_a - M_new) + L_b * exp(M_b - M_new)``.
  - ``b = 2`` (``mp_in_log2=True``): exact ``sk30_decode_1pasada.cu`` base-2 convention,
    ``Mp_rad = lse_rad / ln(2)``, ``Lp_rad = 1.0`` (or ``0.0`` when radiation is empty),
    so ``lse_nats = (M_new + log2(L_new)) * ln(2)`` is preserved identically.

This allows the continuous FP32 Darboux radiation bath ``(o_rad, lse_rad)`` to be
injected directly as virtual Split-KV group ``g30 + 1`` with zero changes to the
exact Split-KV attention kernel.
"""

from __future__ import annotations

import math
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_LN2: float = math.log(2.0)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


if _TRITON_AVAILABLE:

    @triton.jit
    def _sk30_union_triton_kernel(
        OP_PTR,
        MP_PTR,
        LP_PTR,
        OUT_PTR,
        M_OUT_PTR,
        L_OUT_PTR,
        stride_op_g,
        stride_op_r,
        stride_op_d,
        stride_mp_g,
        stride_mp_r,
        stride_lp_g,
        stride_lp_r,
        stride_out_r,
        stride_out_d,
        N_GROUPS,
        D_V,
        MP_IN_LOG2: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused online softmax union across Split-KV groups ``0 .. N_GROUPS - 1``."""
        row_id = tl.program_id(0)
        g_offs = tl.arange(0, BLOCK_G)
        g_mask = g_offs < N_GROUPS

        mp = tl.load(MP_PTR + g_offs * stride_mp_g + row_id * stride_mp_r, mask=g_mask, other=-float("inf")).to(
            tl.float32
        )
        lp = tl.load(LP_PTR + g_offs * stride_lp_g + row_id * stride_lp_r, mask=g_mask, other=0.0).to(tl.float32)

        active = g_mask & (lp > 0.0) & (mp > -1e30)
        mp_safe = tl.where(active, mp, -float("inf"))
        m_new = tl.max(mp_safe, axis=0)
        has_any = m_new > -1e30
        m_ref = tl.where(has_any, m_new, 0.0)

        diff = tl.where(active, mp_safe - m_ref, -float("inf"))
        if MP_IN_LOG2:
            scale = tl.where(active, tl.exp2(diff), 0.0)
        else:
            scale = tl.where(active, tl.exp(diff), 0.0)
        weights = tl.where(active, lp * scale, 0.0)
        l_new = tl.sum(weights, axis=0)
        inv_l = tl.where(l_new > 0.0, 1.0 / tl.maximum(l_new, 1e-38), 0.0)

        tl.store(M_OUT_PTR + row_id, tl.where(has_any, m_new, -float("inf")))
        tl.store(L_OUT_PTR + row_id, l_new)

        for d_start in range(0, D_V, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_V
            op_ptrs = (
                OP_PTR
                + g_offs[:, None] * stride_op_g
                + row_id * stride_op_r
                + d_offs[None, :] * stride_op_d
            )
            op_tile = tl.load(op_ptrs, mask=active[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc = tl.sum(weights[:, None] * op_tile, axis=0) * inv_l
            tl.store(OUT_PTR + row_id * stride_out_r + d_offs * stride_out_d, acc, mask=d_mask)


def pack_darboux_as_sk30_group(
    o_rad: torch.Tensor,
    lse_rad: torch.Tensor,
    *,
    mp_in_log2: bool = False,
    op_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack continuous Darboux radiation readout ``(o_rad, lse_rad)`` as virtual group ``g30 + 1``.

    Args:
        o_rad: Conditional radiation value tensor ``(..., d_v)``.
        lse_rad: 2nd-order cumulant log-sum-exp in **nats**, shape ``(...)`` (``-inf`` if empty).
        mp_in_log2: If ``True``, converts ``lse_rad`` to base-2 log ``lse_rad / ln(2)``
            matching ``vllm-IdiotSavant``'s ``sk30_decode_1pasada.cu`` buffer convention.
            If ``False`` (default), stores ``Mp_rad`` in nats.
        op_dtype: Optional dtype for ``Op_rad`` (e.g., ``torch.float16`` for ``bf.Op30``;
            defaults to ``o_rad.dtype``).

    Returns:
        ``(Op_rad, Mp_rad, Lp_rad)`` with leading singleton group dimension ``1``:
        - ``Op_rad``: ``(1, ..., d_v)``
        - ``Mp_rad``: ``(1, ...)`` FP32
        - ``Lp_rad``: ``(1, ...)`` FP32 (``1.0`` where ``lse_rad`` is finite, else ``0.0``)
    """
    if o_rad.shape[:-1] != lse_rad.shape:
        raise ValueError(
            f"o_rad leading shape {tuple(o_rad.shape[:-1])} must match lse_rad shape {tuple(lse_rad.shape)}."
        )
    target_dtype = o_rad.dtype if op_dtype is None else op_dtype
    lse_f = lse_rad.to(device=o_rad.device, dtype=torch.float32)
    has_rad = torch.isfinite(lse_f)

    o_clean = torch.where(has_rad.unsqueeze(-1), o_rad.float(), torch.zeros_like(o_rad.float()))
    op_rad = o_clean.to(dtype=target_dtype).unsqueeze(0)

    mp_vals = (lse_f / _LN2) if mp_in_log2 else lse_f
    mp_rad = torch.where(has_rad, mp_vals, torch.full_like(mp_vals, float("-inf"))).unsqueeze(0)
    lp_rad = has_rad.to(dtype=torch.float32).unsqueeze(0)
    return op_rad, mp_rad, lp_rad


def pack_condenser_as_sk30_group(
    condenser: Any,
    q_rope: torch.Tensor,
    q_nope: torch.Tensor,
    *,
    mp_in_log2: bool = False,
    op_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a ``SolitonDarbouxCondenser`` and pack its radiation as virtual group ``g30 + 1``."""
    v_rad, lse_rad, _ = condenser.compute_radiation_summary(q_rope, q_nope)
    return pack_darboux_as_sk30_group(v_rad, lse_rad, mp_in_log2=mp_in_log2, op_dtype=op_dtype)


def append_darboux_to_sk30_buffers(
    Op30: torch.Tensor,
    Mp30: torch.Tensor,
    Lp30: torch.Tensor,
    o_rad: torch.Tensor,
    lse_rad: torch.Tensor,
    *,
    mp_in_log2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append Darboux radiation as virtual group ``g30 + 1`` to ``(Op30, Mp30, Lp30)``.

    Args:
        Op30: Partial outputs ``(g30, ..., d_v)`` from exact Split-KV groups.
        Mp30: Partial max logits ``(g30, ...)`` (FP32, base-2 if ``mp_in_log2=True`` else nats).
        Lp30: Partial partition sums ``(g30, ...)`` (FP32).
        o_rad: Radiation output ``(..., d_v)``.
        lse_rad: Radiation log-sum-exp in **nats**, shape ``(...)``.
        mp_in_log2: Whether ``Mp30`` uses base-2 logarithms (``sk30_decode_1pasada.cu``).

    Returns:
        ``(Op31, Mp31, Lp31)`` with leading group axis size ``g30 + 1``.
    """
    if Op30.shape[1:-1] != Mp30.shape[1:] or Mp30.shape != Lp30.shape:
        raise ValueError(
            f"Incompatible SK30 buffer shapes: Op30={tuple(Op30.shape)}, "
            f"Mp30={tuple(Mp30.shape)}, Lp30={tuple(Lp30.shape)}"
        )
    op_rad, mp_rad, lp_rad = pack_darboux_as_sk30_group(
        o_rad,
        lse_rad,
        mp_in_log2=mp_in_log2,
        op_dtype=Op30.dtype,
    )
    op_cat = torch.cat([Op30, op_rad.to(device=Op30.device)], dim=0)
    mp_cat = torch.cat([Mp30.to(dtype=torch.float32), mp_rad.to(device=Mp30.device)], dim=0)
    lp_cat = torch.cat([Lp30.to(dtype=torch.float32), lp_rad.to(device=Lp30.device)], dim=0)
    return op_cat, mp_cat, lp_cat


def sk30_lse_from_ml(
    M: torch.Tensor,
    L: torch.Tensor,
    *,
    mp_in_log2: bool = False,
) -> torch.Tensor:
    """Recover exact log-sum-exp in **nats** from online-softmax ``(M, L)``."""
    mf = M.float()
    lf = L.float()
    active = (lf > 0.0) & torch.isfinite(mf)
    if mp_in_log2:
        lse = (mf + torch.log2(lf.clamp_min(1e-38))) * _LN2
    else:
        lse = mf + torch.log(lf.clamp_min(1e-38))
    return torch.where(active, lse, torch.full_like(mf, float("-inf")))


def sk30_online_softmax_reduce(
    Op: torch.Tensor,
    Mp: torch.Tensor,
    Lp: torch.Tensor,
    *,
    mp_in_log2: bool = False,
    return_stats: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 online softmax union over Split-KV groups ``0 .. G - 1``.

    Computes:
        ``M_new = max_g Mp[g]``
        ``w_g = Lp[g] * exp_base(Mp[g] - M_new)``
        ``L_new = sum_g w_g``
        ``O_new = (sum_g w_g * Op[g]) / L_new``

    Uses a fused Triton GPU kernel when inputs are on CUDA (and ``G <= 256``), with
    an identical FP32 PyTorch fallback on CPU.
    """
    target_dtype = Op.dtype if out_dtype is None else out_dtype
    n_groups = int(Op.shape[0])
    leading = Op.shape[1:-1]
    d_v = int(Op.shape[-1])

    if _TRITON_AVAILABLE and Op.is_cuda and n_groups <= 256:
        dev = Op.device
        op_3d = Op.reshape(n_groups, -1, d_v).contiguous()
        mp_2d = Mp.to(device=dev, dtype=torch.float32).reshape(n_groups, -1).contiguous()
        lp_2d = Lp.to(device=dev, dtype=torch.float32).reshape(n_groups, -1).contiguous()
        n_rows = int(op_3d.shape[1])

        out_2d = torch.empty((n_rows, d_v), dtype=torch.float32, device=dev)
        m_out_1d = torch.empty((n_rows,), dtype=torch.float32, device=dev)
        l_out_1d = torch.empty((n_rows,), dtype=torch.float32, device=dev)

        block_g = _next_power_of_2(max(n_groups, 1))
        block_d = 64 if d_v >= 64 else _next_power_of_2(max(d_v, 16))
        _sk30_union_triton_kernel[(n_rows,)](
            op_3d,
            mp_2d,
            lp_2d,
            out_2d,
            m_out_1d,
            l_out_1d,
            op_3d.stride(0),
            op_3d.stride(1),
            op_3d.stride(2),
            mp_2d.stride(0),
            mp_2d.stride(1),
            lp_2d.stride(0),
            lp_2d.stride(1),
            out_2d.stride(0),
            out_2d.stride(1),
            n_groups,
            d_v,
            MP_IN_LOG2=mp_in_log2,
            BLOCK_G=block_g,
            BLOCK_D=block_d,
            num_warps=4,
        )
        o_new = out_2d.to(dtype=target_dtype).reshape(*leading, d_v)
        if not return_stats:
            return o_new
        return o_new, m_out_1d.reshape(*leading), l_out_1d.reshape(*leading)

    # Exact FP32 PyTorch reduction
    op_f = Op.float()
    mp_f = Mp.to(device=Op.device, dtype=torch.float32)
    lp_f = Lp.to(device=Op.device, dtype=torch.float32)

    active = (lp_f > 0.0) & torch.isfinite(mp_f)
    mp_safe = torch.where(active, mp_f, torch.full_like(mp_f, float("-inf")))
    m_new = mp_safe.amax(dim=0)
    has_any = torch.isfinite(m_new)
    m_ref = torch.where(has_any, m_new, torch.zeros_like(m_new))

    diff = torch.where(active, mp_safe - m_ref.unsqueeze(0), torch.full_like(mp_safe, float("-inf")))
    scale = torch.exp2(diff) if mp_in_log2 else torch.exp(diff)
    weights = torch.where(active, lp_f * scale, torch.zeros_like(mp_safe))

    l_new = weights.sum(dim=0)
    num = (weights.unsqueeze(-1) * op_f).sum(dim=0)
    o_f32 = torch.where(
        (l_new > 0.0).unsqueeze(-1),
        num / l_new.clamp_min(1e-38).unsqueeze(-1),
        torch.zeros_like(num),
    )
    o_new = o_f32.to(dtype=target_dtype)
    if not return_stats:
        return o_new
    return o_new, m_new, l_new


def sk30_union_with_darboux(
    Op30: torch.Tensor,
    Mp30: torch.Tensor,
    Lp30: torch.Tensor,
    o_rad: torch.Tensor,
    lse_rad: torch.Tensor,
    *,
    mp_in_log2: bool = False,
    tau_max_lse_gap: float | None = None,
    return_stats: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform exact ``sk30_union`` across ``g30`` Split-KV groups + virtual Darboux group ``g30 + 1``.

    Matches the online softmax identity:
        ``M_new = max(M_exact, M_rad)``
        ``L_new = L_exact * exp(M_exact - M_new) + L_rad * exp(M_rad - M_new)``
        ``O_new = (O_exact * L_exact * exp(M_exact - M_new) + o_rad * L_rad * exp(M_rad - M_new)) / L_new``
    (using ``exp2`` when ``mp_in_log2=True`` to match ``sk30_decode_1pasada.cu``).

    Args:
        Op30: Exact Split-KV partial outputs of shape ``(g30, ..., d_v)``.
        Mp30: Exact Split-KV partial max logits of shape ``(g30, ...)``.
        Lp30: Exact Split-KV partial partition sums of shape ``(g30, ...)``.
        o_rad: Darboux continuous radiation readout of shape ``(..., d_v)``.
        lse_rad: Darboux 2nd-order cumulant log-sum-exp in **nats**, shape ``(...)``.
        mp_in_log2: Set ``True`` if ``Mp30`` is stored in base-2 log (``sk30_decode_1pasada.cu``);
            ``False`` (default) if ``Mp30`` is in nats.
        tau_max_lse_gap: Optional safety cap on ``lse_rad - lse_exact`` (in nats).
        return_stats: If ``True``, returns ``(O_new, M_new, L_new)``.
        out_dtype: Optional output dtype (defaults to ``Op30.dtype``).

    Returns:
        Merged output ``O_new`` of shape ``(..., d_v)`` (or ``(O_new, M_new, L_new)``).
    """
    lse_rad_eff = lse_rad.to(device=Op30.device, dtype=torch.float32)

    if tau_max_lse_gap is not None:
        _, m_ex, l_ex = sk30_online_softmax_reduce(
            Op30, Mp30, Lp30, mp_in_log2=mp_in_log2, return_stats=True
        )
        lse_ex_nats = sk30_lse_from_ml(m_ex, l_ex, mp_in_log2=mp_in_log2)
        both = torch.isfinite(lse_ex_nats) & torch.isfinite(lse_rad_eff)
        capped = torch.minimum(lse_rad_eff, lse_ex_nats + float(tau_max_lse_gap))
        lse_rad_eff = torch.where(both, capped, lse_rad_eff)

    op31, mp31, lp31 = append_darboux_to_sk30_buffers(
        Op30,
        Mp30,
        Lp30,
        o_rad,
        lse_rad_eff,
        mp_in_log2=mp_in_log2,
    )
    return sk30_online_softmax_reduce(
        op31,
        mp31,
        lp31,
        mp_in_log2=mp_in_log2,
        return_stats=return_stats,
        out_dtype=out_dtype if out_dtype is not None else Op30.dtype,
    )


def split_exact_kv_to_sk30(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_groups: int,
    *,
    scale: float | None = None,
    mp_in_log2: bool = False,
    op_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition exact KV sequence into ``num_groups`` Split-KV ``(Op30, Mp30, Lp30)`` buffers.

    Args:
        q: Queries of shape ``(B, H_q, d_h)``.
        k: Keys of shape ``(T, H_kv, d_h)``.
        v: Values of shape ``(T, H_kv, d_v)``.
        num_groups: Number of Split-KV groups ``g30``.
        scale: Attention logit scale (defaults to ``1 / sqrt(d_h)``).
        mp_in_log2: Store ``Mp30`` in base-2 log (``True``) or nats (``False``).
        op_dtype: Output dtype of ``Op30`` (default ``torch.float32``; ``torch.float16`` for SK30).

    Returns:
        ``(Op30, Mp30, Lp30)`` with shapes ``(g30, B, H_q, d_v)``, ``(g30, B, H_q)``, ``(g30, B, H_q)``.
    """
    if num_groups <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}")
    b, h_q, d_h = q.shape
    t_len, h_kv, d_k = k.shape
    d_v = int(v.shape[-1])
    if d_k != d_h or h_q % h_kv != 0:
        raise ValueError("Incompatible q/k shapes for Split-KV partitioning.")
    g_rep = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(float(d_h))) if scale is None else float(scale)
    dev = q.device

    qf = q.float().view(b, h_kv, g_rep, d_h)
    kf = k.float()
    vf = v.float()

    op_list: list[torch.Tensor] = []
    mp_list: list[torch.Tensor] = []
    lp_list: list[torch.Tensor] = []

    step = max(1, (t_len + num_groups - 1) // num_groups)
    for g in range(num_groups):
        s0 = g * step
        s1 = min(t_len, s0 + step)
        if s0 >= s1:
            op_list.append(torch.zeros((b, h_q, d_v), dtype=op_dtype, device=dev))
            mp_list.append(torch.full((b, h_q), float("-inf"), dtype=torch.float32, device=dev))
            lp_list.append(torch.zeros((b, h_q), dtype=torch.float32, device=dev))
            continue

        kg = kf[s0:s1]  # [S, H_kv, d_h]
        vg = vf[s0:s1]  # [S, H_kv, d_v]
        logits = torch.einsum("bhgd,shd->bhgs", qf, kg) * eff_scale  # [B, H_kv, g_rep, S]
        if mp_in_log2:
            logits_b = logits / _LN2
            m_g = logits_b.amax(dim=-1)
            w_g = torch.exp2(logits_b - m_g.unsqueeze(-1))
        else:
            m_g = logits.amax(dim=-1)
            w_g = torch.exp(logits - m_g.unsqueeze(-1))

        l_g = w_g.sum(dim=-1)  # [B, H_kv, g_rep]
        p_g = w_g / l_g.clamp_min(1e-38).unsqueeze(-1)
        o_g = torch.einsum("bhgs,shv->bhgv", p_g, vg)

        op_list.append(o_g.reshape(b, h_q, d_v).to(dtype=op_dtype))
        mp_list.append(m_g.reshape(b, h_q))
        lp_list.append(l_g.reshape(b, h_q))

    return torch.stack(op_list, dim=0), torch.stack(mp_list, dim=0), torch.stack(lp_list, dim=0)


__all__ = [
    "pack_darboux_as_sk30_group",
    "pack_condenser_as_sk30_group",
    "append_darboux_to_sk30_buffers",
    "sk30_lse_from_ml",
    "sk30_online_softmax_reduce",
    "sk30_union_with_darboux",
    "split_exact_kv_to_sk30",
]
