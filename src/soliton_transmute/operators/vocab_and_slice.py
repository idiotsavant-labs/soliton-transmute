"""Vocabulary pruning, closed-form Readout Residual Adapter tying, and Profile B
helpers (SliceGPT residual width projection and Block Influence depth scoring).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReadoutResidualAdapter(nn.Module):
    """Low-rank readout residual adapter tying ``W_lm_act ~= E_act @ (I + B_out @ A_out)``.

    Given hidden states ``h`` of shape ``(..., D)``:
        ``h_eff = h + (h @ A_out.T) @ B_out.T``
        ``logits = h_eff @ E_act.T``
    which is algebraically identical to ``h @ (E_act @ (I + B_out @ A_out)).T``.
    """

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        # A_out: (r, D), B_out: (D, r)
        self.A_out = nn.Parameter(torch.zeros(rank, hidden_size))
        self.B_out = nn.Parameter(torch.zeros(hidden_size, rank))

    def adapt_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + F.linear(F.linear(hidden_states, self.A_out), self.B_out)

    def forward(self, hidden_states: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        return F.linear(self.adapt_hidden(hidden_states), embed_weight)


def prune_vocab_and_tie_readout(
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor | None,
    *,
    active_ids: list[int] | torch.Tensor | None = None,
    adapter_rank: int = 128,
    ridge_scale: float = 1e-4,
) -> tuple[torch.Tensor, ReadoutResidualAdapter, dict[str, Any]]:
    """Prune vocabulary to ``active_ids`` and solve closed-form reduced-rank readout tying.

    Solves the exact reduced-rank regression problem:
        ``min_{rank(B @ A) <= r} || E_act @ (I + B @ A) - W_lm_act ||_F^2``
    via FP64 Cholesky factorization ``R^T R = E_act^T E_act + lam I`` and SVD of
    ``R @ Delta_M_ls``.

    Returns:
        ``(E_act, adapter, metrics)`` where ``E_act`` has shape ``(V_act, D)``.
    """
    orig_dtype = embed_weight.dtype
    device = embed_weight.device
    hidden_size = embed_weight.shape[1]

    if active_ids is not None:
        idx = (
            active_ids.to(device=device, dtype=torch.long)
            if isinstance(active_ids, torch.Tensor)
            else torch.tensor(active_ids, dtype=torch.long, device=device)
        )
        e_act = embed_weight.index_select(0, idx).contiguous()
        w_lm_act = (
            e_act.clone()
            if lm_head_weight is None
            else lm_head_weight.index_select(0, idx).contiguous()
        )
    else:
        e_act = embed_weight.contiguous()
        w_lm_act = e_act.clone() if lm_head_weight is None else lm_head_weight.contiguous()

    r_eff = min(int(adapter_rank), hidden_size, e_act.shape[0])
    adapter = ReadoutResidualAdapter(hidden_size, r_eff).to(device=device, dtype=orig_dtype)

    # Exact tied case: W_lm_act == E_act => B_out = 0, A_out = 0 identically
    if lm_head_weight is None or torch.equal(e_act, w_lm_act):
        return e_act, adapter, {
            "orig_vocab": int(embed_weight.shape[0]),
            "active_vocab": int(e_act.shape[0]),
            "adapter_rank": r_eff,
            "rel_frob_err": 0.0,
            "cos_lm_head": 1.0,
        }

    e64 = e_act.to(torch.float64)
    delta_w = w_lm_act.to(torch.float64) - e64  # (V_act, D)

    # Gram matrix G = E^T E + lam I (D, D)
    gram = e64.transpose(0, 1) @ e64
    diag_mean = torch.diagonal(gram).mean().item()
    lam = max(abs(diag_mean) * ridge_scale, 1e-6)
    eye = torch.eye(hidden_size, dtype=torch.float64, device=device)
    l_chol = torch.linalg.cholesky(gram + lam * eye)  # L L^T = G
    r_chol = l_chol.transpose(0, 1)  # R^T R = G, R is upper triangular

    # Least squares: G @ Delta_M_ls = E^T @ delta_w
    rhs = e64.transpose(0, 1) @ delta_w  # (D, D)
    delta_m_ls = torch.cholesky_solve(rhs, l_chol)

    # Reduced-rank regression: SVD of R @ Delta_M_ls
    proj_m = r_chol @ delta_m_ls
    u, s, vh = torch.linalg.svd(proj_m, full_matrices=False)
    sqrt_s = torch.sqrt(s[:r_eff].clamp_min(0.0))

    # B_out = R^{-1} U[:, :r] sqrt(S[:r])  (D, r),  A_out = sqrt(S[:r]) V[:, :r]^T (r, D)
    u_scaled = u[:, :r_eff] * sqrt_s.unsqueeze(0)
    b_out = torch.linalg.solve_triangular(r_chol, u_scaled, upper=True)
    a_out = sqrt_s.unsqueeze(1) * vh[:r_eff, :]

    with torch.no_grad():
        adapter.B_out.copy_(b_out.to(orig_dtype))
        adapter.A_out.copy_(a_out.to(orig_dtype))
        approx_w = e64 @ (eye + b_out @ a_out)
        w64 = w_lm_act.to(torch.float64)
        rel_err = float((torch.linalg.norm(approx_w - w64) / torch.linalg.norm(w64).clamp_min(1e-12)).item())
        cos_w = float(
            F.cosine_similarity(approx_w.reshape(1, -1), w64.reshape(1, -1)).item()
        )

    return e_act, adapter, {
        "orig_vocab": int(embed_weight.shape[0]),
        "active_vocab": int(e_act.shape[0]),
        "adapter_rank": r_eff,
        "rel_frob_err": rel_err,
        "cos_lm_head": cos_w,
    }


# ---------------------------------------------------------------------------
# Profile B: SliceGPT Residual Width Projection (D -> D')
# ---------------------------------------------------------------------------


def compute_slicegpt_basis(
    cov_h: torch.Tensor,
    target_dim: int,
) -> tuple[torch.Tensor, float]:
    """Compute top-``target_dim`` orthonormal eigenvectors ``Q`` of residual covariance ``cov_h``.

    Args:
        cov_h: Residual stream covariance ``(D, D)``.
        target_dim: Reduced residual width ``D' <= D``.

    Returns:
        ``(Q, retained_variance_ratio)`` where ``Q`` has shape ``(D, D')`` and
        ``Q.T @ Q == I_{D'}``.
    """
    c64 = cov_h.to(torch.float64)
    c64 = 0.5 * (c64 + c64.transpose(0, 1))
    d = c64.shape[0]
    d_eff = min(int(target_dim), d)
    eigvals, eigvecs = torch.linalg.eigh(c64)
    # eigh returns ascending order -> reverse to descending
    eigvals = torch.flip(eigvals, dims=[0]).clamp_min(0.0)
    eigvecs = torch.flip(eigvecs, dims=[1])
    q = eigvecs[:, :d_eff].contiguous()
    retained = float((eigvals[:d_eff].sum() / eigvals.sum().clamp_min(1e-30)).item())
    return q.to(cov_h.dtype), retained


class SliceGPTProjection:
    """Helper for consistent Profile B residual width projection ``D -> D'``.

    Because RMSNorm is orthogonally invariant once its scale ``(1 + gamma)`` is absorbed
    into the downstream linear projection, rotating the residual stream by ``Q``
    (``Q^T Q = I_{D'}``) preserves layer outputs up to the discarded ``D - D'`` tail.
    """

    def __init__(self, q_basis: torch.Tensor) -> None:
        if q_basis.ndim != 2 or q_basis.shape[0] < q_basis.shape[1]:
            raise ValueError(f"Expected Q of shape (D, D') with D >= D', got {tuple(q_basis.shape)}")
        self.q = q_basis  # (D, D')
        self.orig_dim = int(q_basis.shape[0])
        self.target_dim = int(q_basis.shape[1])

    def absorb_zero_centered_rmsnorm(
        self,
        norm_weight: torch.Tensor,
        linear_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Absorb ``(1 + norm_weight)`` into downstream ``linear_weight`` of shape ``(out, D)``."""
        scale = (1.0 + norm_weight.float()).to(linear_weight.dtype)
        return linear_weight * scale.unsqueeze(0)

    def project_in(self, weight_in: torch.Tensor) -> torch.Tensor:
        """Project input-side linear weight ``(out_dim, D) -> (out_dim, D')`` via ``W @ Q``."""
        return (weight_in.float() @ self.q.to(weight_in.device).float()).to(weight_in.dtype)

    def project_out(self, weight_out: torch.Tensor) -> torch.Tensor:
        """Project output-side linear weight ``(D, in_dim) -> (D', in_dim)`` via ``Q^T @ W``."""
        return (self.q.to(weight_out.device).float().transpose(0, 1) @ weight_out.float()).to(weight_out.dtype)

    def project_embeddings(self, embed_weight: torch.Tensor) -> torch.Tensor:
        """Project token embedding table ``(V, D) -> (V, D')`` via ``E @ Q``."""
        return (embed_weight.float() @ self.q.to(embed_weight.device).float()).to(embed_weight.dtype)


# ---------------------------------------------------------------------------
# Profile B: Block Influence (BI_l = 1 - E[cos(h_l, h_{l+1})]) Depth Scorer
# ---------------------------------------------------------------------------


def compute_block_influence(h_in: torch.Tensor, h_out: torch.Tensor) -> float:
    """Compute Block Influence ``BI_l = 1 - E_t[cos(h_l(t), h_{l+1}(t))]`` in FP64.

    Lower ``BI_l`` indicates a more redundant layer (closer to identity) that is a safer
    candidate for Profile B depth pruning.
    """
    a = h_in.reshape(-1, h_in.shape[-1]).to(torch.float64)
    b = h_out.reshape(-1, h_out.shape[-1]).to(torch.float64)
    cos = F.cosine_similarity(a, b, dim=-1, eps=1e-12)
    return float((1.0 - cos.mean()).item())


def select_layers_to_keep(
    bi_scores: list[float],
    layer_types: list[str],
    target_num_layers: int,
    *,
    protect_first: int = 2,
    protect_last: int = 2,
    protect_full_attention: bool = True,
) -> list[int]:
    """Select ``target_num_layers`` indices to keep by pruning lowest-``BI_l`` layers.

    Always preserves boundary layers ``[0, protect_first)`` and
    ``[L - protect_last, L)``, and optionally protects ``full_attention`` anchor layers.
    """
    num_layers = len(bi_scores)
    if target_num_layers >= num_layers:
        return list(range(num_layers))

    protected: set[int] = set(range(min(protect_first, num_layers)))
    protected.update(range(max(0, num_layers - protect_last), num_layers))
    if protect_full_attention:
        for i, lt in enumerate(layer_types):
            if lt == "full_attention":
                protected.add(i)

    candidates = [i for i in range(num_layers) if i not in protected]
    # Sort candidates by ascending BI (least influential pruned first)
    candidates.sort(key=lambda idx: bi_scores[idx])

    num_to_prune = num_layers - target_num_layers
    pruned = set(candidates[:num_to_prune])

    # If still need to prune more (e.g. aggressive pruning), allow pruning non-boundary full_attn
    if len(pruned) < num_to_prune:
        fallback = [
            i
            for i in range(num_layers)
            if i not in pruned
            and i >= protect_first
            and i < num_layers - protect_last
        ]
        fallback.sort(key=lambda idx: bi_scores[idx])
        pruned.update(fallback[: num_to_prune - len(pruned)])

    return [i for i in range(num_layers) if i not in pruned]
