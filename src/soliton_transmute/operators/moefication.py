"""Solitonic MoEfication: SwiGLU energy splitting, balanced co-activation clustering,
and CODIRT03-style spherical prototype routing.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def swiglu_mlp_reference_forward(
    layer_weights: dict[str, torch.Tensor],
    x: torch.Tensor,
) -> torch.Tensor:
    """Exact reference forward pass of a dense Qwen3.5 SwiGLU MLP."""
    g = F.linear(x, layer_weights["gate_proj.weight"])
    u = F.linear(x, layer_weights["up_proj.weight"])
    return F.linear(F.silu(g) * u, layer_weights["down_proj.weight"])


def compute_swiglu_neuron_stats(
    layer_weights: dict[str, torch.Tensor],
    calib_x: torch.Tensor,
    chunk_tokens: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-neuron SwiGLU output energy ``E_j`` and activation matrix ``A``.

    Args:
        layer_weights: Dict containing ``gate_proj.weight``, ``up_proj.weight``,
            ``down_proj.weight``.
        calib_x: Calibration hidden states of shape ``(N, D)`` or ``(B, T, D)``.

    Returns:
        ``(energy_j, abs_acts)`` where:
          - ``energy_j`` has shape ``(d_ff,)``: ``E[a_j(x)^2] * ||w_down[:, j]||_2^2``
          - ``abs_acts`` has shape ``(N, d_ff)``: ``|a_j(x_n)|`` in FP32.
    """
    w_gate = layer_weights["gate_proj.weight"]
    w_up = layer_weights["up_proj.weight"]
    w_down = layer_weights["down_proj.weight"]
    x_2d = calib_x.reshape(-1, calib_x.shape[-1]).to(device=w_gate.device, dtype=w_gate.dtype)
    n_tok = x_2d.shape[0]
    d_ff = w_gate.shape[0]

    down_col_norm2 = w_down.float().pow(2).sum(dim=0)  # (d_ff,)
    sum_a2 = torch.zeros(d_ff, dtype=torch.float64, device=w_gate.device)
    abs_acts = torch.empty((n_tok, d_ff), dtype=torch.float32, device=w_gate.device)

    with torch.no_grad():
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            xc = x_2d[start:end]
            a = (F.silu(F.linear(xc, w_gate).float()) * F.linear(xc, w_up).float())
            abs_acts[start:end] = a.abs()
            sum_a2 += a.to(torch.float64).pow(2).sum(dim=0)

    mean_a2 = (sum_a2 / max(1, n_tok)).float()
    energy_j = mean_a2 * down_col_norm2
    return energy_j, abs_acts


def balanced_coactivation_clustering(
    abs_acts_spec: torch.Tensor,
    num_experts: int,
    *,
    num_iters: int = 12,
    seed: int = 42,
) -> tuple[list[torch.Tensor], float]:
    """Partition ``d_spec = E * d_exp`` neurons into ``E`` balanced micro-experts.

    Maximizes intra-expert co-activation ``C_{jk} = <a_hat_j, a_hat_k>`` by running
    spherical k-means++ on normalized neuron activation profiles followed by
    capacity-constrained margin-ordered assignment.

    Args:
        abs_acts_spec: Shape ``(N_tok, d_spec)`` of nonnegative neuron activations.
        num_experts: Number of micro-experts ``E``.

    Returns:
        ``(expert_neuron_indices, mean_intra_coact)`` where each element of
        ``expert_neuron_indices`` is a 1D LongTensor of length ``d_exp``.
    """
    n_tok, d_spec = abs_acts_spec.shape
    if d_spec % num_experts != 0:
        raise ValueError(f"d_spec ({d_spec}) must be divisible by num_experts ({num_experts})")
    d_exp = d_spec // num_experts
    device = abs_acts_spec.device

    # Normalized neuron profile vectors: P[j] = |a_j| / ||a_j||_2, so P @ P^T == C_{jk}
    profiles = F.normalize(abs_acts_spec.float().transpose(0, 1), p=2, dim=-1, eps=1e-8)  # (d_spec, N_tok)

    # Deterministic farthest-first (k-means++ style) centroid seeding on co-activation distance
    gen = torch.Generator(device="cpu").manual_seed(seed)
    first_idx = int(torch.randint(0, d_spec, (1,), generator=gen).item())
    centroid_indices = [first_idx]
    centroids = profiles[first_idx : first_idx + 1].clone()  # (1, N_tok)

    for _ in range(1, num_experts):
        sims = torch.matmul(profiles, centroids.transpose(0, 1))  # (d_spec, cur_k)
        max_sim = sims.max(dim=1).values
        # Pick neuron with smallest max similarity to existing centroids
        next_idx = int(torch.argmin(max_sim).item())
        centroid_indices.append(next_idx)
        centroids = torch.cat([centroids, profiles[next_idx : next_idx + 1]], dim=0)

    # Spherical k-means refinement iterations
    for _ in range(num_iters):
        sims = torch.matmul(profiles, centroids.transpose(0, 1))  # (d_spec, E)
        labels = sims.argmax(dim=1)
        new_centroids = []
        for e in range(num_experts):
            mask = labels == e
            if mask.any():
                c = profiles[mask].mean(dim=0)
                new_centroids.append(F.normalize(c, p=2, dim=0, eps=1e-8))
            else:
                new_centroids.append(centroids[e])
        centroids = torch.stack(new_centroids, dim=0)

    # Capacity-constrained balanced assignment: order neurons by preference margin
    sims = torch.matmul(profiles, centroids.transpose(0, 1))  # (d_spec, E)
    if num_experts > 1:
        top2 = torch.topk(sims, k=2, dim=1).values
        margins = top2[:, 0] - top2[:, 1]
    else:
        margins = sims[:, 0]

    order = torch.argsort(margins, descending=True).tolist()
    sims_cpu = sims.detach().cpu()
    counts = [0] * num_experts
    buckets: list[list[int]] = [[] for _ in range(num_experts)]

    for neuron_idx in order:
        prefs = torch.argsort(sims_cpu[neuron_idx], descending=True).tolist()
        for e in prefs:
            if counts[e] < d_exp:
                buckets[e].append(neuron_idx)
                counts[e] += 1
                break

    expert_indices = [torch.tensor(sorted(b), dtype=torch.long, device=device) for b in buckets]

    # Measure mean intra-expert co-activation
    intra_vals: list[float] = []
    for idxs in expert_indices:
        pe = profiles[idxs]  # (d_exp, N_tok)
        c_e = torch.matmul(pe, pe.transpose(0, 1))
        if d_exp > 1:
            off_diag = (c_e.sum() - c_e.diagonal().sum()) / (d_exp * (d_exp - 1))
            intra_vals.append(float(off_diag.item()))
        else:
            intra_vals.append(1.0)
    mean_intra = float(sum(intra_vals) / max(1, len(intra_vals)))
    return expert_indices, mean_intra


class SolitonicMoEFFN(nn.Module):
    """Coherent shared SwiGLU core (`FFN_core`) + spherical-prototype routed micro-experts."""

    def __init__(
        self,
        *,
        hidden_size: int,
        shared_dim: int,
        num_experts: int,
        expert_dim: int,
        top_k: int = 2,
        router_temp: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.shared_dim = shared_dim
        self.num_experts = num_experts
        self.expert_dim = expert_dim
        self.top_k = min(top_k, num_experts) if num_experts > 0 else 0

        # Coherent FFN_core (kept 100% intact)
        self.shared_gate_proj = nn.Linear(hidden_size, shared_dim, bias=False)
        self.shared_up_proj = nn.Linear(hidden_size, shared_dim, bias=False)
        self.shared_down_proj = nn.Linear(shared_dim, hidden_size, bias=False)

        if num_experts > 0 and expert_dim > 0:
            # Stacked micro-expert weights (cleanly initialized to avoid uninitialized NaNs)
            self.experts_gate = nn.Parameter(torch.empty(num_experts, expert_dim, hidden_size))
            self.experts_up = nn.Parameter(torch.empty(num_experts, expert_dim, hidden_size))
            self.experts_down = nn.Parameter(torch.empty(num_experts, hidden_size, expert_dim))
            nn.init.normal_(self.experts_gate, mean=0.0, std=0.02)
            nn.init.normal_(self.experts_up, mean=0.0, std=0.02)
            nn.init.normal_(self.experts_down, mean=0.0, std=0.02)

            # CODIRT03-style spherical unit prototypes p_e in S^{D-1}
            self.prototypes = nn.Parameter(F.normalize(torch.randn(num_experts, hidden_size), p=2, dim=-1))
            self.log_temp = nn.Parameter(torch.tensor(math.log(max(router_temp, 1e-3))))
            self.expert_scale = nn.Parameter(torch.ones(num_experts))
        else:
            self.register_parameter("experts_gate", None)
            self.register_parameter("experts_up", None)
            self.register_parameter("experts_down", None)
            self.register_parameter("prototypes", None)
            self.register_parameter("log_temp", None)
            self.register_parameter("expert_scale", None)

    def route(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute spherical cosine routing weights and top-k expert indices.

        Args:
            x_flat: Shape ``(N, D)``.

        Returns:
            ``(topk_weights, topk_indices)`` of shapes ``(N, top_k)``.
        """
        assert self.prototypes is not None and self.log_temp is not None and self.expert_scale is not None
        x_unit = F.normalize(x_flat.float(), p=2, dim=-1, eps=1e-6)
        p_unit = F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-6)
        temp = torch.exp(self.log_temp.float()).clamp(min=0.02, max=10.0)
        logits = torch.matmul(x_unit, p_unit.transpose(0, 1)) / temp  # (N, E)

        topk_logits, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        topk_probs = torch.softmax(topk_logits, dim=-1)
        # Scale by top_k * expert_scale so sum of active expert outputs matches unrouted magnitude
        scales = self.expert_scale.float()[topk_idx]
        topk_weights = topk_probs * (float(self.top_k) * scales)
        return topk_weights, topk_idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, self.hidden_size)

        # 1. Shared coherent FFN_core (100% intact)
        y_core = self.shared_down_proj(F.silu(self.shared_gate_proj(x_flat)) * self.shared_up_proj(x_flat))

        if self.num_experts == 0 or self.expert_dim == 0 or self.top_k == 0:
            return y_core.reshape(orig_shape)

        assert (
            self.experts_gate is not None
            and self.experts_up is not None
            and self.experts_down is not None
        )

        # 2. Sparse top-k micro-expert dispatch
        topk_weights, topk_idx = self.route(x_flat)  # (N, K)
        y_routed = torch.zeros_like(y_core)

        for e in range(self.num_experts):
            # Find tokens selecting expert e across any of the top_k slots
            mask_e = topk_idx == e  # (N, K)
            if not mask_e.any():
                continue
            tok_ids, slot_ids = torch.nonzero(mask_e, as_tuple=True)
            xe = x_flat[tok_ids]  # (M, D)
            we = topk_weights[tok_ids, slot_ids].to(x_flat.dtype).unsqueeze(-1)  # (M, 1)
            ge = F.linear(xe, self.experts_gate[e])
            ue = F.linear(xe, self.experts_up[e])
            ye = F.linear(F.silu(ge) * ue, self.experts_down[e]) * we
            y_routed.index_add_(0, tok_ids, ye)

        return (y_core + y_routed).reshape(orig_shape)


def transmute_mlp_to_solitonic_moe(
    layer_weights: dict[str, torch.Tensor],
    calib_x: torch.Tensor,
    recipe: Any,
) -> tuple[SolitonicMoEFFN, dict[str, Any]]:
    """Transmute a dense Qwen3.5 SwiGLU MLP into ``SolitonicMoEFFN``.

    Steps:
      1. Measure per-neuron SwiGLU output energy ``E_j`` and activation matrix over ``calib_x``.
      2. Keep top ``d_shared`` neurons 100% intact in ``FFN_core``.
      3. Partition remaining specialized neurons into ``E`` balanced micro-experts via
         co-activation clustering (zero neurons dropped).
      4. Initialize CODIRT03 spherical unit prototypes ``p_e`` as normalized weighted centroids
         of input vectors ``x`` maximally activating each expert.
      5. Calibrate per-expert routing scale in closed form on ``calib_x``.
    """
    w_gate = layer_weights["gate_proj.weight"]
    w_up = layer_weights["up_proj.weight"]
    w_down = layer_weights["down_proj.weight"]
    d_ff, hidden_size = w_gate.shape
    device = w_gate.device
    dtype = w_gate.dtype

    shared_ratio = float(getattr(recipe, "moe_shared_ratio", 0.5))
    num_experts = int(getattr(recipe, "moe_num_experts", 8))
    top_k = int(getattr(recipe, "moe_top_k", 2))
    router_temp = float(getattr(recipe, "moe_router_temp", 0.25))

    x_2d = calib_x.reshape(-1, hidden_size).to(device=device, dtype=dtype)
    energy_j, abs_acts = compute_swiglu_neuron_stats(layer_weights, x_2d)

    # Sort descending by neuron output energy
    sorted_idx = torch.argsort(energy_j, descending=True)
    target_shared = int(round(d_ff * shared_ratio))
    rem = max(0, d_ff - target_shared)
    d_exp = rem // num_experts
    d_shared = d_ff - d_exp * num_experts

    shared_idx = sorted_idx[:d_shared]
    spec_idx = sorted_idx[d_shared:]

    total_energy = float(energy_j.sum().clamp_min(1e-12).item())
    shared_energy_frac = float(energy_j[shared_idx].sum().item() / total_energy)

    moe = SolitonicMoEFFN(
        hidden_size=hidden_size,
        shared_dim=d_shared,
        num_experts=num_experts if d_exp > 0 else 0,
        expert_dim=d_exp,
        top_k=top_k,
        router_temp=router_temp,
    ).to(device=device, dtype=dtype)

    with torch.no_grad():
        moe.shared_gate_proj.weight.copy_(w_gate[shared_idx])
        moe.shared_up_proj.weight.copy_(w_up[shared_idx])
        moe.shared_down_proj.weight.copy_(w_down[:, shared_idx])

        mean_intra_coact = 1.0
        if d_exp > 0 and num_experts > 0:
            abs_acts_spec = abs_acts[:, spec_idx]
            local_clusters, mean_intra_coact = balanced_coactivation_clustering(
                abs_acts_spec, num_experts=num_experts
            )

            x_unit = F.normalize(x_2d.float(), p=2, dim=-1, eps=1e-6)  # (N, D)
            down_col_norm2 = w_down.float().pow(2).sum(dim=0)

            assert (
                moe.experts_gate is not None
                and moe.experts_up is not None
                and moe.experts_down is not None
                and moe.prototypes is not None
                and moe.expert_scale is not None
            )

            protos: list[torch.Tensor] = []
            for e, loc_idx in enumerate(local_clusters):
                glob_idx = spec_idx[loc_idx]
                moe.experts_gate[e].copy_(w_gate[glob_idx])
                moe.experts_up[e].copy_(w_up[glob_idx])
                moe.experts_down[e].copy_(w_down[:, glob_idx])

                # Per-token output energy on expert e: sum_{j in e} a_j(x_n)^2 * ||w_down[:, j]||^2
                tok_energy_e = (abs_acts[:, glob_idx].pow(2) * down_col_norm2[glob_idx].unsqueeze(0)).sum(dim=1)
                # Emphasize tokens maximally activating expert e
                k_top = max(1, min(tok_energy_e.numel(), max(16, tok_energy_e.numel() // 4)))
                top_vals, top_pos = torch.topk(tok_energy_e, k=k_top)
                weights_e = top_vals / top_vals.sum().clamp_min(1e-12)
                centroid = torch.matmul(weights_e.unsqueeze(0), x_unit[top_pos]).squeeze(0)
                if centroid.norm() < 1e-8:
                    centroid = x_unit.mean(dim=0)
                protos.append(F.normalize(centroid, p=2, dim=0, eps=1e-8))

            moe.prototypes.copy_(torch.stack(protos, dim=0).to(dtype))

            # Closed-form global scale calibration on calib_x to minimize ||y_orig - y_moe||^2
            y_orig = swiglu_mlp_reference_forward(layer_weights, x_2d).float()
            y_core = moe.shared_down_proj(
                F.silu(moe.shared_gate_proj(x_2d)) * moe.shared_up_proj(x_2d)
            ).float()
            y_target_spec = y_orig - y_core
            y_moe_init = moe(x_2d).float() - y_core
            num = float((y_target_spec * y_moe_init).sum().item())
            den = float((y_moe_init * y_moe_init).sum().clamp_min(1e-12).item())
            opt_scale = max(0.25, min(2.0, num / den))
            moe.expert_scale.fill_(opt_scale)

        y_orig_final = swiglu_mlp_reference_forward(layer_weights, x_2d).float()
        y_moe_final = moe(x_2d).float()
        cos_y = float(
            F.cosine_similarity(
                y_orig_final.reshape(1, -1),
                y_moe_final.reshape(1, -1),
            ).item()
        )
        mse_y = float(F.mse_loss(y_moe_final, y_orig_final).item())

    metrics: dict[str, Any] = {
        "d_ff": d_ff,
        "d_shared": d_shared,
        "num_experts": num_experts if d_exp > 0 else 0,
        "d_exp": d_exp,
        "top_k": top_k,
        "shared_energy_fraction": shared_energy_frac,
        "mean_intra_coactivation": mean_intra_coact,
        "cos_y": cos_y,
        "mse_y": mse_y,
    }
    return moe, metrics
