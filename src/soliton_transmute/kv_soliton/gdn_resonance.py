"""System #4: Cross-Fiber Resonance Score (GDN -> Full Attention).

Extracts a bounded, prefix-caching-invariant salience score ``r_{j,g}^{(l)} in [0, 1]``
for every token ``j`` and Full-Attention KV head ``g in {0..H_kv-1}`` directly from
the three preceding Gated DeltaNet (GDN) layers ``l-3, l-2, l-1`` (``H_V = 48 -> H_kv = 4``).

Mathematical corrections enforced from the technical audit:
  1. **Zero-norm singularity immunity**: replaces the unstable naive ratio
     ``||delta|| / (||v|| + eps)`` (which explodes to ``> 10^4`` on silent heads
     where ``||v|| ~ 1e-5`` and ``||v_pred|| ~ 1.0``) with the strictly bounded
     symmetric triangular norm:
         ``Delta_hat = ||v - v_pred||_2 / (||v||_2 + ||v_pred||_2 + eps) in [0, 1]``.
  2. **Per-head product before group reduction**: computes
     ``beta_tilde * Delta_hat`` and erase pressure ``max(0, -log(alpha) - mu_D)``
     per GDN head ``h in {0..47}`` BEFORE reducing across the ``H_V / H_kv = 12``
     heads assigned to each FA KV head ``g``, preventing decoupled false positives.
  3. **Direct WY chunk extraction**: recovers ``delta = u_chunk / max(beta, beta_min)``
     and ``v_pred = v - delta`` directly from the inverse-free WY chunk innovation
     ``u_chunk = u_new - w_wy @ S_prev == beta * delta`` with zero extra sequential
     loops, achieving parity with token-by-token ``T = 1`` recurrent execution.
  4. **Strict causality / prefix-caching invariance**: uses fixed (or strictly causal)
     erase baselines ``mu_D`` so ``r_{j,g}^{(l)}`` depends exclusively on tokens
     ``0..j`` and is 100% independent of any future query suffix.
  5. **Zero persistent KV overhead**: uses only an ephemeral FP16 buffer of shape
     ``[B, T, H_kv]`` (``8 B/tok`` for ``H_kv = 4``) recycled at every FA station.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ResonanceConfig:
    """Configuration for System #4 Cross-Fiber Resonance scoring."""

    num_gdn_v_heads: int = 48
    num_fa_kv_heads: int = 4
    num_gdn_layers_per_station: int = 3
    gamma_delta: float = 0.0
    gamma_beta: float = 1.0
    gamma_erase: float = 0.25
    beta_norm: float = 1.0
    tau_erase: float = 1.0
    beta_min: float = 1e-4
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_gdn_v_heads <= 0 or self.num_fa_kv_heads <= 0:
            raise ValueError("Head counts must be positive.")
        if self.num_gdn_v_heads % self.num_fa_kv_heads != 0:
            raise ValueError(
                f"num_gdn_v_heads ({self.num_gdn_v_heads}) must be divisible by "
                f"num_fa_kv_heads ({self.num_fa_kv_heads})."
            )
        if self.beta_norm <= 0.0 or self.tau_erase <= 0.0:
            raise ValueError("beta_norm and tau_erase must be strictly positive.")


def symmetric_triangular_innovation(
    v: torch.Tensor,
    v_pred: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute bounded symmetric triangular innovation ``Delta_hat in [0, 1]``.

    By the triangle inequality ``||v - v_pred||_2 <= ||v||_2 + ||v_pred||_2``,
    the ratio:
        ``Delta_hat = ||v - v_pred||_2 / (||v||_2 + ||v_pred||_2 + eps)``
    is strictly bounded in ``[0, 1]`` and immune to ``||v|| -> 0`` singularities.

    Args:
        v: Target value tensor of shape ``(..., d_v)``.
        v_pred: Recurrent state prediction ``alpha * S_{t-1} k_t`` of shape ``(..., d_v)``.
        eps: Numerical floor in denominator.

    Returns:
        Tensor of shape ``(...)`` in FP32 with values in ``[0, 1]``.
    """
    vf = v.float()
    vpf = v_pred.float()
    delta_norm = torch.linalg.vector_norm(vf - vpf, ord=2, dim=-1)
    denom = torch.linalg.vector_norm(vf, ord=2, dim=-1) + torch.linalg.vector_norm(vpf, ord=2, dim=-1) + eps
    return (delta_norm / denom).clamp(0.0, 1.0)


def _erase_rate_from_alpha_or_g(
    *,
    alpha: torch.Tensor | None,
    g_bulk: torch.Tensor | None,
    ref_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    """Return non-negative erase rate ``-log(alpha) == -g_bulk >= 0`` in FP32."""
    if g_bulk is not None:
        return (-g_bulk.float()).clamp_min(0.0)
    if alpha is not None:
        return (-torch.log(alpha.float().clamp_min(1e-12))).clamp_min(0.0)
    return torch.zeros(ref_shape, dtype=torch.float32, device=device)


class CrossFiberResonanceScorer(nn.Module):
    """System #4 scorer extracting bounded ``[0, 1]`` salience from GDN WY chunks or steps.

    Supports both:
      - Chunked prefill extraction from WY solver outputs ``u_chunk = beta * delta``
        (or explicit ``v_pred``), shape ``(B, H_V, C, d_v)``.
      - Single-token recurrent decode steps ``T = 1``, shape ``(B, H_V, d_v)``.

    The reduction from ``H_V = 48`` GDN value heads to ``H_kv = 4`` FA KV heads is
    performed strictly *after* computing the per-head weighted product
    ``beta_tilde * Delta_hat`` and erase pressure ``tanh(max(0, -log(alpha) - mu_D) / tau_D)``.
    """

    def __init__(
        self,
        num_gdn_v_heads: int = 48,
        num_fa_kv_heads: int = 4,
        *,
        gamma_delta: float = 0.0,
        gamma_beta: float = 1.0,
        gamma_erase: float = 0.25,
        beta_norm: float = 1.0,
        tau_erase: float = 1.0,
        beta_min: float = 1e-4,
        eps: float = 1e-6,
        mu_d: float | torch.Tensor = 0.0,
    ) -> None:
        super().__init__()
        self.cfg = ResonanceConfig(
            num_gdn_v_heads=num_gdn_v_heads,
            num_fa_kv_heads=num_fa_kv_heads,
            gamma_delta=gamma_delta,
            gamma_beta=gamma_beta,
            gamma_erase=gamma_erase,
            beta_norm=beta_norm,
            tau_erase=tau_erase,
            beta_min=beta_min,
            eps=eps,
        )
        self.num_gdn_v_heads = num_gdn_v_heads
        self.num_fa_kv_heads = num_fa_kv_heads
        self.group_size = num_gdn_v_heads // num_fa_kv_heads
        self.gamma_delta = float(gamma_delta)
        self.gamma_beta = float(gamma_beta)
        self.gamma_erase = float(gamma_erase)
        self.beta_norm = float(beta_norm)
        self.tau_erase = float(tau_erase)
        self.beta_min = float(beta_min)
        self.eps = float(eps)

        if isinstance(mu_d, torch.Tensor):
            mu_buf = mu_d.detach().float().clone()
            if mu_buf.ndim == 0:
                mu_buf = mu_buf.expand(num_gdn_v_heads).clone()
            elif mu_buf.shape != (num_gdn_v_heads,):
                raise ValueError(f"mu_d tensor must have shape ({num_gdn_v_heads},), got {tuple(mu_buf.shape)}")
        else:
            mu_buf = torch.full((num_gdn_v_heads,), float(mu_d), dtype=torch.float32)
        self.register_buffer("mu_d", mu_buf)

    def _resolve_mu_d(
        self,
        mu_d: float | torch.Tensor | None,
        *,
        ndim: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Broadcast per-head erase baseline ``mu_D`` to ``(1, H_V)`` or ``(1, H_V, 1)``."""
        if mu_d is None:
            base = self.mu_d.to(device=device, dtype=torch.float32)
        elif isinstance(mu_d, torch.Tensor):
            base = mu_d.to(device=device, dtype=torch.float32)
        else:
            base = torch.tensor(float(mu_d), device=device, dtype=torch.float32)

        if base.ndim == 0:
            return base
        if base.ndim == 1:
            if ndim == 2:  # (B, H_V)
                return base.view(1, -1)
            return base.view(1, -1, 1)  # (B, H_V, C)
        return base

    def _score_per_head(
        self,
        v: torch.Tensor,
        v_pred: torch.Tensor,
        beta: torch.Tensor,
        erase_rate: torch.Tensor,
        mu_d: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute bounded per-head resonance score in ``[0, 1]`` before group reduction."""
        delta_hat = symmetric_triangular_innovation(v, v_pred, eps=self.eps)
        beta_tilde = (beta.float() / self.beta_norm).clamp(0.0, 1.0)

        mu = self._resolve_mu_d(mu_d, ndim=erase_rate.ndim, device=erase_rate.device)
        erase_excess = (erase_rate - mu).clamp_min(0.0)
        erase_hat = torch.tanh(erase_excess / self.tau_erase)

        head_score = (
            self.gamma_delta * delta_hat
            + self.gamma_beta * (beta_tilde * delta_hat)
            + self.gamma_erase * erase_hat
        )
        return head_score.clamp(0.0, 1.0)

    def _recover_v_pred(
        self,
        v: torch.Tensor,
        v_pred: torch.Tensor | None,
        beta: torch.Tensor,
        u_chunk: torch.Tensor | None,
    ) -> torch.Tensor:
        """Obtain ``v_pred`` directly or invert WY innovation ``u_chunk = beta * (v - v_pred)``."""
        if v_pred is not None:
            return v_pred
        if u_chunk is None:
            raise ValueError("Either v_pred or u_chunk must be provided.")
        bf = beta.float().clamp_min(self.beta_min).unsqueeze(-1)
        delta = u_chunk.float() / bf
        return v.float() - delta

    def compute_wy_chunk_resonance(
        self,
        v: torch.Tensor,
        v_pred: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        alpha: torch.Tensor | None = None,
        *,
        u_chunk: torch.Tensor | None = None,
        g_bulk: torch.Tensor | None = None,
        mu_d: float | torch.Tensor | None = None,
        return_per_head: bool = False,
        return_scalar_per_token: bool = False,
        output_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Extract Cross-Fiber Resonance scores for a prefill chunk ``(B, H_V, C, d_v)``.

        Can be invoked either with explicit ``v_pred`` or directly with the WY chunk
        innovation ``u_chunk = beta * (v - v_pred)``.

        Args:
            v: Value chunk of shape ``(B, H_V, C, d_v)``.
            v_pred: Optional predicted value chunk ``(B, H_V, C, d_v)``.
            beta: Step size ``(B, H_V, C)`` in ``(0, 2)``.
            alpha: Optional retention factor ``(B, H_V, C)`` in ``(0, 1]`` (``exp(g_bulk)``).
            u_chunk: Optional WY innovation ``(B, H_V, C, d_v)`` used when ``v_pred`` is ``None``.
            g_bulk: Optional log-decay ``(B, H_V, C) <= 0`` (preferred over ``alpha`` if both exist).
            mu_d: Optional causal/fixed erase baseline per GDN head (overrides ``self.mu_d``).
            return_per_head: If ``True``, returns a dict including per-GDN-head scores ``(B, H_V, C)``.
            return_scalar_per_token: If ``True``, returns a dict including scalar token score ``(B, C)``.
            output_dtype: Dtype of the grouped ``[B, C, H_kv]`` output (default ``torch.float16``,
                corresponding to ``8 B/tok`` for ``H_kv = 4``).

        Returns:
            Grouped resonance scores ``(B, C, H_kv)`` in ``[0, 1]`` (or a dict if
            ``return_per_head`` or ``return_scalar_per_token`` is ``True``).
        """
        if v.ndim != 4:
            raise ValueError(f"Expected v of shape (B, H_V, C, d_v), got {tuple(v.shape)}")
        if beta is None:
            raise ValueError("beta tensor of shape (B, H_V, C) is required.")
        b, hv, clen, _ = v.shape
        if hv != self.num_gdn_v_heads:
            raise ValueError(f"Expected H_V={self.num_gdn_v_heads}, got {hv}")

        v_pred_eff = self._recover_v_pred(v, v_pred, beta, u_chunk)
        erase_rate = _erase_rate_from_alpha_or_g(
            alpha=alpha,
            g_bulk=g_bulk,
            ref_shape=beta.shape,
            device=v.device,
        )
        head_score = self._score_per_head(v, v_pred_eff, beta, erase_rate, mu_d=mu_d)  # (B, H_V, C)

        # Reduce H_V -> H_kv strictly AFTER per-head nonlinearities & products
        grouped = (
            head_score.view(b, self.num_fa_kv_heads, self.group_size, clen)
            .mean(dim=2)
            .transpose(1, 2)
            .clamp(0.0, 1.0)
        )  # (B, C, H_kv)
        grouped_out = grouped.to(dtype=output_dtype)

        if not return_per_head and not return_scalar_per_token:
            return grouped_out

        result: dict[str, torch.Tensor] = {"grouped": grouped_out}
        if return_per_head:
            result["per_head"] = head_score
        if return_scalar_per_token:
            result["scalar"] = grouped.mean(dim=-1).to(dtype=output_dtype)
        return result

    def compute_step_resonance(
        self,
        v: torch.Tensor,
        v_pred: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        alpha: torch.Tensor | None = None,
        *,
        u_step: torch.Tensor | None = None,
        g_bulk: torch.Tensor | None = None,
        mu_d: float | torch.Tensor | None = None,
        return_per_head: bool = False,
        return_scalar_per_token: bool = False,
        output_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Extract Cross-Fiber Resonance scores for a single recurrent decode step ``T = 1``.

        Args:
            v: Value tensor of shape ``(B, H_V, d_v)`` (or ``(H_V, d_v)``).
            v_pred: Optional state prediction ``alpha * S_{t-1} k_t`` of same shape as ``v``.
            beta: Step size ``(B, H_V)`` (or ``(H_V,)``).
            alpha: Optional retention factor ``(B, H_V)`` (or ``(H_V,)``).
            u_step: Optional innovation ``beta * (v - v_pred)`` when ``v_pred`` is ``None``.
            g_bulk: Optional log-decay ``<= 0`` of same shape as ``beta``.
            mu_d: Optional erase baseline per GDN head.
            return_per_head: If ``True``, include ``per_head`` in returned dict.
            return_scalar_per_token: If ``True``, include ``scalar`` in returned dict.
            output_dtype: Output dtype (default ``torch.float16``).

        Returns:
            Grouped scores of shape ``(B, H_kv)`` (or ``(H_kv,)`` if unbatched input),
            or a dict if auxiliary outputs were requested.
        """
        if beta is None:
            raise ValueError("beta tensor is required.")
        unbatched = v.ndim == 2
        if unbatched:
            v_4d = v.unsqueeze(0).unsqueeze(2)
            vp_4d = v_pred.unsqueeze(0).unsqueeze(2) if v_pred is not None else None
            u_4d = u_step.unsqueeze(0).unsqueeze(2) if u_step is not None else None
            b_3d = beta.unsqueeze(0).unsqueeze(2)
            a_3d = alpha.unsqueeze(0).unsqueeze(2) if alpha is not None else None
            g_3d = g_bulk.unsqueeze(0).unsqueeze(2) if g_bulk is not None else None
        elif v.ndim == 3:
            v_4d = v.unsqueeze(2)
            vp_4d = v_pred.unsqueeze(2) if v_pred is not None else None
            u_4d = u_step.unsqueeze(2) if u_step is not None else None
            b_3d = beta.unsqueeze(2)
            a_3d = alpha.unsqueeze(2) if alpha is not None else None
            g_3d = g_bulk.unsqueeze(2) if g_bulk is not None else None
        else:
            raise ValueError(f"Expected v of shape (B, H_V, d_v) or (H_V, d_v), got {tuple(v.shape)}")

        res = self.compute_wy_chunk_resonance(
            v=v_4d,
            v_pred=vp_4d,
            beta=b_3d,
            alpha=a_3d,
            u_chunk=u_4d,
            g_bulk=g_3d,
            mu_d=mu_d,
            return_per_head=return_per_head,
            return_scalar_per_token=return_scalar_per_token,
            output_dtype=output_dtype,
        )

        if isinstance(res, torch.Tensor):
            squeezed = res.squeeze(1)  # (B, H_kv)
            return squeezed.squeeze(0) if unbatched else squeezed

        out: dict[str, torch.Tensor] = {}
        g_sq = res["grouped"].squeeze(1)
        out["grouped"] = g_sq.squeeze(0) if unbatched else g_sq
        if "per_head" in res:
            ph_sq = res["per_head"].squeeze(2)
            out["per_head"] = ph_sq.squeeze(0) if unbatched else ph_sq
        if "scalar" in res:
            sc_sq = res["scalar"].squeeze(1)
            out["scalar"] = sc_sq.squeeze(0) if unbatched else sc_sq
        return out


class CrossFiberStationAggregator:
    """Ephemeral 3-layer GDN aggregator feeding one Full-Attention station ``l``.

    Combines signals from GDN layers ``l-3, l-2, l-1`` into a single streaming
    score ``r_{j,g}^{(l)} in [0, 1]`` using an ephemeral FP16 buffer of
    ``2 * H_kv = 8 B/tok`` (for ``H_kv = 4``), completely recycled after station ``l``
    so persistent KV memory overhead is identically ``0 B``.
    """

    def __init__(
        self,
        num_gdn_layers: int = 3,
        num_fa_kv_heads: int = 4,
        *,
        layer_weights: Sequence[float] | None = None,
        buffer_dtype: torch.dtype = torch.float16,
    ) -> None:
        if num_gdn_layers <= 0:
            raise ValueError("num_gdn_layers must be positive.")
        if layer_weights is not None:
            if len(layer_weights) != num_gdn_layers:
                raise ValueError(
                    f"layer_weights length ({len(layer_weights)}) must match num_gdn_layers ({num_gdn_layers})."
                )
            w_sum = sum(float(w) for w in layer_weights)
            if w_sum <= 0.0:
                raise ValueError("Sum of layer_weights must be positive.")
            self.layer_weights = tuple(float(w) / w_sum for w in layer_weights)
        else:
            self.layer_weights = tuple(1.0 / num_gdn_layers for _ in range(num_gdn_layers))

        self.num_gdn_layers = num_gdn_layers
        self.num_fa_kv_heads = num_fa_kv_heads
        self.buffer_dtype = buffer_dtype

        self._ephemeral_buf: torch.Tensor | None = None
        self._weight_sum: float = 0.0
        self._layers_accumulated: int = 0

    def reset(self) -> None:
        """Release/clear the ephemeral station buffer after FA station ``l`` consumes it."""
        self._ephemeral_buf = None
        self._weight_sum = 0.0
        self._layers_accumulated = 0

    @property
    def layers_accumulated(self) -> int:
        return self._layers_accumulated

    def ephemeral_bytes(self) -> int:
        """Current live bytes held by the ephemeral buffer (``8 B/tok`` for ``H_kv = 4`` FP16)."""
        if self._ephemeral_buf is None:
            return 0
        return int(self._ephemeral_buf.numel() * self._ephemeral_buf.element_size())

    def bytes_per_token(self) -> int:
        """Theoretical ephemeral footprint per token (``H_kv * sizeof(buffer_dtype)``)."""
        elem_size = torch.tensor((), dtype=self.buffer_dtype).element_size()
        return self.num_fa_kv_heads * elem_size

    def accumulate_layer(
        self,
        layer_score: torch.Tensor,
        *,
        layer_offset: int | None = None,
    ) -> None:
        """Accumulate one GDN layer's score ``(..., H_kv)`` into the ephemeral FP16 buffer.

        Args:
            layer_score: Grouped resonance score from one GDN layer of shape
                ``(B, T, H_kv)`` (prefill) or ``(B, H_kv)`` / ``(H_kv,)`` (decode step).
            layer_offset: Index in ``0 .. num_gdn_layers - 1`` (defaults to sequential count).
        """
        if layer_score.shape[-1] != self.num_fa_kv_heads:
            raise ValueError(
                f"Expected last dim H_kv={self.num_fa_kv_heads}, got {layer_score.shape[-1]}"
            )
        idx = self._layers_accumulated if layer_offset is None else int(layer_offset)
        if not (0 <= idx < self.num_gdn_layers):
            raise ValueError(f"layer_offset {idx} out of range [0, {self.num_gdn_layers - 1}]")
        w = self.layer_weights[idx]

        contrib = (layer_score.float() * w).to(dtype=self.buffer_dtype)
        if self._ephemeral_buf is None:
            self._ephemeral_buf = contrib.clone()
        else:
            if self._ephemeral_buf.shape != contrib.shape:
                raise ValueError(
                    f"Shape mismatch in station aggregator: buffer {tuple(self._ephemeral_buf.shape)} "
                    f"vs incoming {tuple(contrib.shape)}"
                )
            self._ephemeral_buf = (self._ephemeral_buf.float() + contrib.float()).to(dtype=self.buffer_dtype)
        self._weight_sum += w
        self._layers_accumulated += 1

    def finalize(
        self,
        *,
        reset_after: bool = True,
        output_dtype: torch.dtype = torch.float32,
        return_scalar_per_token: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Finalize station score ``r_{j,g}^{(l)} in [0, 1]`` and optionally recycle buffer."""
        if self._ephemeral_buf is None or self._weight_sum <= 0.0:
            raise RuntimeError("No GDN layers accumulated before finalize().")

        norm_score = (self._ephemeral_buf.float() / self._weight_sum).clamp(0.0, 1.0)
        out = norm_score.to(dtype=output_dtype)
        if reset_after:
            self.reset()
        if return_scalar_per_token:
            return out, norm_score.mean(dim=-1).to(dtype=output_dtype)
        return out

    def aggregate_triplet(
        self,
        layer_scores: Sequence[torch.Tensor],
        *,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """One-shot functional aggregation of ``[score_{l-3}, score_{l-2}, score_{l-1}]``."""
        self.reset()
        for idx, score in enumerate(layer_scores):
            self.accumulate_layer(score, layer_offset=idx)
        res = self.finalize(reset_after=True, output_dtype=output_dtype)
        assert isinstance(res, torch.Tensor)
        return res


def wy_chunk_gdn_with_resonance(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_bulk: torch.Tensor,
    beta: torch.Tensor,
    scorer: CrossFiberResonanceScorer,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse-free causal relative WY chunked GDN rule with zero-overhead System #4 hook.

    Mirrors ``soliton_transmute.operators.solitonic_gdn.inverse_free_bbp_wy_chunk_rule``
    (isotropic bulk decay path, strictly causal ``exp(G_i - G_j) in (0, 1]``) and extracts
    ``r_{j,g}`` directly from ``u_chunk = u_new - w_wy @ state == beta * delta`` inside
    each chunk loop without any extra sequential pass.

    Args:
        q: L2-normalized, scaled queries ``(B, H_V, T, d_k)``.
        k: L2-normalized keys ``(B, H_V, T, d_k)``.
        v: Values ``(B, H_V, T, d_v)``.
        g_bulk: Log-decay ``<= 0``, shape ``(B, H_V, T)``.
        beta: Step size in ``(0, 2)``, shape ``(B, H_V, T)``.
        scorer: ``CrossFiberResonanceScorer`` instance.
        chunk_size: WY chunk length ``BT`` (default 64).
        initial_state: Optional initial recurrent state ``(B, H_V, d_k, d_v)``.
        output_dtype: Dtype of returned resonance tensor ``(B, T, H_kv)``.

    Returns:
        ``(output, final_state, resonance)`` with shapes:
        - ``output``: ``(B, H_V, T, d_v)`` FP32
        - ``final_state``: ``(B, H_V, d_k, d_v)`` FP32
        - ``resonance``: ``(B, T, H_kv)`` in ``[0, 1]``
    """
    b, hv, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    device = k.device

    qf, kf, vf = q.float(), k.float(), v.float()
    gb, bf = g_bulk.float(), beta.float()

    state = (
        torch.zeros((b, hv, d_k, d_v), dtype=torch.float32, device=device)
        if initial_state is None
        else initial_state.float().clone()
    )

    outputs: list[torch.Tensor] = []
    resonances: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        clen = end - start

        qc = qf[:, :, start:end, :]
        kc = kf[:, :, start:end, :]
        vc = vf[:, :, start:end, :]
        gbc = gb[:, :, start:end]
        bc = bf[:, :, start:end]

        cum_gb = torch.cumsum(gbc, dim=-1)
        rel_gb = cum_gb.unsqueeze(-1) - cum_gb.unsqueeze(-2)
        triu_mask = torch.ones((clen, clen), dtype=torch.bool, device=device).triu(1)
        tril_strict = torch.ones((clen, clen), dtype=torch.bool, device=device).triu(0)
        exp_rel_gb = torch.exp(rel_gb.masked_fill(triu_mask, float("-inf")))

        kk_decayed = torch.matmul(kc, kc.transpose(-1, -2)) * exp_rel_gb
        intra_attn = torch.matmul(qc, kc.transpose(-1, -2)) * exp_rel_gb

        k_beta_dec = (kc * bc.unsqueeze(-1)) * torch.exp(cum_gb).unsqueeze(-1)
        q_dec = qc * torch.exp(cum_gb).unsqueeze(-1)
        k_to_end = kc * torch.exp(cum_gb[:, :, -1:] - cum_gb).unsqueeze(-1)

        l_mat = (bc.unsqueeze(-1) * kk_decayed).masked_fill(tril_strict, 0.0)
        ut_sys = torch.eye(clen, dtype=torch.float32, device=device) + l_mat

        rhs = torch.cat([vc * bc.unsqueeze(-1), k_beta_dec], dim=-1)
        sol = torch.linalg.solve_triangular(ut_sys, rhs, upper=False, unitriangular=True)
        u_new = sol[..., :d_v]
        w_wy = sol[..., d_v:]

        # Exact WY innovation u_chunk[j] == beta_j * (v_j - alpha_j * S_{j-1} k_j)
        u_chunk = u_new - torch.matmul(w_wy, state)

        # Direct System #4 hook (zero extra sequential steps, 100% causal)
        res_chunk = scorer.compute_wy_chunk_resonance(
            v=vc,
            v_pred=None,
            beta=bc,
            alpha=None,
            u_chunk=u_chunk,
            g_bulk=gbc,
            output_dtype=output_dtype,
        )
        assert isinstance(res_chunk, torch.Tensor)
        resonances.append(res_chunk)

        o_chunk = torch.matmul(q_dec, state) + torch.matmul(intra_attn, u_chunk)
        outputs.append(o_chunk)

        state = state * torch.exp(cum_gb[:, :, -1])[..., None, None] + torch.matmul(
            k_to_end.transpose(-1, -2), u_chunk
        )

    out = torch.cat(outputs, dim=2) if outputs else torch.empty((b, hv, 0, d_v), device=device)
    res_all = (
        torch.cat(resonances, dim=1)
        if resonances
        else torch.empty((b, 0, scorer.num_fa_kv_heads), dtype=output_dtype, device=device)
    )
    return out, state, res_all


__all__ = [
    "ResonanceConfig",
    "CrossFiberResonanceScorer",
    "CrossFiberStationAggregator",
    "symmetric_triangular_innovation",
    "wy_chunk_gdn_with_resonance",
]
