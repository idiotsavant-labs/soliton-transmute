# SPDX-License-Identifier: Apache-2.0
"""Solitonic Vision W8A8 Quantization Reference (CPU / PyTorch).

Implements the exact mathematical pipeline for Vision Transformer (ViT) W8A8
solitonic quantization (e.g., Qwen3.5-4B `model.visual.*`):

1. **Diagonal Smooth / WUSH Isometry**:
   For activation X [M, K] and weight W [N, K]:
       D_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)
       (X * D^-1) @ (D * W^T) == X @ W^T
   Migrates persistent ViT channel outliers from activations into weights.

2. **Orthogonal Block-Hadamard & PESQ-2D Spatial Axis Separation**:
   - Standard ViT projections (`linear_fc1`, `linear_fc2`, `attn.proj`,
     `merger.linear_fc1`): local block Hadamard ``I_{K/64} (x) H_64``.
   - `attn.qkv` (`head_dim = 64`): **PESQ-2D** ``I_2 (x) H_32`` per 64-dim
     head block, strictly separating vertical H `[0:32)` and horizontal W
     `[32:64)` 2D spatial RoPE axes with **0.000000** cross-axis leakage.

3. **Boundary BF16 Shielding**:
   `patch_embed` and `merger.linear_fc2` (plus `pos_embed` and LayerNorms)
   remain in BF16 to protect pixel-boundary and LLM-interface fidelity.

4. **Symmetric Per-Token INT8 Activations & Per-Channel INT8 Weights**:
   Exact INT32 matmul + FP32 dequantization `s_x[m] * s_w[n] + bias[n]` +
   optional fused `gelu_pytorch_tanh`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn.functional as F

TransformMode = Literal["had64", "pesq2d_32", "none"]


# ---------------------------------------------------------------------------
# Orthogonal Walsh-Hadamard Matrices & Fast Transforms
# ---------------------------------------------------------------------------

def hadamard_matrix(n: int, device: Optional[torch.device] = None,
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return normalized symmetric orthogonal Walsh-Hadamard matrix H_n (n = 2^k)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([
            torch.cat([h, h], dim=1),
            torch.cat([h, -h], dim=1),
        ], dim=0)
    h = h / math.sqrt(float(n))
    return h.to(device=device, dtype=dtype)


def fwht_last_dim(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply normalized block-diagonal FWHT I_{D/B} (x) H_B along the last dim."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % block_size != 0:
        raise ValueError(f"Last dim {d} not divisible by block_size {block_size}")
    y = x.to(torch.float32).reshape(-1, d // block_size, block_size)
    step = 1
    while step < block_size:
        y = y.reshape(-1, block_size // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        step *= 2
    y = y.reshape(orig_shape) * (1.0 / math.sqrt(float(block_size)))
    return y


def apply_hadamard_64(x: torch.Tensor) -> torch.Tensor:
    """Apply local block Hadamard I_{K/64} (x) H_64 along the last dimension."""
    return fwht_last_dim(x, 64)


def apply_pesq2d_32(x: torch.Tensor) -> torch.Tensor:
    """Apply PESQ-2D I_2 (x) H_32 per 64-dim head block along the last dimension.

    For each 64-dim head chunk:
      - Vertical spatial RoPE axis H = [0:32) is transformed by H_32
      - Horizontal spatial RoPE axis W = [32:64) is transformed by H_32
    Strictly 0.000000 cross-axis leakage between H and W.
    """
    if x.shape[-1] % 64 != 0:
        raise ValueError(f"PESQ-2D requires last dim divisible by 64, got {x.shape[-1]}")
    return fwht_last_dim(x, 32)


def apply_vision_transform(x: torch.Tensor, mode: TransformMode) -> torch.Tensor:
    if mode == "had64":
        return apply_hadamard_64(x)
    if mode == "pesq2d_32":
        return apply_pesq2d_32(x)
    if mode == "none":
        return x.to(torch.float32)
    raise ValueError(f"Unknown transform mode: {mode}")


def gelu_pytorch_tanh(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch tanh-approximated GELU used by Qwen3.5 ViT."""
    return F.gelu(x, approximate="tanh")


# ---------------------------------------------------------------------------
# Boundary Shielding & Layer Policy
# ---------------------------------------------------------------------------

def is_boundary_shielded(layer_name: str) -> bool:
    """Return True if a ViT layer must stay in BF16 (boundary shielding)."""
    name = layer_name.lower()
    if "patch_embed" in name:
        return True
    if "merger.linear_fc2" in name:
        return True
    if "pos_embed" in name or ".norm" in name or name.endswith("norm"):
        return True
    return False


def select_vision_transform_mode(layer_name: str) -> TransformMode:
    """Select orthogonal transform for a ViT linear layer."""
    if is_boundary_shielded(layer_name):
        return "none"
    name = layer_name.lower()
    if "attn.qkv" in name:
        return "pesq2d_32"
    return "had64"


# ---------------------------------------------------------------------------
# Smooth / WUSH Diagonal Isometry & Symmetric INT8 Quantization
# ---------------------------------------------------------------------------

def compute_smooth_scales(
    x_calib: torch.Tensor,
    weight: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-5,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> torch.Tensor:
    """Compute SmoothQuant / WUSH diagonal isometry vector D [K].

    D_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)
    Satisfies (X * D^-1) @ (D * W^T) == X @ W^T.
    """
    x_f = x_calib.to(torch.float32).reshape(-1, x_calib.shape[-1])
    w_f = weight.to(torch.float32)
    if x_f.shape[1] != w_f.shape[1]:
        raise ValueError(f"Channel mismatch: X has K={x_f.shape[1]}, W has K={w_f.shape[1]}")
    act_max = x_f.abs().amax(dim=0).clamp(min=eps)
    w_max = w_f.abs().amax(dim=0).clamp(min=eps)
    scales = (act_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=min_scale, max=max_scale)
    return scales


def quantize_per_token_i8(x: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token (per-row) INT8 quantization of X [..., K]."""
    x_f = x.to(torch.float32)
    row_max = x_f.abs().amax(dim=-1)
    scale = (row_max / 127.0).clamp(min=eps)
    q = torch.round(x_f / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def quantize_per_channel_i8(w: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel (per-row) INT8 quantization of W [N, K]."""
    w_f = w.to(torch.float32)
    ch_max = w_f.abs().amax(dim=1)
    scale = (ch_max / 127.0).clamp(min=eps)
    q = torch.round(w_f / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


@dataclass
class SolitonVisionW8A8Weight:
    """Quantized Solitonic Vision W8A8 linear layer parameters."""
    w_q: torch.Tensor            # [N, K] int8 (after smooth * D and orthogonal transform)
    w_scale: torch.Tensor        # [N] float32 per-channel dequant scale
    smooth_inv: torch.Tensor     # [K] float32 (= D^-1 applied to X before transform)
    bias: Optional[torch.Tensor] # [N] float32 or None
    mode: TransformMode          # "had64" | "pesq2d_32" | "none"
    fused_gelu: bool = False


def pack_vision_w8a8_weight(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    x_calib: Optional[torch.Tensor] = None,
    mode: TransformMode = "had64",
    alpha: float = 0.5,
    fused_gelu: bool = False,
) -> SolitonVisionW8A8Weight:
    """Apply Smooth/WUSH isometry D + orthogonal transform + per-channel INT8 quant."""
    w_f = weight.to(torch.float32)
    k = w_f.shape[1]
    if x_calib is not None:
        d = compute_smooth_scales(x_calib, w_f, alpha=alpha)
    else:
        d = torch.ones(k, dtype=torch.float32, device=w_f.device)
    w_smooth = w_f * d.unsqueeze(0)
    w_rot = apply_vision_transform(w_smooth, mode)
    w_q, w_scale = quantize_per_channel_i8(w_rot)
    b_f = bias.to(torch.float32) if bias is not None else None
    return SolitonVisionW8A8Weight(
        w_q=w_q,
        w_scale=w_scale,
        smooth_inv=(1.0 / d).to(torch.float32),
        bias=b_f,
        mode=mode,
        fused_gelu=fused_gelu,
    )


def vision_w8a8_linear_ref(
    x: torch.Tensor,
    packed: SolitonVisionW8A8Weight,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference for Solitonic Vision W8A8 Linear."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.to(torch.float32).reshape(-1, k)
    x_smooth = x_2d * packed.smooth_inv.unsqueeze(0)
    x_rot = apply_vision_transform(x_smooth, packed.mode)
    x_q, x_scale = quantize_per_token_i8(x_rot)

    # Exact INT32 accumulation matching Tensor Core mma.sync.m16n8k32.s32.s8.s8.s32
    acc_i32 = torch.matmul(x_q.to(torch.int32), packed.w_q.to(torch.int32).t())
    y = acc_i32.to(torch.float32) * (x_scale.unsqueeze(1) * packed.w_scale.unsqueeze(0))
    if packed.bias is not None:
        y = y + packed.bias.unsqueeze(0)
    if packed.fused_gelu:
        y = gelu_pytorch_tanh(y)
    return y.reshape(*orig_shape[:-1], packed.w_q.shape[0])


def naive_w8a8_linear_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    fused_gelu: bool = False,
) -> torch.Tensor:
    """Naive W8A8 baseline (no Smooth/WUSH, no Hadamard/PESQ-2D)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.to(torch.float32).reshape(-1, k)
    x_q, x_scale = quantize_per_token_i8(x_2d)
    w_q, w_scale = quantize_per_channel_i8(weight.to(torch.float32))
    acc_i32 = torch.matmul(x_q.to(torch.int32), w_q.to(torch.int32).t())
    y = acc_i32.to(torch.float32) * (x_scale.unsqueeze(1) * w_scale.unsqueeze(0))
    if bias is not None:
        y = y + bias.to(torch.float32).unsqueeze(0)
    if fused_gelu:
        y = gelu_pytorch_tanh(y)
    return y.reshape(*orig_shape[:-1], weight.shape[0])


# ---------------------------------------------------------------------------
# Quality & Memory Metrics
# ---------------------------------------------------------------------------

def compute_snr_db(ref: torch.Tensor, approx: torch.Tensor, eps: float = 1e-12) -> float:
    """Signal-to-Noise Ratio in dB: 10 * log10(||ref||^2 / ||ref - approx||^2)."""
    r = ref.to(torch.float64).reshape(-1)
    a = approx.to(torch.float64).reshape(-1)
    sig = torch.sum(r * r).item()
    noise = torch.sum((r - a) * (r - a)).item()
    return 10.0 * math.log10((sig + eps) / (noise + eps))


def compute_cosine_sim(ref: torch.Tensor, approx: torch.Tensor, eps: float = 1e-12) -> float:
    """Cosine similarity between flattened reference and approximation."""
    r = ref.to(torch.float64).reshape(-1)
    a = approx.to(torch.float64).reshape(-1)
    num = torch.dot(r, a).item()
    den = math.sqrt(torch.dot(r, r).item() * torch.dot(a, a).item()) + eps
    return num / den


def estimate_vit_vram_bytes(
    tensor_shapes: Dict[str, Tuple[int, ...]],
) -> Dict[str, float]:
    """Compute exact BF16 vs Solitonic W8A8 (with boundary BF16 shielding) VRAM in bytes and MB."""
    bf16_bytes = 0
    w8a8_bytes = 0
    quantized_params = 0
    shielded_params = 0

    for name, shape in tensor_shapes.items():
        numel = 1
        for dim in shape:
            numel *= dim
        bf16_bytes += numel * 2  # BF16 = 2 B/param

        is_2d_weight = name.endswith(".weight") and len(shape) == 2
        if is_2d_weight and not is_boundary_shielded(name):
            n_out, k_in = shape
            # INT8 weights (1 B) + FP32 w_scale (4 B * N) + FP32 smooth_inv (4 B * K)
            w8a8_bytes += numel * 1 + n_out * 4 + k_in * 4
            quantized_params += numel
        else:
            w8a8_bytes += numel * 2
            shielded_params += numel

    return {
        "bf16_bytes": float(bf16_bytes),
        "w8a8_bytes": float(w8a8_bytes),
        "bf16_mb": bf16_bytes / (1024.0 * 1024.0),
        "w8a8_mb": w8a8_bytes / (1024.0 * 1024.0),
        "savings_mb": (bf16_bytes - w8a8_bytes) / (1024.0 * 1024.0),
        "compression_ratio": bf16_bytes / max(w8a8_bytes, 1),
        "quantized_params": float(quantized_params),
        "shielded_params": float(shielded_params),
    }
