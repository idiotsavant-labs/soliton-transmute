# SPDX-License-Identifier: Apache-2.0
"""CPU verification suite for Solitonic Vision W8A8 quantization.

Tests:
1. Exact orthogonality of H_64 and PESQ-2D (I_2 (x) H_32) (< 1e-6).
2. Zero (0.000000) W -> H cross-axis leakage under +100.0 outlier in W axis.
3. Diagonal Smooth/WUSH isometry exactness: (X * D^-1)(D * W^T) == X W^T.
4. Boundary BF16 shielding policy (`patch_embed`, `merger.linear_fc2`).
5. Exact SNR (dB) gain of Solitonic W8A8 vs Naive INT8 on outlier-heavy ViT activations.
6. Real Qwen3.5-4B `model.visual.blocks.{0,11,23}.*` weights loaded CPU-only:
   cos > 0.999, exact SNR dB, and full-ViT VRAM savings (~640 MB -> ~330 MB).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from soliton_transmute.quant_v3.vision_soliton_w8a8 import (
    apply_hadamard_64,
    apply_pesq2d_32,
    compute_cosine_sim,
    compute_smooth_scales,
    compute_snr_db,
    estimate_vit_vram_bytes,
    gelu_pytorch_tanh,
    hadamard_matrix,
    is_boundary_shielded,
    naive_w8a8_linear_ref,
    pack_vision_w8a8_weight,
    select_vision_transform_mode,
    vision_w8a8_linear_ref,
)

QWEN35_4B_DIR = Path(
    "/home/usuario/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/"
    "snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
)


def _make_outlier_vit_activations(m: int, k: int, seed: int = 42) -> torch.Tensor:
    """Synthetic ViT activations with realistic channel-wise + token outliers."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.5
    # Persistent channel outliers (characteristic of ViT LayerNorm outputs)
    outlier_cols = torch.tensor([7, 31, 63, 128, 255, 511, 768, k - 1])
    outlier_cols = outlier_cols[outlier_cols < k]
    x[:, outlier_cols] *= 28.0
    # Rare massive token-channel spikes
    x[0, 7] = 65.0
    x[m // 2, 31] = -72.0
    return x


def test_hadamard_and_pesq2d_exact_orthogonality():
    h64 = hadamard_matrix(64)
    err64 = (h64.t() @ h64 - torch.eye(64)).abs().max().item()
    assert err64 < 1e-6, f"H_64 orthogonality error {err64}"

    h32 = hadamard_matrix(32)
    err32 = (h32.t() @ h32 - torch.eye(32)).abs().max().item()
    assert err32 < 1e-6, f"H_32 orthogonality error {err32}"

    g = torch.Generator().manual_seed(123)
    x = torch.randn((16, 1024), generator=g, dtype=torch.float32)

    # Round-trip involution: H(H(x)) == x
    rt64 = (apply_hadamard_64(apply_hadamard_64(x)) - x).abs().max().item()
    rt32 = (apply_pesq2d_32(apply_pesq2d_32(x)) - x).abs().max().item()
    assert rt64 < 1e-6, f"H_64 round-trip error {rt64}"
    assert rt32 < 1e-6, f"PESQ-2D round-trip error {rt32}"

    # Verify FWHT matches explicit matrix multiply (FP32 butterfly vs GEMM <= 2e-6)
    x_blocks = x.reshape(16, 16, 64)
    ref64 = torch.matmul(x_blocks, h64.t()).reshape(16, 1024)
    assert (apply_hadamard_64(x) - ref64).abs().max().item() < 2e-6


def test_pesq2d_zero_cross_axis_leakage():
    """+100.0 outlier in horizontal W axis [32:64) must have 0.000000 leakage into vertical H [0:32)."""
    g = torch.Generator().manual_seed(7)
    # 16 heads x 64 head_dim = 1024
    x_clean = torch.randn((8, 16, 64), generator=g, dtype=torch.float32)
    x_outlier = x_clean.clone()
    x_outlier[:, :, 32] += 100.0  # Inject +100.0 outlier strictly in W axis

    y_clean = apply_pesq2d_32(x_clean.reshape(8, 1024)).reshape(8, 16, 64)
    y_outlier = apply_pesq2d_32(x_outlier.reshape(8, 1024)).reshape(8, 16, 64)

    # Vertical H axis [0:32) must be bit-for-bit identical (0.000000 leakage)
    h_leakage = (y_outlier[:, :, :32] - y_clean[:, :, :32]).abs().max().item()
    assert h_leakage == 0.0, f"PESQ-2D W->H leakage must be 0.0, got {h_leakage}"

    # Contrast: full H_64 DOES leak into H axis (~100 / sqrt(64) = 12.5)
    y64_clean = apply_hadamard_64(x_clean.reshape(8, 1024)).reshape(8, 16, 64)
    y64_outlier = apply_hadamard_64(x_outlier.reshape(8, 1024)).reshape(8, 16, 64)
    h64_leakage = (y64_outlier[:, :, :32] - y64_clean[:, :, :32]).abs().max().item()
    assert h64_leakage > 10.0, f"Expected H_64 leakage > 10.0, got {h64_leakage}"


def test_diagonal_smooth_wush_isometry():
    g = torch.Generator().manual_seed(19)
    x = _make_outlier_vit_activations(64, 1024, seed=19)
    w = torch.randn((3072, 1024), generator=g, dtype=torch.float32) * 0.02
    d = compute_smooth_scales(x, w, alpha=0.5)

    ref = x @ w.t()
    iso = (x / d.unsqueeze(0)) @ (w * d.unsqueeze(0)).t()
    max_err = (ref - iso).abs().max().item()
    rel_err = max_err / (ref.abs().max().item() + 1e-8)
    assert rel_err < 1e-5, f"Smooth/WUSH isometry rel_err={rel_err}"


def test_boundary_bf16_shielding_policy():
    assert is_boundary_shielded("model.visual.patch_embed.proj.weight")
    assert is_boundary_shielded("model.visual.merger.linear_fc2.weight")
    assert is_boundary_shielded("model.visual.pos_embed.weight")
    assert is_boundary_shielded("model.visual.blocks.0.norm1.weight")

    assert not is_boundary_shielded("model.visual.blocks.0.attn.qkv.weight")
    assert not is_boundary_shielded("model.visual.blocks.0.attn.proj.weight")
    assert not is_boundary_shielded("model.visual.blocks.0.mlp.linear_fc1.weight")
    assert not is_boundary_shielded("model.visual.blocks.0.mlp.linear_fc2.weight")
    assert not is_boundary_shielded("model.visual.merger.linear_fc1.weight")

    assert select_vision_transform_mode("model.visual.blocks.0.attn.qkv.weight") == "pesq2d_32"
    assert select_vision_transform_mode("model.visual.blocks.0.mlp.linear_fc1.weight") == "had64"
    assert select_vision_transform_mode("model.visual.patch_embed.proj.weight") == "none"
    assert select_vision_transform_mode("model.visual.merger.linear_fc2.weight") == "none"


def test_soliton_w8a8_snr_gain_over_naive_on_outliers():
    g = torch.Generator().manual_seed(101)
    x = _make_outlier_vit_activations(256, 1024, seed=101)
    w = torch.randn((4096, 1024), generator=g, dtype=torch.float32) * 0.02
    b = torch.randn((4096,), generator=g, dtype=torch.float32) * 0.01

    ref = gelu_pytorch_tanh(F.linear(x, w, b))
    naive = naive_w8a8_linear_ref(x, w, b, fused_gelu=True)
    packed = pack_vision_w8a8_weight(w, b, x_calib=x, mode="had64", alpha=0.5, fused_gelu=True)
    soliton = vision_w8a8_linear_ref(x, packed)

    snr_naive = compute_snr_db(ref, naive)
    snr_soliton = compute_snr_db(ref, soliton)
    gain_db = snr_soliton - snr_naive
    cos_soliton = compute_cosine_sim(ref, soliton)

    print(
        f"\n[Synthetic Outlier ViT 1024->4096] "
        f"Naive SNR={snr_naive:.2f} dB | Soliton SNR={snr_soliton:.2f} dB | "
        f"Gain=+{gain_db:.2f} dB | cos={cos_soliton:.6f}"
    )
    assert gain_db >= 6.0, f"Expected >= +6 dB SNR gain, got +{gain_db:.2f} dB"
    assert cos_soliton > 0.999, f"Expected cos > 0.999, got {cos_soliton:.6f}"


def test_real_qwen35_4b_vit_blocks_cpu_parity_and_vram():
    idx_path = QWEN35_4B_DIR / "model.safetensors.index.json"
    if not idx_path.is_file():
        pytest.skip(f"Local Qwen3.5-4B weights not found at {QWEN35_4B_DIR}")

    from safetensors import safe_open

    weight_map = json.loads(idx_path.read_text())["weight_map"]
    vis_files = sorted({v for k, v in weight_map.items() if k.startswith("model.visual.")})
    assert len(vis_files) >= 1

    # 1. Exact full-ViT VRAM savings across all 297 model.visual.* tensors
    tensor_shapes = {}
    for fname in vis_files:
        with safe_open(str(QWEN35_4B_DIR / fname), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    tensor_shapes[k] = tuple(f.get_slice(k).get_shape())

    vram = estimate_vit_vram_bytes(tensor_shapes)
    print(
        f"\n[Qwen3.5-4B ViT VRAM ({len(tensor_shapes)} tensors)] "
        f"BF16={vram['bf16_mb']:.2f} MB -> Soliton W8A8={vram['w8a8_mb']:.2f} MB "
        f"(saved {vram['savings_mb']:.2f} MB, {vram['compression_ratio']:.2f}x)"
    )
    assert vram["bf16_mb"] > 500.0
    assert vram["w8a8_mb"] < vram["bf16_mb"] * 0.60

    # 2. Real parity & SNR on blocks.{0, 11, 23} across qkv, proj, fc1, fc2
    target_blocks = (0, 11, 23)
    target_projs = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")

    shard_path = QWEN35_4B_DIR / vis_files[0]
    results = []
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        for blk in target_blocks:
            for proj in target_projs:
                w_name = f"model.visual.blocks.{blk}.{proj}.weight"
                b_name = f"model.visual.blocks.{blk}.{proj}.bias"
                w = f.get_tensor(w_name).to(torch.float32)
                b = f.get_tensor(b_name).to(torch.float32) if b_name in weight_map else None
                n_out, k_in = w.shape
                mode = select_vision_transform_mode(w_name)
                fused_gelu = proj == "mlp.linear_fc1"

                x = _make_outlier_vit_activations(128, k_in, seed=blk * 100 + len(proj))
                ref = F.linear(x, w, b)
                if fused_gelu:
                    ref = gelu_pytorch_tanh(ref)

                naive = naive_w8a8_linear_ref(x, w, b, fused_gelu=fused_gelu)
                packed = pack_vision_w8a8_weight(
                    w, b, x_calib=x, mode=mode, alpha=0.5, fused_gelu=fused_gelu
                )
                soliton = vision_w8a8_linear_ref(x, packed)

                snr_n = compute_snr_db(ref, naive)
                snr_s = compute_snr_db(ref, soliton)
                cos_s = compute_cosine_sim(ref, soliton)
                results.append((blk, proj, mode, snr_n, snr_s, snr_s - snr_n, cos_s))

                assert cos_s > 0.999, f"blk={blk} {proj}: cos={cos_s:.6f} <= 0.999"
                assert snr_s > snr_n + 4.0, (
                    f"blk={blk} {proj}: Soliton SNR {snr_s:.2f} did not beat Naive {snr_n:.2f} by >4 dB"
                )

    print("\n[Qwen3.5-4B Real ViT Weights CPU Parity]")
    for blk, proj, mode, snr_n, snr_s, gain, cos_s in results:
        print(
            f"  blk.{blk:2d}.{proj:14s} ({mode:9s}): "
            f"Naive={snr_n:5.2f} dB | Soliton={snr_s:5.2f} dB | "
            f"Gain=+{gain:5.2f} dB | cos={cos_s:.6f}"
        )
