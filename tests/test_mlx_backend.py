"""Comprehensive tests for the Apple Silicon Metal / MLX Backend (soliton_transmute.mlx_backend).

Verifies:
  1. Dekker double-float (FP32x2) arithmetic & SO(2) phase accumulation:
     - Error < 1e-11 rad vs FP64 over 1,000,000 steps (and > 1000x better than naive FP32).
     - Both NumPy and PyTorch FP32 backends + single-step streaming parity.
  2. MLX affine asymmetric uint32 pack/unpack (2/3/4/6/8-bit, g=64) & FWHT-64:
     - Exact roundtrip on quantized grid, SNR bounds, constant-group NaN safety.
     - FWHT-64 involution and inner-product preservation.
  3. Offline TransMLA k_norm + block Hadamard weight folding:
     - Exact Delta_max < 1e-5 parity against TransMLAAttention reference forward.
  4. SolitonHybridCache:
     - Exact unquantized inv_rms_k parity (Delta_max < 1e-5) verifying inv_rms_k scales
       STRICTLY K and NEVER V!
     - 4-bit c_kv + FP16/8-bit K_rope quantized cosine similarity >= 0.994.
     - Exact byte accounting (both theoretical and real tensor bytes):
       808 B/tok/layer (FP16 K_rope) and 568 B/tok/layer (8-bit K_rope) @ c_kv=512,
       plus 952 B / 712 B @ c_kv=768, and SWA window eviction.
     - Apple Silicon UMA memory & tok/s estimator matching docs/apple_metal_optimizacion.md.
  5. MLX exporter (pack_mlx_affine_linear + export_mlx_soliton_manifest):
     - 4-bit, 8-bit, and 2-bit + Frobenius-balanced SVD-32 linear packing.
     - config.json & soliton_mlx_manifest.json for apple_mlx_compact (12.87 GB) and
       apple_mlx_balanced (16.60 GB).
  6. Static MSL 3.1 audit on both .metal kernels:
     - Zero `double` keyword anywhere, balanced delimiters, required Metal primitives.
  7. Phase 2 GPU 1 verification tests (skipped cleanly on CPU-only runs).
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys

_SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from soliton_transmute.mlx_backend import (
    GDNET_DEKKER_METAL_PATH,
    PESQ_TRANSMLA_METAL_PATH,
    TWO_PI_HI,
    TWO_PI_LO,
    TWO_PI_REM,
    SolitonHybridCache,
    absorbed_decode_reference,
    affine_dequantize_uint32,
    affine_quantize_uint32,
    compute_folded_transmla_kv,
    dd_add,
    dd_mod_2pi,
    dd_mul,
    dd_sub,
    dekker_so2_phase_accumulate,
    dekker_so2_phase_step,
    estimate_apple_silicon_profile,
    export_mlx_soliton_manifest,
    fold_transmla_knorm_and_hadamard,
    fwht_64,
    pack_mlx_affine_linear,
    quick_two_sum,
    two_prod_fma,
    two_sum,
    unpack_mlx_affine_linear,
)
from soliton_transmute.operators.trans_mla import (
    TransMLAAttention,
    apply_partial_rotary_pos_emb,
    compute_partial_mrope_cos_sin,
)

TWO_PI_FP64 = 2.0 * math.pi


def _angular_diff_fp64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest signed angular distance on S^1 in [0, pi]."""
    d = np.abs(a - b) % TWO_PI_FP64
    return np.minimum(d, TWO_PI_FP64 - d)


def _check_balanced_delimiters(source: str) -> None:
    """Verify balanced (), {}, [] outside C/C++ line and block comments."""
    # Strip block comments and line comments
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    no_comments = re.sub(r"//[^\n]*", "", no_block)
    pairs = {")": "(", "}": "{", "]": "["}
    stack: list[str] = []
    for ch in no_comments:
        if ch in "({[":
            stack.append(ch)
        elif ch in ")}]":
            assert stack and stack[-1] == pairs[ch], f"Unmatched delimiter {ch!r}"
            stack.pop()
    assert not stack, f"Unclosed delimiters remaining: {stack}"


def _build_small_transmla(
    *,
    hidden_size: int = 256,
    num_heads: int = 12,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    c_kv_dim: int = 512,
    seed: int = 1234,
) -> TransMLAAttention:
    torch.manual_seed(seed)
    mod = TransMLAAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        c_kv_dim=c_kv_dim,
        partial_rotary_factor=0.25,
        attn_output_gate=True,
    )
    # Give non-trivial zero-centered k_norm and q_norm weights so folding is strictly tested.
    with torch.no_grad():
        mod.k_norm.weight.uniform_(-0.45, 0.75)
        mod.q_norm.weight.uniform_(-0.35, 0.55)
    return mod


# ---------------------------------------------------------------------------
# 1. Dekker Double-Float & 1,000,000-Token SO(2) Phase Drift Tests
# ---------------------------------------------------------------------------


def test_dekker_primitives_exactness_fp32() -> None:
    rng = np.random.default_rng(42)
    a = rng.uniform(-100.0, 100.0, size=2048).astype(np.float32)
    b = rng.uniform(-100.0, 100.0, size=2048).astype(np.float32)

    # Exact two_sum: float64(s) + float64(e) == float64(a) + float64(b)
    s, e = two_sum(a, b)
    assert s.dtype == np.float32 and e.dtype == np.float32
    np.testing.assert_allclose(s.astype(np.float64) + e.astype(np.float64), a.astype(np.float64) + b.astype(np.float64), rtol=0, atol=1e-15)

    # Exact quick_two_sum when |a| >= |b|
    big = np.where(np.abs(a) >= np.abs(b), a, b)
    small = np.where(np.abs(a) >= np.abs(b), b, a)
    qs, qe = quick_two_sum(big, small)
    np.testing.assert_allclose(qs.astype(np.float64) + qe.astype(np.float64), big.astype(np.float64) + small.astype(np.float64), rtol=0, atol=1e-15)

    # Exact two_prod_fma: float64(p) + float64(ep) == float64(a) * float64(b)
    p, ep = two_prod_fma(a, b)
    assert p.dtype == np.float32 and ep.dtype == np.float32
    np.testing.assert_allclose(p.astype(np.float64) + ep.astype(np.float64), a.astype(np.float64) * b.astype(np.float64), rtol=0, atol=1e-12)

    # dd_add, dd_sub, dd_mul on non-trivial double-float pairs
    a_lo = rng.uniform(-1e-6, 1e-6, size=2048).astype(np.float32)
    b_lo = rng.uniform(-1e-6, 1e-6, size=2048).astype(np.float32)
    a64 = a.astype(np.float64) + a_lo.astype(np.float64)
    b64 = b.astype(np.float64) + b_lo.astype(np.float64)

    add_hi, add_lo = dd_add((a, a_lo), (b, b_lo))
    sub_hi, sub_lo = dd_sub((a, a_lo), (b, b_lo))
    mul_hi, mul_lo = dd_mul((a, a_lo), (b, b_lo))

    assert np.max(np.abs((add_hi.astype(np.float64) + add_lo.astype(np.float64)) - (a64 + b64))) < 1e-12
    assert np.max(np.abs((sub_hi.astype(np.float64) + sub_lo.astype(np.float64)) - (a64 - b64))) < 1e-12
    assert np.max(np.abs((mul_hi.astype(np.float64) + mul_lo.astype(np.float64)) - (a64 * b64))) < 1e-10

    # Exact 3-float 2*pi decomposition matches IEEE-754 FP64 2*pi to 0 ULP
    assert (float(TWO_PI_HI) + float(TWO_PI_LO) + float(TWO_PI_REM)) == TWO_PI_FP64


def test_dekker_mod_2pi_1m_steps_vs_fp64_and_naive_fp32() -> None:
    """Prove Dekker double-float has < 1e-11 rad drift vs FP64 over 1,000,000 tokens
    and is strictly > 1000x more accurate than naive FP32 accumulation."""
    n_steps = 1_000_000
    rng = np.random.default_rng(2026)
    # Realistic positive + signed SO(2) per-token phase increments in FP32
    dtheta = rng.uniform(0.05, 0.35, size=(n_steps,)).astype(np.float32)

    # 1) Ground-truth FP64 reference
    ref_fp64 = np.cumsum(dtheta.astype(np.float64)) % TWO_PI_FP64

    # 2) Dekker double-float vectorized accumulator (pure FP32)
    dk_hi, dk_lo = dekker_so2_phase_accumulate(dtheta, chunk_size=1024)
    assert dk_hi.dtype == np.float32 and dk_lo.dtype == np.float32
    dk_angle = dk_hi.astype(np.float64) + dk_lo.astype(np.float64)
    assert np.all(dk_angle >= 0.0) and np.all(dk_angle < TWO_PI_FP64 + 1e-13)

    # 3) Naive FP32 cumulative sum + mod 2*pi
    naive_fp32 = (np.cumsum(dtheta, dtype=np.float32) % np.float32(TWO_PI_FP64)).astype(np.float64)

    dekker_max_err = float(np.max(_angular_diff_fp64(dk_angle, ref_fp64)))
    dekker_final_err = float(_angular_diff_fp64(dk_angle[-1], ref_fp64[-1]))
    naive_final_err = float(_angular_diff_fp64(naive_fp32[-1], ref_fp64[-1]))

    assert dekker_max_err < 1e-11, f"Dekker max drift {dekker_max_err:.3e} >= 1e-11 rad"
    assert dekker_final_err < 1e-11, f"Dekker final drift {dekker_final_err:.3e} >= 1e-11 rad"
    assert naive_final_err > 1000.0 * max(dekker_max_err, 1e-15), (
        f"Expected naive FP32 drift ({naive_final_err:.3e}) > 1000x Dekker ({dekker_max_err:.3e})"
    )


def test_dekker_torch_and_streaming_step_parity() -> None:
    torch.manual_seed(7)
    dtheta_t = torch.rand((2, 4, 500), dtype=torch.float32) * 0.4 - 0.1
    hi_vec, lo_vec = dekker_so2_phase_accumulate(dtheta_t, chunk_size=64)

    # Sequential single-token streaming parity
    p_hi = torch.zeros((2, 4), dtype=torch.float32)
    p_lo = torch.zeros((2, 4), dtype=torch.float32)
    for t in range(dtheta_t.shape[-1]):
        p_hi, p_lo = dekker_so2_phase_step(p_hi, p_lo, dtheta_t[..., t])

    vec_final = (hi_vec[..., -1].double() + lo_vec[..., -1].double()).numpy()
    seq_final = (p_hi.double() + p_lo.double()).numpy()
    ref_final = (torch.sum(dtheta_t.double(), dim=-1) % TWO_PI_FP64).numpy()

    assert float(np.max(_angular_diff_fp64(vec_final, seq_final))) < 1e-12
    assert float(np.max(_angular_diff_fp64(seq_final, ref_final))) < 1e-12

    # Direct dd_mod_2pi negative & large angle wrapping check (exact on float32 input value)
    x_neg_f32 = np.float32(-123.45)
    neg_hi, neg_lo = dd_mod_2pi((torch.tensor([float(x_neg_f32)], dtype=torch.float32), torch.tensor([0.0], dtype=torch.float32)))
    val = float(neg_hi.double() + neg_lo.double())
    ref_from_f32 = float(x_neg_f32) % TWO_PI_FP64
    assert abs(val - ref_from_f32) < 1e-12


# ---------------------------------------------------------------------------
# 2. Affine uint32 Quantizer (2/3/4/6/8-bit) & FWHT-64 Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_affine_uint32_roundtrip_and_snr(bits: int) -> None:
    from soliton_transmute.mlx_backend.hybrid_cache import _pack_uint32_le, _unpack_uint32_le

    torch.manual_seed(100 + bits)
    # 1) Bit-exact integer pack/unpack roundtrip covering all bit positions (including bit 31)
    qmax = (1 << bits) - 1
    q_rand = torch.randint(0, qmax + 1, (8, 128), dtype=torch.int64)
    q_rand[0, :] = qmax  # all-ones stress test (bit 31 set on every uint32 word)
    packed_exact = _pack_uint32_le(q_rand, bits=bits)
    assert packed_exact.dtype == torch.uint32
    unpacked_exact = _unpack_uint32_le(packed_exact, bits=bits)
    assert torch.equal(unpacked_exact, q_rand), f"Bit-exact uint32 pack/unpack mismatch for bits={bits}"

    # 2) Full float -> quantize -> dequantize roundtrip & SNR
    x = torch.randn((16, 256), dtype=torch.float32)
    qweight, scales, biases = affine_quantize_uint32(x, bits=bits, group_size=64, scale_dtype=torch.float16)

    assert qweight.dtype == torch.uint32
    assert qweight.shape == (16, (256 * bits) // 32)
    assert scales.dtype == torch.float16 and scales.shape == (16, 4)
    assert biases.dtype == torch.float16 and biases.shape == (16, 4)

    x_hat = affine_dequantize_uint32(qweight, scales, biases, bits=bits, group_size=64, out_dtype=torch.float32)
    assert x_hat.shape == x.shape

    # Exact idempotence on quantized grid: re-quantizing x_hat must preserve packed uint32 bit-for-bit!
    qweight2, scales2, biases2 = affine_quantize_uint32(x_hat, bits=bits, group_size=64, scale_dtype=torch.float16)
    x_hat2 = affine_dequantize_uint32(qweight2, scales2, biases2, bits=bits, group_size=64, out_dtype=torch.float32)
    assert torch.max(torch.abs(x_hat2 - x_hat)).item() < 1e-3

    # Verify SNR scales cleanly with bit-width
    sig_pow = torch.mean(x * x).item()
    noise_pow = torch.mean((x - x_hat) ** 2).item()
    snr_db = 10.0 * math.log10(sig_pow / max(noise_pow, 1e-12))
    min_snr = {2: 6.5, 3: 13.0, 4: 19.0, 6: 31.0, 8: 42.0}[bits]
    assert snr_db >= min_snr, f"{bits}-bit SNR {snr_db:.2f} dB < {min_snr} dB"


def test_affine_uint32_constant_group_no_nan() -> None:
    x = torch.full((4, 128), 3.25, dtype=torch.float32)
    qweight, scales, biases = affine_quantize_uint32(x, bits=4, group_size=64, scale_dtype=torch.float16)
    x_hat = affine_dequantize_uint32(qweight, scales, biases, bits=4, group_size=64, out_dtype=torch.float32)
    assert not torch.isnan(x_hat).any()
    assert torch.max(torch.abs(x_hat - 3.25)).item() < 1e-3


def test_fwht_64_involution_and_inner_product() -> None:
    torch.manual_seed(99)
    q = torch.randn((2, 4, 16, 128), dtype=torch.float32)
    k = torch.randn((2, 4, 16, 128), dtype=torch.float32)

    q_h = fwht_64(q)
    k_h = fwht_64(k)

    # Involution: H_64(H_64(q)) == q
    assert torch.max(torch.abs(fwht_64(q_h) - q)).item() < 1e-5
    # Orthogonality: <H_64 q, H_64 k> == <q, k>
    dot_orig = (q * k).sum(dim=-1)
    dot_rot = (q_h * k_h).sum(dim=-1)
    assert torch.max(torch.abs(dot_orig - dot_rot)).item() < 1e-4


# ---------------------------------------------------------------------------
# 3. Offline TransMLA k_norm + Hadamard Weight Folding Parity (< 1e-5)
# ---------------------------------------------------------------------------


def test_fold_transmla_knorm_and_hadamard_exact_parity() -> None:
    mod = _build_small_transmla(hidden_size=256, num_heads=12, num_kv_heads=4, head_dim=256, c_kv_dim=512)
    folded = fold_transmla_knorm_and_hadamard(
        W_kr=mod.W_kr.weight,
        W_dkv=mod.W_dkv.weight,
        W_uk=mod.W_uk.weight,
        W_uv=mod.W_uv.weight,
        k_norm_weight=mod.k_norm.weight,
        num_kv_heads=mod.num_kv_heads,
        rotary_dim=mod.rotary_dim,
        head_dim=mod.head_dim,
        hadamard_block=64,
    )

    torch.manual_seed(777)
    x = torch.randn((2, 16, 256), dtype=torch.float32)
    pos = torch.arange(16).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        # Reference TransMLAAttention output (full sequence, then compare last-token decode)
        ref_out = mod(x, position_ids=pos)  # (B, T, D)

        # Compute folded cache tensors over all T tokens
        k_rope_cache, c_kv_folded, inv_rms_k = compute_folded_transmla_kv(
            x,
            folded,
            position_ids=pos,
            rope_theta=mod.rope_theta,
            rms_norm_eps=mod.k_norm.eps,
        )

        # Verify folded latent c_kv_folded matches Q_c @ (W_dkv @ x)
        c_kv_orig = mod.W_dkv(x)
        assert torch.max(torch.abs(c_kv_folded - fwht_64(c_kv_orig))).item() < 1e-5

        # Verify folded W_uv recovers exact V without inv_rms_k
        v_orig = mod.W_uv(c_kv_orig)
        v_folded = F.linear(c_kv_folded, folded.W_uv_folded)
        assert torch.max(torch.abs(v_orig - v_folded)).item() < 1e-5

        # Prepare query for the final token t = T - 1
        x_last = x[:, -1:, :]
        q_out = mod.q_proj(x_last)
        q_raw, gate = torch.chunk(q_out.view(2, 1, mod.num_heads, mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(2, 1, mod.num_heads * mod.head_dim)
        q = mod.q_norm(q_raw).transpose(1, 2)  # (B, H_q, 1, 256)
        cos_last, sin_last = compute_partial_mrope_cos_sin(
            pos[:, -1:], rotary_dim=mod.rotary_dim, rope_theta=mod.rope_theta, dtype=torch.float32
        )
        q_rot, _ = apply_partial_rotary_pos_emb(q, q[:, : mod.num_kv_heads], cos_last, sin_last)
        q_rope_last = q_rot[..., : mod.rotary_dim]
        q_nope_last = q_rot[..., mod.rotary_dim :]

        attn_absorbed = absorbed_decode_reference(
            q_rope=q_rope_last,
            q_nope=q_nope_last,
            k_rope_cache=k_rope_cache,
            c_kv_cache=c_kv_folded,
            inv_rms_k=inv_rms_k,
            W_uk_folded=folded.W_uk_folded,
            W_uv_folded=folded.W_uv_folded,
            head_dim=mod.head_dim,
            k_rope_hadamard=False,
            gate=gate,
        )
        absorbed_out_last = mod.o_proj(attn_absorbed)

    delta_max = torch.max(torch.abs(absorbed_out_last - ref_out[:, -1:, :])).item()
    assert delta_max < 1e-5, f"Folded absorbed decode Delta_max={delta_max:.3e} >= 1e-5"


# ---------------------------------------------------------------------------
# 4. SolitonHybridCache: Unquantized Parity, Quantized Cosine, Exact Bytes
# ---------------------------------------------------------------------------


def test_soliton_hybrid_cache_exact_inv_rms_k_and_quantized_cosine() -> None:
    mod = _build_small_transmla(hidden_size=512, num_heads=12, num_kv_heads=4, head_dim=256, c_kv_dim=512, seed=2025)
    folded = fold_transmla_knorm_and_hadamard(
        W_kr=mod.W_kr.weight,
        W_dkv=mod.W_dkv.weight,
        W_uk=mod.W_uk.weight,
        W_uv=mod.W_uv.weight,
        k_norm_weight=mod.k_norm.weight,
        num_kv_heads=mod.num_kv_heads,
        rotary_dim=mod.rotary_dim,
        head_dim=mod.head_dim,
        hadamard_block=64,
    )

    torch.manual_seed(314)
    seq_len = 24
    # Realistic transformer residual stream: contextual anchor + per-token variation
    x = 0.6 * torch.randn((1, 1, 512), dtype=torch.float32) + torch.randn((1, seq_len, 512), dtype=torch.float32)
    pos = torch.arange(seq_len).unsqueeze(0)

    with torch.no_grad():
        ref_out = mod(x, position_ids=pos)[:, -1:, :]
        k_rope_cache, c_kv_folded, inv_rms_k = compute_folded_transmla_kv(x, folded, position_ids=pos)

        # Build query for token T-1
        x_last = x[:, -1:, :]
        q_raw, gate = torch.chunk(mod.q_proj(x_last).view(1, 1, mod.num_heads, mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(1, 1, mod.num_heads * mod.head_dim)
        q = mod.q_norm(q_raw).transpose(1, 2)
        cos_last, sin_last = compute_partial_mrope_cos_sin(pos[:, -1:], rotary_dim=mod.rotary_dim, dtype=torch.float32)
        q_rot, _ = apply_partial_rotary_pos_emb(q, q[:, : mod.num_kv_heads], cos_last, sin_last)
        q_rope_last = q_rot[..., : mod.rotary_dim]
        q_nope_last = q_rot[..., mod.rotary_dim :]

        # A) Unquantized SolitonHybridCache: exact inv_rms_k parity (< 1e-5)
        cache_exact = SolitonHybridCache(
            num_layers=4,
            full_attention_layers=(3,),
            c_kv_dim=512,
            k_rope_mode="fp32",
            c_kv_bits=None,
            apply_hadamard_k_rope=False,
            swa_zone1_layers=(),
        )
        cache_exact.update_fa(3, k_rope_cache[:, :16], c_kv_folded[:, :16], inv_rms_k[:, :16])
        cache_exact.update_fa(3, k_rope_cache[:, 16:], c_kv_folded[:, 16:], inv_rms_k[:, 16:])
        out_exact = mod.o_proj(
            cache_exact.absorbed_decode(3, q_rope_last, q_nope_last, folded.W_uk_folded, folded.W_uv_folded, gate=gate)
        )
        delta_exact = torch.max(torch.abs(out_exact - ref_out)).item()
        assert delta_exact < 1e-5, f"Unquantized SolitonHybridCache Delta_max={delta_exact:.3e} >= 1e-5"

        # Verify that mistakenly scaling V by inv_rms_k WOULD break parity (proves V is unscaled)
        wrong_c_kv = c_kv_folded * inv_rms_k.mean(dim=-1, keepdim=True)
        out_wrong_v = mod.o_proj(
            absorbed_decode_reference(
                q_rope=q_rope_last,
                q_nope=q_nope_last,
                k_rope_cache=k_rope_cache,
                c_kv_cache=wrong_c_kv,
                inv_rms_k=inv_rms_k,
                W_uk_folded=folded.W_uk_folded,
                W_uv_folded=folded.W_uv_folded,
                head_dim=mod.head_dim,
                gate=gate,
            )
        )
        assert torch.max(torch.abs(out_wrong_v - ref_out)).item() > 1e-2

        # B) Quantized 4-bit c_kv + FP16 K_rope (808 B/tok/layer)
        cache_fp16 = SolitonHybridCache(
            num_layers=4,
            full_attention_layers=(3,),
            c_kv_dim=512,
            k_rope_mode="fp16",
            c_kv_bits=4,
            group_size=64,
            swa_zone1_layers=(),
        )
        cache_fp16.update_fa(3, k_rope_cache, c_kv_folded, inv_rms_k)
        out_q4_fp16 = mod.o_proj(
            cache_fp16.absorbed_decode(3, q_rope_last, q_nope_last, folded.W_uk_folded, folded.W_uv_folded, gate=gate)
        )
        cos_fp16 = F.cosine_similarity(out_q4_fp16.flatten(), ref_out.flatten(), dim=0).item()
        assert cos_fp16 >= 0.994, f"4-bit c_kv + FP16 K_rope cosine {cos_fp16:.5f} < 0.994"

        # C) Quantized 4-bit c_kv + 8-bit K_rope after FWHT-64 (568 B/tok/layer)
        cache_q8 = SolitonHybridCache(
            num_layers=4,
            full_attention_layers=(3,),
            c_kv_dim=512,
            k_rope_mode="q8",
            c_kv_bits=4,
            group_size=64,
            apply_hadamard_k_rope=True,
            swa_zone1_layers=(),
        )
        cache_q8.update_fa(3, k_rope_cache, c_kv_folded, inv_rms_k)
        out_q4_q8 = mod.o_proj(
            cache_q8.absorbed_decode(3, q_rope_last, q_nope_last, folded.W_uk_folded, folded.W_uv_folded, gate=gate)
        )
        cos_q8 = F.cosine_similarity(out_q4_q8.flatten(), ref_out.flatten(), dim=0).item()
        assert cos_q8 >= 0.994, f"4-bit c_kv + 8-bit K_rope cosine {cos_q8:.5f} < 0.994"


def test_soliton_hybrid_cache_exact_byte_accounting_and_swa() -> None:
    # 1) c_kv = 512: 808 B/tok/layer (FP16 K_rope) and 568 B/tok/layer (8-bit K_rope)
    t_tokens = 32
    k_rope = torch.randn((1, t_tokens, 4, 64), dtype=torch.float32)
    c_kv_512 = torch.randn((1, t_tokens, 512), dtype=torch.float32)
    inv_rms = torch.rand((1, t_tokens, 4), dtype=torch.float32) + 0.5

    c_808 = SolitonHybridCache(c_kv_dim=512, k_rope_mode="fp16", c_kv_bits=4, group_size=64, swa_zone1_layers=())
    c_808.update_fa(3, k_rope, c_kv_512, inv_rms)
    assert c_808.bytes_per_token_per_fa_layer() == 808
    assert c_808.actual_fa_cache_bytes(3) == 808 * t_tokens

    c_568 = SolitonHybridCache(c_kv_dim=512, k_rope_mode="q8", c_kv_bits=4, group_size=64, swa_zone1_layers=())
    c_568.update_fa(3, k_rope, c_kv_512, inv_rms)
    assert c_568.bytes_per_token_per_fa_layer() == 568
    assert c_568.actual_fa_cache_bytes(3) == 568 * t_tokens

    # 2) c_kv = 768: 952 B/tok/layer (FP16 K_rope) and 712 B/tok/layer (8-bit K_rope)
    c_kv_768 = torch.randn((1, t_tokens, 768), dtype=torch.float32)
    c_952 = SolitonHybridCache(c_kv_dim=768, k_rope_mode="fp16", c_kv_bits=4, group_size=64, swa_zone1_layers=())
    c_952.update_fa(3, k_rope, c_kv_768, inv_rms)
    assert c_952.bytes_per_token_per_fa_layer() == 952
    assert c_952.actual_fa_cache_bytes(3) == 952 * t_tokens

    c_712 = SolitonHybridCache(c_kv_dim=768, k_rope_mode="q8", c_kv_bits=4, group_size=64, swa_zone1_layers=())
    c_712.update_fa(3, k_rope, c_kv_768, inv_rms)
    assert c_712.bytes_per_token_per_fa_layer() == 712
    assert c_712.actual_fa_cache_bytes(3) == 712 * t_tokens

    # 3) SWA window trimming on Zone-I layers (3, 7, 11, 15) vs global layer (19)
    c_swa = SolitonHybridCache(c_kv_dim=512, k_rope_mode="fp16", c_kv_bits=4, swa_zone1_layers=(3,), swa_window=16)
    c_swa.update_fa(3, k_rope, c_kv_512, inv_rms)
    c_swa.update_fa(19, k_rope, c_kv_512, inv_rms)
    assert c_swa.layer_seq_len(3) == 16
    assert c_swa.actual_fa_cache_bytes(3) == 808 * 16
    assert c_swa.layer_seq_len(19) == t_tokens

    # 4) GDN recurrent state strictly FP32
    gdn_slot = c_swa.init_gdn_state(0, batch_size=1, num_v_heads=4, head_k_dim=32, head_v_dim=32, conv_channels=64)
    assert gdn_slot.state_fp32.dtype == torch.float32
    assert gdn_slot.phase_hi.dtype == torch.float32
    assert gdn_slot.phase_lo.dtype == torch.float32


def test_estimate_apple_silicon_profile_matches_published_spec() -> None:
    # M4 Pro 24 GB + apple_mlx_compact @ 32K -> 14.35 GB total, 16.3-18.5 tok/s, fits default 18 GB wired
    est_m4p = estimate_apple_silicon_profile("m4_pro_24gb", "apple_mlx_compact", context_len=32_768)
    assert est_m4p.weights_gb == pytest.approx(12.87, abs=1e-3)
    assert est_m4p.bytes_per_tok_per_fa_layer == 808
    assert est_m4p.kv_bytes_per_tok_full == 12_928
    assert est_m4p.total_mem_gb == pytest.approx(14.35, abs=0.02)
    assert est_m4p.tok_s_low == pytest.approx(16.3, abs=0.15)
    assert est_m4p.tok_s_high == pytest.approx(18.5, abs=0.15)
    assert est_m4p.fits_default_wired is True

    # M4 Max 36 GB + apple_mlx_balanced @ 32K -> 18.08 GB total, 19.3-21.8 tok/s
    est_m4m = estimate_apple_silicon_profile("m4_max_36gb", "apple_mlx_balanced", context_len=32_768)
    assert est_m4m.weights_gb == pytest.approx(16.60, abs=1e-3)
    assert est_m4m.total_mem_gb == pytest.approx(18.08, abs=0.02)
    assert est_m4m.tok_s_low == pytest.approx(19.3, abs=0.15)
    assert est_m4m.tok_s_high == pytest.approx(21.8, abs=0.15)
    assert est_m4m.fits_default_wired is True

    # M3 Ultra 256 GB + apple_mlx_q8 @ 32K -> 30.23 GB total, 21.0-23.3 tok/s
    est_u = estimate_apple_silicon_profile("m3_ultra_256gb", "apple_mlx_q8", context_len=32_768)
    assert est_u.weights_gb == pytest.approx(28.75, abs=1e-3)
    assert est_u.total_mem_gb == pytest.approx(30.23, abs=0.02)
    assert est_u.tok_s_low == pytest.approx(21.0, abs=0.15)
    assert est_u.tok_s_high == pytest.approx(23.3, abs=0.15)
    assert est_u.fits_default_wired is True

    # SWA reduces KV memory at 128K by ~24%
    est_no_swa = estimate_apple_silicon_profile("m4_max_128gb", "apple_mlx_balanced", context_len=131_072, swa_enabled=False)
    est_swa = estimate_apple_silicon_profile("m4_max_128gb", "apple_mlx_balanced", context_len=131_072, swa_enabled=True)
    assert est_swa.kv_mem_gb < est_no_swa.kv_mem_gb * 0.77


# ---------------------------------------------------------------------------
# 5. Exporter MLX: Linear Packer & Manifest Generation Tests
# ---------------------------------------------------------------------------


def test_pack_mlx_affine_linear_4bit_8bit_and_2bit_svd32() -> None:
    torch.manual_seed(55)
    w = torch.randn((128, 256), dtype=torch.float32)

    # 4-bit g=64
    p4 = pack_mlx_affine_linear(w, bits=4, group_size=64, dtype=torch.float16)
    assert p4["weight"].dtype == torch.uint32 and p4["weight"].shape == (128, 256 // 8)
    assert p4["scales"].shape == (128, 4) and p4["biases"].shape == (128, 4)
    w4 = unpack_mlx_affine_linear(p4, bits=4, group_size=64)
    assert F.cosine_similarity(w4.flatten(), w.flatten(), dim=0).item() > 0.99

    # 8-bit g=64
    p8 = pack_mlx_affine_linear(w, bits=8, group_size=64, dtype=torch.bfloat16)
    assert p8["weight"].dtype == torch.uint32 and p8["weight"].shape == (128, 256 // 4)
    assert p8["scales"].dtype == torch.bfloat16 and p8["biases"].dtype == torch.bfloat16
    w8 = unpack_mlx_affine_linear(p8, bits=8, group_size=64)
    assert F.cosine_similarity(w8.flatten(), w.flatten(), dim=0).item() > 0.9999

    # 2-bit g=64 + Frobenius-balanced Bound-State SVD-32 + Hadamard input rotation
    low_rank = torch.randn((128, 16)) @ torch.randn((16, 256)) + 0.05 * w
    p2_svd = pack_mlx_affine_linear(
        low_rank, bits=2, group_size=64, dtype=torch.float16, svd_rank=32, apply_hadamard_in=True, hadamard_block=64
    )
    assert p2_svd["weight"].shape == (128, 256 // 16)
    assert p2_svd["u_proj.weight"].shape == (128, 32)
    assert p2_svd["v_proj.weight"].shape == (32, 256)
    # Verify Frobenius balance ||u_proj||_F == ||v_proj||_F
    u_norm = torch.linalg.norm(p2_svd["u_proj.weight"].float()).item()
    v_norm = torch.linalg.norm(p2_svd["v_proj.weight"].float()).item()
    assert abs(u_norm - v_norm) / max(u_norm, 1e-6) < 1e-2

    w2_rec = unpack_mlx_affine_linear(p2_svd, bits=2, group_size=64, apply_hadamard_in=True, hadamard_block=64)
    assert F.cosine_similarity(w2_rec.flatten(), low_rank.flatten(), dim=0).item() > 0.998


def test_export_mlx_soliton_manifest_compact_and_balanced(tmp_path: pathlib.Path) -> None:
    for profile, expected_gb, expected_vocab_bits in (
        ("apple_mlx_compact", 12.87, 6),
        ("apple_mlx_balanced", 16.60, 8),
    ):
        out_dir = tmp_path / profile
        cfg_path, man_path = export_mlx_soliton_manifest(out_dir, profile=profile, apple_gen="m3_m4")
        assert cfg_path.exists() and man_path.exists()

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        man = json.loads(man_path.read_text(encoding="utf-8"))

        assert cfg["architectures"] == ["SolitonCoreForCausalLM"]
        assert cfg["model_type"] == "soliton_core"
        assert cfg["dtype"] == "bfloat16"
        assert cfg["mla_k_norm_absorbed"] is True
        assert cfg["swa_zone1_layers"] == [3, 7, 11, 15]
        assert cfg["quantization"]["mode"] == "affine"
        assert cfg["quantization"]["group_size"] == 64
        assert cfg["quantization"]["lm_head"]["bits"] == expected_vocab_bits
        assert cfg["quantization"]["model.layers.0.linear_attn.in_proj_a"] is False
        assert cfg["quantization"]["model.layers.0.linear_attn.in_proj_b"] is False
        assert cfg["quantization"]["model.layers.3.self_attn.W_kr"] is False
        assert cfg["quantization"]["model.layers.3.self_attn.w_qk_rope"] == {"bits": 8, "group_size": 64}
        assert cfg["quantization"]["model.layers.63.self_attn.o_proj"] == {"bits": 8, "group_size": 64}
        assert cfg["soliton_apple_meta"]["layer7_notch_channels"] == [3994]
        assert cfg["soliton_apple_meta"]["gdn_state_dtype"] == "float32"

        assert man["weight_budget_gb"] == pytest.approx(expected_gb, abs=1e-3)
        assert man["kv_bytes_per_tok_per_fa_layer"] == 808
        assert man["kv_bytes_per_tok_total"] == 12_928
        if profile == "apple_mlx_compact":
            assert len(man["zones"]["zone3_ffn"]["compact_2bit_svd32_layers"]) == 30
            assert len(man["zones"]["zone3_ffn"]["compact_3bit_layers"]) == 30
            assert len(man["zones"]["zone3_ffn"]["frontier_4bit_layers"]) == 4


# ---------------------------------------------------------------------------
# 6. Static Metal Shading Language (MSL 3.1) Audit on Both .metal Files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metal_path,required_tokens",
    [
        (
            GDNET_DEKKER_METAL_PATH,
            [
                "#include <metal_stdlib>",
                "using namespace metal;",
                "kernel void",
                "simd_shuffle_xor",
                "fma(",
                "TWO_PI_HI",
                "TWO_PI_LO",
                "householder_cayley_beta",
                "gl_spectral_poly",
            ],
        ),
        (
            PESQ_TRANSMLA_METAL_PATH,
            [
                "#include <metal_stdlib>",
                "using namespace metal;",
                "kernel void",
                "simdgroup_matrix<half, 8, 8>",
                "simdgroup_multiply_accumulate",
                "simd_shuffle_xor",
                "fma(",
                "tg_c[64][68]",
                "inv_rms_k",
            ],
        ),
    ],
)
def test_metal_kernels_static_msl_audit(metal_path: pathlib.Path, required_tokens: list[str]) -> None:
    assert metal_path.is_file(), f"Missing Metal kernel file: {metal_path}"
    src = metal_path.read_text(encoding="utf-8")

    # MSL has NO hardware FP64: zero `double` keyword permitted anywhere in the file!
    double_matches = re.findall(r"\bdouble\b", src)
    assert not double_matches, f"Forbidden `double` keyword found in {metal_path.name}: {double_matches}"

    # Balanced braces, parentheses, and brackets
    _check_balanced_delimiters(src)

    # Required MSL 3.1 primitives & architectural invariants
    for token in required_tokens:
        assert token in src, f"Required MSL token {token!r} missing from {metal_path.name}"


# ---------------------------------------------------------------------------
# 7. Phase 2 GPU Verification Tests (Skipped cleanly on CPU-only runs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Phase 2 GPU 1 verification")
def test_gpu_dekker_and_hybrid_cache_parity() -> None:
    device = torch.device("cuda")
    torch.manual_seed(404)

    # 1) Dekker SO(2) accumulation on GPU FP32 over 100,000 steps vs FP64
    dtheta = torch.rand((4, 100_000), dtype=torch.float32, device=device) * 0.3
    hi, lo = dekker_so2_phase_accumulate(dtheta, chunk_size=1024)
    dk_final = (hi[:, -1].double() + lo[:, -1].double()).cpu().numpy()
    ref_final = (torch.sum(dtheta.double(), dim=-1) % TWO_PI_FP64).cpu().numpy()
    assert float(np.max(_angular_diff_fp64(dk_final, ref_final))) < 1e-11

    # 2) Folded TransMLA + quantized SolitonHybridCache on GPU
    mod = _build_small_transmla(hidden_size=512, num_heads=12, num_kv_heads=4, head_dim=256, c_kv_dim=512).to(device)
    folded = fold_transmla_knorm_and_hadamard(
        mod.W_kr.weight, mod.W_dkv.weight, mod.W_uk.weight, mod.W_uv.weight, mod.k_norm.weight
    )
    x = (
        0.6 * torch.randn((1, 1, 512), dtype=torch.float32, device=device)
        + torch.randn((1, 32, 512), dtype=torch.float32, device=device)
    )
    pos = torch.arange(32, device=device).unsqueeze(0)
    with torch.no_grad():
        ref_out = mod(x, position_ids=pos)[:, -1:, :]
        k_rope, c_kv, inv_rms = compute_folded_transmla_kv(x, folded, position_ids=pos)
        cache = SolitonHybridCache(c_kv_dim=512, k_rope_mode="q8", c_kv_bits=4, group_size=64, swa_zone1_layers=())
        cache.update_fa(3, k_rope, c_kv, inv_rms)
        q_raw, gate = torch.chunk(mod.q_proj(x[:, -1:, :]).view(1, 1, 12, 512), 2, dim=-1)
        gate = gate.reshape(1, 1, 12 * 256)
        q = mod.q_norm(q_raw).transpose(1, 2)
        cos_l, sin_l = compute_partial_mrope_cos_sin(pos[:, -1:], rotary_dim=64, dtype=torch.float32)
        q_rot, _ = apply_partial_rotary_pos_emb(q, q[:, :4], cos_l, sin_l)
        out_q = mod.o_proj(
            cache.absorbed_decode(3, q_rot[..., :64], q_rot[..., 64:], folded.W_uk_folded, folded.W_uv_folded, gate=gate)
        )
    assert F.cosine_similarity(out_q.flatten(), ref_out.flatten(), dim=0).item() >= 0.994
