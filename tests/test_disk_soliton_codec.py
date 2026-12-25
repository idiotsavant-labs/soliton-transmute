"""Comprehensive CPU test suite for the Solitonic On-Disk Compression Framework (``.solpak`` v1)."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import zlib

import numpy as np
import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from soliton_transmute.disk_codec import (  # noqa: E402
    E8P_NZ_COUNT,
    E8P_NZ_MASK,
    SOLPAK_MAGIC,
    SolPakIntegrityError,
    SolPakReader,
    SolPakWriter,
    adaptive_compress_stream,
    adaptive_decompress_stream,
    bitplane_split_w3_decode,
    bitplane_split_w3_encode,
    bitplane_split_w4_decode,
    bitplane_split_w4_encode,
    e8p_canonicalize_signs,
    e8p_ecvq_quantize_matrix,
    e8p_section_decode,
    e8p_section_encode,
    e8p_zero_sign_elide_decode,
    e8p_zero_sign_elide_encode,
    log_scale_delta_decode,
    log_scale_delta_encode,
    moe_centroid_delta_pack,
    moe_centroid_delta_unpack,
    moe_independent_pack,
    moe_independent_unpack,
    rans_decode_u8,
    rans_encode_u8,
    svd_bound_state_pack,
    svd_bound_state_unpack,
)
from soliton_transmute.quant_v3.e8_svd import (  # noqa: E402
    _quant_sym_group_w4,
    _unpack_sign_bits,
    apply_block_hadamard,
    build_e8p_abs_codebook,
    e8p_quantize_matrix,
    quantize_lloyd_max_3bit,
)


def _pack_w3_raw(q3: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(q3, dtype=np.uint8).ravel()
    pad = (-flat.size) % 8
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    g = flat.reshape(-1, 8).astype(np.uint32)
    packed24 = (
        g[:, 0]
        | (g[:, 1] << 3)
        | (g[:, 2] << 6)
        | (g[:, 3] << 9)
        | (g[:, 4] << 12)
        | (g[:, 5] << 15)
        | (g[:, 6] << 18)
        | (g[:, 7] << 21)
    )
    return np.stack(
        [packed24 & 0xFF, (packed24 >> 8) & 0xFF, (packed24 >> 16) & 0xFF], axis=1
    ).astype(np.uint8).ravel().tobytes()


def _pack_w4_raw(q4: np.ndarray) -> bytes:
    u4 = (np.ascontiguousarray(q4, dtype=np.int8).ravel().astype(np.int16) + 8).astype(np.uint8)
    if u4.size % 2 == 1:
        u4 = np.append(u4, np.uint8(0))
    return (u4[0::2] | (u4[1::2] << 4)).tobytes()


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / max(np.linalg.norm(a64) * np.linalg.norm(b64), 1e-12))


# ---------------------------------------------------------------------------
# 1. Exact Losslessness (Delta == 0) Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", [0, 1, 7, 128, 4099, 65536])
def test_rans_u8_exact_roundtrip_various_distributions(length: int) -> None:
    rng = np.random.default_rng(100 + length)
    # Skewed Gaussian-like uint8 distribution
    if length == 0:
        arr = np.empty(0, dtype=np.uint8)
    else:
        arr = np.clip(np.round(rng.standard_normal(length) * 3.0) + 12, 0, 255).astype(np.uint8)
    blob = rans_encode_u8(arr)
    rec = rans_decode_u8(blob, length=length)
    assert rec.dtype == np.uint8
    assert np.array_equal(arr, rec)

    # Constant stream
    if length > 0:
        const = np.full(length, 42, dtype=np.uint8)
        c_blob = rans_encode_u8(const)
        assert len(c_blob) <= 8
        assert np.array_equal(const, rans_decode_u8(c_blob, length=length))


def test_rans_u8_dense_256_alphabet_and_length_check() -> None:
    rng = np.random.default_rng(77)
    # Guarantee all 256 byte values appear so dense frequency table mode is exercised
    arr = np.concatenate([np.arange(256, dtype=np.uint8), rng.integers(0, 256, size=20000, dtype=np.uint8)])
    blob = rans_encode_u8(arr)
    rec = rans_decode_u8(blob, length=arr.size)
    assert np.array_equal(arr, rec)

    with pytest.raises(ValueError, match="length mismatch"):
        rans_decode_u8(blob, length=arr.size + 1)


def test_e8p_zero_sign_elide_exact_lossless_and_canonical() -> None:
    # Verify exact E8P codebook non-zero counts match build_e8p_abs_codebook
    cb = build_e8p_abs_codebook(torch.float32)
    assert int(E8P_NZ_COUNT[0]) == 0
    assert np.all(E8P_NZ_COUNT[1:29] == 2)
    assert np.all(E8P_NZ_COUNT[29:] == 8)

    rng = np.random.default_rng(123)
    # Mix all shells (0^8), (1^2, 0^6), and half-integer shells with arbitrary dirty zero-sign bits
    e8_idx = rng.choice(np.arange(256, dtype=np.uint8), size=(64, 128))
    e8_idx[:20, :] = rng.integers(0, 29, size=(20, 128), dtype=np.uint8)
    e8_sign = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)

    packed = e8p_zero_sign_elide_encode(e8_idx, e8_sign)
    expected_bits = int(E8P_NZ_COUNT[e8_idx].sum())
    assert len(packed) == (expected_bits + 7) // 8
    assert len(packed) < e8_sign.size  # Zero-sign elision strictly saves bytes

    rec_sign = e8p_zero_sign_elide_decode(e8_idx, packed)
    canon_sign = e8p_canonicalize_signs(e8_idx, e8_sign)
    assert np.array_equal(rec_sign, canon_sign)
    # Zero-coordinate sign bits are strictly 0
    assert np.all((rec_sign & (~E8P_NZ_MASK[e8_idx])) == 0)

    # Dequantized float weights must be 100% bit-for-bit identical (Delta == 0.0)
    chosen = cb[torch.from_numpy(e8_idx).long()]
    deq_orig = chosen * _unpack_sign_bits(torch.from_numpy(e8_sign), torch.float32)
    deq_rec = chosen * _unpack_sign_bits(torch.from_numpy(rec_sign), torch.float32)
    assert torch.equal(deq_orig, deq_rec)


@pytest.mark.parametrize("shape", [(0,), (17,), (64, 128), (33, 65)])
def test_bitplane_split_w4_and_w3_exact_lossless(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(321)
    # W4 symmetric [-7, 7]
    q4_sym = rng.integers(-7, 8, size=shape, dtype=np.int8)
    rec4_sym = bitplane_split_w4_decode(bitplane_split_w4_encode(q4_sym), shape)
    assert rec4_sym.dtype == np.int8
    assert np.array_equal(q4_sym, rec4_sym)

    # W4 full asymmetric [-8, 7]
    q4_full = rng.integers(-8, 8, size=shape, dtype=np.int8)
    rec4_full = bitplane_split_w4_decode(bitplane_split_w4_encode(q4_full), shape)
    assert np.array_equal(q4_full, rec4_full)

    # W3 Lloyd-Max {0..7}
    q3 = rng.integers(0, 8, size=shape, dtype=np.uint8)
    rec3 = bitplane_split_w3_decode(bitplane_split_w3_encode(q3), shape)
    assert rec3.dtype == np.uint8
    assert np.array_equal(q3, rec3)


# ---------------------------------------------------------------------------
# 2. Compression Beats Raw AND Generic zlib on Hadamard-Rotated Gaussians
# ---------------------------------------------------------------------------


def test_solpak_beats_raw_and_zlib_on_hadamard_gaussian_w2_w3_w4() -> None:
    torch.manual_seed(2026)
    w = torch.randn(256, 1024, dtype=torch.float32)
    w_rot, _ = apply_block_hadamard(w, block_size=256)
    n_weights = w.numel()

    # 1) W2_E8 (disk-aware ECVQ lossless: effective bpw strictly < 1.65!)
    cb_ec, sgn_ec, _sc_ec, _ = e8p_ecvq_quantize_matrix(w_rot, group_size=64, rd_lambda=0.25, num_iters=4)
    raw_w2 = cb_ec.numpy().tobytes() + sgn_ec.numpy().tobytes()
    zlib_w2 = zlib.compress(raw_w2, level=6)
    sol_w2 = e8p_section_encode(cb_ec, sgn_ec)
    cb_rec, sgn_rec = e8p_section_decode(sol_w2, tuple(cb_ec.shape))
    assert np.array_equal(cb_ec.numpy(), cb_rec)
    assert np.array_equal(e8p_canonicalize_signs(cb_ec, sgn_ec), sgn_rec)
    eff_bpw_w2 = len(sol_w2) * 8.0 / n_weights
    assert len(sol_w2) < len(raw_w2)
    assert len(sol_w2) < len(zlib_w2)
    assert eff_bpw_w2 < 1.65, f"Expected lossless W2_E8 effective bpw < 1.65, got {eff_bpw_w2:.4f}"

    # Also verify standard MSE-optimal lam=0 E8P beats both raw and zlib losslessly
    cb_mse, sgn_mse, _, _ = e8p_quantize_matrix(w_rot, group_size=64, num_iters=2)
    raw_mse = cb_mse.numpy().tobytes() + sgn_mse.numpy().tobytes()
    sol_mse = e8p_section_encode(cb_mse, sgn_mse)
    assert len(sol_mse) < len(raw_mse)
    assert len(sol_mse) < len(zlib.compress(raw_mse, level=6))

    # 2) W3_LLOYD (exact lossless beats raw 3-bit packed AND generic zlib)
    res3 = quantize_lloyd_max_3bit(w, group_size=64, use_hadamard=True, hadamard_block=256)
    q3_np = res3.qcodes.numpy()
    raw_w3 = _pack_w3_raw(q3_np)
    zlib_w3 = zlib.compress(raw_w3, level=6)
    sol_w3 = bitplane_split_w3_encode(q3_np)
    assert np.array_equal(q3_np, bitplane_split_w3_decode(sol_w3, q3_np.shape))
    assert len(sol_w3) < len(raw_w3)
    assert len(sol_w3) < len(zlib_w3)
    assert (len(sol_w3) * 8.0 / n_weights) < 2.90

    # 3) W4_SYM_G64 (exact lossless beats raw 4-bit packed AND generic zlib)
    q4_t, _, _ = _quant_sym_group_w4(w_rot, group_size=64)
    q4_np = q4_t.numpy()
    raw_w4 = _pack_w4_raw(q4_np)
    zlib_w4 = zlib.compress(raw_w4, level=6)
    sol_w4 = bitplane_split_w4_encode(q4_np)
    assert np.array_equal(q4_np, bitplane_split_w4_decode(sol_w4, q4_np.shape))
    assert len(sol_w4) < len(raw_w4)
    assert len(sol_w4) < len(zlib_w4)
    assert (len(sol_w4) * 8.0 / n_weights) < 3.60


# ---------------------------------------------------------------------------
# 3. Group Scales, SVD_32, and MoE Spectral Centroid Tests
# ---------------------------------------------------------------------------


def test_log_scale_delta_compression_and_accuracy() -> None:
    rng = np.random.default_rng(42)
    row_base = np.exp(rng.normal(-2.5, 0.45, size=(512, 1))).astype(np.float32)
    group_jitter = np.exp(rng.normal(0.0, 0.08, size=(512, 32))).astype(np.float32)
    scales = (row_base * group_jitter).astype(np.float16)

    blob = log_scale_delta_encode(scales)
    rec = log_scale_delta_decode(blob)
    assert rec.shape == scales.shape
    assert rec.dtype == np.float16

    ratio = scales.nbytes / len(blob)
    rel_err = np.abs(rec.astype(np.float32) - scales.astype(np.float32)) / np.maximum(
        scales.astype(np.float32), 1e-7
    )
    max_rel = float(rel_err.max())
    assert ratio >= 2.5, f"Expected >= 2.5x scale compression, got {ratio:.2f}x"
    assert max_rel < 0.015, f"Expected < 1.5% max relative error, got {max_rel * 100:.2f}%"

    # Extreme dynamic range (>12 octaves) fallback still guarantees <1.5% max rel error
    wide = scales.astype(np.float32).copy()
    wide[0, 0] = 1e-4
    wide[-1, -1] = 10.0
    wide_fp16 = wide.astype(np.float16)
    wide_rec = log_scale_delta_decode(log_scale_delta_encode(wide_fp16))
    wide_rel = float(
        (
            np.abs(wide_rec.astype(np.float32) - wide_fp16.astype(np.float32))
            / np.maximum(wide_fp16.astype(np.float32), 1e-7)
        ).max()
    )
    assert wide_rel < 0.015


def test_svd_bound_state_pack_compression_and_cosine() -> None:
    rng = np.random.default_rng(99)
    out_f, rank, in_f = 512, 32, 1024
    sig = np.exp(-np.linspace(0.0, 2.2, rank)).astype(np.float32)
    b1 = (rng.standard_normal((out_f, rank)).astype(np.float32) * np.sqrt(sig)[None, :]).astype(np.float16)
    a1 = (rng.standard_normal((rank, in_f)).astype(np.float32) * np.sqrt(sig)[:, None]).astype(np.float16)

    # Standalone packing
    raw_bytes = b1.nbytes + a1.nbytes
    blob_standalone = svd_bound_state_pack(b1, a1)
    b1_rec, a1_rec = svd_bound_state_unpack(blob_standalone)
    assert b1_rec.shape == b1.shape and a1_rec.shape == a1.shape
    ratio = raw_bytes / len(blob_standalone)
    cos = _cosine_sim(
        b1.astype(np.float32) @ a1.astype(np.float32),
        b1_rec.astype(np.float32) @ a1_rec.astype(np.float32),
    )
    assert ratio >= 2.0, f"Expected >= 2.0x SVD compression, got {ratio:.2f}x"
    assert cos >= 0.999, f"Expected SVD cosine >= 0.999, got {cos:.6f}"

    # Cross-layer fiber coherence packing
    b2 = (0.85 * b1.astype(np.float32) + 0.52 * rng.standard_normal((out_f, rank)).astype(np.float32) * np.sqrt(sig)[None, :]).astype(np.float16)
    a2 = (0.85 * a1.astype(np.float32) + 0.52 * rng.standard_normal((rank, in_f)).astype(np.float32) * np.sqrt(sig)[:, None]).astype(np.float16)
    blob_fiber = svd_bound_state_pack(b2, a2, prev_svd_b=b1, prev_svd_a=a1)
    b2_rec, a2_rec = svd_bound_state_unpack(blob_fiber, prev_svd_b=b1, prev_svd_a=a1)
    cos_fiber = _cosine_sim(
        b2.astype(np.float32) @ a2.astype(np.float32),
        b2_rec.astype(np.float32) @ a2_rec.astype(np.float32),
    )
    assert (raw_bytes / len(blob_fiber)) >= 2.0
    assert cos_fiber >= 0.999


def test_moe_centroid_delta_beats_independent_compression() -> None:
    rng = np.random.default_rng(777)
    num_experts, rows, cols = 24, 64, 256
    shared = rng.standard_normal((rows, cols)).astype(np.float32) * 0.85
    experts = [
        shared + rng.standard_normal((rows, cols)).astype(np.float32) * 0.28
        for _ in range(num_experts)
    ]

    blob_centroid = moe_centroid_delta_pack(experts, bits=4, group_size=64)
    blob_indep = moe_independent_pack(experts, bits=4, group_size=64)
    assert len(blob_centroid) < len(blob_indep) * 0.80, (
        f"Expected Centroid+Delta ({len(blob_centroid)} B) to beat independent ({len(blob_indep)} B) by >20%"
    )

    rec_centroid = moe_centroid_delta_unpack(blob_centroid)
    rec_indep = moe_independent_unpack(blob_indep)
    assert len(rec_centroid) == num_experts
    cos_centroid = float(np.mean([_cosine_sim(e, r) for e, r in zip(experts, rec_centroid)]))
    cos_indep = float(np.mean([_cosine_sim(e, r) for e, r in zip(experts, rec_indep)]))
    assert cos_centroid >= 0.99
    assert cos_centroid >= cos_indep - 0.002


# ---------------------------------------------------------------------------
# 4. .solpak v1 Binary Container Roundtrip & SHA-256 Tamper Detection
# ---------------------------------------------------------------------------


def test_solpak_container_roundtrip_and_sha256_tamper_detection(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    w = torch.randn(64, 256)
    w_rot, _ = apply_block_hadamard(w, 256)

    cb_ec, sgn_ec, sc_ec, _ = e8p_ecvq_quantize_matrix(w_rot, group_size=64, rd_lambda=0.25)
    res3 = quantize_lloyd_max_3bit(w, group_size=64, use_hadamard=True, hadamard_block=256)
    q4, sc4, _ = _quant_sym_group_w4(w_rot, group_size=64)
    norm_fp32 = rng.standard_normal(256).astype(np.float32)

    pak_path = tmp_path / "model.solpak"
    with SolPakWriter(pak_path, manifest={"model": "test-27b", "profile": "solpak_v1"}) as writer:
        writer.add_w2_e8("l0.w2", cb_ec, sgn_ec)
        writer.add_w3_lloyd("l0.w3", res3.qcodes)
        writer.add_w4_sym("l0.w4", q4)
        writer.add_scales("l0.scales", sc4)
        writer.add_raw_tensor("l0.norm", norm_fp32, section_type="ZONE1_FP32")

    raw_bytes = pak_path.read_bytes()
    assert raw_bytes[:4] == SOLPAK_MAGIC

    with SolPakReader(pak_path) as reader:
        assert reader.manifest["model"] == "test-27b"
        assert reader.verify_all()
        cb_r, sgn_r = reader.read_section("l0.w2")
        assert np.array_equal(cb_ec.numpy(), cb_r)
        assert np.array_equal(e8p_canonicalize_signs(cb_ec, sgn_ec), sgn_r)
        assert np.array_equal(res3.qcodes.numpy(), reader.read_section("l0.w3"))
        assert np.array_equal(q4.numpy(), reader.read_section("l0.w4"))
        assert np.array_equal(norm_fp32, reader.read_section("l0.norm"))

        rep = reader.section_report()
        assert rep["num_sections"] == 5
        assert rep["file_bytes"] < rep["total_raw_bytes"]
        assert set(rep["by_type"].keys()) == {"W2_E8", "W3_LLOYD", "W4_SYM", "SCALES", "ZONE1_FP32"}

    # Tamper detection 1: flip 1 bit in payload -> whole-file SHA-256 fails on open
    tampered = bytearray(raw_bytes)
    tampered[len(tampered) // 2] ^= 0x01
    tampered_path = tmp_path / "tampered.solpak"
    tampered_path.write_bytes(bytes(tampered))
    with pytest.raises(SolPakIntegrityError, match="SHA-256"):
        SolPakReader(tampered_path)

    # Tamper detection 2: bypass whole-file hash -> per-section SHA-256 STILL catches tampering
    with SolPakReader(tampered_path, verify_file_hash=False) as reader_nofile:
        with pytest.raises(SolPakIntegrityError, match="SHA-256"):
            reader_nofile.verify_all()


# ---------------------------------------------------------------------------
# 5. CLI Benchmark Smoke Test (--quick)
# ---------------------------------------------------------------------------


def test_bench_disk_soliton_codec_quick_cli() -> None:
    script = REPO_ROOT / "scripts" / "bench_disk_soliton_codec.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--quick"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Benchmark failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "@@TP pasos=" in proc.stdout
    assert "@@TP hecho=9 total=9 unidad=secciones" in proc.stdout
    assert "EXACT (Delta=0)" in proc.stdout
    assert "Projected Model On-Disk Budgets" in proc.stdout
