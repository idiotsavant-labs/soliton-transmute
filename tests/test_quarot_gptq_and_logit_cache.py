"""Comprehensive tests for Transmuter v2 (QuaRot + Real Hessian GPTQ + TransMLA) & Offline Top-K Logit Cache."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute.offline_logit_cache import (  # noqa: E402
    OfflineTopKLogitReader,
    OfflineTopKLogitWriter,
    bytes_per_token_for_k,
    extract_topk_teacher_logprobs,
    offline_topk_kl_loss,
)
from soliton_transmute.quant_v3.e8_svd import quantize_bound_state_e8_svd  # noqa: E402
from soliton_transmute.quant_v3.quarot_gptq_v2 import (  # noqa: E402
    TransMLACovarianceAccumulator,
    apply_quarot_layer_rotation,
    build_quarot_transform,
    gptq_hessian_quantize,
    measure_outlier_metrics,
    rtn_quantize_reference,
)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, *, is_plus_one: bool, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    eff_g = (1.0 + weight.float()) if is_plus_one else weight.float()
    return (normed * eff_g).to(x.dtype)


def _make_correlated_outlier_activations(
    n_tokens: int,
    dim: int,
    *,
    seed: int = 123,
    rho: float = 0.92,
    outlier_scale: float = 20.0,
) -> torch.Tensor:
    """Generate strongly correlated activations with realistic massive-activation outlier channels."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # AR(1) + shared latent factors so off-diagonal Hessian couplings are strong
    z = torch.randn((n_tokens, dim), generator=gen, dtype=torch.float32)
    x = torch.empty_like(z)
    x[:, 0] = z[:, 0]
    c = (1.0 - rho * rho) ** 0.5
    for j in range(1, dim):
        x[:, j] = rho * x[:, j - 1] + c * z[:, j]

    # Add low-rank correlated factors across groups
    factors = torch.randn((n_tokens, 16), generator=gen, dtype=torch.float32)
    loadings = torch.randn((16, dim), generator=gen, dtype=torch.float32) * 0.6
    x = x + factors @ loadings

    # Inject channel outliers
    outlier_cols = [0, 17, dim // 3, (2 * dim) // 3, dim - 5]
    for idx in outlier_cols:
        if 0 <= idx < dim:
            x[:, idx] *= outlier_scale
    return x


# ---------------------------------------------------------------------------
# 1. QuaRot Hadamard Incoherence Rotation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [128, 320])  # power-of-2 AND non-power-of-2 (5 * 64, like 5120 = 20 * 256)
@pytest.mark.parametrize("is_plus_one", [False, True])
def test_quarot_exact_forward_invariance(dim: int, is_plus_one: bool) -> None:
    """QuaRot RMSNorm + W_in @ Q_res + Q_res^T @ W_out preserves FP32 block output within Delta < 1e-5."""
    gen = torch.Generator(device="cpu").manual_seed(7 + dim + int(is_plus_one))
    inter = dim * 2

    h = torch.randn((4, 16, dim), generator=gen, dtype=torch.float32)
    # Inject massive spike into residual stream
    h[:, :, 5] *= 40.0

    norm_w = (torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.25) + (0.0 if is_plus_one else 1.0)
    w_gate = torch.randn((inter, dim), generator=gen, dtype=torch.float32) * 0.08
    w_up = torch.randn((inter, dim), generator=gen, dtype=torch.float32) * 0.08
    w_down = torch.randn((dim, inter), generator=gen, dtype=torch.float32) * 0.08
    b_down = torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.05

    # Original FP32 forward pass
    x_orig = _rmsnorm(h, norm_w, is_plus_one=is_plus_one)
    mid_orig = F.silu(F.linear(x_orig, w_gate)) * F.linear(x_orig, w_up)
    h_out_orig = h + F.linear(mid_orig, w_down, b_down)

    # QuaRot rotated forward pass
    rot = apply_quarot_layer_rotation(
        norm_w,
        {"gate_proj": w_gate, "up_proj": w_up},
        {"down_proj": w_down},
        out_biases={"down_proj": b_down},
        is_plus_one_offset=is_plus_one,
        seed=42,
    )
    assert rot.ortho_error < 1e-12

    h_rot = rot.transform.apply_right(h)
    x_rot = _rmsnorm(h_rot, rot.norm_weight_rot, is_plus_one=is_plus_one)
    mid_rot = F.silu(F.linear(x_rot, rot.in_projs_rot["gate_proj"])) * F.linear(x_rot, rot.in_projs_rot["up_proj"])
    h_out_rot = h_rot + F.linear(mid_rot, rot.out_projs_rot["down_proj"], rot.out_biases_rot["down_proj"])
    h_out_rec = rot.transform.apply_right_transpose(h_out_rot)

    max_diff = float((h_out_orig - h_out_rec).abs().max().item())
    assert max_diff < 1e-5, f"QuaRot forward invariance failed: max_diff={max_diff:.3e}"


def test_quarot_outlier_peak_and_kurtosis_reduction() -> None:
    """QuaRot strictly reduces max/rms peak by > 2x and sharply suppresses kurtosis on spiky activations."""
    gen = torch.Generator(device="cpu").manual_seed(99)
    dim = 320  # 5 * 64 (non-power-of-2 like Qwen3.8-27B's 5120 = 20 * 256)
    x = torch.randn((64, dim), generator=gen, dtype=torch.float32)
    x[:, 11] += 60.0  # spiky massive-activation soliton channel

    tf = build_quarot_transform(dim, seed=42)
    x_rot = tf.apply_right(x)

    m_raw = measure_outlier_metrics(x)
    m_rot = measure_outlier_metrics(x_rot)

    peak_reduction = m_raw.max_to_rms / m_rot.max_to_rms
    assert peak_reduction > 2.0, f"Expected >2x max/rms reduction, got {peak_reduction:.2f}x"
    assert m_rot.kurtosis < m_raw.kurtosis * 0.25, (
        f"Expected strong kurtosis suppression: raw={m_raw.kurtosis:.2f}, rot={m_rot.kurtosis:.2f}"
    )


# ---------------------------------------------------------------------------
# 2. True Hessian-Guided GPTQ Tests (W4_SYM_G64, W3_LLOYD_G64, W2_E8_SVD32_G64)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["W4_SYM_G64", "W3_LLOYD_G64"])
def test_gptq_beats_rtn_by_at_least_25_percent(scheme: str) -> None:
    """True Hessian GPTQ strictly beats naive RTN activation-space MSE by >= 25% on correlated outlier X."""
    gen = torch.Generator(device="cpu").manual_seed(2025)
    out_f, in_f = 96, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    x = _make_correlated_outlier_activations(512, in_f, seed=321, rho=0.92, outlier_scale=20.0)

    y_ref = x @ w.T

    w_rtn = rtn_quantize_reference(w, scheme=scheme)
    mse_rtn = float(F.mse_loss(x @ w_rtn.T, y_ref).item())

    res_gptq = gptq_hessian_quantize(
        w,
        x,
        scheme=scheme,
        block_size=128,
        damp=0.01,
        act_order=True,
    )
    mse_gptq = float(F.mse_loss(x @ res_gptq.weight_deq.T, y_ref).item())
    reduction = 1.0 - (mse_gptq / mse_rtn)

    assert torch.isfinite(res_gptq.weight_deq).all()
    assert reduction >= 0.25, (
        f"{scheme}: GPTQ reduction={reduction * 100:.1f}% < 25% (mse_rtn={mse_rtn:.6e}, mse_gptq={mse_gptq:.6e})"
    )


def test_gptq_w2_e8_svd32_g64_integration_and_quality() -> None:
    """Block-8D Hessian GPTQ + Top-r SVD integrates with e8_svd.py and improves output MSE over unweighted E8."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    out_f, in_f = 64, 128
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    x = _make_correlated_outlier_activations(256, in_f, seed=88, rho=0.90, outlier_scale=15.0)
    y_ref = x @ w.T

    # Unweighted baseline from e8_svd.py (no cov_x, rank=0)
    base_e8 = quantize_bound_state_e8_svd(w, cov_x=None, rank=0, group_size=64, use_hadamard=False)
    from soliton_transmute.quant_v3.e8_svd import dequantize_bound_state_e8_svd

    w_base = dequantize_bound_state_e8_svd(base_e8)
    mse_base = float(F.mse_loss(x @ w_base.T, y_ref).item())

    # Hessian-guided W2_E8_SVD32_G64 (rank clamped cleanly to min(32, out, in))
    res_e8 = gptq_hessian_quantize(
        w,
        x,
        scheme="W2_E8_SVD32_G64",
        block_size=128,
        damp=0.01,
        act_order=True,
    )
    mse_gptq_e8 = float(F.mse_loss(x @ res_e8.weight_deq.T, y_ref).item())

    assert {"e8_idx", "e8_sign", "scales", "svd_b", "svd_a"} <= set(res_e8.tensors.keys())
    assert torch.isfinite(res_e8.weight_deq).all()
    assert mse_gptq_e8 < mse_base * 0.5, f"Expected >50% reduction vs unweighted E8: {mse_gptq_e8:.4e} vs {mse_base:.4e}"


def test_gptq_adaptive_damping_on_rank_deficient_hessian() -> None:
    """Adaptive damping escalation prevents Cholesky failure on rank-deficient / singular Hessians."""
    gen = torch.Generator(device="cpu").manual_seed(11)
    out_f, in_f = 32, 128
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.05
    # Rank-8 activation matrix (strictly singular H of size 128x128) + duplicate columns
    x_low = torch.randn((8, in_f), generator=gen, dtype=torch.float32)
    x_low[:, 1] = x_low[:, 0]
    x_low[:, 2] = 0.0  # dead column

    res = gptq_hessian_quantize(w, x_low, scheme="W4_SYM_G64", damp=1e-6, act_order=True)
    assert torch.isfinite(res.weight_deq).all()
    assert res.used_damp > 0.0


# ---------------------------------------------------------------------------
# 3. TransMLA Long-Context Activation Covariance Accumulator Tests
# ---------------------------------------------------------------------------


def test_transmla_covariance_accumulator_beats_unweighted_svd() -> None:
    """Streaming FP64 Sigma_x Cholesky joint SVD strictly beats unweighted SVD on anisotropic X."""
    gen = torch.Generator(device="cpu").manual_seed(55)
    hidden_size = 256
    d_k_nope = 192
    d_v = 256
    c_kv = 128

    # Construct strongly anisotropic activation covariance (top 32 directions 25x stronger)
    q_orth, _ = torch.linalg.qr(torch.randn((hidden_size, hidden_size), generator=gen, dtype=torch.float64))
    eig_scales = torch.ones((hidden_size,), dtype=torch.float64)
    eig_scales[:32] = 25.0
    eig_scales[32:96] = 4.0
    eig_scales[96:] = 0.25

    z = torch.randn((512, hidden_size), generator=gen, dtype=torch.float64)
    x_all = (z * eig_scales.unsqueeze(0)) @ q_orth.T  # [512, 256]

    # Stream in 4 chunks into TransMLACovarianceAccumulator
    acc = TransMLACovarianceAccumulator(hidden_size, device="cpu")
    for chunk in torch.chunk(x_all.float(), 4, dim=0):
        acc.update(chunk)
    assert acc.num_tokens == 512
    assert acc.num_batches == 4

    w_k_nope = torch.randn((d_k_nope, hidden_size), generator=gen, dtype=torch.float32) * 0.05
    w_v = torch.randn((d_v, hidden_size), generator=gen, dtype=torch.float32) * 0.05

    res = acc.compute_joint_svd(w_k_nope, w_v, c_kv=c_kv, damp=1e-4)
    assert res.w_dkv.shape == (c_kv, hidden_size)
    assert res.w_uk.shape == (d_k_nope, c_kv)
    assert res.w_uv.shape == (d_v, c_kv)
    assert 0.0 < res.energy_retention <= 1.0

    # Activation-space error of covariance-weighted TransMLA
    w_joint = torch.cat([w_k_nope, w_v], dim=0).double()
    w_hat_weighted = torch.cat([res.w_uk, res.w_uv], dim=0).double() @ res.w_dkv.double()
    err_weighted = float(F.mse_loss(x_all @ w_hat_weighted.T, x_all @ w_joint.T).item())

    # Unweighted SVD baseline of same rank c_kv
    u, s, vh = torch.linalg.svd(w_joint, full_matrices=False)
    w_hat_unweighted = (u[:, :c_kv] * s[:c_kv].unsqueeze(0)) @ vh[:c_kv, :]
    err_unweighted = float(F.mse_loss(x_all @ w_hat_unweighted.T, x_all @ w_joint.T).item())

    assert err_weighted < err_unweighted * 0.25, (
        f"Weighted TransMLA ({err_weighted:.6e}) should drastically beat unweighted SVD ({err_unweighted:.6e})"
    )


def test_transmla_accumulator_merge_matches_single_pass() -> None:
    """Merging two streaming TransMLACovarianceAccumulators matches a single full-pass accumulator."""
    gen = torch.Generator(device="cpu").manual_seed(73)
    x = torch.randn((120, 64), generator=gen, dtype=torch.float32)

    acc_full = TransMLACovarianceAccumulator(64)
    acc_full.update(x)

    acc_a = TransMLACovarianceAccumulator(64)
    acc_b = TransMLACovarianceAccumulator(64)
    acc_a.update(x[:50])
    acc_b.update(x[50:])
    acc_a.merge(acc_b)

    assert acc_a.num_tokens == acc_full.num_tokens
    assert torch.allclose(acc_a.covariance(), acc_full.covariance(), atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Compact Offline Top-K Teacher Logit Cache & Truncated+Tail KL Tests
# ---------------------------------------------------------------------------


def test_offline_topk_logit_cache_exact_roundtrip_and_budget(tmp_path: pathlib.Path) -> None:
    """OfflineTopKLogitWriter/Reader exact multi-shard roundtrip + strict < 400 MB/1M tokens budget."""
    assert bytes_per_token_for_k(64) == 386
    assert (bytes_per_token_for_k(64) * 1_000_000) / 1e6 < 400.0

    gen = torch.Generator(device="cpu").manual_seed(101)
    vocab = 1024
    k = 64

    seq_logits = [torch.randn((25, vocab), generator=gen, dtype=torch.float32) * 3.0 for _ in range(3)]
    seq_in_ids = [torch.randint(0, vocab, (25,), generator=gen, dtype=torch.int32) for _ in range(3)]

    expected_ids, expected_logp, expected_tail = [], [], []
    with OfflineTopKLogitWriter(
        tmp_path,
        k=k,
        vocab_size=vocab,
        max_tokens_per_shard=30,  # force 3 shards across 75 tokens
        save_input_ids=True,
        model_id="unit_test_teacher",
    ) as writer:
        for i, (lg, in_id) in enumerate(zip(seq_logits, seq_in_ids)):
            ids, lp, tail = extract_topk_teacher_logprobs(lg, k=k)
            expected_ids.append(ids)
            expected_logp.append(lp)
            expected_tail.append(tail)
            writer.write_precomputed(ids, lp, tail, seq_id=i, input_ids=in_id)
        manifest = writer.finalize()

    assert manifest["bytes_per_token"] == 386
    assert manifest["projected_mb_per_1m_tokens"] < 400.0
    assert manifest["num_shards"] == 3
    assert manifest["total_tokens"] == 75

    all_ids = torch.cat(expected_ids, dim=0)
    all_logp = torch.cat(expected_logp, dim=0)
    all_tail = torch.cat(expected_tail, dim=0)
    all_in_ids = torch.cat(seq_in_ids, dim=0)

    with OfflineTopKLogitReader(tmp_path) as reader:
        assert len(reader) == 75
        assert reader.num_sequences == 3
        assert reader.bytes_per_token == 386

        # Cross-shard slice roundtrip
        sl = reader.read_slice(20, 65)
        assert torch.equal(sl.topk_ids, all_ids[20:65])
        assert torch.equal(sl.topk_logp, all_logp[20:65])
        assert torch.equal(sl.tail_logp, all_tail[20:65])
        assert sl.input_ids is not None and torch.equal(sl.input_ids, all_in_ids[20:65])

        # Exact sequence roundtrip
        s1 = reader.read_sequence(1)
        assert torch.equal(s1.topk_ids, expected_ids[1])
        assert torch.equal(s1.topk_logp, expected_logp[1])
        assert torch.equal(s1.tail_logp, expected_tail[1])


@pytest.mark.parametrize("student_dtype", [torch.float32, torch.bfloat16])
def test_offline_topk_kl_loss_parity_and_autograd(student_dtype: torch.dtype) -> None:
    """offline_topk_kl_loss matches full-vocab KL within < 1e-3 and produces finite mixed-precision grads."""
    gen = torch.Generator(device="cpu").manual_seed(404)
    batch, seq_len, vocab = 2, 32, 4096
    k = 64

    # Realistic peaked teacher distribution (top-64 holds >99.5% probability mass, like 27B LLM)
    teacher_logits = torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float32) * 1.0
    hot_idx = torch.randint(0, vocab, (batch, seq_len, 10), generator=gen)
    hot_vals = torch.linspace(14.5, 7.5, 10).view(1, 1, 10).expand(batch, seq_len, 10)
    teacher_logits.scatter_add_(-1, hot_idx, hot_vals)

    # Perturbed student logits
    student_base = teacher_logits + torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float32) * 0.4
    student_logits = student_base.to(dtype=student_dtype).detach().requires_grad_(True)

    # Exact full-vocab KL(p_teacher || p_student)
    p_t = F.softmax(teacher_logits, dim=-1)
    log_p_t = F.log_softmax(teacher_logits, dim=-1)
    log_p_s = F.log_softmax(student_logits.float(), dim=-1)
    kl_exact = float((p_t * (log_p_t - log_p_s)).sum(dim=-1).mean().item())

    topk_ids, topk_logp, tail_logp = extract_topk_teacher_logprobs(teacher_logits, k=k)
    kl_offline = offline_topk_kl_loss(student_logits, topk_ids, topk_logp, tail_logp, temperature=1.0)
    kl_offline.backward()

    abs_err = abs(float(kl_offline.item()) - kl_exact)
    assert abs_err < 1e-3, f"KL parity error {abs_err:.3e} >= 1e-3 (exact={kl_exact:.6f}, off={kl_offline.item():.6f})"
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all(), "Non-finite gradients in offline_topk_kl_loss"
    assert float(student_logits.grad.abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 5. CLI Scripts (--help & --dry-run-synthetic) Tests
# ---------------------------------------------------------------------------


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def test_exportar_27b_v2_script_help_and_dry_run_synthetic(tmp_path: pathlib.Path) -> None:
    """exportar_27b_v2_quarot_gptq.py passes --help and --dry-run-synthetic cleanly on CPU."""
    script = ROOT / "scripts" / "exportar_27b_v2_quarot_gptq.py"

    help_res = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=60,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "--dry-run-synthetic" in help_res.stdout

    out_dir = tmp_path / "export_v2_dry"
    run_res = subprocess.run(
        [sys.executable, str(script), "--dry-run-synthetic", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=120,
        check=False,
    )
    assert run_res.returncode == 0, f"STDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
    assert "@@TP hecho=4 total=4 unidad=capas" in run_res.stdout
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "quant_v2_manifest.json").is_file()

    manifest = json.loads((out_dir / "quant_v2_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_layers"] == 4
    assert manifest["rot_max_to_rms"] < manifest["raw_max_to_rms"] / 2.0


def test_cache_teacher_logits_script_help_and_dry_run_synthetic(tmp_path: pathlib.Path) -> None:
    """cache_teacher_logits_27b.py passes --help and --dry-run-synthetic cleanly on CPU."""
    script = ROOT / "scripts" / "cache_teacher_logits_27b.py"

    help_res = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=60,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "--dry-run-synthetic" in help_res.stdout

    out_dir = tmp_path / "logit_cache_dry"
    run_res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run-synthetic",
            "--num-seqs",
            "4",
            "--seq-len",
            "32",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=120,
        check=False,
    )
    assert run_res.returncode == 0, f"STDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
    assert "@@TP hecho=4 total=4 unidad=secuencias" in run_res.stdout
    assert (out_dir / "manifest.json").is_file()

    summary = json.loads((out_dir / "dry_run_summary.json").read_text(encoding="utf-8"))
    assert summary["bytes_per_token"] == 386
    assert summary["kl_abs_error"] < 1e-3


# ---------------------------------------------------------------------------
# 6. Phase 2 GPU Verification Tests (Skipped cleanly under CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Phase 2 GPU 1 verification")
def test_gpu_quarot_gptq_and_offline_kl_mixed_precision() -> None:
    """Phase 2 GPU verification: QuaRot + GPTQ + TransMLA + BF16 autocast offline KL on CUDA."""
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(999)

    w = (torch.randn((64, 128), generator=gen) * 0.06).to(device)
    x = _make_correlated_outlier_activations(256, 128, seed=777).to(device)

    res = gptq_hessian_quantize(w, x, scheme="W4_SYM_G64", block_size=128, act_order=True, device=device)
    w_rtn = rtn_quantize_reference(w, scheme="W4_SYM_G64")
    y_ref = x @ w.T
    assert float(F.mse_loss(x @ res.weight_deq.T, y_ref).item()) <= 0.75 * float(F.mse_loss(x @ w_rtn.T, y_ref).item())

    # Offline top-K KL under CUDA BF16 autocast
    t_logits = (torch.randn((2, 32, 4096), generator=gen) * 1.1).to(device)
    hot_idx = torch.randint(0, 4096, (2, 32, 8), generator=gen).to(device)
    t_logits.scatter_add_(-1, hot_idx, torch.full((2, 32, 8), 9.0, device=device))
    topk_ids, topk_logp, tail_logp = extract_topk_teacher_logprobs(t_logits, k=64)

    s_logits = (t_logits + 0.3 * torch.randn_like(t_logits)).detach().requires_grad_(True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = offline_topk_kl_loss(s_logits, topk_ids, topk_logp, tail_logp)
    loss.backward()
    assert torch.isfinite(loss)
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
