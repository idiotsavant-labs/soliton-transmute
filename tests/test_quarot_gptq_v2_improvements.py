"""Unit tests for quarot_gptq_v2.py upgrades:
1. Exact _fwht_hessian_2d rotation (v^T H v == fwht(v)^T H_rot fwht(v)).
2. Exact dequantization parity of W2_E8_SVD32_G64 (had_block=256) and
   W3_LLOYD_G64 (had_block=256) with e8_svd.py / codi-engine format.
3. Stale-scale bug fix verification for act_order=False inside macro-blocks.
4. Post-GPTQ alternating SVD32 re-fit (svd_refit_iters >= 1) strictly reduces Hessian loss.
5. Hessian-weighted Coordinate Descent + scale polish (cd_iters >= 1) strictly reduces Hessian loss.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute.quant_v3.e8_svd import (  # noqa: E402
    BoundStateE8SVDResult,
    LloydMax3BitResult,
    dequantize_bound_state_e8_svd,
    dequantize_lloyd_max_3bit,
)
from soliton_transmute.quant_v3.quarot_gptq_v2 import (  # noqa: E402
    _apply_had_block_2d,
    _fwht_hessian_2d,
    compute_gptq_hessian,
    gptq_hessian_quantize,
)


def _make_anisotropic_activations(
    n_tokens: int,
    dim: int,
    *,
    seed: int = 123,
    rho: float = 0.90,
    outlier_scale: float = 15.0,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((n_tokens, dim), generator=gen, dtype=torch.float32)
    x = torch.empty_like(z)
    x[:, 0] = z[:, 0]
    c = (1.0 - rho * rho) ** 0.5
    for j in range(1, dim):
        x[:, j] = rho * x[:, j - 1] + c * z[:, j]
    factors = torch.randn((n_tokens, 12), generator=gen, dtype=torch.float32)
    loadings = torch.randn((12, dim), generator=gen, dtype=torch.float32) * 0.5
    x = x + factors @ loadings
    for idx in (0, 19, dim // 3, (2 * dim) // 3, dim - 7):
        if 0 <= idx < dim:
            x[:, idx] *= outlier_scale
    return x


# ---------------------------------------------------------------------------
# 1. _fwht_hessian_2d Exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim,had_block", [(256, 64), (256, 256), (512, 256)])
def test_fwht_hessian_2d_exact_quadratic_form(dim: int, had_block: int) -> None:
    """Verify v^T H v == fwht(v)^T H_rot fwht(v) to < 1e-10 in FP64."""
    gen = torch.Generator(device="cpu").manual_seed(100 + dim + had_block)
    a = torch.randn((dim, dim), generator=gen, dtype=torch.float64) * 0.1
    h = a.T @ a + 1e-3 * torch.eye(dim, dtype=torch.float64)
    h = 0.5 * (h + h.T)

    h_rot = _fwht_hessian_2d(h, had_block)

    # Symmetry & involution check
    assert float((h_rot - h_rot.T).abs().max().item()) < 1e-12
    h_back = _fwht_hessian_2d(h_rot, had_block)
    assert float((h_back - h).abs().max().item()) < 1e-10

    # Quadratic form invariance on multiple random vectors
    v = torch.randn((8, dim), generator=gen, dtype=torch.float64)
    v_rot = _apply_had_block_2d(v, had_block)

    qf_orig = ((v @ h) * v).sum(dim=1)
    qf_rot = ((v_rot @ h_rot) * v_rot).sum(dim=1)
    rel_err = float(((qf_orig - qf_rot).abs() / qf_orig.abs().clamp(min=1e-12)).max().item())
    abs_err = float((qf_orig - qf_rot).abs().max().item())
    assert abs_err < 1e-10, f"abs_err={abs_err:.3e}, rel_err={rel_err:.3e}"
    assert rel_err < 1e-12, f"rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# 2. Exact Dequantization Parity with e8_svd.py / codi-engine (had_block=256)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("act_order", [False, True])
@pytest.mark.parametrize("cd_iters,svd_refit_iters", [(0, 0), (1, 1)])
def test_w2_e8_svd32_g64_had256_dequant_parity(
    act_order: bool,
    cd_iters: int,
    svd_refit_iters: int,
) -> None:
    """Emitted tensors for W2_E8_SVD32_G64 (had_block=256) reconstruct identically via e8_svd.py."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    out_f, in_f = 64, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    x = _make_anisotropic_activations(256, in_f, seed=7)

    res = gptq_hessian_quantize(
        w,
        x,
        scheme="W2_E8_SVD32_G64",
        block_size=128,
        damp=0.01,
        act_order=act_order,
        had_block=256,
        svd_refit_iters=svd_refit_iters,
        cd_iters=cd_iters,
    )

    assert res.extra["had_block"] == 256
    e8_res = BoundStateE8SVDResult(
        b_r=res.tensors["svd_b"],
        a_r=res.tensors["svd_a"],
        cb_idx=res.tensors["e8_idx"],
        sign_bits=res.tensors["e8_sign"],
        scales=res.tensors["scales"],
        rank=32,
        group_size=64,
        hadamard_block=256,
        use_hadamard=True,
        bpw=res.bpw,
        mse=0.0,
        snr_db=res.snr_db,
    )
    w_reconstructed = dequantize_bound_state_e8_svd(e8_res, dtype=torch.float32)
    max_abs = float((res.weight_deq - w_reconstructed).abs().max().item())
    assert max_abs < 1e-5, f"W2_E8_SVD32_G64 had_block=256 parity failed: max_abs={max_abs:.3e}"


@pytest.mark.parametrize("act_order", [False, True])
@pytest.mark.parametrize("cd_iters", [0, 2])
def test_w3_lloyd_g64_had256_dequant_parity(act_order: bool, cd_iters: int) -> None:
    """Emitted tensors for W3_LLOYD_G64 (had_block=256) reconstruct identically via e8_svd.py."""
    gen = torch.Generator(device="cpu").manual_seed(55)
    out_f, in_f = 64, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    x = _make_anisotropic_activations(256, in_f, seed=9)

    res = gptq_hessian_quantize(
        w,
        x,
        scheme="W3_LLOYD_G64",
        block_size=128,
        damp=0.01,
        act_order=act_order,
        had_block=256,
        cd_iters=cd_iters,
    )

    assert res.extra["had_block"] == 256
    lloyd_res = LloydMax3BitResult(
        qcodes=res.tensors["qcodes"],
        scales=res.tensors["scales"],
        group_size=64,
        hadamard_block=256,
        use_hadamard=True,
        bpw=res.bpw,
        mse=0.0,
        snr_db=res.snr_db,
    )
    w_reconstructed = dequantize_lloyd_max_3bit(lloyd_res, dtype=torch.float32)
    max_abs = float((res.weight_deq - w_reconstructed).abs().max().item())
    assert max_abs < 1e-5, f"W3_LLOYD_G64 had_block=256 parity failed: max_abs={max_abs:.3e}"


# ---------------------------------------------------------------------------
# 3. Stale-Scale Bug Fix Verification (act_order=False, block_size=128, g=64)
# ---------------------------------------------------------------------------


def test_stale_scale_fix_uses_live_w1_inside_macro_block() -> None:
    """With act_order=False, block_size=128, group_size=64, group 1 (cols 64..127)
    must fit its scale from live updated w1[:, 64:128], NOT stale w[:, 64:128].
    """
    gen = torch.Generator(device="cpu").manual_seed(2026)
    out_f, in_f = 32, 128
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.1
    # Strongly correlated X between cols 0..63 and cols 64..127 so GPTQ propagates large delta into w1[:, 64:128]
    x = _make_anisotropic_activations(256, in_f, seed=404, rho=0.95, outlier_scale=10.0)

    # Compare W4_SYM_G64 scales for group 1 against stale pre-GPTQ max_abs / 7
    res_sym = gptq_hessian_quantize(
        w,
        x,
        scheme="W4_SYM_G64",
        group_size=64,
        block_size=128,
        act_order=False,
    )
    stale_g1_scale = torch.clamp(w[:, 64:128].abs().amax(dim=1) / 7.0, min=1e-12).to(torch.float16)
    live_g1_scale = res_sym.tensors["scales"][:, 1]
    assert not torch.equal(live_g1_scale, stale_g1_scale), (
        "Group 1 scale matched stale pre-GPTQ weights; live w1 update was not used!"
    )

    # Same check for W2_E8_SVD32_G64 with act_order=False
    res_e8 = gptq_hessian_quantize(
        w,
        x,
        scheme="W2_E8_SVD32_G64",
        group_size=64,
        block_size=128,
        act_order=False,
        had_block=0,
    )
    res_e8_bs64 = gptq_hessian_quantize(
        w,
        x,
        scheme="W2_E8_SVD32_G64",
        group_size=64,
        block_size=64,
        act_order=False,
        had_block=0,
    )
    # With live scale refresh, block_size=128 and block_size=64 must produce IDENTICAL scales & deq!
    assert torch.equal(res_e8.tensors["scales"], res_e8_bs64.tensors["scales"]), (
        "Live scale refresh should make block_size=128 match block_size=64 identically for act_order=False!"
    )
    assert torch.allclose(res_e8.weight_deq, res_e8_bs64.weight_deq, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. svd_refit_iters & cd_iters Strictly Reduce Exact Hessian Loss
# ---------------------------------------------------------------------------


def test_svd_refit_and_cd_strictly_reduce_hessian_loss_e8_svd() -> None:
    """Post-GPTQ SVD32 refit and Block-8D CD polish strictly reduce exact Hessian loss."""
    gen = torch.Generator(device="cpu").manual_seed(303)
    out_f, in_f = 96, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    x = _make_anisotropic_activations(384, in_f, seed=304, rho=0.90, outlier_scale=12.0)
    h = compute_gptq_hessian(x)

    res_base = gptq_hessian_quantize(
        w, hessian=h, scheme="W2_E8_SVD32_G64", had_block=256, act_order=True, svd_refit_iters=0, cd_iters=0
    )
    res_refit1 = gptq_hessian_quantize(
        w, hessian=h, scheme="W2_E8_SVD32_G64", had_block=256, act_order=True, svd_refit_iters=1, cd_iters=0
    )
    res_cd2 = gptq_hessian_quantize(
        w, hessian=h, scheme="W2_E8_SVD32_G64", had_block=256, act_order=True, svd_refit_iters=0, cd_iters=2
    )
    res_both = gptq_hessian_quantize(
        w, hessian=h, scheme="W2_E8_SVD32_G64", had_block=256, act_order=True, svd_refit_iters=1, cd_iters=2
    )

    assert res_refit1.hessian_loss < res_base.hessian_loss, (
        f"svd_refit_iters=1 did not reduce loss: {res_refit1.hessian_loss:.6e} vs {res_base.hessian_loss:.6e}"
    )
    assert res_cd2.hessian_loss < res_base.hessian_loss, (
        f"cd_iters=2 did not reduce loss: {res_cd2.hessian_loss:.6e} vs {res_base.hessian_loss:.6e}"
    )
    assert res_both.hessian_loss < res_refit1.hessian_loss
    assert res_both.hessian_loss < res_cd2.hessian_loss


@pytest.mark.parametrize("scheme,had_block", [("W3_LLOYD_G64", 256), ("W4_SYM_G64", 0)])
def test_cd_polish_strictly_reduces_hessian_loss_scalar(scheme: str, had_block: int) -> None:
    """Blocked scalar CD + Hessian-optimal scale polish strictly reduces Hessian loss."""
    gen = torch.Generator(device="cpu").manual_seed(505)
    out_f, in_f = 96, 256
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    x = _make_anisotropic_activations(384, in_f, seed=506, rho=0.90, outlier_scale=12.0)
    h = compute_gptq_hessian(x)

    res0 = gptq_hessian_quantize(w, hessian=h, scheme=scheme, had_block=had_block, act_order=True, cd_iters=0)
    res1 = gptq_hessian_quantize(w, hessian=h, scheme=scheme, had_block=had_block, act_order=True, cd_iters=1)
    res2 = gptq_hessian_quantize(w, hessian=h, scheme=scheme, had_block=had_block, act_order=True, cd_iters=2)

    assert res1.hessian_loss < res0.hessian_loss, (
        f"{scheme}: cd_iters=1 ({res1.hessian_loss:.6e}) did not beat cd_iters=0 ({res0.hessian_loss:.6e})"
    )
    assert res2.hessian_loss <= res1.hessian_loss
