"""Comprehensive mathematical unit tests for all soliton-transmute operators."""

from __future__ import annotations

import json
import math
import pathlib
import tempfile
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from soliton_transmute import sysguard
from soliton_transmute.config import (
    SolitonCoreConfig,
    TransmuteRecipe,
    inspect_qwen_checkpoint,
)
from soliton_transmute.operators.moefication import (
    swiglu_mlp_reference_forward,
    transmute_mlp_to_solitonic_moe,
)
from soliton_transmute.operators.solitonic_gdn import (
    TWO_PI,
    DarbouxSplitMemory,
    SolitonicGDNLayer,
    accumulate_so2_phase_fp64,
    apply_so2_rotation,
    conjugate_state_hadamard,
    gl_spectral_derivative,
    gl_spectral_map,
    hadamard_matrix,
    householder_cayley_beta,
    inverse_free_bbp_wy_chunk_rule,
    l2norm,
    qwen_gdn_reference_forward,
    recurrent_bbp_gdn_reference,
    so2_chunk_phase_wrap_fp64,
    split_subspace_ginzburg_landau_filter,
    transmute_gdn_layer,
)
from soliton_transmute.operators.trans_mla import (
    qwen_full_attn_reference_forward,
    transmute_full_attn_to_mla,
)
from soliton_transmute.operators.vocab_and_slice import (
    SliceGPTProjection,
    compute_block_influence,
    compute_slicegpt_basis,
    prune_vocab_and_tie_readout,
    select_layers_to_keep,
)
from soliton_transmute.vllm_bridge import (
    SolitonCoreForCausalLM,
    register_soliton_core_in_vllm,
)


def test_so2_zero_init_and_fp64_wrap_1m() -> str:
    """Verify SO(2)^64 zero-init identity, orthogonality, and FP64 wrap < 1e-6 at 1M steps."""
    torch.manual_seed(0)
    # 1. Zero-init exact identity on SolitonicGDNLayer SO(2) adapter
    layer = SolitonicGDNLayer(
        hidden_size=64,
        num_k_heads=2,
        num_v_heads=2,
        head_k_dim=128,
        head_v_dim=128,
        so2_rank=8,
    )
    x = torch.randn(1, 32, 64)
    d_theta = layer.so2_B(layer.so2_A(x))
    assert float(d_theta.abs().max().item()) == 0.0, "so2_B must be exact zero-init"

    theta_zero, _ = accumulate_so2_phase_fp64(torch.zeros(1, 2, 32, 64), chunk_size=64)
    vec = torch.randn(1, 2, 32, 128)
    rot_zero = apply_so2_rotation(vec, theta_zero)
    assert float((rot_zero - vec).abs().max().item()) == 0.0, "R(0) must be exact identity"

    # Orthogonality preservation for random angles
    theta_rand = torch.rand(1, 2, 32, 64, dtype=torch.float64) * TWO_PI
    rot_rand = apply_so2_rotation(vec, theta_rand)
    norm_diff = float((rot_rand.norm(dim=-1) - vec.norm(dim=-1)).abs().max().item())
    assert norm_diff < 1e-5, f"SO(2) rotation norm drift too large: {norm_diff}"

    # 2. 1,000,000-step phase accumulation with BT=64 chunk-boundary FP64 mod 2*pi wrapping
    total_steps = 1_000_000
    bt = 64
    n_planes = 64
    # Constant irrational per-step frequencies in [0.05, 0.75] rad/step
    omega = torch.linspace(0.05 * math.pi, 0.23 * math.e, n_planes, dtype=torch.float64)
    chunk_dtheta = omega.view(1, 1, 1, n_planes).expand(1, 1, bt, n_planes)

    boundary = torch.zeros((1, 1, n_planes), dtype=torch.float64)
    n_full_chunks = total_steps // bt
    rem = total_steps % bt
    for _ in range(n_full_chunks):
        _, boundary = so2_chunk_phase_wrap_fp64(chunk_dtheta, boundary)
    if rem > 0:
        _, boundary = so2_chunk_phase_wrap_fp64(chunk_dtheta[:, :, :rem, :], boundary)

    # Exact closed-form angle at step 1,000,000: (total_steps * omega) mod 2*pi
    exact_phase = torch.remainder(float(total_steps) * omega, TWO_PI)
    # Circular phase error on S^1
    diff = torch.abs(boundary.view(-1) - exact_phase)
    circ_err = torch.minimum(diff, TWO_PI - diff)
    max_err_fp64 = float(circ_err.max().item())
    assert max_err_fp64 < 1e-6, f"FP64 wrapped phase drift at 1M steps exceeded 1e-6: {max_err_fp64:.3e}"

    return f"1M_step_err={max_err_fp64:.2e} (<1e-6), norm_err={norm_diff:.2e}"


def test_householder_cayley_beta_step0_and_range() -> str:
    """Verify exact step-0 parity beta == sigmoid(b) and smooth (1, 2) unlock."""
    b = torch.linspace(-25.0, 25.0, 2001)
    beta_orig = torch.sigmoid(b)
    beta_step0 = householder_cayley_beta(b, delta_b=torch.zeros_like(b))
    max_err = float((beta_step0 - beta_orig).abs().max().item())
    assert max_err < 1e-6, f"Householder-Cayley step-0 mismatch: {max_err}"

    # Positive delta_b unlocks (1, 2)
    beta_unlocked = householder_cayley_beta(torch.tensor([2.0, 5.0, 10.0]), delta_b=torch.tensor([1.0, 3.0, 8.0]))
    assert bool((beta_unlocked > 1.0).all().item()), f"Expected beta > 1.0, got {beta_unlocked}"
    assert bool((beta_unlocked < 2.0).all().item()), f"Expected beta < 2.0, got {beta_unlocked}"
    return f"step0_max_err={max_err:.2e}, unlocked_max={float(beta_unlocked.max().item()):.4f}"


def test_bbp_inverse_free_wy_exact_and_extreme_decay() -> str:
    """Verify inverse-free causal relative WY BBP anisotropic decay (r=8) < 1e-5 vs sequential."""
    torch.manual_seed(7)
    b, h, seq_len, d_k, d_v, r = 2, 3, 150, 32, 32, 8
    q = l2norm(torch.randn(b, h, seq_len, d_k), dim=-1) * (d_k**-0.5)
    k = l2norm(torch.randn(b, h, seq_len, d_k), dim=-1)
    v = torch.randn(b, h, seq_len, d_v)
    # Householder-Cayley beta across full (0.05, 1.90) range!
    beta = 0.05 + 1.85 * torch.rand(b, h, seq_len)
    # Random orthonormal Q_r per (batch, head)
    raw_q = torch.randn(b, h, d_k, r)
    q_r, _ = torch.linalg.qr(raw_q, mode="reduced")
    # Anisotropic decays: bulk faster than signal modes, all <= 0
    g_bulk = -0.02 - 0.15 * torch.rand(b, h, seq_len)
    g_sig = torch.clamp(g_bulk.unsqueeze(-1) + 0.10 * torch.rand(b, h, seq_len, r), max=0.0)
    s0 = torch.randn(b, h, d_k, d_v) * 0.1

    out_ref, state_ref = recurrent_bbp_gdn_reference(
        q, k, v, g_bulk, beta, q_r=q_r, g_sig=g_sig, initial_state=s0
    )
    out_wy, state_wy = inverse_free_bbp_wy_chunk_rule(
        q, k, v, g_bulk, beta, chunk_size=64, q_r=q_r, g_sig=g_sig, initial_state=s0
    )

    err_out = float((out_wy - out_ref).abs().max().item())
    err_state = float((state_wy - state_ref).abs().max().item())
    assert err_out < 1e-5, f"BBP WY output mismatch vs reference: {err_out}"
    assert err_state < 1e-5, f"BBP WY state mismatch vs reference: {err_state}"

    # Stress test: extreme decay g_bulk = -40.0 where D_c^{-t} overflows to Inf/NaN
    g_extreme = torch.full_like(g_bulk, -40.0)
    g_sig_ext = torch.full_like(g_sig, -0.01)
    out_ext_ref, st_ext_ref = recurrent_bbp_gdn_reference(
        q, k, v, g_extreme, beta, q_r=q_r, g_sig=g_sig_ext, initial_state=s0
    )
    out_ext_wy, st_ext_wy = inverse_free_bbp_wy_chunk_rule(
        q, k, v, g_extreme, beta, chunk_size=64, q_r=q_r, g_sig=g_sig_ext, initial_state=s0
    )
    assert bool(torch.isfinite(out_ext_wy).all().item()) and bool(torch.isfinite(st_ext_wy).all().item())
    err_ext = float((out_ext_wy - out_ext_ref).abs().max().item())
    assert err_ext < 1e-5, f"BBP WY extreme-decay error: {err_ext}"

    return f"out_err={err_out:.2e}, state_err={err_state:.2e}, extreme_g40_err={err_ext:.2e}"


def test_split_subspace_ginzburg_landau_filter() -> str:
    """Verify GL monotonicity f' >= 0.60, exact top-r preservation, bulk map, and anti-zombie."""
    gamma, kappa, mu = 0.08, 0.36, 0.28
    grid = torch.linspace(0.0, 1.0, 10001, dtype=torch.float64)
    f_vals = gl_spectral_map(grid, gamma=gamma, kappa=kappa, mu=mu)
    df_vals = gl_spectral_derivative(grid, gamma=gamma, kappa=kappa, mu=mu)

    min_df = float(df_vals.min().item())
    f_at_1 = float(f_vals[-1].item())
    assert min_df >= 0.60 - 1e-12, f"Expected f'(sigma) >= 0.60, got {min_df}"
    assert abs(f_at_1 - 1.0) < 1e-12, f"Expected f(1) == 1.0, got {f_at_1}"

    # Construct matrix with known singular values (8 spikes > 1.0, 24 bulk in [0.05, 0.95])
    torch.manual_seed(11)
    r = 8
    d = 32
    u, _ = torch.linalg.qr(torch.randn(d, d))
    v, _ = torch.linalg.qr(torch.randn(d, d))
    spikes = torch.linspace(5.0, 1.5, r)
    bulk = torch.linspace(1.3, 0.05, d - r)
    sv_in = torch.cat([spikes, bulk])
    s_mat = (u * sv_in.unsqueeze(0)) @ v.T

    # Batch of 2 heads: head 0 active (alpha=0.85 > 0.30), head 1 zombie-guarded (alpha=0.20 <= 0.30)
    state = torch.stack([s_mat, s_mat], dim=0)
    alpha_chunk = torch.tensor([0.85, 0.20])
    s_filt, _ = split_subspace_ginzburg_landau_filter(
        state,
        rank_r=r,
        gamma=gamma,
        kappa=kappa,
        mu=mu,
        alpha_chunk=alpha_chunk,
        alpha_floor=0.30,
        strength=1.0,
    )

    # Head 0: top-r singular values preserved EXACTLY; bulk mapped by scale * f(s / scale)
    sv_out_0 = torch.linalg.svdvals(s_filt[0])
    top_r_err = float((sv_out_0[:r] - spikes).abs().max().item())
    assert top_r_err < 1e-5, f"Top-r singular values perturbed: {top_r_err}"

    scale = float(spikes[-1].item())
    expected_bulk = scale * gl_spectral_map(bulk / scale, gamma=gamma, kappa=kappa, mu=mu)
    bulk_err = float((sv_out_0[r:] - expected_bulk).abs().max().item())
    assert bulk_err < 1e-5, f"Bulk GL singular value mismatch: {bulk_err}"

    # Head 1: anti-zombie guard must return state identically untouched
    zombie_err = float((s_filt[1] - state[1]).abs().max().item())
    assert zombie_err == 0.0, f"Anti-zombie guard modified decayed state: {zombie_err}"

    return f"min_df={min_df:.4f}, top_r_err={top_r_err:.2e}, bulk_err={bulk_err:.2e}, zombie_err={zombie_err:.1e}"


def test_darboux_split_step0_and_hopfield() -> str:
    """Verify Darboux-Split M=24 step-0 parity (lambda_sol=0) and differentiable Hopfield path."""
    torch.manual_seed(13)
    mem = DarbouxSplitMemory(hidden_size=64, num_v_heads=4, head_k_dim=32, head_v_dim=32, num_slots=24, ema_rho=0.999)
    mem.eval()
    x = torch.randn(2, 96, 64)
    q = l2norm(torch.randn(2, 4, 96, 32), dim=-1)
    k = l2norm(torch.randn(2, 4, 96, 32), dim=-1)
    v = torch.randn(2, 4, 96, 32)

    with torch.no_grad():
        out0, _ = mem(x, q, k, v, chunk_size=32)
    assert float(out0.abs().max().item()) == 0.0, "Darboux-Split must have exact 0 delta at step 0"

    # Enable lambda_sol and verify differentiable write/readout + EMA recency
    mem.train()
    with torch.no_grad():
        mem.lambda_sol.fill_(0.5)
    out1, (k_sol, v_sol, usage) = mem(x, q, k, v, chunk_size=32)
    assert out1.shape == v.shape and k_sol.shape == (2, 4, 24, 32)
    assert float(usage.max().item()) > 0.0 and float(usage.max().item()) <= 1.0
    loss = out1.pow(2).mean()
    loss.backward()
    assert mem.lambda_sol.grad is not None and float(mem.lambda_sol.grad.abs().sum().item()) > 0.0
    assert mem.salience_proj.weight.grad is not None
    return f"step0_err=0.0, slots=24, usage_max={float(usage.max().item()):.4f}"


def test_internal_hadamard_conjugation_invariance() -> str:
    """Verify S_tilde = H_V @ S @ H_K.T exactness (< 1e-5) and full GDN recurrence invariance."""
    torch.manual_seed(17)
    d_v, d_k = 64, 64
    h_v = hadamard_matrix(d_v)
    h_k = hadamard_matrix(d_k)
    s = torch.randn(2, 4, d_v, d_k)

    s_tilde_fast = conjugate_state_hadamard(s, layout="vk")
    s_tilde_exact = torch.matmul(torch.matmul(h_v, s), h_k.T)
    err_mat = float((s_tilde_fast - s_tilde_exact).abs().max().item())
    assert err_mat < 1e-5, f"Hadamard conjugation mismatch: {err_mat}"

    # Involution check
    s_back = conjugate_state_hadamard(s_tilde_fast, layout="vk")
    err_inv = float((s_back - s).abs().max().item())
    assert err_inv < 1e-5, f"Hadamard involution error: {err_inv}"

    # Full SolitonicGDNLayer invariance under internal Hadamard conjugation
    base = SolitonicGDNLayer(
        hidden_size=64,
        num_k_heads=2,
        num_v_heads=2,
        head_k_dim=64,
        head_v_dim=64,
        use_hadamard_state=False,
    ).eval()
    had = SolitonicGDNLayer(
        hidden_size=64,
        num_k_heads=2,
        num_v_heads=2,
        head_k_dim=64,
        head_v_dim=64,
        use_hadamard_state=True,
    ).eval()
    had.load_state_dict(base.state_dict())

    x = torch.randn(1, 48, 64)
    with torch.no_grad():
        y_base, st_base = base(x, return_state=True)
        y_had, st_had = had(x, return_state=True)
    err_y = float((y_base - y_had).abs().max().item())
    err_st = float((st_base["recurrent_state"] - st_had["recurrent_state"]).abs().max().item())
    assert err_y < 1e-5 and err_st < 1e-5, f"GDN Hadamard invariance broken: y={err_y}, st={err_st}"

    return f"mat_err={err_mat:.2e}, inv_err={err_inv:.2e}, gdn_y_err={err_y:.2e}"


def test_gdn_key_head_decoupling_h16_to_48_step0() -> str:
    """Verify H_k: 16 -> 48 decoupling exact step-0 parity (Delta=0) + 0 extra state bytes + W_z ASVD."""
    torch.manual_seed(23)
    hidden_size = 64
    num_k_heads = 16
    num_v_heads = 48
    head_k_dim = 16
    head_v_dim = 16
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_dim = 2 * key_dim + value_dim

    weights = {
        "in_proj_qkv.weight": torch.randn(conv_dim, hidden_size) * 0.05,
        "in_proj_z.weight": torch.randn(value_dim, hidden_size) * 0.05,
        "in_proj_b.weight": torch.randn(num_v_heads, hidden_size) * 0.05,
        "in_proj_a.weight": torch.randn(num_v_heads, hidden_size) * 0.05,
        "conv1d.weight": torch.randn(conv_dim, 1, 4) * 0.1,
        "A_log": torch.randn(num_v_heads) * 0.2,
        "dt_bias": torch.ones(num_v_heads) * 0.5,
        "norm.weight": torch.ones(head_v_dim),
        "out_proj.weight": torch.randn(hidden_size, value_dim) * 0.05,
    }
    x = torch.randn(2, 40, hidden_size)
    x_2d = x.reshape(-1, hidden_size).double()
    cov_x = (x_2d.T @ x_2d) / x_2d.shape[0]

    with torch.no_grad():
        y_ref = qwen_gdn_reference_forward(
            weights,
            x,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
        )

    recipe = TransmuteRecipe(gdn_decouple_key_heads=True, gdn_z_svd_rank=None)
    gdn_layer, meta = transmute_gdn_layer(
        weights,
        cov_x,
        recipe,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
    )
    gdn_layer.eval()
    assert gdn_layer.num_k_heads == 48 and gdn_layer.num_v_heads == 48

    with torch.no_grad():
        y_dec, st_dec = gdn_layer(x, return_state=True)

    max_err = float((y_ref - y_dec).abs().max().item())
    cos = float(F.cosine_similarity(y_ref.reshape(1, -1), y_dec.reshape(1, -1)).item())
    assert max_err < 1e-5, f"H:16->48 step-0 parity mismatch: {max_err}"
    assert st_dec["recurrent_state"].shape == (2, 48, head_k_dim, head_v_dim), "State shape changed!"

    # Also test optional in_proj_z ASVD compression
    recipe_z = TransmuteRecipe(gdn_decouple_key_heads=True, gdn_z_svd_rank=32)
    gdn_z, meta_z = transmute_gdn_layer(
        weights,
        cov_x,
        recipe_z,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
    )
    assert gdn_z.z_A is not None and gdn_z.z_B is not None
    assert 0.5 < meta_z["z_retained_energy"] <= 1.0001
    with torch.no_grad():
        y_z = gdn_z(x)
    cos_z = float(F.cosine_similarity(y_ref.reshape(1, -1), y_z.reshape(1, -1)).item())
    assert cos_z > 0.85, f"W_z ASVD cosine unexpectedly low: {cos_z}"

    return f"16->48_err={max_err:.2e}, cos={cos:.6f}, z_asvd_retE={meta_z['z_retained_energy']:.4f}"


def test_trans_mla_joint_asvd_and_pesq_shield() -> str:
    """Verify TransMLA PESQ-shielded W_kr (Delta=0), exact full-rank parity, and Joint-ASVD superiority."""
    torch.manual_seed(29)
    hidden_size = 128
    num_heads = 4
    num_kv_heads = 2
    head_dim = 64
    partial_rotary = 0.25
    rotary_dim = int(head_dim * partial_rotary)  # 16
    nope_dim = head_dim - rotary_dim  # 48

    weights = {
        "q_proj.weight": torch.randn(num_heads * head_dim * 2, hidden_size) * 0.05,
        "k_proj.weight": torch.randn(num_kv_heads * head_dim, hidden_size) * 0.05,
        "v_proj.weight": torch.randn(num_kv_heads * head_dim, hidden_size) * 0.05,
        "o_proj.weight": torch.randn(hidden_size, num_heads * head_dim) * 0.05,
        "q_norm.weight": torch.randn(head_dim) * 0.1,
        "k_norm.weight": torch.randn(head_dim) * 0.1,
    }

    # Correlated calibration activations (strong low-rank subspace -> ASVD shines over plain SVD)
    basis = torch.randn(hidden_size, 32)
    z_lat = torch.randn(2, 64, 32)
    x = torch.matmul(z_lat, basis.T) + 0.05 * torch.randn(2, 64, hidden_size)
    x_2d = x.reshape(-1, hidden_size).double()
    cov_x = (x_2d.T @ x_2d) / x_2d.shape[0]

    # 1. Full-rank TransMLA must match original attention identically
    full_rank = min(hidden_size, num_kv_heads * (nope_dim + head_dim))
    mla_full, meta_full = transmute_full_attn_to_mla(
        weights,
        cov_x,
        TransmuteRecipe(mla_c_kv_dim=full_rank),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary,
        calib_x=x,
    )
    assert meta_full["cos_y"] > 0.99999, f"Full-rank TransMLA cos too low: {meta_full['cos_y']}"

    # 2. Compressed rank c_kv=32: verify W_kr bit-exact untouched and ASVD > unweighted SVD
    mla_asvd, meta_asvd = transmute_full_attn_to_mla(
        weights,
        cov_x,
        TransmuteRecipe(mla_c_kv_dim=32),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary,
        swa_window=2048,
        calib_x=x,
    )
    mla_plain, meta_plain = transmute_full_attn_to_mla(
        weights,
        None,
        TransmuteRecipe(mla_c_kv_dim=32),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary,
        swa_window=2048,
        calib_x=x,
    )

    # Check PESQ-shielded W_kr is 100% bit-exact untouched
    w_k_3d = weights["k_proj.weight"].view(num_kv_heads, head_dim, hidden_size)
    expected_w_kr = w_k_3d[:, :rotary_dim, :].reshape(num_kv_heads * rotary_dim, hidden_size)
    kr_delta = float((mla_asvd.W_kr.weight - expected_w_kr).abs().max().item())
    assert kr_delta == 0.0, f"W_kr was modified! delta={kr_delta}"
    assert mla_asvd.swa_window == 2048
    assert meta_asvd["cos_y"] > meta_plain["cos_y"], (
        f"Expected ASVD ({meta_asvd['cos_y']}) > unweighted SVD ({meta_plain['cos_y']})"
    )
    assert meta_asvd["cos_y"] > 0.99, f"Expected high ASVD cos on correlated data, got {meta_asvd['cos_y']}"

    return (
        f"W_kr_delta=0.0, full_cos={meta_full['cos_y']:.6f}, "
        f"asvd_cos={meta_asvd['cos_y']:.5f} vs plain={meta_plain['cos_y']:.5f}"
    )


def test_moefication_and_spherical_router() -> str:
    """Verify Solitonic MoEfication: intact FFN_core, balanced clusters, spherical unit prototypes."""
    torch.manual_seed(31)
    hidden_size = 64
    d_ff = 256
    weights = {
        "gate_proj.weight": torch.randn(d_ff, hidden_size) * 0.1,
        "up_proj.weight": torch.randn(d_ff, hidden_size) * 0.1,
        "down_proj.weight": torch.randn(hidden_size, d_ff) * 0.1,
    }
    # Create clustered calibration inputs so specialized experts have distinct directional patterns
    centers = F.normalize(torch.randn(8, hidden_size), dim=-1)
    xs = [centers[i % 8] * 2.0 + 0.25 * torch.randn(32, hidden_size) for i in range(8)]
    calib_x = torch.cat(xs, dim=0)

    recipe = TransmuteRecipe(moe_enabled=True, moe_shared_ratio=0.5, moe_num_experts=8, moe_top_k=2)
    moe, meta = transmute_mlp_to_solitonic_moe(weights, calib_x, recipe)

    assert meta["d_shared"] + meta["num_experts"] * meta["d_exp"] == d_ff, "Neurons were dropped!"
    assert moe.prototypes is not None
    proto_norms = moe.prototypes.float().norm(dim=-1)
    proto_err = float((proto_norms - 1.0).abs().max().item())
    assert proto_err < 1e-5, f"Prototypes not unit-normalized: err={proto_err}"
    assert meta["cos_y"] > 0.85, f"MoE zero-shot cosine too low: {meta['cos_y']}"

    # Verify differentiability of spherical router parameters
    moe.train()
    y = moe(calib_x[:16])
    y.pow(2).mean().backward()
    assert moe.prototypes.grad is not None and float(moe.prototypes.grad.abs().sum().item()) > 0.0
    assert moe.expert_scale is not None and moe.expert_scale.grad is not None

    return (
        f"d_shared={meta['d_shared']}, E={meta['num_experts']}x{meta['d_exp']}, "
        f"shared_E={meta['shared_energy_fraction']:.3f}, cos={meta['cos_y']:.4f}"
    )


def test_vocab_readout_adapter_and_profile_b() -> str:
    """Verify Readout Residual Adapter closed-form LS, SliceGPT basis, and Block Influence."""
    torch.manual_seed(37)
    vocab, d, rank = 256, 64, 16
    embed = torch.randn(vocab, d) * 0.2
    # Construct lm_head = embed @ (I + B_true @ A_true) with exact rank 12 <= 16
    b_true = torch.randn(d, 12) * 0.1
    a_true = torch.randn(12, d) * 0.1
    lm_head = embed @ (torch.eye(d) + b_true @ a_true)

    active_ids = list(range(0, 200))
    e_act, adapter, meta = prune_vocab_and_tie_readout(
        embed, lm_head, active_ids=active_ids, adapter_rank=rank, ridge_scale=1e-10
    )
    assert e_act.shape == (200, d)
    assert meta["rel_frob_err"] < 1e-4, f"Readout adapter fit error too high: {meta['rel_frob_err']}"

    # Verify forward logits match W_lm_act
    h = torch.randn(4, d)
    logits_approx = adapter(h, e_act)
    logits_exact = F.linear(h, lm_head[active_ids])
    logit_err = float((logits_approx - logits_exact).abs().max().item())
    assert logit_err < 1e-3, f"Readout adapter logit error: {logit_err}"

    # Tied case -> exact zeros
    _, adapter_tied, meta_tied = prune_vocab_and_tie_readout(embed, None, active_ids=active_ids, adapter_rank=rank)
    assert meta_tied["rel_frob_err"] == 0.0
    assert float(adapter_tied.B_out.abs().max().item()) == 0.0

    # Profile B: SliceGPT basis orthonormality + variance retention
    z = torch.randn(512, 32) @ torch.randn(32, d)
    cov_h = (z.T @ z) / z.shape[0]
    q_basis, ret_var = compute_slicegpt_basis(cov_h, target_dim=32)
    ortho_err = float((q_basis.T @ q_basis - torch.eye(32)).abs().max().item())
    assert ortho_err < 1e-5 and ret_var > 0.9999
    proj = SliceGPTProjection(q_basis)
    w_proj = proj.project_in(torch.randn(16, d))
    assert w_proj.shape == (16, 32)

    # Profile B: Block Influence
    h_in = torch.randn(4, 32, d)
    bi_id = compute_block_influence(h_in, h_in)
    bi_rot = compute_block_influence(h_in, h_in + 0.5 * torch.randn_like(h_in))
    assert abs(bi_id) < 1e-6 and bi_rot > 0.05
    kept = select_layers_to_keep(
        [0.5, 0.4, 0.02, 0.3, 0.01, 0.6, 0.5, 0.7],
        ["linear_attention", "linear_attention", "linear_attention", "full_attention",
         "linear_attention", "linear_attention", "linear_attention", "full_attention"],
        target_num_layers=6,
        protect_first=2,
        protect_last=2,
    )
    assert kept == [0, 1, 3, 5, 6, 7], f"Unexpected kept layers: {kept}"

    return f"readout_err={meta['rel_frob_err']:.2e}, slice_ortho={ortho_err:.2e}, bi_rot={bi_rot:.4f}"


def test_config_auto_inspector_and_vllm_registry() -> str:
    """Verify inspect_qwen_checkpoint on both key prefixes + SolitonCoreForCausalLM + vLLM registry."""
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp)
        cfg = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "vocab_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "attn_output_gate": True,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "tie_word_embeddings": True,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            },
        }
        (p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file({"model.language_model.layers.0.input_layernorm.weight": torch.zeros(64)}, str(p / "model.safetensors"))

        info = inspect_qwen_checkpoint(p)
        assert info.layers_prefix == "model.language_model.layers."
        assert info.rotary_dim == 4 and info.kv_nope_dim == 12
        recipe = TransmuteRecipe.profile_bridge(info)
        scfg = SolitonCoreConfig.from_checkpoint_and_recipe(info, recipe)
        assert scfg.linear_num_key_heads == 4  # decoupled 2 -> 4
        assert scfg.moe_shared_dim + scfg.moe_num_experts * scfg.moe_expert_dim == 128

        # Smoke test tiny SolitonCoreForCausalLM forward on CPU
        model = SolitonCoreForCausalLM(scfg).eval()
        with torch.no_grad():
            logits = model(torch.randint(0, 256, (1, 16)))
        assert logits.shape == (1, 16, 256) and bool(torch.isfinite(logits).all().item())

    reg_ok, reg_msg = register_soliton_core_in_vllm()
    assert reg_ok, f"vLLM ModelRegistry registration failed: {reg_msg}"
    return f"inspector=ok, tiny_logits={list(logits.shape)}, vllm_reg=ok"


def test_sysguard_health_check() -> str:
    """Verify sysguard metrics & GPU 1 health check without touching GPU 0."""
    m = sysguard.leer_metricas_sistema()
    assert m["mem_total_gb"] > 0 and m["disk_total_gb"] > 0
    ok, msg = sysguard.verificar_salud(min_disk_gb=10.0, min_ram_gb=2.0, gpu_id=1, min_vram_gb=4.0)
    assert ok, f"GPU 1 health check failed: {msg}"
    return msg


ALL_TESTS: list[tuple[str, Callable[[], str]]] = [
    ("so2_zero_init_and_fp64_wrap_1m", test_so2_zero_init_and_fp64_wrap_1m),
    ("householder_cayley_beta_step0_and_range", test_householder_cayley_beta_step0_and_range),
    ("bbp_inverse_free_wy_exact_and_extreme_decay", test_bbp_inverse_free_wy_exact_and_extreme_decay),
    ("split_subspace_ginzburg_landau_filter", test_split_subspace_ginzburg_landau_filter),
    ("darboux_split_step0_and_hopfield", test_darboux_split_step0_and_hopfield),
    ("internal_hadamard_conjugation_invariance", test_internal_hadamard_conjugation_invariance),
    ("gdn_key_head_decoupling_h16_to_48_step0", test_gdn_key_head_decoupling_h16_to_48_step0),
    ("trans_mla_joint_asvd_and_pesq_shield", test_trans_mla_joint_asvd_and_pesq_shield),
    ("moefication_and_spherical_router", test_moefication_and_spherical_router),
    ("vocab_readout_adapter_and_profile_b", test_vocab_readout_adapter_and_profile_b),
    ("config_auto_inspector_and_vllm_registry", test_config_auto_inspector_and_vllm_registry),
    ("sysguard_health_check", test_sysguard_health_check),
]
