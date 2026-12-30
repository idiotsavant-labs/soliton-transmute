#!/usr/bin/env python3
"""CPU-only repack of Qwen3.8-27B 12GB into Super-KV v2 (.bacodi):
  #2 PESQ-TransMLA Spectral-Tiered Absorbed (c_kv=512, Q_c = I_8 (x) H_64) + #6A Zona I SWA.

Reads existing HF safetensors from:
  /home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv
Writes new `.bacodi` (never overwrites v1!) to:
  /home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v2.bacodi
Symlinks `.mtp` and `.vit` to `qwen3.8-27b-soliton-vl-v3.bacodi.{mtp,vit}`.

100% CPU-only (forces CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import os

# Hard guardrail: 100% CPU only — never touch GPU 0 or GPU 1!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import pathlib
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODI_ENGINE_DIR = pathlib.Path(os.environ.get("CODI_ENGINE_DIR") or ROOT.parent / "codi-engine")
CODI_ENGINE_PYTHON = CODI_ENGINE_DIR / "python"
DEFAULT_HF_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv")
DEFAULT_OUT_BACODI = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v2.bacodi")
DEFAULT_V1_BACODI = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv.bacodi")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def build_sylvester_hadamard(n: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix H_n (H_n^T = H_n, H_n^T H_n = I_n)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(n))).astype(np.float32)


def build_block64_hadamard(dim: int) -> np.ndarray:
    """Exact orthogonal block-64 matrix Q_c = I_{dim/64} (x) H_64."""
    if dim % 64 != 0:
        raise ValueError(f"dim must be divisible by 64, got {dim}")
    h64 = build_sylvester_hadamard(64)
    return np.kron(np.eye(dim // 64, dtype=np.float32), h64).astype(np.float32)


def _round_half_away(x: np.ndarray) -> np.ndarray:
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _ensure_codi_imports() -> None:
    if str(CODI_ENGINE_PYTHON) not in sys.path:
        sys.path.insert(0, str(CODI_ENGINE_PYTHON))
    user_site = (
        pathlib.Path.home()
        / ".local"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if user_site.is_dir() and str(user_site) not in sys.path:
        sys.path.append(str(user_site))


def verify_layers_cpu(
    hf_dir: pathlib.Path,
    verify_layers: Sequence[int] = (3, 15),
    clip4: float = 0.88,
) -> dict[str, Any]:
    """Verify FP32 algebraic parity (max_abs_diff < 1e-5) and Spectral-Tiered quantization cosine (>= 0.995)."""
    _ensure_codi_imports()
    import torch
    from safetensors import safe_open
    from codi_dev.soliton_exporter import dequant_vllm_w4_g64

    _tp(f'fase=cpu_algebra_verify tope=180 detalle="Verificando paridad FP32 y cuantizacion Spectral-Tiered en capas {list(verify_layers)}"')

    cfg_raw = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    cfg = {**cfg_raw, **cfg_raw["text_config"]} if isinstance(cfg_raw.get("text_config"), dict) else dict(cfg_raw)
    hidden_size = int(cfg["hidden_size"])
    num_attn_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    rope_params = cfg.get("rope_parameters") or {}
    rotary_dim = int(round(head_dim * float(rope_params.get("partial_rotary_factor", 0.25))))
    nope_dim = head_dim - rotary_dim
    rms_eps = float(cfg["rms_norm_eps"])
    c_kv_dim = int(cfg.get("mla_c_kv_dim", 512))
    rep = num_attn_heads // num_kv_heads

    idx = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = {k: hf_dir / fname for k, fname in idx["weight_map"].items()}
    lang_pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in weight_map else "model."

    handles: dict[pathlib.Path, Any] = {}

    def _open(sp: pathlib.Path) -> Any:
        h = handles.get(sp)
        if h is None:
            h = safe_open(str(sp), framework="pt", device="cpu")
            handles[sp] = h
        return h

    def load_raw(k: str) -> np.ndarray:
        t = _open(weight_map[k]).get_tensor(k)
        return t.to(torch.float32).numpy() if t.dtype == torch.bfloat16 else t.numpy()

    def deq_lin(base_k: str) -> np.ndarray:
        if base_k + ".qweight_packed" in weight_map:
            return dequant_vllm_w4_g64(load_raw(base_k + ".qweight_packed"), load_raw(base_k + ".scales"))
        if base_k + ".qweight" in weight_map:
            qw = load_raw(base_k + ".qweight").astype(np.float32)
            sc = load_raw(base_k + ".scales").astype(np.float32).reshape(-1, 1)
            return qw * sc
        return load_raw(base_k + ".weight").astype(np.float32)

    q_c = build_block64_hadamard(c_kv_dim)
    # Sanity check orthogonality
    orth_err = float(np.max(np.abs(q_c @ q_c.T - np.eye(c_kv_dim, dtype=np.float32))))
    assert orth_err < 1e-6, f"Q_c not orthogonal: {orth_err}"

    layer_results: dict[str, Any] = {}
    worst_fp32_diff = 0.0
    worst_quant_cos = 1.0

    for i_l, l in enumerate(verify_layers):
        src_p = f"{lang_pfx}layers.{l}.self_attn."
        w_q = deq_lin(src_p + "q_proj")          # [q_out, 5120]
        w_kr = deq_lin(src_p + "W_kr")           # [256, 5120]
        w_dkv = deq_lin(src_p + "W_dkv")         # [512, 5120]
        w_uk = deq_lin(src_p + "W_uk")           # [768, 512]
        w_uv = deq_lin(src_p + "W_uv")           # [1024, 512]
        gamma_qn = 1.0 + load_raw(src_p + "q_norm.weight").astype(np.float32)  # [256]
        gamma_kn = 1.0 + load_raw(src_p + "k_norm.weight").astype(np.float32)  # [256]
        gamma_rope = gamma_kn[:rotary_dim]       # [64]
        gamma_nope = gamma_kn[rotary_dim:]       # [192]

        # Fold offline
        w_dkv_rot = q_c @ w_dkv                                                                       # [512, 5120]
        w_uk_rot = (w_uk.reshape(num_kv_heads, nope_dim, c_kv_dim) * gamma_nope[None, :, None]) @ q_c.T  # [4, 192, 512]
        w_uv_rot = w_uv.reshape(num_kv_heads, head_dim, c_kv_dim) @ q_c.T                             # [4, 256, 512]

        # Realistic RMSNorm(x) activations (RMS = 1.0) and real q_proj + q_norm query
        rng = np.random.default_rng(1000 + l)
        T = 32
        x = rng.standard_normal((T, hidden_size), dtype=np.float32)
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + rms_eps)
        q_raw = (x[-1] @ w_q.T).reshape(num_attn_heads, -1)[:, :head_dim]
        q = q_raw / np.sqrt(np.mean(q_raw * q_raw, axis=-1, keepdims=True) + rms_eps) * gamma_qn[None, :]

        # --- Reference HF non-absorbed FP32 ---
        k_rope_pre = (x @ w_kr.T).reshape(T, num_kv_heads, rotary_dim)
        c_ref = x @ w_dkv.T  # [T, 512]
        k_nope_pre = (c_ref @ w_uk.T).reshape(T, num_kv_heads, nope_dim)
        k_pre = np.concatenate([k_rope_pre, k_nope_pre], axis=-1)  # [T, 4, 256]
        r_ref = 1.0 / np.sqrt(np.mean(k_pre * k_pre, axis=-1) + rms_eps)  # [T, 4]
        k_ref = k_pre * r_ref[:, :, None] * gamma_kn[None, None, :]
        v_ref = (c_ref @ w_uv.T).reshape(T, num_kv_heads, head_dim)

        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
        s_ref = np.zeros((num_attn_heads, T), dtype=np.float32)
        o_ref = np.zeros((num_attn_heads, head_dim), dtype=np.float32)
        for h in range(num_attn_heads):
            g = h // rep
            sc = (k_ref[:, g, :] @ q[h]) * inv_sqrt_d
            s_ref[h] = sc
            p = np.exp(sc - np.max(sc))
            p /= np.sum(p)
            o_ref[h] = p @ v_ref[:, g, :]

        # --- Absorbed FP32 (using folded W_dkv_rot, W_uk_rot, W_uv_rot) ---
        c_rot = x @ w_dkv_rot.T  # [T, 512]
        # Recover k_nope_pre from W_uk_rot @ c_rot / gamma_nope (exact!)
        y_uk = np.einsum("gdc,tc->tgd", w_uk_rot, c_rot)  # [T, 4, 192]
        k_nope_pre_rec = y_uk / gamma_nope[None, None, :]
        sq_rope = np.sum(k_rope_pre * k_rope_pre, axis=-1)  # [T, 4]
        sq_nope = np.sum(k_nope_pre_rec * k_nope_pre_rec, axis=-1)  # [T, 4]
        r_abs = 1.0 / np.sqrt((sq_rope + sq_nope) / float(head_dim) + rms_eps)  # [T, 4]
        k_rope_post = k_rope_pre * r_abs[:, :, None] * gamma_rope[None, None, :]  # [T, 4, 64]

        v_abs = np.einsum("gdc,tc->tgd", w_uv_rot, c_rot)  # [T, 4, 256]

        s_abs = np.zeros((num_attn_heads, T), dtype=np.float32)
        o_abs = np.zeros((num_attn_heads, head_dim), dtype=np.float32)
        for h in range(num_attn_heads):
            g = h // rep
            q_rope = q[h, :rotary_dim]
            q_nope = q[h, rotary_dim:]
            q_tilde = w_uk_rot[g].T @ q_nope  # [512]
            sc = (k_rope_post[:, g, :] @ q_rope + r_abs[:, g] * (c_rot @ q_tilde)) * inv_sqrt_d
            s_abs[h] = sc
            p = np.exp(sc - np.max(sc))
            p /= np.sum(p)
            c_out = p @ c_rot  # [512]
            o_abs[h] = w_uv_rot[g] @ c_out

        diff_r = float(np.max(np.abs(r_abs - r_ref)))
        diff_s = float(np.max(np.abs(s_abs - s_ref)))
        diff_v = float(np.max(np.abs(v_abs - v_ref)))
        diff_o = float(np.max(np.abs(o_abs - o_ref)))
        max_diff_l = max(diff_r, diff_s, diff_v, diff_o)
        worst_fp32_diff = max(worst_fp32_diff, max_diff_l)

        # --- Spectral-Tiered Quantization (K_rope INT8 + c_rot[0:64] INT8 + c_rot[64:512] INT4 g64 clip=0.88 + r_knorm FP16) ---
        # 1) K_rope INT8 per (t, g)
        kr_amax = np.max(np.abs(k_rope_post), axis=-1, keepdims=True)
        kr_sc = np.maximum(kr_amax / 127.0, 1e-8).astype(np.float16)
        kr_q = np.clip(_round_half_away(k_rope_post / kr_sc.astype(np.float32)), -127, 127).astype(np.int8)
        k_rope_dq = kr_q.astype(np.float32) * kr_sc.astype(np.float32)

        # 2) c_rot[0:64] INT8 per token
        c_top = c_rot[:, :64]
        ct_amax = np.max(np.abs(c_top), axis=-1, keepdims=True)
        ct_sc = np.maximum(ct_amax / 127.0, 1e-8).astype(np.float16)
        ct_q = np.clip(_round_half_away(c_top / ct_sc.astype(np.float32)), -127, 127).astype(np.int8)
        c_top_dq = ct_q.astype(np.float32) * ct_sc.astype(np.float32)

        # 3) c_rot[64:512] INT4 g64 clip=0.88 (7 groups of 64)
        c_tail = c_rot[:, 64:].reshape(T, 7, 64)
        cl_amax = np.max(np.abs(c_tail), axis=-1, keepdims=True)
        cl_sc = np.maximum(clip4 * cl_amax / 7.0, 1e-8).astype(np.float16)
        cl_q = np.clip(_round_half_away(c_tail / cl_sc.astype(np.float32)), -7, 7).astype(np.int8)
        c_tail_dq = (cl_q.astype(np.float32) * cl_sc.astype(np.float32)).reshape(T, 448)

        c_rot_dq = np.concatenate([c_top_dq, c_tail_dq], axis=-1)  # [T, 512]
        r_dq = r_abs.astype(np.float16).astype(np.float32)         # [T, 4]

        # Also evaluate with FP16 weights W_uk_rot, W_uv_rot as stored in .bacodi
        w_uk_f16 = w_uk_rot.astype(np.float16).astype(np.float32)
        w_uv_f16 = w_uv_rot.astype(np.float16).astype(np.float32)

        s_q = np.zeros((num_attn_heads, T), dtype=np.float32)
        o_q = np.zeros((num_attn_heads, head_dim), dtype=np.float32)
        for h in range(num_attn_heads):
            g = h // rep
            q_rope = q[h, :rotary_dim]
            q_nope = q[h, rotary_dim:]
            q_tilde = w_uk_f16[g].T @ q_nope
            sc = (k_rope_dq[:, g, :] @ q_rope + r_dq[:, g] * (c_rot_dq @ q_tilde)) * inv_sqrt_d
            s_q[h] = sc
            p = np.exp(sc - np.max(sc))
            p /= np.sum(p)
            c_out = p @ c_rot_dq
            o_q[h] = w_uv_f16[g] @ c_out

        v_dq = np.einsum("gdc,tc->tgd", w_uv_f16, c_rot_dq)
        cos_c = _cosine_sim(c_rot_dq, c_rot)
        cos_kr = _cosine_sim(k_rope_dq, k_rope_post)
        cos_v = _cosine_sim(v_dq, v_ref)
        cos_s = _cosine_sim(s_q, s_ref)
        cos_o = _cosine_sim(o_q, o_ref)
        kv_score_min_cos = min(cos_kr, cos_v, cos_s)
        worst_quant_cos = min(worst_quant_cos, kv_score_min_cos)

        layer_results[f"layer_{l}"] = {
            "fp32_diff_r_knorm": diff_r,
            "fp32_diff_scores": diff_s,
            "fp32_diff_v": diff_v,
            "fp32_diff_o": diff_o,
            "fp32_max_abs_diff": max_diff_l,
            "quant_cos_c_rot": round(cos_c, 6),
            "quant_cos_k_rope": round(cos_kr, 6),
            "quant_cos_v": round(cos_v, 6),
            "quant_cos_scores": round(cos_s, 6),
            "quant_cos_attn_out": round(cos_o, 6),
            "quant_kv_score_min_cos": round(kv_score_min_cos, 6),
            "pass_fp32": bool(max_diff_l < 1e-5),
            "pass_quant": bool(kv_score_min_cos >= 0.995),
        }
        _tp(
            f'hecho={i_l + 1} total={len(verify_layers)} unidad=capas '
            f'detalle="L{l}: fp32_max_diff={max_diff_l:.2e}, cos_kr={cos_kr:.5f}, cos_v={cos_v:.5f}, cos_s={cos_s:.5f}, cos_c={cos_c:.5f}, cos_o={cos_o:.5f}"'
        )

    passed = (worst_fp32_diff < 1e-5) and (worst_quant_cos >= 0.995)
    status = "ok" if passed else "MAL"
    _tp(
        f'resultado="{status} cpu_algebra_verify: worst_fp32_diff={worst_fp32_diff:.2e} (<1e-5), '
        f'worst_quant_cos={worst_quant_cos:.5f} (>=0.995)"'
    )
    if not passed:
        raise RuntimeError(
            f"CPU verification failed: worst_fp32_diff={worst_fp32_diff:.3e}, worst_quant_cos={worst_quant_cos:.6f}"
        )
    return {
        "q_c_orth_err": orth_err,
        "worst_fp32_max_abs_diff": worst_fp32_diff,
        "worst_quant_cos": round(worst_quant_cos, 6),
        "layers": layer_results,
        "passed": passed,
    }


def repack_superkv_v2_bacodi(
    hf_dir: pathlib.Path,
    out_bacodi: pathlib.Path,
    *,
    min_free_disk_gb: float = 20.0,
    prepack_imma: bool = True,
) -> dict[str, Any]:
    """Pack Super-KV v2 `.bacodi` (#2 PESQ-TransMLA Spectral-Tiered Absorbed + #6A SWA) on CPU."""
    if out_bacodi.resolve() == DEFAULT_V1_BACODI.resolve():
        raise RuntimeError("Refusing to overwrite v1 .bacodi!")

    free_gb = shutil.disk_usage(out_bacodi.parent).free / 1e9
    _tp(f'fase=repack_bacodi_v2 tope=420 detalle="Empaquetando Super-KV v2 .bacodi (disco libre: {free_gb:.1f} GB)"')
    if free_gb - 11.5 < min_free_disk_gb:
        raise RuntimeError(
            f"Disco insuficiente para repack_bacodi_v2: {free_gb:.1f} GB libres < {min_free_disk_gb + 11.5:.1f} GB"
        )

    _ensure_codi_imports()
    import torch
    from safetensors import safe_open

    from codi_dev.quant import pack_w4_sym_from_q
    from codi_dev.soliton_exporter import (
        FLAG_PREPACKED_IMMA_TILE16,
        FLAG_PREPACKED_W2E8_V5,
        FLAG_PREPACKED_W4_P,
        FLAG_SOLITON_CORE,
        SolitonBacodiWriter,
        SolitonDtype,
        _RawSection,
        _pack_hadamard_section,
        dequant_vllm_w4_g64,
        is_imma_tile16_eligible,
        pack_hadamard_reserved,
        quantize_w8_sym_pc,
        repack_vllm_w2_e8_to_codi,
        repack_vllm_w3_lloyd_to_codi,
        repack_vllm_w4_to_codi,
        pack_w2_e8_native,
        pack_w3_lloyd_native,
        repack_w4_canonical_to_p,
    )

    t0 = time.monotonic()
    cfg_raw = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    cfg = {**cfg_raw, **cfg_raw["text_config"]} if isinstance(cfg_raw.get("text_config"), dict) else dict(cfg_raw)
    v3_manifest = json.loads((hf_dir / "quant_v3_manifest.json").read_text(encoding="utf-8"))
    v3_tmeta: dict[str, dict[str, Any]] = v3_manifest.get("tensor_metadata", {})

    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    vocab_size = int(cfg["vocab_size"])
    num_attn_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    lin_k_heads = int(cfg["linear_num_key_heads"])
    lin_v_heads = int(cfg["linear_num_value_heads"])
    lin_k_dim = int(cfg["linear_key_head_dim"])
    lin_v_dim = int(cfg["linear_value_head_dim"])
    conv_k = int(cfg["linear_conv_kernel_dim"])
    rms_eps = float(cfg["rms_norm_eps"])
    rope_params = cfg.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta", 10000000.0))
    partial_rot = float(rope_params.get("partial_rotary_factor", 0.25))
    rotary_dim = int(round(head_dim * partial_rot))
    nope_dim = head_dim - rotary_dim
    attn_gate = bool(cfg.get("attn_output_gate", True))
    layer_types = [str(t) for t in cfg["layer_types"][:num_layers]]
    c_kv_dim = int(cfg.get("mla_c_kv_dim", 512))
    swa_layers = [int(x) for x in (cfg.get("swa_zone1_layers") or [3, 7, 11])]
    swa_window = int(cfg.get("swa_window") or 4096) if swa_layers else 4096

    idx = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = {k: hf_dir / fname for k, fname in idx["weight_map"].items()}
    lang_pfx = "model.language_model." if "model.language_model.embed_tokens.weight" in weight_map else "model."

    shard_handles: dict[pathlib.Path, Any] = {}

    def _open(sp: pathlib.Path) -> Any:
        h = shard_handles.get(sp)
        if h is None:
            h = safe_open(str(sp), framework="pt", device="cpu")
            shard_handles[sp] = h
        return h

    def has_k(k: str) -> bool:
        return k in weight_map

    def load_pt(k: str) -> torch.Tensor:
        return _open(weight_map[k]).get_tensor(k)

    def load_f32(k: str) -> np.ndarray:
        return load_pt(k).to(torch.float32).numpy()

    def load_raw(k: str) -> np.ndarray:
        t = load_pt(k)
        if t.dtype == torch.bfloat16:
            return t.to(torch.float32).numpy()
        return t.numpy()

    def _meta_had(base_k: str) -> int:
        m = v3_tmeta.get(base_k + ".weight") or v3_tmeta.get(base_k) or {}
        return int(m.get("hadamard_block", 0))

    def detect_kind(base_k: str) -> str:
        if has_k(base_k + ".e8_idx"):
            return "W2_E8_SVD32_G64"
        if has_k(base_k + ".qcodes_packed"):
            return "W3_LLOYD_G64"
        if has_k(base_k + ".qweight_packed"):
            return "W4_SYM_G64"
        if has_k(base_k + ".qweight"):
            return "W8_SYM_PC"
        return "BF16"

    def deq_lin(base_k: str) -> np.ndarray:
        kind = detect_kind(base_k)
        if kind == "W4_SYM_G64":
            return dequant_vllm_w4_g64(load_raw(base_k + ".qweight_packed"), load_raw(base_k + ".scales"))
        if kind == "W8_SYM_PC":
            qw = load_raw(base_k + ".qweight").astype(np.float32)
            sc = load_raw(base_k + ".scales").astype(np.float32).reshape(-1, 1)
            return qw * sc
        return load_f32(base_k + ".weight")

    def quant_w4_g64_np(w_f32: np.ndarray) -> tuple[bytes, np.ndarray]:
        out_f, in_f = w_f32.shape
        wg = w_f32.reshape(out_f, in_f // 64, 64)
        amax = np.max(np.abs(wg), axis=-1)
        sc = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
        sc32 = sc.astype(np.float32)[..., None]
        q_i8 = np.clip(np.rint(wg / sc32), -7, 7).astype(np.int8).reshape(out_f, in_f)
        packed = pack_w4_sym_from_q(torch.from_numpy(q_i8), group_size=64)
        return packed, np.ascontiguousarray(sc, dtype="<f2")

    q_c = build_block64_hadamard(c_kv_dim)  # [512, 512] = I_8 (x) H_64

    manifest: dict[str, Any] = {
        "profile": "soliton_27b_12gb_ultracompacto_superkv_v2",
        "architecture": "soliton_core",
        "flag_soliton_core": True,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_layers": num_layers,
        "layer_types": layer_types,
        "num_attention_heads": num_attn_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "attn_output_gate": attn_gate,
        "partial_rotary_factor": partial_rot,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_eps,
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_key_head_dim": lin_k_dim,
        "linear_value_head_dim": lin_v_dim,
        "linear_conv_kernel_dim": conv_k,
        "vocab_size": vocab_size,
        "kv_transmla_absorbed": True,
        "mla_c_kv_dim": c_kv_dim,
        "kv_spectral_tiered": True,
        "kv_soliton_mode": "pesq_transmla_spectral",
        "soliton_gdn": {"enabled": True, "chunk_size": 64, "state_dtype": "fp32"},
        "soliton_pesq": {
            "enabled": True,
            "transmla_absorbed": True,
            "c_kv_dim": c_kv_dim,
            "spectral_tiered": True,
            "clip4": 0.88,
            "swa_zone1_layers": swa_layers,
            "swa_zone1_window": swa_window,
        },
        "embed_dtype": "w8_sym_pc",
        "lm_head_dtype": "w4_sym_g64",
        "prepacked_imma_tile16": bool(prepack_imma),
        "prepacked_w2e8_v5": False,  # True solo si queda algun W2_E8 en v5
        "prepacked_w4_p": bool(prepack_imma),
    }

    writer_flags = FLAG_SOLITON_CORE | ((FLAG_PREPACKED_IMMA_TILE16 | FLAG_PREPACKED_W4_P) if prepack_imma else 0)
    writer = SolitonBacodiWriter(manifest=manifest, flags=writer_flags)
    dtype_counts: dict[str, int] = {}

    def _bump(dt: str) -> None:
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype="<f4")
        writer.add_tensor(name, a.tobytes(), a.shape, SolitonDtype.FP32)
        _bump("FP32")

    def add_fp16(name: str, w: np.ndarray) -> None:
        a = np.ascontiguousarray(w.astype(np.float16), dtype="<f2")
        writer.add_tensor(name, a.tobytes(), a.shape, SolitonDtype.W16_FP16)
        _bump("W16_FP16")

    def add_w8_quant(name: str, w: np.ndarray) -> None:
        qw, sc = quantize_w8_sym_pc(w)
        sc_f16 = np.ascontiguousarray(sc.astype(np.float16), dtype="<f2")
        writer.add_tensor(f"{name}.scales", sc_f16.tobytes(), sc_f16.shape, SolitonDtype.FP16)
        writer.add_tensor(name, qw.tobytes(), w.shape, SolitonDtype.W8_SYM_PC, scale_name=f"{name}.scales")
        _bump("W8_SYM_PC")

    def add_w4_raw(name: str, packed_bytes: bytes, scales_f16: np.ndarray, shape: tuple[int, int]) -> None:
        sc = np.ascontiguousarray(scales_f16, dtype="<f2")
        if prepack_imma and is_imma_tile16_eligible(SolitonDtype.W4_SYM_G64, shape):
            pk_arr = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(shape[0], shape[1] // 2)
            pk_arr, sc = repack_w4_canonical_to_p(pk_arr, sc)
            packed_bytes = pk_arr.tobytes()
        writer.add_tensor(f"{name}.scales", sc.tobytes(), sc.shape, SolitonDtype.FP16)
        writer.add_tensor(name, packed_bytes, shape, SolitonDtype.W4_SYM_G64, group_size=64, scale_name=f"{name}.scales")
        _bump("W4_SYM_G64")

    def add_w4_repacked(name: str, packed_codi: np.ndarray, scales_g64: np.ndarray) -> None:
        p = np.ascontiguousarray(packed_codi, dtype=np.uint8)
        sc = np.ascontiguousarray(scales_g64, dtype="<f2")
        shape = (int(p.shape[0]), int(p.shape[1]) * 2)
        add_w4_raw(name, p.tobytes(), sc, shape)

    def add_w3_repacked(name: str, packed_codi: np.ndarray, scales_g64: np.ndarray, had_block: int) -> None:
        p = np.ascontiguousarray(packed_codi, dtype=np.uint8)
        sc = np.ascontiguousarray(scales_g64, dtype="<f2")
        shape = (int(p.shape[0]), int(p.shape[1] * 8 // 3))
        dt = SolitonDtype.W3_LLOYD_G64
        if prepack_imma:
            p, sc, dt = pack_w3_lloyd_native(p, sc)
        writer.add_tensor(f"{name}.scales", sc.tobytes(), sc.shape, SolitonDtype.FP16)
        writer.add_tensor(
            name,
            p.tobytes(),
            shape,
            dt,
            group_size=64,
            scale_name=f"{name}.scales",
            reserved=pack_hadamard_reserved(had_block),
        )
        _bump(dt.name)

    def add_w2_repacked(
        name: str,
        codes_u16: np.ndarray,
        scales_g64: np.ndarray,
        svd_a: np.ndarray | None,
        svd_b: np.ndarray | None,
        had_block: int,
    ) -> None:
        c = np.ascontiguousarray(codes_u16, dtype="<u2")
        sc = np.ascontiguousarray(scales_g64, dtype="<f2")
        shape = (int(c.shape[0]), int(c.shape[1]) * 8)
        dt = SolitonDtype.W2_E8_SVD32_G64
        if prepack_imma:
            c, sc, dt = pack_w2_e8_native(c, sc, int(svd_a.shape[0]) if svd_a is not None and svd_b is not None else 0)
            if dt == SolitonDtype.W2_E8_SVD32_G64 and is_imma_tile16_eligible(dt, shape):
                writer.flags |= FLAG_PREPACKED_W2E8_V5
                writer.manifest["prepacked_w2e8_v5"] = True
        writer.add_tensor(f"{name}.scales", sc.tobytes(), sc.shape, SolitonDtype.FP16)
        writer.add_tensor(
            name,
            c.tobytes(),
            shape,
            dt,
            group_size=64,
            scale_name=f"{name}.scales",
            reserved=pack_hadamard_reserved(had_block),
        )
        if svd_a is not None and svd_b is not None:
            sa = np.ascontiguousarray(svd_a.astype(np.float16), dtype="<f2")
            sb = np.ascontiguousarray(svd_b.astype(np.float16), dtype="<f2")
            writer.add_tensor(f"{name}.svd_a", sa.tobytes(), sa.shape, SolitonDtype.FP16)
            writer.add_tensor(f"{name}.svd_b", sb.tobytes(), sb.shape, SolitonDtype.FP16)
        _bump(dt.name)

    def repack_linear(dst_name: str, src_keys: list[str]) -> None:
        kind = detect_kind(src_keys[0])
        if kind == "W4_SYM_G64":
            ps = [repack_vllm_w4_to_codi(load_raw(k + ".qweight_packed"), 64) for k in src_keys]
            scs = [load_raw(k + ".scales").astype("<f2") for k in src_keys]
            add_w4_repacked(dst_name, np.concatenate(ps, axis=0), np.concatenate(scs, axis=0))
        elif kind == "W3_LLOYD_G64":
            ps = [repack_vllm_w3_lloyd_to_codi(load_raw(k + ".qcodes_packed")) for k in src_keys]
            scs = [load_raw(k + ".scales").astype("<f2") for k in src_keys]
            add_w3_repacked(dst_name, np.concatenate(ps, axis=0), np.concatenate(scs, axis=0), _meta_had(src_keys[0]))
        elif kind == "W2_E8_SVD32_G64":
            cs = [repack_vllm_w2_e8_to_codi(load_raw(k + ".e8_idx"), load_raw(k + ".e8_sign")) for k in src_keys]
            scs = [load_raw(k + ".scales").astype("<f2") for k in src_keys]
            had_b = _meta_had(src_keys[0])
            if all(has_k(k + ".svd_a") and has_k(k + ".svd_b") for k in src_keys):
                sas = [load_raw(k + ".svd_a").astype("<f2") for k in src_keys]
                sbs = [load_raw(k + ".svd_b").astype("<f2") for k in src_keys]
                if len(src_keys) == 1:
                    sa_out, sb_out = sas[0], sbs[0]
                else:
                    sa_out = np.concatenate(sas, axis=0)
                    tot_r = sum(b.shape[1] for b in sbs)
                    tot_m = sum(b.shape[0] for b in sbs)
                    sb_out = np.zeros((tot_m, tot_r), dtype="<f2")
                    r_off = c_off = 0
                    for b in sbs:
                        sb_out[r_off : r_off + b.shape[0], c_off : c_off + b.shape[1]] = b
                        r_off += b.shape[0]
                        c_off += b.shape[1]
                add_w2_repacked(dst_name, np.concatenate(cs, axis=0), np.concatenate(scs, axis=0), sa_out, sb_out, had_b)
            else:
                add_w2_repacked(dst_name, np.concatenate(cs, axis=0), np.concatenate(scs, axis=0), None, None, had_b)
        else:
            mats = [deq_lin(k) for k in src_keys]
            cat = np.concatenate(mats, axis=0)
            p_b, sc_f16 = quant_w4_g64_np(cat)
            add_w4_raw(dst_name, p_b, sc_f16, cat.shape)

    # 1. Embeddings (W8_SYM_PC) + LM Head (W4_SYM_G64) + Final Norm
    emb_f32 = load_f32(lang_pfx + "embed_tokens.weight")
    add_w8_quant("embed_tokens", emb_f32)
    del emb_f32

    if has_k("lm_head.qweight_packed"):
        repack_linear("lm_head", ["lm_head"])
    else:
        lm_f32 = load_f32("lm_head.weight")
        p_b, sc_f16 = quant_w4_g64_np(lm_f32)
        add_w4_raw("lm_head", p_b, sc_f16, lm_f32.shape)
        del lm_f32

    gamma_final = 1.0 + load_f32(lang_pfx + "norm.weight")
    add_f32("norm.weight", gamma_final)
    writer.hadamard = _RawSection(
        _pack_hadamard_section(hidden_size, 0, rms_norm_eps=rms_eps, gamma_final=gamma_final),
        codi_k=0,
    )  # type: ignore[assignment]

    # 2. All 64 layers (Full-Attention layers folded into Super-KV v2 TransMLA Absorbed!)
    fa_count = 0
    for l in range(num_layers):
        src_p = f"{lang_pfx}layers.{l}."
        dst_p = f"layers.{l}."
        add_f32(dst_p + "input_layernorm.weight", 1.0 + load_f32(src_p + "input_layernorm.weight"))
        add_f32(dst_p + "post_attention_layernorm.weight", 1.0 + load_f32(src_p + "post_attention_layernorm.weight"))

        if layer_types[l] == "linear_attention":
            repack_linear(dst_p + "gdn.w_qkvz", [src_p + "linear_attn.in_proj_qkv", src_p + "linear_attn.in_proj_z"])
            w_b = load_f32(src_p + "linear_attn.in_proj_b.weight")
            w_a = load_f32(src_p + "linear_attn.in_proj_a.weight")
            add_fp16(dst_p + "gdn.w_ab", np.concatenate([w_b, w_a], axis=0))
            repack_linear(dst_p + "gdn.out_proj", [src_p + "linear_attn.out_proj"])
            add_f32(dst_p + "gdn.conv1d.weight", load_f32(src_p + "linear_attn.conv1d.weight").reshape(-1, conv_k))
            add_f32(dst_p + "gdn.A_log", load_f32(src_p + "linear_attn.A_log"))
            add_f32(dst_p + "gdn.dt_bias", load_f32(src_p + "linear_attn.dt_bias"))
            add_f32(dst_p + "gdn.norm.weight", load_f32(src_p + "linear_attn.norm.weight"))
        else:
            fa_count += 1
            w_q = deq_lin(src_p + "self_attn.q_proj")        # [q_out, 5120]
            w_kr = deq_lin(src_p + "self_attn.W_kr")         # [256, 5120]
            w_dkv = deq_lin(src_p + "self_attn.W_dkv")       # [512, 5120]
            w_uk = deq_lin(src_p + "self_attn.W_uk")         # [4*192, 512]
            w_uv = deq_lin(src_p + "self_attn.W_uv")         # [4*256, 512]
            gamma_qn = 1.0 + load_f32(src_p + "self_attn.q_norm.weight")  # [256]
            gamma_kn = 1.0 + load_f32(src_p + "self_attn.k_norm.weight")  # [256]

            # Offline folding (0 runtime FLOPs!):
            #   W_dkv_rot = Q_c @ W_dkv                              [512, 5120]
            #   w_q_kr_dkv = [w_q; W_kr; W_dkv_rot]                  [q_out + 256 + 512, 5120] (W4_SYM_G64)
            #   W_uk_rot = diag(gamma_kn[64:256]) * W_uk @ Q_c^T     [4, 192, 512] (W16_FP16)
            #   W_uv_rot = W_uv @ Q_c^T                              [4, 256, 512] (W16_FP16)
            w_dkv_rot = q_c @ w_dkv
            w_q_kr_dkv = np.concatenate([w_q, w_kr, w_dkv_rot], axis=0)
            p_b, sc_f16 = quant_w4_g64_np(w_q_kr_dkv)
            add_w4_raw(dst_p + "attn.w_q_kr_dkv", p_b, sc_f16, w_q_kr_dkv.shape)

            gamma_nope = gamma_kn[rotary_dim:head_dim]  # [192]
            w_uk_rot = (w_uk.reshape(num_kv_heads, nope_dim, c_kv_dim) * gamma_nope[None, :, None]) @ q_c.T
            w_uv_rot = w_uv.reshape(num_kv_heads, head_dim, c_kv_dim) @ q_c.T
            add_fp16(dst_p + "attn.w_uk_rot", w_uk_rot)
            add_fp16(dst_p + "attn.w_uv_rot", w_uv_rot)

            repack_linear(dst_p + "attn.o_proj", [src_p + "self_attn.o_proj"])
            add_f32(dst_p + "attn.q_norm.weight", gamma_qn)
            add_f32(dst_p + "attn.k_norm.weight", gamma_kn)

        repack_linear(dst_p + "mlp.w_gate_up", [src_p + "mlp.gate_proj", src_p + "mlp.up_proj"])
        repack_linear(dst_p + "mlp.down_proj", [src_p + "mlp.down_proj"])
        _tp(f'hecho={l + 1} total={num_layers} unidad=capas detalle="Repack Super-KV v2 .bacodi {l + 1}/{num_layers}"')

    hdr = writer.write(out_bacodi)
    f_bytes = out_bacodi.stat().st_size

    # Create relative symlinks for .mtp and .vit
    symlinks: dict[str, str] = {}
    for ext in ("mtp", "vit"):
        link_path = pathlib.Path(f"{out_bacodi}.{ext}")
        target_name = f"qwen3.8-27b-soliton-vl-v3.bacodi.{ext}"
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(target_name)
        symlinks[ext] = f"{link_path} -> {target_name}"

    v1_bytes = DEFAULT_V1_BACODI.stat().st_size if DEFAULT_V1_BACODI.is_file() else 0
    res = {
        "bacodi_v2_path": str(out_bacodi),
        "bacodi_v2_bytes": f_bytes,
        "bacodi_v2_gb": round(f_bytes / 1e9, 4),
        "bacodi_v2_gib": round(f_bytes / (1024**3), 4),
        "bacodi_v1_bytes": v1_bytes,
        "bacodi_v1_gib": round(v1_bytes / (1024**3), 4) if v1_bytes else None,
        "delta_mib_vs_v1": round((f_bytes - v1_bytes) / (1024**2), 2) if v1_bytes else None,
        "full_attn_layers_folded": fa_count,
        "num_tensors": hdr.num_tensors,
        "dtype_counts": dtype_counts,
        "symlinks": symlinks,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "free_gb_after": round(shutil.disk_usage(out_bacodi.parent).free / 1e9, 2),
    }
    _tp(
        f'resultado="ok repack_bacodi_v2: {res["bacodi_v2_gib"]:.4f} GiB '
        f'(delta {res["delta_mib_vs_v1"]:+.2f} MiB vs v1), {res["elapsed_s"]}s"'
    )
    return res


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CPU-only repack Qwen3.8-27B 12GB into Super-KV v2 .bacodi")
    p.add_argument("--hf-dir", type=pathlib.Path, default=DEFAULT_HF_DIR)
    p.add_argument("--out-bacodi", type=pathlib.Path, default=DEFAULT_OUT_BACODI)
    p.add_argument("--min-free-disk-gb", type=float, default=20.0)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument(
        "--prepack-imma",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-pack eligible W4/W3/W2_E8 tensors in native tile16-IMMA layout on disk (default: True).",
    )
    args = p.parse_args(argv)

    summary: dict[str, Any] = {}
    if not args.verify_only:
        summary["repack"] = repack_superkv_v2_bacodi(
            args.hf_dir,
            args.out_bacodi,
            min_free_disk_gb=args.min_free_disk_gb,
            prepack_imma=args.prepack_imma,
        )
    if not args.skip_verify:
        summary["cpu_verify"] = verify_layers_cpu(args.hf_dir, verify_layers=(3, 15), clip4=0.88)

    print("SUPERKV_V2_SUMMARY=" + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
