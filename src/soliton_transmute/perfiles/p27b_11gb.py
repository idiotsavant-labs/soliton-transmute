"""Ultra-compact 12 GB-target Qwen3.8-27B Soliton + Super-KV exporter & real codi-engine VRAM verifier.

Targets **<= 11.5 GiB total VRAM on a 12 GB GPU** (weights + Super-KV + GDN FP32 state + CUDA workspace):
  - Base text-only footprint (Vision & MTP omitted from base `.bacodi` to keep footprint <= 10.5 GiB)
  - 64 Zone-tiered MLPs (`single_gpu_ultracompacto`):
      * 8 boundary/sensitive MLPs `{0, 1, 2, 3, 7, 59, 62, 63}` -> `W3_LLOYD_G64` (+ FWHT-256)
      * 56 interior/deep MLPs -> `W2_E8_SVD32_G64` (+ FWHT-256 + Top-32 FP16 SVD Bound-State)
  - 48 Soliton-GDN layers: FP32 state params + 3-step scalar Newton `dt_bias` drift zeroing,
    BF16 `in_proj_a`/`in_proj_b`, RA-GPTQ `W4_SYM_G64` on `in_proj_qkv`/`in_proj_z`/`out_proj`
  - 16 Full-Attention Super-KV layers: `#2 TransMLA` (`c_kv=768`) from real 50/50 mixed-calib FP64 `Sigma_x`
    + `#1 PESQ` shielded `W_kr` (`W8_SYM_PC`) + RA-GPTQ `W4_SYM_G64` + Zona I SWA (`L3,L7,L11 W=4096`)
    + spectral-tiered Super-KV metadata (`kv_soliton_mode="pesq_transmla_spectral"`)
  - Vocab (248,320) compression in `.bacodi` (100% native `codi-engine` CUDA support without editing `codi-engine`):
      * `embed_tokens`: `W8_SYM_PC` (`1.27 GB`, supported by `k_embed_lookup_w8`)
      * `lm_head`: `W4_SYM_G64` (`0.67 GB`, supported by `launch_tensor_gemv`, saving ~3.1 GB vs BF16!)
      * `attn.w_qkvg`: `W4_SYM_G64` (saving ~0.55 GB vs `W8_SYM_PC`)

Outputs:
  - HF dir: `/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv`
  - `.bacodi`: `/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv.bacodi`
  - Eval JSON: `/home/usuario/proyectos/soliton-transmute/outputs/eval_27b_12gb_superkv.json`
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Any, Sequence

import numpy as np

from soliton_transmute.perfiles.comun import CODI_ENGINE_DIR, CODI_ENGINE_PYTHON, ROOT, exigir_cuantizador, usar_codi_engine
DEFAULT_MODEL_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
DEFAULT_OUT_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv")
DEFAULT_BACODI_OUT = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv.bacodi")
DEFAULT_CALIB_NPY = ROOT / "outputs" / "calib_27b_mix_agent_perfectblend.npy"
DEFAULT_EVAL_OUT = ROOT / "outputs" / "eval_27b_12gb_superkv.json"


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


def _gpu_used_mib(gpu_id: int) -> float:
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    return float(out.splitlines()[0].strip())


def _ultracompact_mlp_scheme(layer_idx: int, num_layers: int, layer_types: Sequence[str]) -> str:
    """`single_gpu_ultracompacto` 12 GB schedule: 8 sensitive/boundary W3_LLOYD + 56 W2_E8_SVD32."""
    if num_layers == 64:
        if layer_idx in (0, 1, 2, 3, 7, 59, 62, 63):
            return "W3_LLOYD_G64"
        return "W2_E8_SVD32_G64"
    if layer_idx in (0, num_layers - 1):
        return "W3_LLOYD_G64"
    return "W2_E8_SVD32_G64"


def _eff_had_block(in_f: int, target_had: int = 256) -> int:
    b = min(target_had, in_f & -in_f)
    return b if b >= 8 else 0


def _quant_v3_w3_lloyd_gptq_v2(
    full_weight_key: str,
    weight: Any,
    hessian: Any,
    *,
    group_size: int = 64,
    had_block: int = 256,
    cd_iters: int = 2,
    device: Any,
    compute_dtype: Any,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    from soliton_transmute.quant_v3.quarot_gptq_v2 import gptq_hessian_quantize

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    eff_g = min(group_size, in_f)
    eff_had = _eff_had_block(in_f, had_block)
    res = gptq_hessian_quantize(
        weight,
        hessian=hessian,
        scheme=f"W3_LLOYD_G{eff_g}",
        group_size=eff_g,
        act_order=False,
        pack_weights=True,
        device=device,
        had_block=eff_had,
        cd_iters=cd_iters,
    )
    base = full_weight_key[:-7] if full_weight_key.endswith(".weight") else full_weight_key
    tensors = {
        f"{base}.qcodes_packed": res.tensors["qcodes_packed"].detach().cpu().contiguous(),
        f"{base}.scales": res.tensors["scales"].detach().cpu().contiguous(),
    }
    meta = {
        "scheme": f"W3_LLOYD_G{res.group_size}",
        "bits": 3,
        "packed": "uint3_8in3bytes",
        "group_size": int(res.group_size),
        "hadamard_block": int(eff_had),
        "gptq_v2": True,
        "act_order": False,
        "cd_iters": int(cd_iters),
        "bpw": round(float(res.bpw), 4),
        "snr_db": round(float(res.snr_db), 3),
        "rel_frob_error": round(float(res.rel_frob_error), 6),
        "hessian_loss": round(float(res.hessian_loss), 6),
        "shape": [out_f, in_f],
    }
    return tensors, res.weight_deq.to(device=device, dtype=compute_dtype), meta


def _quant_v3_w2_e8_svd_gptq_v2(
    full_weight_key: str,
    weight: Any,
    hessian: Any,
    *,
    rank: int = 32,
    group_size: int = 64,
    had_block: int = 256,
    cd_iters: int = 2,
    svd_refit_iters: int = 1,
    device: Any,
    compute_dtype: Any,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    from soliton_transmute.quant_v3.quarot_gptq_v2 import gptq_hessian_quantize

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    eff_g = min(group_size, in_f)
    eff_had = _eff_had_block(in_f, had_block)
    eff_r = min(rank, min(out_f, in_f) // 4) if rank > 0 else 0
    res = gptq_hessian_quantize(
        weight,
        hessian=hessian,
        scheme=f"W2_E8_SVD{eff_r}_G{eff_g}",
        group_size=eff_g,
        svd_rank=eff_r,
        act_order=False,
        pack_weights=True,
        device=device,
        had_block=eff_had,
        svd_refit_iters=svd_refit_iters,
        cd_iters=cd_iters,
    )
    base = full_weight_key[:-7] if full_weight_key.endswith(".weight") else full_weight_key
    tensors = {
        f"{base}.e8_idx": res.tensors["e8_idx"].detach().cpu().contiguous(),
        f"{base}.e8_sign": res.tensors["e8_sign"].detach().cpu().contiguous(),
        f"{base}.scales": res.tensors["scales"].detach().cpu().contiguous(),
    }
    if "svd_b" in res.tensors and "svd_a" in res.tensors:
        tensors[f"{base}.svd_b"] = res.tensors["svd_b"].detach().cpu().contiguous()
        tensors[f"{base}.svd_a"] = res.tensors["svd_a"].detach().cpu().contiguous()
    meta = {
        "scheme": f"W2_E8_SVD{eff_r}_G{res.group_size}",
        "bits": 2,
        "svd_rank": int(eff_r),
        "group_size": int(res.group_size),
        "hadamard_block": int(eff_had),
        "gptq_v2": True,
        "act_order": False,
        "cd_iters": int(cd_iters),
        "svd_refit_iters": int(svd_refit_iters),
        "bpw": round(float(res.bpw), 4),
        "snr_db": round(float(res.snr_db), 3),
        "rel_frob_error": round(float(res.rel_frob_error), 6),
        "hessian_loss": round(float(res.hessian_loss), 6),
        "shape": [out_f, in_f],
    }
    return tensors, res.weight_deq.to(device=device, dtype=compute_dtype), meta


def _sim_pesq_int4_g64(x: Any, group_size: int = 64) -> Any:
    import torch

    orig_shape = x.shape
    dim = orig_shape[-1]
    eff_g = min(group_size, dim)
    xf = x.float().reshape(-1, dim // eff_g, eff_g)
    sc = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-8)
    q = torch.clamp(torch.round(xf / sc), -7.0, 7.0) * sc
    return q.reshape(orig_shape).to(dtype=x.dtype)


def _sim_pesq_int8_per_head(x: Any) -> Any:
    import torch

    xf = x.float()
    sc = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 127.0, min=1e-8)
    q = torch.clamp(torch.round(xf / sc), -127.0, 127.0) * sc
    return q.to(dtype=x.dtype)


def _mla_forward_with_pesq_int4_kv(mla_mod: Any, hidden_states: Any) -> Any:
    """TransMLAAttention forward with simulated PESQ KV quantization (INT4 g64 on c_kv, INT8 on k_rope)."""
    import torch

    from soliton_transmute.operators.trans_mla import (
        _build_causal_swa_mask,
        _repeat_kv,
        apply_partial_rotary_pos_emb,
        compute_partial_mrope_cos_sin,
    )

    b, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    device = hidden_states.device

    q_out = mla_mod.q_proj(hidden_states)
    if mla_mod.attn_output_gate:
        q_raw, gate = torch.chunk(q_out.view(b, seq_len, mla_mod.num_heads, mla_mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(b, seq_len, mla_mod.num_heads * mla_mod.head_dim)
    else:
        q_raw = q_out.view(b, seq_len, mla_mod.num_heads, mla_mod.head_dim)
        gate = None

    # Simulated PESQ KV quantization: INT8 on k_rope_pre, symmetric INT4-g64 on c_kv
    k_rope_pre = _sim_pesq_int8_per_head(
        mla_mod.W_kr(hidden_states).view(b, seq_len, mla_mod.num_kv_heads, mla_mod.rotary_dim)
    )
    c_kv_q = _sim_pesq_int4_g64(mla_mod.W_dkv(hidden_states), group_size=64)
    k_nope_pre = mla_mod.W_uk(c_kv_q).view(b, seq_len, mla_mod.num_kv_heads, mla_mod.nope_dim)
    v_raw = mla_mod.W_uv(c_kv_q).view(b, seq_len, mla_mod.num_kv_heads, mla_mod.head_dim)

    k_pre = torch.cat((k_rope_pre, k_nope_pre), dim=-1)
    q = mla_mod.q_norm(q_raw).transpose(1, 2)
    k = mla_mod.k_norm(k_pre).transpose(1, 2)
    v = v_raw.transpose(1, 2)

    position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
    cos, sin = compute_partial_mrope_cos_sin(
        position_ids,
        rotary_dim=mla_mod.rotary_dim,
        rope_theta=mla_mod.rope_theta,
        mrope_section=mla_mod.mrope_section,
        dtype=dtype,
    )
    q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

    n_rep = mla_mod.num_heads // mla_mod.num_kv_heads
    k_rep = _repeat_kv(k, n_rep)
    v_rep = _repeat_kv(v, n_rep)

    mask = _build_causal_swa_mask(seq_len, device=device, dtype=torch.float32, swa_window=mla_mod.swa_window)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * mla_mod.scaling + mask
    probs = torch.softmax(scores, dim=-1).to(dtype)
    attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(b, seq_len, mla_mod.num_heads * mla_mod.head_dim)

    if gate is not None:
        attn_out = attn_out * torch.sigmoid(gate)
    return mla_mod.o_proj(attn_out)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ultra-compact 12 GB-target Qwen3.8-27B Soliton + Super-KV exporter.")
    p.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--out-dir", type=pathlib.Path, default=None)
    p.add_argument("--bacodi-out", "--out-bacodi", dest="bacodi_out", type=pathlib.Path, default=DEFAULT_BACODI_OUT)
    p.add_argument("--calib-npy", type=pathlib.Path, default=DEFAULT_CALIB_NPY)
    p.add_argument("--calib-seqs", type=int, default=64, help="Calibration sequences (even -> exact 50/50 mix; default: 64 = 131,072 tokens).")
    p.add_argument("--calib-seq-len", type=int, default=2048)
    p.add_argument("--micro-bs", type=int, default=2)
    p.add_argument("--eval-seqs", type=int, default=8)
    p.add_argument("--eval-seq-len", type=int, default=512)
    p.add_argument("--mla-c-kv-dim", type=int, default=768, help="TransMLA compressed KV dim (default: 768).")
    p.add_argument("--swa-window", type=int, default=4096)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--min-free-disk-gb", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run-synthetic", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Run synthetic micro-model smoke test (GPU if available) including .bacodi pack & verification.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-transmute", action="store_true")
    p.add_argument("--repack-only", action="store_true", help="Skip transmutation and directly pack .bacodi on CPU from existing --out-dir.")
    p.add_argument("--skip-codi-vram-probe", action="store_true", help="Skip built-in codi-engine VRAM probe (e.g. when running external validator on GPU 1).")
    p.add_argument(
        "--o-proj-w3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Quantize 64x o_proj/out_proj with W3_LLOYD_G64 (had_block=256, GPTQ v2 + cd_iters=2) instead of W4_SYM_G64 (default: True).",
    )
    p.add_argument(
        "--cleanup-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete .resume_state right after consolidating shards and BEFORE writing .bacodi (default: True).",
    )
    p.add_argument(
        "--prepack-imma",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-pack eligible W4/W3/W2_E8 tensors in native tile16-IMMA layout on disk (default: True).",
    )
    p.add_argument(
        "--prepack-q-s4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write W2_E8 in formato q and W3_LLOYD in formato s4, the exact layouts the codi-engine CUDA kernels read (default: True). "
        "--no-prepack-q-s4 writes the previous v5/tile16 layouts for older engines.",
    )
    p.add_argument(
        "--prepack-w4-p",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-pack eligible W4_SYM_G64 tensors in native formato p (default: True).",
    )
    p.add_argument(
        "--dflash2-src",
        type=pathlib.Path,
        default=None,
        help="DFlash2 safetensors directory: also writes <bacodi-out>.dflash2 with its W4 in formato p.",
    )
    p.add_argument(
        "--mtp-vit-src",
        type=pathlib.Path,
        default=None,
        help="Original BF16 model directory (with mtp.* and model.visual.*): also writes <bacodi-out>.mtp and <bacodi-out>.vit.",
    )
    p.add_argument(
        "--nativo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Quantize [q; W_kr; Q_c W_dkv] once, with its Hessian and as the engine reads it, keep W_uk/W_uv in FP16 and quantize "
        "lm_head with a Hessian (default: True). --no-nativo is the old recipe, which rounds those matrices twice.",
    )
    p.add_argument(
        "--w4-quantizer",
        default="max",
        help="How the 4-bit weights are rounded, in the same format: max (RA-GPTQ, default) or a quantizer of codi_dev.quant.W4_QUANTIZERS, "
        "such as signed. Needs --nativo.",
    )
    p.add_argument("--eval-out", type=pathlib.Path, default=DEFAULT_EVAL_OUT)
    args = p.parse_args(argv)
    if args.w4_quantizer != "max" and not args.nativo:
        p.error("--w4-quantizer needs --nativo: the old recipe rounds the attention matrices again when packing")
    return args


def _pack_dflash2(src_dir: pathlib.Path, out_bacodi: pathlib.Path, *, prepack: bool) -> dict[str, Any]:
    """Write `<out_bacodi>.dflash2` with codi-engine's own exporter. Call after `_pack_12gb_bacodi` (it sets sys.path)."""
    import importlib.util

    out = pathlib.Path(f"{out_bacodi}.dflash2")
    if out.is_symlink():
        raise RuntimeError(f"{out} is a symlink: writing it would overwrite {out.resolve()}")
    spec = importlib.util.spec_from_file_location("_codi_export_dflash2", CODI_ENGINE_DIR / "tools" / "export_dflash2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod.export_dflash2(src_dir, out, prepack_imma=prepack)


def _pack_mtp_vit(src_dir: pathlib.Path, out_bacodi: pathlib.Path) -> dict[str, Any]:
    """Write `<out_bacodi>.mtp` and `.vit` with codi-engine's own exporters. Call after `_pack_12gb_bacodi` (it sets sys.path)."""
    import torch
    from codi_dev.soliton_exporter import export_codimtp2_sidecar
    from codi_runtime.vision import export_vision_sidecar
    from safetensors import safe_open

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg = {**cfg, **cfg.get("text_config", {})}
    rope = cfg.get("rope_parameters") or {}
    weight_map = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    mtp: dict[str, np.ndarray] = {}
    for k, fname in weight_map.items():
        if k.startswith("mtp."):
            with safe_open(str(src_dir / fname), framework="pt", device="cpu") as f:
                mtp[k] = f.get_tensor(k).to(torch.float32).numpy()

    def write_mtp(out: pathlib.Path) -> dict[str, Any]:
        return export_codimtp2_sidecar(
            mtp, out, hidden_size=int(cfg["hidden_size"]), inter_size=int(cfg["intermediate_size"]),
            num_q_heads=int(cfg["num_attention_heads"]), num_kv_heads=int(cfg["num_key_value_heads"]), head_dim=int(cfg["head_dim"]),
            rotary_dim=int(round(int(cfg["head_dim"]) * float(rope.get("partial_rotary_factor", 0.25)))),
            attn_output_gate=bool(cfg.get("attn_output_gate", True)), rope_theta=float(rope.get("rope_theta", 10000000.0)),
            rms_eps=float(cfg["rms_norm_eps"]),
        )

    res: dict[str, Any] = {}
    for ext, write in ((".mtp", write_mtp), (".vit", lambda out: export_vision_sidecar(src_dir, out))):
        final = pathlib.Path(f"{out_bacodi}{ext}")
        tmp = pathlib.Path(f"{final}.tmp")
        try:
            write(tmp)
            os.replace(tmp, final)  # a symlink is replaced, never written through
        finally:
            tmp.unlink(missing_ok=True)
        res[ext] = {"path": str(final), "bytes": final.stat().st_size}
    return res


def _pack_sidecars(args: argparse.Namespace) -> dict[str, Any]:
    res: dict[str, Any] = {}
    if args.dflash2_src is not None:
        res["dflash2"] = _pack_dflash2(args.dflash2_src, args.bacodi_out, prepack=args.prepack_imma and args.prepack_w4_p)
    if args.mtp_vit_src is not None:
        res["mtp_vit"] = _pack_mtp_vit(args.mtp_vit_src, args.bacodi_out)
    return res


def _pack_12gb_bacodi(
    hf_dir: pathlib.Path,
    out_bacodi: pathlib.Path,
    *,
    min_free_disk_gb: float = 12.5,
    prepack_imma: bool = True,
    prepack_q_s4: bool = True,
    prepack_w4_p: bool = True,
    phase_name: str | None = "empaquetar_bacodi",
) -> dict[str, Any]:
    """Pack ultra-compact `.bacodi` (Absorbed TransMLA + W8 embed + W4_P lm_head/attn/GDN + W2_E8 q / W3 s4).

    With c_kv=768 it also writes `<out_bacodi>.atnw8`, the INT8 [W_uk; W_uv] the engine reads to serve batches.
    """
    free_gb = shutil.disk_usage(out_bacodi.parent).free / 1e9
    if phase_name:
        _tp(f'fase={phase_name} tope=1200 detalle="Empaquetando .bacodi 12GB v3 (disco libre: {free_gb:.1f} GB)"')
    req_free_gb = max(12.5, float(min_free_disk_gb)) if min_free_disk_gb > 0 else 0.0
    if free_gb < req_free_gb:
        raise RuntimeError(f"Disco insuficiente para pack_12gb: {free_gb:.1f} GB libres < {req_free_gb:.1f} GB")

    if str(CODI_ENGINE_PYTHON) not in sys.path:
        sys.path.insert(0, str(CODI_ENGINE_PYTHON))
    user_site = pathlib.Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if user_site.is_dir() and str(user_site) not in sys.path:
        sys.path.append(str(user_site))

    import torch
    from safetensors import safe_open

    from codi_dev.exporter import _write_atnw8
    from codi_dev.quant import pack_w4_sym_from_q
    from codi_dev.soliton_exporter import (
        FLAG_PREPACKED_IMMA_TILE16,
        FLAG_PREPACKED_W2E8_V5,
        FLAG_PREPACKED_W4_P,
        FLAG_SOLITON_CORE,
        SolitonBacodiWriter,
        SolitonDtype,
        _pack_hadamard_section,
        quantize_w8_sym_pc,
        _RawSection,
        dequant_vllm_w4_g64,
        is_imma_tile16_eligible,
        pack_hadamard_reserved,
        pack_w2_e8_native,
        pack_w3_lloyd_native,
        repack_vllm_w2_e8_to_codi,
        repack_vllm_w3_lloyd_to_codi,
        repack_vllm_w4_to_codi,
        repack_w2_e8_canonical_to_v5,
        repack_w3_lloyd_canonical_to_imma_tile16,
        repack_w4_canonical_to_imma_tile16,
        repack_w4_canonical_to_p,
    )
    use_q_s4 = bool(prepack_imma and prepack_q_s4)
    use_w4_p = bool(prepack_imma and prepack_w4_p)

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
    swa_layers = [int(x) for x in (cfg.get("swa_zone1_layers") or [])]
    swa_window = int(cfg.get("swa_window") or 0) if swa_layers else 0
    c_kv_dim = int(cfg.get("mla_c_kv_dim", 768))
    q_c = build_block64_hadamard(c_kv_dim)
    orth_err = float(np.max(np.abs(q_c @ q_c.T - np.eye(c_kv_dim, dtype=np.float32))))
    if orth_err >= 1e-6:
        raise RuntimeError(f"Q_c orthogonality check failed for c_kv_dim={c_kv_dim}: err={orth_err}")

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

    manifest: dict[str, Any] = {
        "profile": "soliton_27b_12gb_ultracompacto_superkv",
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
        "kv_spectral_tiered": True,
        "mla_c_kv_dim": c_kv_dim,
        "kv_soliton_mode": "pesq_transmla_spectral",
        "soliton_gdn": {"enabled": True, "chunk_size": 64, "state_dtype": "fp32"},
        "soliton_pesq": {
            "enabled": True,
            "transmla_absorbed": True,
            "spectral_tiered": True,
            "clip4": 0.88,
            "swa_zone1_layers": swa_layers,
            "swa_zone1_window": swa_window,
            "c_kv_dim": c_kv_dim,
        },
        "embed_dtype": "w8_sym_pc",
        "lm_head_dtype": "w4_sym_g64",
        "prepacked_imma_tile16": bool(prepack_imma),
        "prepacked_w2e8_v5": False,  # True solo si queda algun W2_E8 en v5
        "prepacked_w4_p": bool(use_w4_p),
    }

    writer_flags = (
        FLAG_SOLITON_CORE
        | (FLAG_PREPACKED_IMMA_TILE16 if prepack_imma else 0)
        | (FLAG_PREPACKED_W4_P if use_w4_p else 0)
    )
    writer = SolitonBacodiWriter(manifest=manifest, flags=writer_flags)
    dtype_counts: dict[str, int] = {}
    atn_w8: list[tuple[int, Any, Any]] = []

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
            if use_w4_p:
                pk_arr, sc = repack_w4_canonical_to_p(pk_arr, sc)
            else:
                pk_arr, sc = repack_w4_canonical_to_imma_tile16(pk_arr, sc)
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
        if use_q_s4:
            p, sc, dt = pack_w3_lloyd_native(p, sc)
        elif prepack_imma and is_imma_tile16_eligible(dt, shape):
            p, sc = repack_w3_lloyd_canonical_to_imma_tile16(p, sc)
        writer.add_tensor(f"{name}.scales", sc.tobytes(), sc.shape, SolitonDtype.FP16)
        writer.add_tensor(
            name, p.tobytes(), shape, dt, group_size=64,
            scale_name=f"{name}.scales", reserved=pack_hadamard_reserved(had_block),
        )
        _bump(dt.name)

    def add_w2_repacked(
        name: str, codes_u16: np.ndarray, scales_g64: np.ndarray,
        svd_a: np.ndarray | None, svd_b: np.ndarray | None, had_block: int,
    ) -> None:
        c = np.ascontiguousarray(codes_u16, dtype="<u2")
        sc = np.ascontiguousarray(scales_g64, dtype="<f2")
        shape = (int(c.shape[0]), int(c.shape[1]) * 8)
        dt = SolitonDtype.W2_E8_SVD32_G64
        if use_q_s4:
            c, sc, dt = pack_w2_e8_native(c, sc, int(svd_a.shape[0]) if svd_a is not None and svd_b is not None else 0)
        elif prepack_imma and is_imma_tile16_eligible(dt, shape):
            c, sc = repack_w2_e8_canonical_to_v5(c, sc)
        if prepack_imma and dt == SolitonDtype.W2_E8_SVD32_G64 and is_imma_tile16_eligible(dt, shape):
            writer.flags |= FLAG_PREPACKED_W2E8_V5
            writer.manifest["prepacked_w2e8_v5"] = True
        writer.add_tensor(f"{name}.scales", sc.tobytes(), sc.shape, SolitonDtype.FP16)
        writer.add_tensor(
            name, c.tobytes(), shape, dt, group_size=64,
            scale_name=f"{name}.scales", reserved=pack_hadamard_reserved(had_block),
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

    # 1. Embeddings (W8_SYM_PC) + LM Head (W4_SYM_G64!) + Final Norm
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

    # 2. All 64 layers (attn.w_qkvg packed in W4_SYM_G64 for 12 GB budget!)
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
            nativo = has_k(src_p + "self_attn.w_q_kr_dkv.qweight_packed")  # already quantized as the engine reads it
            w_uk = deq_lin(src_p + "self_attn.W_uk")
            w_uv = deq_lin(src_p + "self_attn.W_uv")
            gamma_qn = 1.0 + load_f32(src_p + "self_attn.q_norm.weight")
            gamma_kn = 1.0 + load_f32(src_p + "self_attn.k_norm.weight")

            # Absorbed TransMLA offline folding (0 runtime FLOPs):
            #   W_dkv_rot = Q_c @ W_dkv                              [c_kv_dim, hidden_size]
            #   w_q_kr_dkv = [w_q; W_kr; W_dkv_rot]                  [q_out + 256 + c_kv_dim, hidden_size] (W4_SYM_G64)
            #   W_uk_rot = diag(gamma_kn[64:256]) * W_uk @ Q_c^T     [num_kv_heads, nope_dim, c_kv_dim] (W16_FP16)
            #   W_uv_rot = W_uv @ Q_c^T                              [num_kv_heads, head_dim, c_kv_dim] (W16_FP16)
            if nativo:
                repack_linear(dst_p + "attn.w_q_kr_dkv", [src_p + "self_attn.w_q_kr_dkv"])
            else:
                w_q, w_kr, w_dkv = (deq_lin(src_p + f"self_attn.{n}") for n in ("q_proj", "W_kr", "W_dkv"))
                w_q_kr_dkv = np.concatenate([w_q, w_kr, q_c @ w_dkv], axis=0)
                p_b, sc_f16 = quant_w4_g64_np(w_q_kr_dkv)
                add_w4_raw(dst_p + "attn.w_q_kr_dkv", p_b, sc_f16, w_q_kr_dkv.shape)

            gamma_nope = gamma_kn[rotary_dim:head_dim]
            w_uk_rot = (w_uk.reshape(num_kv_heads, nope_dim, c_kv_dim) * gamma_nope[None, :, None]) @ q_c.T
            w_uv_rot = w_uv.reshape(num_kv_heads, head_dim, c_kv_dim) @ q_c.T
            add_fp16(dst_p + "attn.w_uk_rot", w_uk_rot)
            add_fp16(dst_p + "attn.w_uv_rot", w_uv_rot)
            if c_kv_dim == 768:  # the only size the engine's INT8 attention kernels take
                atn_w8.append((l, *(torch.from_numpy(w.reshape(-1, c_kv_dim).astype(np.float16)) for w in (w_uk_rot, w_uv_rot))))

            repack_linear(dst_p + "attn.o_proj", [src_p + "self_attn.o_proj"])
            add_f32(dst_p + "attn.q_norm.weight", gamma_qn)
            add_f32(dst_p + "attn.k_norm.weight", gamma_kn)

        repack_linear(dst_p + "mlp.w_gate_up", [src_p + "mlp.gate_proj", src_p + "mlp.up_proj"])
        repack_linear(dst_p + "mlp.down_proj", [src_p + "mlp.down_proj"])
        _tp(f'hecho={l + 1} total={num_layers} unidad=capas detalle="Pack 12GB .bacodi {l + 1}/{num_layers}"')

    tmp_bacodi = out_bacodi.with_suffix(".bacodi.tmp")
    out_atn, tmp_atn = pathlib.Path(f"{out_bacodi}.atnw8"), pathlib.Path(f"{tmp_bacodi}.atnw8")
    try:
        hdr = writer.write(tmp_bacodi)
        if atn_w8:
            _write_atnw8(tmp_atn, atn_w8)
            os.replace(tmp_atn, out_atn)
        os.replace(tmp_bacodi, out_bacodi)
    except Exception:
        tmp_bacodi.unlink(missing_ok=True)
        tmp_atn.unlink(missing_ok=True)
        raise
    f_bytes = out_bacodi.stat().st_size
    res = {
        "bacodi_path": str(out_bacodi),
        "bacodi_bytes": f_bytes,
        "bacodi_gb": round(f_bytes / 1e9, 4),
        "bacodi_gib": round(f_bytes / (1024**3), 4),
        "flags_hex": hex(writer.flags),
        "num_tensors": hdr.num_tensors,
        "atnw8_layers": [l for l, _, _ in atn_w8],
        "dtype_counts": dtype_counts,
        "kv_transmla_absorbed": True,
        "mla_c_kv_dim": c_kv_dim,
        "prepacked_imma_tile16": bool(prepack_imma),
        "prepacked_w2e8_v5": bool(writer.flags & FLAG_PREPACKED_W2E8_V5),
        "prepacked_w4_p": bool(use_w4_p),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "free_gb_after": round(shutil.disk_usage(out_bacodi.parent).free / 1e9, 2),
    }
    if phase_name:
        _tp(f'resultado="ok {phase_name}: {res["bacodi_gb"]:.3f} GB ({res["bacodi_gib"]:.3f} GiB), {res["elapsed_s"]}s"')
    return res


def _measure_codi_engine_vram_subprocess(bacodi_path: pathlib.Path, gpu_id: int, max_ctx: int) -> dict[str, Any]:
    """Load `.bacodi` in a fresh subprocess on `gpu_id` via `codi-engine` CUDA and measure exact peak VRAM!"""
    probe_code = f"""
import json, pathlib, subprocess, sys, time
sys.path.insert(0, {str(CODI_ENGINE_PYTHON)!r})
user_site = pathlib.Path.home() / ".local" / "lib" / f"python{{sys.version_info.major}}.{{sys.version_info.minor}}" / "site-packages"
if user_site.is_dir():
    sys.path.append(str(user_site))
from codi_runtime.engine import CodiEngine

def gpu_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--id={gpu_id}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=10
    ).strip()
    return float(out.splitlines()[0].strip())

mib_before = gpu_mib()
t0 = time.monotonic()
eng = CodiEngine(
    model_path={str(bacodi_path)!r},
    backend="cuda",
    device_index={gpu_id},
    max_slots=1,
    max_context={max_ctx},
    vram_reserve_mb=256,
    auto_mtp=False,
    auto_vision=False,
    enable_trie=False,
)
load_s = time.monotonic() - t0
mib_loaded = gpu_mib()
# Run a real 8-token generation step so workspace/KV/logits buffers are touched!
gen_ok = False
gen_err = None
sample_toks = None
try:
    if hasattr(eng, "generate"):
        out = eng.generate("def fib(n):", max_tokens=8, temperature=0.0)
        gen_ok = True
        sample_toks = str(out)[:120]
except Exception as e:
    gen_err = f"{{type(e).__name__}}: {{e}}"
mib_peak = max(mib_loaded, gpu_mib())
res = {{
    "max_context": {max_ctx},
    "backend": getattr(eng, "backend_name", "unknown"),
    "load_s": round(load_s, 2),
    "vram_before_mib": round(mib_before, 1),
    "vram_loaded_mib": round(mib_loaded, 1),
    "vram_peak_mib": round(mib_peak, 1),
    "vram_peak_gib": round(mib_peak / 1024.0, 4),
    "fits_12gb_gpu_le_11_5_gib": bool((mib_peak / 1024.0) <= 11.5),
    "gen_ok": gen_ok,
    "gen_err": gen_err,
    "sample_out": sample_toks,
}}
print("CODI_VRAM_JSON=" + json.dumps(res), flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=300,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("CODI_VRAM_JSON="):
            return json.loads(line[len("CODI_VRAM_JSON=") :])
    return {
        "max_context": max_ctx,
        "error": f"rc={proc.returncode}",
        "stdout_tail": proc.stdout[-500:],
        "stderr_tail": proc.stderr[-800:],
        "fits_12gb_gpu_le_11_5_gib": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.repack_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        out_dir = args.out_dir if args.out_dir is not None else DEFAULT_OUT_DIR
        pack_res = _pack_12gb_bacodi(
            out_dir,
            args.bacodi_out,
            min_free_disk_gb=12.5,
            prepack_imma=args.prepack_imma,
            prepack_q_s4=args.prepack_q_s4,
            prepack_w4_p=args.prepack_w4_p,
        )
        pack_res.update(_pack_sidecars(args))
        print("\n=== REPACK_27B_12GB_SUPERKV_SUMMARY ===", flush=True)
        print(json.dumps(pack_res, indent=2, ensure_ascii=False), flush=True)
        return 0

    is_synthetic = bool(args.dry_run_synthetic or args.smoke_test)
    if args.dry_run_synthetic and not args.smoke_test:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from soliton_transmute.perfiles import vl_fullstack_27b as full_mod
    from soliton_transmute import sysguard  # noqa: E402

    # Monkey-patch MLP scheme to 12 GB ultracompacto schedule!
    full_mod._soliton_27b_mlp_scheme = _ultracompact_mlp_scheme
    if args.w4_quantizer != "max":
        usar_codi_engine()
        exigir_cuantizador(args.w4_quantizer)
    quant_w4 = functools.partial(full_mod._quant_v3_w4_ragptq, w4_quantizer=args.w4_quantizer)

    t0 = time.monotonic()
    tmp_ctx = None
    if args.out_dir is not None:
        out_dir = args.out_dir
    elif is_synthetic:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="soliton_27b_12gb_smoke_")
        out_dir = pathlib.Path(tmp_ctx.name)
    else:
        out_dir = DEFAULT_OUT_DIR

    try:
        if not is_synthetic and not args.skip_transmute:
            free_gb = shutil.disk_usage(out_dir if out_dir.exists() else out_dir.parent).free / 1e9
            if free_gb < args.min_free_disk_gb + 12.0:
                _tp(f'resultado="MAL disco insuficiente: {free_gb:.1f} GB libres"')
                return 1

        lock_ctx: Any = None
        if not is_synthetic:
            full_mod._wait_for_gpu_free(args.gpu, max_used_mib=2000, poll_s=15.0)
            lock_ctx = sysguard.CandadoGPU(
                gpu_id=args.gpu,
                nombre="exportar_27b_12gb_superkv",
                min_vram_gb=12.0,
                min_ram_gb=10.0,
                min_disk_gb=args.min_free_disk_gb,
                set_cuda_env=("CUDA_VISIBLE_DEVICES" not in os.environ),
            )

        with (lock_ctx if lock_ctx is not None else nullcontext()):
            import torch
            import torch.nn.functional as F

            from soliton_transmute.config import TransmuteRecipe, inspect_qwen_checkpoint
            from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics
            from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward
            from soliton_transmute.operators.trans_mla import qwen_full_attn_reference_forward, transmute_full_attn_to_mla
            from soliton_transmute.quant_v3.ra_gptq import detect_notch_channels, zero_dt_bias_drift
            from soliton_transmute.transmuter import StreamingShardReader

            torch.manual_seed(args.seed)
            if args.smoke_test:
                work_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
                compute_dtype = torch.bfloat16 if work_device.type == "cuda" else torch.float32
            elif args.dry_run_synthetic:
                work_device = torch.device("cpu")
                compute_dtype = torch.float32
            else:
                work_device = torch.device("cuda:0")
                compute_dtype = torch.bfloat16
            save_dtype = torch.bfloat16

            report: dict[str, Any] = {}
            if args.skip_transmute:
                rep_p = out_dir / "eval_report.json"
                if rep_p.is_file():
                    report = json.loads(rep_p.read_text(encoding="utf-8"))
            else:
                phase_name = "smoke" if args.smoke_test else ("dry_run_12gb" if args.dry_run_synthetic else "transmutar_64L")
                _tp(f'fase={phase_name} tope=10800 detalle="Transmutando 27B 12GB v3 GPTQ-v2 + Super-KV c_kv={args.mla_c_kv_dim} o_proj_w3={args.o_proj_w3}"')

                out_dir.mkdir(parents=True, exist_ok=True)
                resume_dir = out_dir / ".resume_state"
                if not args.resume and resume_dir.exists():
                    shutil.rmtree(resume_dir, ignore_errors=True)
                resume_dir.mkdir(parents=True, exist_ok=True)

                reader: StreamingShardReader | None = None
                dry_weights: dict[str, Any] | None = None
                if is_synthetic:
                    ckpt, dry_weights, src_cfg = full_mod._build_dryrun_checkpoint_and_weights(args.seed)
                    c_kv_dim = 128
                    calib_seqs_n, calib_seq_len, eval_seqs_n, eval_seq_len, micro_bs = 4, 64, 4, 64, 2
                    gen = torch.Generator().manual_seed(args.seed)
                    calib_ids = torch.randint(4, ckpt.vocab_size - 4, (calib_seqs_n, calib_seq_len), generator=gen)
                    eval_ids = torch.randint(4, ckpt.vocab_size - 4, (eval_seqs_n, eval_seq_len), generator=gen)
                    calib_meta = {"mode": "synthetic"}
                else:
                    ckpt = inspect_qwen_checkpoint(args.model_dir)
                    src_cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
                    reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
                    c_kv_dim = int(args.mla_c_kv_dim)
                    micro_bs = max(1, int(args.micro_bs))
                    calib_ids, eval_ids, calib_meta = full_mod._load_calib_and_disjoint_eval_ids(
                        args.calib_npy, full_mod.DEFAULT_AGENT_NPY, full_mod.DEFAULT_CALIB_JSONL, args.model_dir,
                        calib_seqs=args.calib_seqs, calib_seq_len=args.calib_seq_len,
                        eval_seqs=args.eval_seqs, eval_seq_len=args.eval_seq_len,
                        vocab_size=ckpt.vocab_size, seed=args.seed,
                    )
                    calib_seqs_n, calib_seq_len = int(calib_ids.shape[0]), int(calib_ids.shape[1])
                    eval_seqs_n, eval_seq_len = int(eval_ids.shape[0]), int(eval_ids.shape[1])

                recipe = TransmuteRecipe.profile_idiotsavant_soliton(ckpt, mla_c_kv_dim=c_kv_dim, decouple_key_heads=False)

                if is_synthetic:
                    assert dry_weights is not None
                    embed_weight = dry_weights["embed_tokens"].cpu()
                    lm_head_weight = dry_weights["lm_head"].cpu()
                else:
                    assert reader is not None
                    embed_weight = reader.get_tensor("model.language_model.embed_tokens.weight", device="cpu")
                    lm_head_weight = reader.get_tensor("lm_head.weight", device="cpu")

                # Base tensors: text-only (embed_tokens BF16 + lm_head W4_SYM_G64 or BF16; NO Vision/MTP in 12 GB base!)
                tensor_metadata: dict[str, dict[str, Any]] = {}
                base_st_path = resume_dir / "base.safetensors"
                base_meta_path = resume_dir / "base_meta.json"
                if args.resume and base_st_path.is_file() and base_meta_path.is_file():
                    bm = json.loads(base_meta_path.read_text(encoding="utf-8"))
                    tensor_metadata.update(bm.get("tensor_metadata", {}))
                    cum_bytes = int(bm.get("base_bytes", 0))
                else:
                    # Quantize lm_head to W4_SYM_G64 right away (saves ~1.87 GB on disk & ~1.87 GB in .bacodi!)
                    from soliton_transmute.quant_v3.e8_svd import pack_symmetric_int4

                    lm_f = lm_head_weight.float()
                    out_v, in_d = lm_f.shape
                    wg = lm_f.view(out_v, in_d // 64, 64)
                    sc = torch.clamp(wg.abs().amax(dim=-1) / 7.0, min=1e-8).to(torch.float16)
                    q_i8 = torch.clamp(torch.round(wg / sc.float().unsqueeze(-1)), -7.0, 7.0).to(torch.int8).view(out_v, in_d)
                    lm_packed = pack_symmetric_int4(q_i8.cpu())
                    base_tensors = {
                        "model.language_model.embed_tokens.weight": embed_weight.to(save_dtype).cpu(),
                    }
                    if not args.nativo:  # native: quantized after the last layer, with its Hessian
                        base_tensors |= {"lm_head.qweight_packed": lm_packed, "lm_head.scales": sc.cpu()}
                    tensor_metadata["model.language_model.embed_tokens.weight"] = {"scheme": "BF16", "shape": list(embed_weight.shape)}
                    tensor_metadata["lm_head.weight"] = {"scheme": "W4_SYM_G64", "bits": 4, "group_size": 64, "shape": [out_v, in_d]}
                    cum_bytes = full_mod._atomic_save_safetensors(base_tensors, base_st_path)
                    full_mod._atomic_write_json({"base_bytes": cum_bytes, "tensor_metadata": tensor_metadata}, base_meta_path)
                    del base_tensors, lm_f, wg, q_i8, lm_packed, sc
                    gc.collect()

                num_layers = ckpt.num_hidden_layers
                rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
                mrope_sec = ckpt.rope_parameters.get("mrope_section")
                n_tok_cal = float(max(1, calib_seqs_n * calib_seq_len))

                layer_reports: list[dict[str, Any]] = []
                dt_bias_drifts: list[dict[str, Any]] = []
                e8_snrs, lloyd_snrs, w4_rel_errs = [], [], []

                stream_state_path = resume_dir / "stream_state.pt"
                start_layer = 0
                if args.resume and stream_state_path.is_file():
                    st_obj = torch.load(str(stream_state_path), map_location="cpu", weights_only=False)
                    cand_next = int(st_obj.get("next_layer", 0))
                    if cand_next > 0 and all(
                        (resume_dir / f"layer_{i:03d}.safetensors").is_file()
                        and (resume_dir / f"layer_{i:03d}.json").is_file()
                        for i in range(cand_next)
                    ):
                        start_layer = cand_next
                        h_cal_t = st_obj["h_cal_t"].to(dtype=compute_dtype)
                        h_cal_s = st_obj["h_cal_s"].to(dtype=compute_dtype)
                        h_eval_t = st_obj["h_eval_t"].to(dtype=compute_dtype)
                        h_eval_s = st_obj["h_eval_s"].to(dtype=compute_dtype)
                        h_eval_s_kv = st_obj.get("h_eval_s_kv", h_eval_s).to(dtype=compute_dtype)
                        for i in range(start_layer):
                            lm = json.loads((resume_dir / f"layer_{i:03d}.json").read_text(encoding="utf-8"))
                            layer_reports.append(lm["layer_report"])
                            tensor_metadata.update(lm["tensor_metadata"])
                            if lm.get("dt_bias_drift") is not None:
                                dt_bias_drifts.append(lm["dt_bias_drift"])
                            e8_snrs.extend(lm.get("e8_snrs", []))
                            lloyd_snrs.extend(lm.get("lloyd_snrs", []))
                            w4_rel_errs.extend(lm.get("w4_rel_errs", []))
                            cum_bytes += int(lm.get("layer_bytes", 0))
                        _tp(f'hecho={start_layer} total={num_layers} unidad=capas detalle="Retomando 12GB desde capa {start_layer}"')
                    del st_obj

                if start_layer == 0:
                    with torch.no_grad():
                        h_cal_t = F.embedding(calib_ids, embed_weight).to(dtype=compute_dtype)
                        h_cal_s = h_cal_t.clone()
                        h_eval_t = F.embedding(eval_ids, embed_weight).to(dtype=compute_dtype)
                        h_eval_s = h_eval_t.clone()
                        h_eval_s_kv = h_eval_t.clone()
                    _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Iniciando transmutacion 12GB v3 ({num_layers} capas)"')

                for layer_idx in range(start_layer, num_layers):
                    l_t0 = time.monotonic()
                    layer_tmeta_keys_before = set(tensor_metadata.keys())
                    len_dt_before, len_e8_before, len_lloyd_before, len_w4_before = (
                        len(dt_bias_drifts), len(e8_snrs), len(lloyd_snrs), len(w4_rel_errs)
                    )
                    lt = ckpt.layer_types[layer_idx]
                    layer_prefix = f"model.language_model.layers.{layer_idx}"
                    raw_layer = (
                        {k: v.to(device=work_device) for k, v in dry_weights["layers"][layer_idx].items()}  # type: ignore[index]
                        if is_synthetic
                        else reader.load_layer_tensors("model.language_model.layers.", layer_idx, device=work_device)  # type: ignore[union-attr]
                    )

                    in_ln_w = raw_layer["input_layernorm.weight"].to(device=work_device, dtype=compute_dtype)
                    post_ln_w = raw_layer["post_attention_layernorm.weight"].to(device=work_device, dtype=compute_dtype)
                    layer_out: dict[str, Any] = {
                        f"{layer_prefix}.input_layernorm.weight": raw_layer["input_layernorm.weight"].float().cpu(),
                        f"{layer_prefix}.post_attention_layernorm.weight": raw_layer["post_attention_layernorm.weight"].float().cpu(),
                    }
                    tensor_metadata[f"{layer_prefix}.input_layernorm.weight"] = {"scheme": "FP32", "shape": list(in_ln_w.shape)}
                    tensor_metadata[f"{layer_prefix}.post_attention_layernorm.weight"] = {"scheme": "FP32", "shape": list(post_ln_w.shape)}

                    in_notches_det = detect_notch_channels(in_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
                    dt_bias_max_drift = 0.0
                    mixer_meta: dict[str, Any] = {}
                    h_mid_cal_t = torch.empty_like(h_cal_t)
                    h_mid_cal_s = torch.empty_like(h_cal_s)
                    h_mid_eval_t = torch.empty_like(h_eval_t)
                    h_mid_eval_s = torch.empty_like(h_eval_s)
                    h_mid_eval_s_kv = torch.empty_like(h_eval_s_kv)

                    if lt == "linear_attention":
                        sub_w = {k[len("linear_attn.") :]: v.to(work_device, compute_dtype) for k, v in raw_layer.items() if k.startswith("linear_attn.")}
                        for fp32_k in ("A_log", "dt_bias", "norm.weight", "conv1d.weight"):
                            if f"linear_attn.{fp32_k}" in raw_layer:
                                sub_w[fp32_k] = raw_layer[f"linear_attn.{fp32_k}"].to(work_device, torch.float32)
                        w_a_bf16 = sub_w["in_proj_a.weight"].to(save_dtype)
                        w_b_bf16 = sub_w["in_proj_b.weight"].to(save_dtype)

                        h_attn_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                        h_attn_n_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64) if in_notches_det else None
                        a_stud_chunks, g_bf16_chunks, omega_chunks = [], [], []
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_t = h_cal_t[sl].to(work_device, compute_dtype)
                                hc_s = h_cal_s[sl].to(work_device, compute_dtype)
                                n_t = full_mod._unit_rmsnorm(hc_t, ckpt.rms_norm_eps)
                                x_t = (n_t * (1.0 + in_ln_w.float())).to(compute_dtype)
                                x_s = full_mod._zero_centered_rmsnorm(hc_s, in_ln_w, ckpt.rms_norm_eps)
                                y_t, _, omega_mb, g_mb = full_mod._gdn_forward_with_intermediates(
                                    sub_w, x_t,
                                    num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=True,
                                )
                                h_mid_cal_t[sl] = (hc_t + y_t).cpu()
                                assert omega_mb is not None
                                w_flat = omega_mb.to(work_device, torch.float64).reshape(-1, 1)
                                x2d = x_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                h_attn_acc += (x2d * w_flat).transpose(0, 1) @ x2d
                                if h_attn_n_acc is not None:
                                    n2d = n_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                    h_attn_n_acc += (n2d * w_flat).transpose(0, 1) @ n2d
                                omega_chunks.append(omega_mb.detach().cpu())
                                a_stud_chunks.append(F.linear(x_s.float(), w_a_bf16.float()).cpu())
                                g_bf16_chunks.append(g_mb.detach().cpu())
                                del hc_t, hc_s, n_t, x_t, x_s, y_t, omega_mb, g_mb, x2d, w_flat
                            dt_res = zero_dt_bias_drift(
                                torch.cat(a_stud_chunks, 0).to(work_device),
                                torch.cat(g_bf16_chunks, 0).to(work_device),
                                sub_w["A_log"], sub_w["dt_bias"], num_steps=3, device=work_device,
                            )
                            dt_bias_new = dt_res.dt_bias_new.float()
                            dt_bias_max_drift = float(dt_res.max_abs_drift)
                            dt_bias_drifts.append({"layer_idx": layer_idx, "final_max_abs_drift": dt_bias_max_drift})
                            del a_stud_chunks, g_bf16_chunks

                        for k_z1, t_z1 in (("A_log", sub_w["A_log"]), ("dt_bias", dt_bias_new), ("norm.weight", sub_w["norm.weight"]), ("conv1d.weight", sub_w["conv1d.weight"])):
                            layer_out[f"{layer_prefix}.linear_attn.{k_z1}"] = t_z1.float().cpu()
                            tensor_metadata[f"{layer_prefix}.linear_attn.{k_z1}"] = {"scheme": "FP32", "shape": list(t_z1.shape)}
                        layer_out[f"{layer_prefix}.linear_attn.in_proj_a.weight"] = w_a_bf16.cpu()
                        layer_out[f"{layer_prefix}.linear_attn.in_proj_b.weight"] = w_b_bf16.cpu()
                        tensor_metadata[f"{layer_prefix}.linear_attn.in_proj_a.weight"] = {"scheme": "BF16", "shape": list(w_a_bf16.shape)}
                        tensor_metadata[f"{layer_prefix}.linear_attn.in_proj_b.weight"] = {"scheme": "BF16", "shape": list(w_b_bf16.shape)}

                        h_attn, in_notches, _ = full_mod._finalize_notch_hessian(h_attn_acc, h_attn_n_acc, rmsnorm_weight=in_ln_w, layer_idx=layer_idx)
                        del h_attn_acc, h_attn_n_acc
                        student_gdn_w = {
                            "A_log": sub_w["A_log"].float(), "dt_bias": dt_bias_new.float(),
                            "norm.weight": sub_w["norm.weight"].float(), "conv1d.weight": sub_w["conv1d.weight"].float(),
                            "in_proj_a.weight": w_a_bf16.to(work_device, compute_dtype), "in_proj_b.weight": w_b_bf16.to(work_device, compute_dtype),
                            "out_proj.weight": sub_w["out_proj.weight"],
                        }
                        for proj_name in ("in_proj_qkv", "in_proj_z"):
                            fqn = f"{layer_prefix}.linear_attn.{proj_name}"
                            q_t, w_deq, qm = quant_w4(
                                f"{fqn}.weight", sub_w[f"{proj_name}.weight"], h_attn,
                                group_size=64, notch_channels=in_notches, device=work_device, compute_dtype=compute_dtype,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            student_gdn_w[f"{proj_name}.weight"] = w_deq
                        del h_attn

                        val_dim = ckpt.linear_num_value_heads * ckpt.linear_value_head_dim
                        h_out_acc = torch.zeros((val_dim, val_dim), device=work_device, dtype=torch.float64)
                        x_out_cal_cpu = torch.empty((calib_seqs_n, calib_seq_len, val_dim), dtype=compute_dtype)
                        with torch.no_grad():
                            for mb_i, mb in enumerate(range(0, calib_seqs_n, micro_bs)):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                x_s = full_mod._zero_centered_rmsnorm(h_cal_s[sl].to(work_device, compute_dtype), in_ln_w, ckpt.rms_norm_eps)
                                _, x_out_mb, _, _ = full_mod._gdn_forward_with_intermediates(
                                    student_gdn_w, x_s,
                                    num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                x_out_cal_cpu[sl] = x_out_mb.cpu()
                                w_flat = omega_chunks[mb_i].to(work_device, torch.float64).reshape(-1, 1)
                                xo2d = x_out_mb.reshape(-1, val_dim).to(torch.float64)
                                h_out_acc += (xo2d * w_flat).transpose(0, 1) @ xo2d
                                del x_s, x_out_mb, xo2d, w_flat
                        del omega_chunks

                        fqn_out = f"{layer_prefix}.linear_attn.out_proj"
                        if args.o_proj_w3:
                            q_t, w_deq, qm = _quant_v3_w3_lloyd_gptq_v2(
                                f"{fqn_out}.weight", sub_w["out_proj.weight"], (h_out_acc * (2.0 / n_tok_cal)).float(),
                                group_size=64, had_block=256, cd_iters=2, device=work_device, compute_dtype=compute_dtype,
                            )
                            lloyd_snrs.append(float(qm["snr_db"]))
                        else:
                            q_t, w_deq, qm = quant_w4(
                                f"{fqn_out}.weight", sub_w["out_proj.weight"], h_out_acc.float(),
                                group_size=64, notch_channels=None, device=work_device, compute_dtype=compute_dtype,
                            )
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn_out}.weight"] = qm
                        student_gdn_w["out_proj.weight"] = w_deq
                        del h_out_acc

                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_s = h_cal_s[sl].to(work_device, compute_dtype)
                                y_s = F.linear(x_out_cal_cpu[sl].to(work_device, compute_dtype), student_gdn_w["out_proj.weight"])
                                h_mid_cal_s[sl] = (hc_s + y_s).cpu()
                            del x_out_cal_cpu
                            y_et_l, y_loc_l = [], []
                            for mb in range(0, eval_seqs_n, micro_bs):
                                sl = slice(mb, min(eval_seqs_n, mb + micro_bs))
                                he_t = h_eval_t[sl].to(work_device, compute_dtype)
                                he_s = h_eval_s[sl].to(work_device, compute_dtype)
                                he_skv = h_eval_s_kv[sl].to(work_device, compute_dtype)
                                xe_t = full_mod._zero_centered_rmsnorm(he_t, in_ln_w, ckpt.rms_norm_eps)
                                xe_s = full_mod._zero_centered_rmsnorm(he_s, in_ln_w, ckpt.rms_norm_eps)
                                xe_skv = full_mod._zero_centered_rmsnorm(he_skv, in_ln_w, ckpt.rms_norm_eps)
                                ye_t, _, _, _ = full_mod._gdn_forward_with_intermediates(
                                    sub_w, xe_t, num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                ye_s, _, _, _ = full_mod._gdn_forward_with_intermediates(
                                    student_gdn_w, xe_s, num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                ye_skv, _, _, _ = full_mod._gdn_forward_with_intermediates(
                                    student_gdn_w, xe_skv, num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                ye_loc, _, _, _ = full_mod._gdn_forward_with_intermediates(
                                    student_gdn_w, xe_t, num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                h_mid_eval_t[sl] = (he_t + ye_t).cpu()
                                h_mid_eval_s[sl] = (he_s + ye_s).cpu()
                                h_mid_eval_s_kv[sl] = (he_skv + ye_skv).cpu()
                                y_et_l.append(ye_t.cpu())
                                y_loc_l.append(ye_loc.cpu())
                            mixer_cos, _ = full_mod._cosine_and_mse(torch.cat(y_et_l, 0), torch.cat(y_loc_l, 0))
                        del sub_w, student_gdn_w
                    else:
                        sub_w = {k[len("self_attn.") :]: v.to(work_device, compute_dtype) for k, v in raw_layer.items() if k.startswith("self_attn.")}
                        h_attn_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                        h_attn_n_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64) if in_notches_det else None
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_t = h_cal_t[sl].to(work_device, compute_dtype)
                                n_t = full_mod._unit_rmsnorm(hc_t, ckpt.rms_norm_eps)
                                x_t = (n_t * (1.0 + in_ln_w.float())).to(compute_dtype)
                                y_t = qwen_full_attn_reference_forward(
                                    sub_w, x_t, num_heads=ckpt.num_attention_heads, num_kv_heads=ckpt.num_key_value_heads,
                                    head_dim=ckpt.head_dim, partial_rotary_factor=ckpt.partial_rotary_factor,
                                    rope_theta=rope_theta, mrope_section=mrope_sec, attn_output_gate=ckpt.attn_output_gate,
                                    rms_norm_eps=ckpt.rms_norm_eps, swa_window=None,
                                )
                                h_mid_cal_t[sl] = (hc_t + y_t).cpu()
                                x2d = x_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                h_attn_acc += x2d.transpose(0, 1) @ x2d
                                if h_attn_n_acc is not None:
                                    n2d = n_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                    h_attn_n_acc += n2d.transpose(0, 1) @ n2d
                        mla_mod, mixer_meta = transmute_full_attn_to_mla(
                            sub_w, h_attn_acc / n_tok_cal, recipe,
                            num_heads=ckpt.num_attention_heads, num_kv_heads=ckpt.num_key_value_heads,
                            head_dim=ckpt.head_dim, partial_rotary_factor=ckpt.partial_rotary_factor,
                            rope_theta=rope_theta, mrope_section=mrope_sec, attn_output_gate=ckpt.attn_output_gate,
                            rms_norm_eps=ckpt.rms_norm_eps, swa_window=None,
                        )
                        layer_out[f"{layer_prefix}.self_attn.q_norm.weight"] = mla_mod.q_norm.weight.detach().float().cpu()
                        layer_out[f"{layer_prefix}.self_attn.k_norm.weight"] = mla_mod.k_norm.weight.detach().float().cpu()
                        h_attn, in_notches, _ = full_mod._finalize_notch_hessian(h_attn_acc, h_attn_n_acc, rmsnorm_weight=in_ln_w, layer_idx=layer_idx)
                        del h_attn_acc, h_attn_n_acc

                        if args.nativo:
                            full_mod._atomic_torch_save(
                                {f"{layer_idx}.{n}": getattr(mla_mod, n).weight.data.float().cpu() for n in ("W_kr", "W_dkv", "W_uk", "W_uv")},
                                out_dir / f"factores_{layer_idx:02d}.pt",
                            )
                            q_lat = torch.from_numpy(build_block64_hadamard(c_kv_dim)).to(work_device, torch.float32)
                            partes = [mla_mod.q_proj, mla_mod.W_kr, mla_mod.W_dkv]
                            w_q, w_kr, w_dkv = (m.weight.data.float() for m in partes)
                            fqn = f"{layer_prefix}.self_attn.w_q_kr_dkv"
                            q_t, w_deq, qm = quant_w4(
                                f"{fqn}.weight", torch.cat([w_q, w_kr, q_lat @ w_dkv]), h_attn,
                                group_size=64, notch_channels=in_notches, device=work_device, compute_dtype=torch.float32,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            w_q, w_kr, w_dkv = w_deq.split([len(w_q), len(w_kr), len(w_dkv)])
                            for m, w_new in zip(partes, (w_q, w_kr, q_lat.T @ w_dkv)):
                                m.weight.data.copy_(w_new)
                            for proj_name in ("W_uk", "W_uv"):
                                w_new = getattr(mla_mod, proj_name).weight.data
                                layer_out[f"{layer_prefix}.self_attn.{proj_name}.weight"] = w_new.to(torch.float16).cpu().contiguous()
                                tensor_metadata[f"{layer_prefix}.self_attn.{proj_name}.weight"] = {"scheme": "FP16", "shape": list(w_new.shape)}
                            del h_attn, w_deq, w_q, w_kr, w_dkv
                        else:
                            fqn_kr = f"{layer_prefix}.self_attn.W_kr"
                            q_kr, s_kr, w_kr_deq, err_kr = full_mod._quant_w8_sym_pc(mla_mod.W_kr.weight.data, work_device, compute_dtype)
                            layer_out[f"{fqn_kr}.qweight"] = q_kr
                            layer_out[f"{fqn_kr}.scales"] = s_kr
                            tensor_metadata[f"{fqn_kr}.weight"] = {"scheme": "W8_SYM_PC", "bits": 8, "shape": list(mla_mod.W_kr.weight.shape)}
                            with torch.no_grad():
                                mla_mod.W_kr.weight.data.copy_(w_kr_deq)

                            for proj_name in ("q_proj", "W_dkv"):
                                proj_mod = getattr(mla_mod, proj_name)
                                fqn = f"{layer_prefix}.self_attn.{proj_name}"
                                q_t, w_deq, qm = quant_w4(
                                    f"{fqn}.weight", proj_mod.weight.data, h_attn,
                                    group_size=64, notch_channels=in_notches, device=work_device, compute_dtype=compute_dtype,
                                )
                                layer_out.update(q_t)
                                tensor_metadata[f"{fqn}.weight"] = qm
                                w4_rel_errs.append(float(qm["rel_frob_error"]))
                                with torch.no_grad():
                                    proj_mod.weight.data.copy_(w_deq)
                            del h_attn

                            h_ckv_acc = torch.zeros((c_kv_dim, c_kv_dim), device=work_device, dtype=torch.float64)
                            with torch.no_grad():
                                for mb in range(0, calib_seqs_n, micro_bs):
                                    sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                    x_s = full_mod._zero_centered_rmsnorm(h_cal_s[sl].to(work_device, compute_dtype), in_ln_w, ckpt.rms_norm_eps)
                                    c_mb = mla_mod.W_dkv(x_s).reshape(-1, c_kv_dim).to(torch.float64)
                                    h_ckv_acc += c_mb.transpose(0, 1) @ c_mb
                            for proj_name in ("W_uk", "W_uv"):
                                proj_mod = getattr(mla_mod, proj_name)
                                fqn = f"{layer_prefix}.self_attn.{proj_name}"
                                q_t, w_deq, qm = quant_w4(
                                    f"{fqn}.weight", proj_mod.weight.data, h_ckv_acc.float(),
                                    group_size=64, notch_channels=None, device=work_device, compute_dtype=compute_dtype,
                                )
                                layer_out.update(q_t)
                                tensor_metadata[f"{fqn}.weight"] = qm
                                w4_rel_errs.append(float(qm["rel_frob_error"]))
                                with torch.no_grad():
                                    proj_mod.weight.data.copy_(w_deq)
                            del h_ckv_acc

                        o_in_dim = ckpt.num_attention_heads * ckpt.head_dim
                        h_o_acc = torch.zeros((o_in_dim, o_in_dim), device=work_device, dtype=torch.float64)
                        def _oh(_m: Any, inp: Any) -> None:
                            oi = inp[0].detach().reshape(-1, o_in_dim).to(torch.float64)
                            h_o_acc.add_(oi.transpose(0, 1) @ oi)
                        hk = mla_mod.o_proj.register_forward_pre_hook(_oh)
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                _ = mla_mod(full_mod._zero_centered_rmsnorm(h_cal_s[sl].to(work_device, compute_dtype), in_ln_w, ckpt.rms_norm_eps))
                        hk.remove()
                        fqn_o = f"{layer_prefix}.self_attn.o_proj"
                        if args.o_proj_w3:
                            q_t, w_deq, qm = _quant_v3_w3_lloyd_gptq_v2(
                                f"{fqn_o}.weight", mla_mod.o_proj.weight.data, (h_o_acc * (2.0 / n_tok_cal)).float(),
                                group_size=64, had_block=256, cd_iters=2, device=work_device, compute_dtype=compute_dtype,
                            )
                            lloyd_snrs.append(float(qm["snr_db"]))
                        else:
                            q_t, w_deq, qm = quant_w4(
                                f"{fqn_o}.weight", mla_mod.o_proj.weight.data, h_o_acc.float(),
                                group_size=64, notch_channels=None, device=work_device, compute_dtype=compute_dtype,
                            )
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn_o}.weight"] = qm
                        with torch.no_grad():
                            mla_mod.o_proj.weight.data.copy_(w_deq)
                        del h_o_acc

                        mla_mod.eval()
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_s = h_cal_s[sl].to(work_device, compute_dtype)
                                y_s = mla_mod(full_mod._zero_centered_rmsnorm(hc_s, in_ln_w, ckpt.rms_norm_eps))
                                h_mid_cal_s[sl] = (hc_s + y_s).cpu()
                            y_et_l, y_loc_l = [], []
                            for mb in range(0, eval_seqs_n, micro_bs):
                                sl = slice(mb, min(eval_seqs_n, mb + micro_bs))
                                he_t = h_eval_t[sl].to(work_device, compute_dtype)
                                he_s = h_eval_s[sl].to(work_device, compute_dtype)
                                he_skv = h_eval_s_kv[sl].to(work_device, compute_dtype)
                                xe_t = full_mod._zero_centered_rmsnorm(he_t, in_ln_w, ckpt.rms_norm_eps)
                                xe_s = full_mod._zero_centered_rmsnorm(he_s, in_ln_w, ckpt.rms_norm_eps)
                                xe_skv = full_mod._zero_centered_rmsnorm(he_skv, in_ln_w, ckpt.rms_norm_eps)
                                ye_t = qwen_full_attn_reference_forward(
                                    sub_w, xe_t, num_heads=ckpt.num_attention_heads, num_kv_heads=ckpt.num_key_value_heads,
                                    head_dim=ckpt.head_dim, partial_rotary_factor=ckpt.partial_rotary_factor,
                                    rope_theta=rope_theta, mrope_section=mrope_sec, attn_output_gate=ckpt.attn_output_gate,
                                    rms_norm_eps=ckpt.rms_norm_eps, swa_window=None,
                                )
                                ye_s = mla_mod(xe_s)
                                ye_skv = _mla_forward_with_pesq_int4_kv(mla_mod, xe_skv)
                                ye_loc = mla_mod(xe_t)
                                h_mid_eval_t[sl] = (he_t + ye_t).cpu()
                                h_mid_eval_s[sl] = (he_s + ye_s).cpu()
                                h_mid_eval_s_kv[sl] = (he_skv + ye_skv).cpu()
                                y_et_l.append(ye_t.cpu())
                                y_loc_l.append(ye_loc.cpu())
                            mixer_cos, _ = full_mod._cosine_and_mse(torch.cat(y_et_l, 0), torch.cat(y_loc_l, 0))
                        del mla_mod, sub_w

                    # Ultra-compact MLP (W3_LLOYD_G64 on 8 boundary/sensitive, W2_E8_SVD32_G64 on 56 interior)
                    # QEP: accumulate BOTH h_mlp_acc ([5120, 5120]) and h_down_acc ([17408, 17408])
                    # from STUDENT activations h_mid_cal_s across ALL 64 layers while advancing teacher h_cal_t!
                    mlp_w = {k[len("mlp.") :]: v.to(work_device, compute_dtype) for k, v in raw_layer.items() if k.startswith("mlp.")}
                    ffn_scheme = _ultracompact_mlp_scheme(layer_idx, num_layers, ckpt.layer_types)
                    h_mlp_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                    with torch.no_grad():
                        for mb in range(0, calib_seqs_n, micro_bs):
                            sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                            hm_t = h_mid_cal_t[sl].to(work_device, compute_dtype)
                            x_m_t = full_mod._zero_centered_rmsnorm(hm_t, post_ln_w, ckpt.rms_norm_eps)
                            y_m_t = swiglu_mlp_reference_forward(mlp_w, x_m_t)
                            h_cal_t[sl] = (hm_t + y_m_t).cpu()

                            hm_s = h_mid_cal_s[sl].to(work_device, compute_dtype)
                            x_m_s = full_mod._zero_centered_rmsnorm(hm_s, post_ln_w, ckpt.rms_norm_eps)
                            xm2d = x_m_s.reshape(-1, ckpt.hidden_size).to(torch.float64)
                            h_mlp_acc += xm2d.transpose(0, 1) @ xm2d
                            del hm_t, x_m_t, y_m_t, hm_s, x_m_s, xm2d

                    h_mlp = (h_mlp_acc * (2.0 / n_tok_cal)).float()
                    del h_mlp_acc

                    mlp_deq: dict[str, Any] = {}
                    for proj_name in ("gate_proj", "up_proj"):
                        fqn = f"{layer_prefix}.mlp.{proj_name}"
                        if ffn_scheme == "W3_LLOYD_G64":
                            q_t, w_deq, qm = _quant_v3_w3_lloyd_gptq_v2(
                                f"{fqn}.weight", mlp_w[f"{proj_name}.weight"], h_mlp,
                                group_size=64, had_block=256, cd_iters=2, device=work_device, compute_dtype=compute_dtype,
                            )
                            lloyd_snrs.append(float(qm["snr_db"]))
                        else:
                            q_t, w_deq, qm = _quant_v3_w2_e8_svd_gptq_v2(
                                f"{fqn}.weight", mlp_w[f"{proj_name}.weight"], h_mlp,
                                rank=32, group_size=64, had_block=256, cd_iters=2, svd_refit_iters=1,
                                device=work_device, compute_dtype=compute_dtype,
                            )
                            e8_snrs.append(float(qm["snr_db"]))
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn}.weight"] = qm
                        mlp_deq[f"{proj_name}.weight"] = w_deq
                    del h_mlp
                    if work_device.type == "cuda":
                        torch.cuda.empty_cache()

                    h_down_acc = torch.zeros((ckpt.intermediate_size, ckpt.intermediate_size), device=work_device, dtype=torch.float32)
                    with torch.no_grad():
                        for mb in range(0, calib_seqs_n, micro_bs):
                            sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                            x_ms = full_mod._zero_centered_rmsnorm(h_mid_cal_s[sl].to(work_device, compute_dtype), post_ln_w, ckpt.rms_norm_eps)
                            inter_mb = (
                                F.silu(F.linear(x_ms, mlp_deq["gate_proj.weight"]).float())
                                * F.linear(x_ms, mlp_deq["up_proj.weight"]).float()
                            ).reshape(-1, ckpt.intermediate_size)
                            h_down_acc.add_(inter_mb.transpose(0, 1) @ inter_mb)
                            del x_ms, inter_mb
                    h_down_acc.mul_(2.0 / n_tok_cal)

                    fqn_d = f"{layer_prefix}.mlp.down_proj"
                    if ffn_scheme == "W3_LLOYD_G64":
                        q_t, w_deq, qm = _quant_v3_w3_lloyd_gptq_v2(
                            f"{fqn_d}.weight", mlp_w["down_proj.weight"], h_down_acc,
                            group_size=64, had_block=256, cd_iters=2, device=work_device, compute_dtype=compute_dtype,
                        )
                        lloyd_snrs.append(float(qm["snr_db"]))
                    else:
                        q_t, w_deq, qm = _quant_v3_w2_e8_svd_gptq_v2(
                            f"{fqn_d}.weight", mlp_w["down_proj.weight"], h_down_acc,
                            rank=32, group_size=64, had_block=256, cd_iters=2, svd_refit_iters=1,
                            device=work_device, compute_dtype=compute_dtype,
                        )
                        e8_snrs.append(float(qm["snr_db"]))
                    layer_out.update(q_t)
                    tensor_metadata[f"{fqn_d}.weight"] = qm
                    mlp_deq["down_proj.weight"] = w_deq
                    del h_down_acc

                    with torch.no_grad():
                        for mb in range(0, calib_seqs_n, micro_bs):
                            sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                            hm_s = h_mid_cal_s[sl].to(work_device, compute_dtype)
                            x_ms = full_mod._zero_centered_rmsnorm(hm_s, post_ln_w, ckpt.rms_norm_eps)
                            h_cal_s[sl] = (hm_s + swiglu_mlp_reference_forward(mlp_deq, x_ms)).cpu()
                        ym_et_l, ym_loc_l = [], []
                        for mb in range(0, eval_seqs_n, micro_bs):
                            sl = slice(mb, min(eval_seqs_n, mb + micro_bs))
                            hm_et = h_mid_eval_t[sl].to(work_device, compute_dtype)
                            hm_es = h_mid_eval_s[sl].to(work_device, compute_dtype)
                            hm_eskv = h_mid_eval_s_kv[sl].to(work_device, compute_dtype)
                            xm_et = full_mod._zero_centered_rmsnorm(hm_et, post_ln_w, ckpt.rms_norm_eps)
                            xm_es = full_mod._zero_centered_rmsnorm(hm_es, post_ln_w, ckpt.rms_norm_eps)
                            xm_eskv = full_mod._zero_centered_rmsnorm(hm_eskv, post_ln_w, ckpt.rms_norm_eps)
                            ym_et = swiglu_mlp_reference_forward(mlp_w, xm_et)
                            ym_es = swiglu_mlp_reference_forward(mlp_deq, xm_es)
                            ym_eskv = swiglu_mlp_reference_forward(mlp_deq, xm_eskv)
                            ym_loc = swiglu_mlp_reference_forward(mlp_deq, xm_et)
                            h_eval_t[sl] = (hm_et + ym_et).cpu()
                            h_eval_s[sl] = (hm_es + ym_es).cpu()
                            h_eval_s_kv[sl] = (hm_eskv + ym_eskv).cpu()
                            ym_et_l.append(ym_et.cpu())
                            ym_loc_l.append(ym_loc.cpu())
                        mlp_cos, _ = full_mod._cosine_and_mse(torch.cat(ym_et_l, 0), torch.cat(ym_loc_l, 0))
                        stream_cos, _ = full_mod._cosine_and_mse(h_eval_t, h_eval_s)

                    layer_bytes = full_mod._atomic_save_safetensors(layer_out, resume_dir / f"layer_{layer_idx:03d}.safetensors")
                    cum_bytes += layer_bytes
                    layer_elapsed = round(time.monotonic() - l_t0, 2)
                    l_rep = {
                        "layer_idx": layer_idx, "layer_type": lt, "ffn_scheme": ffn_scheme,
                        "o_proj_scheme": "W3_LLOYD_G64" if args.o_proj_w3 else "W4_SYM_G64",
                        "mixer_cos": round(mixer_cos, 6), "mlp_cos": round(mlp_cos, 6),
                        "stream_hidden_cos": round(stream_cos, 6),
                        "mixer_meta": {k: v for k, v in mixer_meta.items() if k != "top_singular_values"},
                        "elapsed_s": layer_elapsed, "cum_gb": round(cum_bytes / 1e9, 4),
                    }
                    layer_reports.append(l_rep)
                    full_mod._atomic_write_json(
                        {
                            "layer_bytes": layer_bytes, "layer_report": l_rep,
                            "tensor_metadata": {k: v for k, v in tensor_metadata.items() if k not in layer_tmeta_keys_before},
                            "dt_bias_drift": dt_bias_drifts[-1] if len(dt_bias_drifts) > len_dt_before else None,
                            "e8_snrs": e8_snrs[len_e8_before:], "lloyd_snrs": lloyd_snrs[len_lloyd_before:], "w4_rel_errs": w4_rel_errs[len_w4_before:],
                        },
                        resume_dir / f"layer_{layer_idx:03d}.json",
                    )
                    full_mod._atomic_torch_save(
                        {
                            "next_layer": layer_idx + 1,
                            "h_cal_t": h_cal_t, "h_cal_s": h_cal_s,
                            "h_eval_t": h_eval_t, "h_eval_s": h_eval_s, "h_eval_s_kv": h_eval_s_kv,
                        },
                        stream_state_path,
                    )
                    del raw_layer, h_mid_cal_t, h_mid_cal_s, h_mid_eval_t, h_mid_eval_s, h_mid_eval_s_kv, mlp_w, mlp_deq, layer_out
                    if work_device.type == "cuda":
                        torch.cuda.empty_cache()
                    if layer_idx % 8 == 7:
                        gc.collect()
                    _tp(
                        f'hecho={layer_idx + 1} total={num_layers} unidad=capas '
                        f'detalle="12GB L{layer_idx:02d} {lt[:4]} {ffn_scheme} mix={mixer_cos:.4f} mlp={mlp_cos:.4f} hcos={stream_cos:.4f} ({cum_bytes / 1e9:.2f}GB, {layer_elapsed:.1f}s)"'
                    )

                # Assemble final shards & free .resume_state
                from safetensors.torch import load_file as st_load_file

                writer = full_mod._BoundedShardWriter(out_dir, max_shard_bytes=int(4.0 * 1e9))
                writer.add(st_load_file(str(base_st_path), device="cpu"))
                if args.cleanup_resume:
                    base_st_path.unlink(missing_ok=True)
                for li in range(num_layers):
                    lp = resume_dir / f"layer_{li:03d}.safetensors"
                    writer.add(st_load_file(str(lp), device="cpu"))
                    if args.cleanup_resume:
                        lp.unlink(missing_ok=True)
                if args.nativo:
                    _tp(f'hecho={num_layers} total={num_layers} unidad=capas detalle="lm_head en 4 bits con hessiana"')
                    norm_h = (dry_weights["norm"] if is_synthetic else reader.get_tensor("model.language_model.norm.weight", device="cpu")).to(work_device)  # type: ignore[index,union-attr]
                    h_lm = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float32)
                    with torch.no_grad():
                        for mb in range(0, calib_seqs_n, micro_bs):
                            x2d = full_mod._zero_centered_rmsnorm(h_cal_s[mb : mb + micro_bs].to(work_device), norm_h, ckpt.rms_norm_eps).float().reshape(-1, ckpt.hidden_size)
                            h_lm.addmm_(x2d.T, x2d)
                        h_lm.mul_(2.0 / n_tok_cal)
                        partes_lm = []
                        for w_lm in lm_head_weight.split(32768):
                            q_t, _, _ = quant_w4(
                                "lm_head.weight", w_lm.to(work_device).float(), h_lm, group_size=64, notch_channels=None, device=work_device, compute_dtype=torch.float32
                            )
                            partes_lm.append(q_t)
                    writer.add({k: torch.cat([q[k] for q in partes_lm]) for k in partes_lm[0]})
                    del h_lm, partes_lm, norm_h
                    if work_device.type == "cuda":
                        torch.cuda.empty_cache()
                norm_w = dry_weights["norm"].cpu() if is_synthetic else reader.get_tensor("model.language_model.norm.weight", device="cpu")  # type: ignore[index,union-attr]
                if reader is not None:
                    reader.close()
                writer.add({"model.language_model.norm.weight": norm_w.float().cpu()})
                tensor_metadata["model.language_model.norm.weight"] = {"scheme": "FP32", "shape": list(norm_w.shape)}
                writer.flush()
                if args.cleanup_resume:
                    shutil.rmtree(resume_dir, ignore_errors=True)

                (out_dir / "model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {"total_size": writer.total_bytes, "profile": "soliton_27b_12gb_ultracompacto_superkv_v3"}, "weight_map": writer.weight_map}, indent=2),
                    encoding="utf-8",
                )
                manifest_path = out_dir / "quant_v3_manifest.json"
                manifest_path.write_text(
                    json.dumps({"profile": "soliton_27b_12gb_ultracompacto_superkv_v3", "total_exported_gb": round(writer.total_bytes / 1e9, 4), "layers": layer_reports, "tensor_metadata": tensor_metadata}, indent=2),
                    encoding="utf-8",
                )
                q_cfg = {"quant_method": "soliton_v3", "profile": "soliton_27b_12gb_ultracompacto_superkv_v3", "manifest_path": str(manifest_path)}
                v3_sum = {"profile": "soliton_27b_12gb_ultracompacto_superkv_v3", "kv_soliton_mode": "pesq_transmla_spectral", "total_exported_gb": round(writer.total_bytes / 1e9, 4)}
                vl_cfg = full_mod._build_soliton_27b_vl_config(
                    src_cfg, ckpt, c_kv_dim=c_kv_dim, swa_window=args.swa_window, out_dir=out_dir, quant_config_dict=q_cfg, soliton_v3_summary=v3_sum
                )
                (out_dir / "config.json").write_text(json.dumps(vl_cfg, indent=2), encoding="utf-8")
                if not is_synthetic:
                    full_mod._copy_aux_files(args.model_dir, out_dir)

                # Held-out KL/top-1 vs BF16 teacher (using quantized W4 lm_head for student, BF16 for teacher!)
                from soliton_transmute.quant_v3.e8_svd import unpack_symmetric_int4
                from safetensors import safe_open

                norm_dev = norm_w.to(work_device, compute_dtype)
                head_t = lm_head_weight.to(work_device, compute_dtype)
                with safe_open(str(out_dir / writer.weight_map["lm_head.qweight_packed"]), framework="pt", device="cpu") as f:
                    lmp = f.get_tensor("lm_head.qweight_packed")
                with safe_open(str(out_dir / writer.weight_map["lm_head.scales"]), framework="pt", device="cpu") as f:
                    lms = f.get_tensor("lm_head.scales")
                head_s = (unpack_symmetric_int4(lmp).to(work_device, torch.float32) * lms.to(work_device, torch.float32).repeat_interleave(64, dim=1)).to(compute_dtype)

                kls, h_coss, top1s, nll_t_l, nll_s_l = [], [], [], [], []
                kls_kv, h_coss_kv, top1s_kv = [], [], []
                with torch.no_grad():
                    for i in range(eval_seqs_n):
                        ht = full_mod._zero_centered_rmsnorm(h_eval_t[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                        hs = full_mod._zero_centered_rmsnorm(h_eval_s[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                        hskv = full_mod._zero_centered_rmsnorm(h_eval_s_kv[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                        lt_seq = F.linear(ht, head_t)
                        ls_seq = F.linear(hs, head_s)
                        lskv_seq = F.linear(hskv, head_s)
                        _, kl_v, hc_v, t1_v = compute_exact_kl_and_hidden_metrics(lt_seq, ls_seq, ht, hs)
                        _, kl_kv_v, hc_kv_v, t1_kv_v = compute_exact_kl_and_hidden_metrics(lt_seq, lskv_seq, ht, hskv)
                        kls.append(kl_v)
                        h_coss.append(hc_v)
                        top1s.append(t1_v)
                        kls_kv.append(kl_kv_v)
                        h_coss_kv.append(hc_kv_v)
                        top1s_kv.append(t1_kv_v)
                        ids_seq = eval_ids[i : i + 1].to(work_device)
                        if ids_seq.shape[1] >= 2:
                            tgt = ids_seq[:, 1:].reshape(-1)
                            nll_t_l.append(float(F.cross_entropy(lt_seq[:, :-1, :].float().reshape(-1, lt_seq.shape[-1]), tgt).item()))
                            nll_s_l.append(float(F.cross_entropy(ls_seq[:, :-1, :].float().reshape(-1, ls_seq.shape[-1]), tgt).item()))
                del norm_dev, head_t, head_s
                if work_device.type == "cuda":
                    torch.cuda.empty_cache()

                kl_mean = sum(kls) / max(1, len(kls))
                kl_kv_mean = sum(kls_kv) / max(1, len(kls_kv))
                top1_mean = sum(top1s) / max(1, len(top1s))
                top1_kv_mean = sum(top1s_kv) / max(1, len(top1s_kv))
                hcos_mean = sum(h_coss) / max(1, len(h_coss))
                hcos_kv_mean = sum(h_coss_kv) / max(1, len(h_coss_kv))
                mla_ret = [float(r["mixer_meta"]["retained_energy"]) for r in layer_reports if r["layer_type"] == "full_attention" and "retained_energy" in r["mixer_meta"]]
                report = {
                    "profile": "soliton_27b_12gb_ultracompacto_superkv_v3",
                    "dry_run": bool(is_synthetic),
                    "smoke_test": bool(args.smoke_test),
                    "out_dir": str(out_dir),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "mla_c_kv_dim": c_kv_dim,
                    "calib_shape": [calib_seqs_n, calib_seq_len],
                    "gptq_v2_config": {
                        "had_block": 256,
                        "act_order": False,
                        "cd_iters": 2,
                        "svd_refit_iters": 1,
                        "svd_rank": 32,
                        "o_proj_w3": bool(args.o_proj_w3),
                        "qep_student_activations": True,
                    },
                    "hf_weights_gb": round(writer.total_bytes / 1e9, 4),
                    "hf_weights_gib": round(writer.total_bytes / (1024**3), 4),
                    "transmla_mean_retained_energy": round(sum(mla_ret) / max(1, len(mla_ret)), 6) if mla_ret else 1.0,
                    "eval_metrics": {
                        "kl_bf16_student_mean": round(kl_mean, 6),
                        "kl_bf16_student_with_pesq_int4_kv": round(kl_kv_mean, 6),
                        "hidden_cosine_mean": round(hcos_mean, 6),
                        "hidden_cosine_with_pesq_int4_kv": round(hcos_kv_mean, 6),
                        "top1_agreement_mean": round(top1_mean, 6),
                        "top1_agreement_with_pesq_int4_kv": round(top1_kv_mean, 6),
                        "teacher_nll_mean": round(sum(nll_t_l) / max(1, len(nll_t_l)), 6) if nll_t_l else None,
                        "student_nll_mean": round(sum(nll_s_l) / max(1, len(nll_s_l)), 6) if nll_s_l else None,
                        "delta_nll": round((sum(nll_s_l) - sum(nll_t_l)) / max(1, len(nll_t_l)), 6) if nll_t_l else None,
                    },
                    "layers": layer_reports,
                }
                (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                _tp(f'resultado="ok {phase_name}: {num_layers}L HF={report["hf_weights_gb"]:.3f}GB KL={kl_mean:.5f} KL_kv4={kl_kv_mean:.5f} top1={top1_mean:.4f}"')

            if args.smoke_test:
                # Verify zero NaNs in eval metrics + pack .bacodi + verify W3_LLOYD_G64 on o_proj/out_proj + reserved=256!
                import math as _math

                for mk, mv in report["eval_metrics"].items():
                    if mv is not None and not _math.isfinite(float(mv)):
                        raise RuntimeError(f"Smoke test NaN/Inf detected in eval metric {mk}={mv}")
                smoke_bacodi = out_dir / "smoke_test.bacodi"
                pack_res = _pack_12gb_bacodi(
                    out_dir,
                    smoke_bacodi,
                    min_free_disk_gb=0.0,
                    prepack_imma=args.prepack_imma,
                    prepack_q_s4=args.prepack_q_s4,
                    prepack_w4_p=args.prepack_w4_p,
                    phase_name=None,
                )
                report["bacodi_pack"] = pack_res

                # Verify .bacodi binary header & tensor entries cleanly
                if str(CODI_ENGINE_PYTHON) not in sys.path:
                    sys.path.insert(0, str(CODI_ENGINE_PYTHON))
                from codi_dev.soliton_exporter import (
                    FLAG_PREPACKED_IMMA_TILE16,
                    FileHeader,
                    SolitonDtype,
                    SolitonTensorEntry,
                    pack_hadamard_reserved,
                )

                raw_b = smoke_bacodi.read_bytes()
                hdr = FileHeader.unpack(raw_b[:4096])
                if args.prepack_imma and not (hdr.flags & FLAG_PREPACKED_IMMA_TILE16):
                    raise RuntimeError("Smoke test: missing FLAG_PREPACKED_IMMA_TILE16 in .bacodi header")
                entries = {}
                for ei in range(hdr.num_tensors):
                    off = hdr.tensor_dir_off + ei * 128
                    ent = SolitonTensorEntry.unpack(raw_b[off : off + 128])
                    entries[ent.name] = ent
                exp_had = pack_hadamard_reserved(256)
                checked_o = 0
                for ename, ent in entries.items():
                    if ename.endswith("gdn.out_proj") or ename.endswith("attn.o_proj"):
                        checked_o += 1
                        if args.o_proj_w3:
                            s4_ok = args.prepack_imma and args.prepack_q_s4 and ent.shape[0] % 32 == 0 and ent.shape[1] % 256 == 0
                            exp_dt = SolitonDtype.W3_LLOYD_G64_S4 if s4_ok else SolitonDtype.W3_LLOYD_G64
                            if ent.dtype != exp_dt:
                                raise RuntimeError(f"Smoke test: expected {exp_dt.name} on {ename}, got {ent.dtype}")
                            if ent.reserved != exp_had:
                                raise RuntimeError(f"Smoke test: expected reserved=256 on {ename}, got {ent.reserved!r}")
                if checked_o == 0:
                    raise RuntimeError("Smoke test: no o_proj/out_proj tensors found in .bacodi")
                report["smoke_verify"] = {
                    "bacodi_valid": True,
                    "num_tensors": hdr.num_tensors,
                    "checked_o_proj_tensors": checked_o,
                    "o_proj_w3_lloyd_had256": bool(args.o_proj_w3),
                    "prepacked_imma_tile16": bool(hdr.flags & FLAG_PREPACKED_IMMA_TILE16),
                    "zero_nans": True,
                }
                _tp(f'resultado="ok smoke: bacodi valid ({hdr.num_tensors} tensors, {checked_o} o_proj/out_proj W3_LLOYD+had256, 0 NaNs)"')
            elif not is_synthetic:
                # Stage 3: Pack ultra-compact .bacodi
                pack_res = _pack_12gb_bacodi(
                    out_dir,
                    args.bacodi_out,
                    min_free_disk_gb=args.min_free_disk_gb,
                    prepack_imma=args.prepack_imma,
                    prepack_q_s4=args.prepack_q_s4,
                    prepack_w4_p=args.prepack_w4_p,
                )
                pack_res.update(_pack_sidecars(args))
                report["bacodi_pack"] = pack_res

                # Stage 4: Super-KV eval
                if not args.nativo:  # reads the old attention tensors
                    report["superkv_eval"] = full_mod._run_superkv_eval_on_checkpoint(out_dir, report, device=work_device, seed=args.seed)
                torch.cuda.empty_cache()

        # Outside CandadoGPU (so subprocess can allocate cleanly on physical GPU without our process holding CUDA context!)
        if not is_synthetic:
            if not args.skip_codi_vram_probe:
                _tp('fase=eval_12gb_vram tope=600 detalle="Midiendo VRAM pico real en codi-engine CUDA (4K y 32K)"')
                _tp('hecho=0 total=2 unidad=contextos detalle="Cargando .bacodi en codi-engine ctx=4096"')
                vram_4k = _measure_codi_engine_vram_subprocess(args.bacodi_out, args.gpu, 4096)
                _tp(f'hecho=1 total=2 unidad=contextos detalle="ctx=4096 peak={vram_4k.get("vram_peak_gib")} GiB PASS={vram_4k.get("fits_12gb_gpu_le_11_5_gib")}"')
                vram_32k = _measure_codi_engine_vram_subprocess(args.bacodi_out, args.gpu, 32768)
                _tp(f'hecho=2 total=2 unidad=contextos detalle="ctx=32768 peak={vram_32k.get("vram_peak_gib")} GiB PASS={vram_32k.get("fits_12gb_gpu_le_11_5_gib")}"')
                report["codi_engine_vram_12gb_test"] = {
                    "target_max_gib": 11.5,
                    "ctx_4k": vram_4k,
                    "ctx_32k": vram_32k,
                    "verdict_4k": "PASS" if vram_4k.get("fits_12gb_gpu_le_11_5_gib") else "FAIL",
                    "verdict_32k": "PASS" if vram_32k.get("fits_12gb_gpu_le_11_5_gib") else "FAIL",
                }
                _tp(
                    f'resultado="ok eval_12gb_vram: 4K={vram_4k.get("vram_peak_gib")}GiB ({report["codi_engine_vram_12gb_test"]["verdict_4k"]}) '
                    f'32K={vram_32k.get("vram_peak_gib")}GiB ({report["codi_engine_vram_12gb_test"]["verdict_32k"]})"'
                )
            args.eval_out.parent.mkdir(parents=True, exist_ok=True)
            args.eval_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== EXPORT_27B_12GB_SUPERKV_SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in report.items() if k != "layers"}, indent=2, ensure_ascii=False), flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
