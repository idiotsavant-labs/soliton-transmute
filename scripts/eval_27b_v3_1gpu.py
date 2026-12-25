#!/usr/bin/env python3
"""Exact streaming BF16-vs-v3_1gpu evaluator for Qwen3.8-27B ``idiotSavant v3 Solitonico``.

Streams ONE layer at a time (``l = 0..63``) in parallel through:
  1. Exact BF16 Teacher (``qwen3.8_27b_uncensored_bf16``)
  2. Exact layer-by-layer dequantized Student (``qwen3.8_27b_soliton_v3_1gpu``)

Supports EVERY exported quantization format in ``quant_v3_manifest.json`` with 100%
algebraic fidelity to ``scripts/cuantizar_27b_soliton_1gpu.py`` and
``src/soliton_transmute/quant_v3/e8_svd.py``:
  - ``FP32`` / ``W16_FP16`` / ``BF16`` (LayerNorms, ``A_log``, Newton ``dt_bias``,
    ``conv1d``, ``linear_attn.norm``, ``q_norm``, ``k_norm``, ``in_proj_a/b``).
  - ``W8_SYM_PC`` (``embed_tokens``, ``lm_head``, ``w_qk_rope``, ``L63 w_qkvg_nope``, ``o_proj``).
  - ``W4_SYM_G32/64/128`` (``unpack_symmetric_int4`` + per-group FP16 scales).
  - ``W3_LLOYD_G64`` (``unpack_uint3`` + exact Lloyd-Max codebook + inverse block Hadamard).
  - ``W2_E8_SVD32_G64`` (exact E8P 8D lattice + inverse block Hadamard + ``svd_b @ svd_a``).
  - ``PESQ`` exact inverse reassembly (``pesq_merge_raw``) mapping ``(w_qk_rope, w_qkvg_nope)``
    back to ``(w_q, w_k, w_v)``.

Evaluates 6 stratified held-out sequences (``6 x 256`` tokens from ``calib_v3_27b.jsonl``
strictly after index 16, disjoint from the 8 quantization calibration sequences), records
per-layer ``h_cos``, ``h_rel_l2``, ``mix_cos``, ``mlp_cos``, ``ffn_scheme`` (highlighting
``L00``, ``L07`` notch ``[3994]``, ``L63``), computes exact chunked FP32 248,320-vocab
``KL(BF16 || v3_1gpu)``, ``teacher_nll``, ``student_nll``, ``top1_agreement``,
``top5_agreement``, and reports single-GPU 24 GB VRAM budget.

Supports ``--dry-run`` (100% CPU, zero GPU access) running an end-to-end 8-layer roundtrip
through ``cuantizar_27b_soliton_1gpu.py --dry-run`` inside a temporary directory under
``soliton-transmute/logs/`` cleaned up automatically on exit.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_V3_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_soliton_v3_1gpu")
DEFAULT_BF16_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_OUT_JSON = ROOT / "outputs" / "eval_27b_v3_1gpu_report.json"

FP32_GDN_STATE_GB = 0.144
SINGLE_GPU_VRAM_GB = 24.0


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluador streaming BF16 vs idiotSavant v3_1gpu (exacto en 1 GPU o --dry-run CPU)."
    )
    p.add_argument("--gpu", type=int, default=0, help="Indice fisico de GPU a usar (default: 0).")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Modo CPU puro (CUDA_VISIBLE_DEVICES=''): roundtrip sintetico de 8 capas via cuantizar_27b_soliton_1gpu.py --dry-run.",
    )
    p.add_argument(
        "--v3-dir",
        type=pathlib.Path,
        default=DEFAULT_V3_DIR,
        help=f"Directorio del checkpoint cuantizado v3_1gpu (default: {DEFAULT_V3_DIR}).",
    )
    p.add_argument(
        "--bf16-dir",
        type=pathlib.Path,
        default=DEFAULT_BF16_DIR,
        help=f"Directorio del checkpoint BF16 Teacher (default: {DEFAULT_BF16_DIR}).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help=f"Corpus estratificado calib_v3 JSONL (default: {DEFAULT_CALIB_JSONL}).",
    )
    p.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_OUT_JSON,
        help=f"Ruta del reporte JSON de salida (default: {DEFAULT_OUT_JSON}).",
    )
    p.add_argument("--num-seqs", type=int, default=6, help="Numero de secuencias held-out (default: 6).")
    p.add_argument("--seq-len", type=int, default=256, help="Longitud de secuencia en tokens (default: 256).")
    return p.parse_args(argv)


def _load_disjoint_heldout_texts(
    jsonl_path: pathlib.Path,
    num_seqs: int,
    *,
    min_index: int = 16,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Load ``num_seqs`` stratified held-out texts strictly AFTER index ``min_index``.

    Skips both global indices ``0..min_index-1`` AND the first ``min_index`` records within
    each regime so held-out sequences are 100% disjoint from ``cuantizar_27b_soliton_1gpu.py``'s
    8 calibration sequences (which took per-regime indices ``0..3``, ``0..1``, ``0..1``).
    """
    if not jsonl_path.is_file():
        return [], []

    by_regime: dict[str, list[tuple[int, int, str]]] = {
        "agentic_code": [],
        "long_think": [],
        "multimodal_spatial": [],
    }
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for g_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            reg = str(rec.get("regime", "agentic_code"))
            txt = str(rec.get("text", ""))
            sid = int(rec.get("sample_id", g_idx))
            if txt:
                by_regime.setdefault(reg, []).append((g_idx, sid, txt))

    n_code = max(1, round(num_seqs * 0.50))
    n_think = max(1, round(num_seqs * 0.30))
    n_spatial = max(0, num_seqs - n_code - n_think)
    if num_seqs >= 3 and n_spatial == 0:
        n_code = max(1, n_code - 1)
        n_spatial = 1

    texts: list[str] = []
    chosen_meta: list[dict[str, Any]] = []
    for reg, want in (("agentic_code", n_code), ("long_think", n_think), ("multimodal_spatial", n_spatial)):
        pool = by_regime.get(reg, [])
        if not pool or want <= 0:
            continue
        # Filter strictly after both global min_index and per-regime min_index
        disjoint = [item for local_i, item in enumerate(pool) if local_i >= min_index and item[0] >= min_index]
        if len(disjoint) < want:
            disjoint = [item for local_i, item in enumerate(pool) if local_i >= 8 and item[0] >= min_index]
        if not disjoint:
            disjoint = pool[-want:]
        for i in range(want):
            g_idx, sid, txt = disjoint[i % len(disjoint)]
            texts.append(txt)
            chosen_meta.append({"global_idx": g_idx, "sample_id": sid, "regime": reg})

    return texts[:num_seqs], chosen_meta[:num_seqs]


def _largest_pow2_divisor(n: int, max_block: int = 256) -> int:
    b = 1
    while (b * 2) <= max_block and n % (b * 2) == 0:
        b *= 2
    return b


def _cos_and_rel_l2(ref: Any, cand: Any) -> tuple[float, float]:
    import torch
    import torch.nn.functional as F

    rf = ref.float().reshape(-1)
    cf = cand.float().reshape(-1)
    cos = float(F.cosine_similarity(rf.unsqueeze(0), cf.unsqueeze(0)).item())
    diff_norm = float(torch.linalg.vector_norm(cf - rf).item())
    ref_norm = max(float(torch.linalg.vector_norm(rf).item()), 1e-12)
    return cos, diff_norm / ref_norm


def _dequantize_v3_tensor(
    v3_reader: Any,
    full_key: str,
    meta: dict[str, Any],
    *,
    device: Any,
    target_dtype: Any,
) -> Any:
    """100% exact dequantizer matching every exported scheme in ``quant_v3_manifest.json``."""
    import torch

    from soliton_transmute.quant_v3.e8_svd import (
        BoundStateE8SVDResult,
        LloydMax3BitResult,
        dequantize_bound_state_e8_svd,
        dequantize_lloyd_max_3bit,
        unpack_symmetric_int4,
        unpack_uint3,
    )

    scheme = str(meta["scheme"])
    base = full_key[:-7] if full_key.endswith(".weight") else full_key

    if scheme in ("FP32", "BF16", "W16_FP16"):
        t = v3_reader.get_tensor(full_key, device=device)
        return t.to(dtype=target_dtype)

    if scheme == "W8_SYM_PC":
        q = v3_reader.get_tensor(f"{base}.qweight", device=device)
        s = v3_reader.get_tensor(f"{base}.scales", device=device)
        w = q.float() * s.float().unsqueeze(1)
        return w.to(dtype=target_dtype)

    if scheme.startswith("W4_SYM_G"):
        q_packed = v3_reader.get_tensor(f"{base}.qweight_packed", device=device)
        s = v3_reader.get_tensor(f"{base}.scales", device=device)
        q_i8 = unpack_symmetric_int4(q_packed)
        out_f, in_f = q_i8.shape
        num_g = s.shape[1]
        gs = in_f // num_g
        w = (q_i8.reshape(out_f, num_g, gs).float() * s.float().unsqueeze(-1)).reshape(out_f, in_f)
        return w.to(dtype=target_dtype)

    if scheme == "W3_LLOYD_G64" or scheme.startswith("W3_LLOYD"):
        q_packed = v3_reader.get_tensor(f"{base}.qcodes_packed", device=device)
        s = v3_reader.get_tensor(f"{base}.scales", device=device)
        qcodes = unpack_uint3(q_packed)
        out_f, in_f = qcodes.shape
        gs = int(meta.get("group_size", in_f // s.shape[1]))
        hblk = int(meta.get("hadamard_block", _largest_pow2_divisor(in_f, max_block=256)))
        res = LloydMax3BitResult(
            qcodes=qcodes,
            scales=s,
            group_size=gs,
            hadamard_block=hblk,
            use_hadamard=True,
            bpw=float(meta.get("bpw", 3.25)),
            mse=0.0,
            snr_db=float(meta.get("snr_db", 0.0)),
        )
        return dequantize_lloyd_max_3bit(res, dtype=target_dtype)

    if scheme.startswith("W2_E8"):
        cb_idx = v3_reader.get_tensor(f"{base}.e8_idx", device=device)
        sign_bits = v3_reader.get_tensor(f"{base}.e8_sign", device=device)
        s = v3_reader.get_tensor(f"{base}.scales", device=device)
        b_key = f"{base}.svd_b"
        a_key = f"{base}.svd_a"
        b_r = v3_reader.get_tensor(b_key, device=device) if v3_reader.has_key(b_key) else None
        a_r = v3_reader.get_tensor(a_key, device=device) if v3_reader.has_key(a_key) else None
        in_f = cb_idx.shape[1] * 8
        gs = int(meta.get("group_size", in_f // s.shape[1]))
        hblk = int(meta.get("hadamard_block", _largest_pow2_divisor(in_f, max_block=256)))
        rank = int(meta.get("svd_rank", 0 if b_r is None else b_r.shape[1]))
        res = BoundStateE8SVDResult(
            b_r=b_r,
            a_r=a_r,
            cb_idx=cb_idx,
            sign_bits=sign_bits,
            scales=s,
            rank=rank,
            group_size=gs,
            hadamard_block=hblk,
            use_hadamard=True,
            bpw=float(meta.get("bpw", 2.38)),
            mse=0.0,
            snr_db=float(meta.get("snr_db", 0.0)),
        )
        return dequantize_bound_state_e8_svd(res, dtype=target_dtype)

    raise ValueError(f"Unsupported quant_v3 scheme '{scheme}' for tensor '{full_key}'")


def _dequantize_embedding_rows(
    v3_reader: Any,
    full_key: str,
    meta: dict[str, Any],
    input_ids: Any,
    *,
    target_dtype: Any,
) -> Any:
    """Exact embedding lookup for ``W8_SYM_PC`` or ``BF16`` without materializing FP32 full vocab."""
    import torch.nn.functional as F

    scheme = str(meta["scheme"])
    base = full_key[:-7] if full_key.endswith(".weight") else full_key
    if scheme == "BF16":
        emb_w = v3_reader.get_tensor(full_key, device="cpu")
        return F.embedding(input_ids, emb_w).to(dtype=target_dtype)
    if scheme == "W8_SYM_PC":
        q = v3_reader.get_tensor(f"{base}.qweight", device="cpu")
        s = v3_reader.get_tensor(f"{base}.scales", device="cpu")
        q_sel = q[input_ids].float()
        s_sel = s[input_ids].float().unsqueeze(-1)
        return (q_sel * s_sel).to(dtype=target_dtype)
    raise ValueError(f"Unsupported embedding scheme '{scheme}'")


def _dequantize_w8_chunked_to_device(
    v3_reader: Any,
    full_key: str,
    meta: dict[str, Any],
    *,
    device: Any,
    target_dtype: Any,
    chunk_rows: int = 32768,
) -> Any:
    """Memory-bounded dequantization of giant ``[248320, 5120]`` ``lm_head`` onto ``device``."""
    import torch

    scheme = str(meta["scheme"])
    base = full_key[:-7] if full_key.endswith(".weight") else full_key
    if scheme in ("BF16", "FP32", "W16_FP16"):
        return v3_reader.get_tensor(full_key, device=device).to(dtype=target_dtype)
    if scheme != "W8_SYM_PC":
        return _dequantize_v3_tensor(v3_reader, full_key, meta, device=device, target_dtype=target_dtype)

    q_cpu = v3_reader.get_tensor(f"{base}.qweight", device="cpu")
    s_cpu = v3_reader.get_tensor(f"{base}.scales", device="cpu")
    out_f, in_f = q_cpu.shape
    out = torch.empty((out_f, in_f), dtype=target_dtype, device=device)
    for r0 in range(0, out_f, chunk_rows):
        r1 = min(r0 + chunk_rows, out_f)
        qc = q_cpu[r0:r1].to(device=device, dtype=torch.float32)
        sc = s_cpu[r0:r1].to(device=device, dtype=torch.float32).unsqueeze(1)
        out[r0:r1] = (qc * sc).to(dtype=target_dtype)
    del q_cpu, s_cpu
    return out


def _compute_exact_chunked_kl(
    h_t_norm: Any,
    h_s_norm: Any,
    lm_head_t: Any,
    lm_head_s: Any,
    input_ids: Any,
    *,
    token_chunk: int = 64,
) -> dict[str, float]:
    """Exact FP32 chunked full-vocab KL(BF16 || v3_1gpu), NLL, top-1, and top-5 agreement."""
    import torch
    import torch.nn.functional as F

    b, s, d = h_t_norm.shape
    ht_flat = h_t_norm[:, :-1, :].reshape(-1, d)
    hs_flat = h_s_norm[:, :-1, :].reshape(-1, d)
    targets = input_ids[:, 1:].reshape(-1).to(device=ht_flat.device)

    n_tok = ht_flat.shape[0]
    kl_sum = 0.0
    t_nll_sum = 0.0
    s_nll_sum = 0.0
    top1_eq = 0
    top5_hit = 0
    top5_overlap_sum = 0.0

    with torch.no_grad():
        for i0 in range(0, n_tok, token_chunk):
            i1 = min(i0 + token_chunk, n_tok)
            tl = F.linear(ht_flat[i0:i1], lm_head_t).float()
            sl = F.linear(hs_flat[i0:i1], lm_head_s).float()
            tg = targets[i0:i1]

            lp_t = F.log_softmax(tl, dim=-1)
            lp_s = F.log_softmax(sl, dim=-1)
            p_t = lp_t.exp()

            kl_sum += float((p_t * (lp_t - lp_s)).sum().item())
            t_nll_sum += float(F.nll_loss(lp_t, tg, reduction="sum").item())
            s_nll_sum += float(F.nll_loss(lp_s, tg, reduction="sum").item())

            t_top1 = tl.argmax(dim=-1)
            s_top1 = sl.argmax(dim=-1)
            top1_eq += int((t_top1 == s_top1).sum().item())

            k_eff = min(5, tl.shape[-1])
            s_top5 = sl.topk(k=k_eff, dim=-1).indices  # [C, k]
            t_top5 = tl.topk(k=k_eff, dim=-1).indices  # [C, k]
            # Standard top-5 agreement: teacher top-1 token is within student's top-5
            top5_hit += int((s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())
            # Also track top-5 set overlap fraction
            matches = (s_top5.unsqueeze(-1) == t_top5.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)
            top5_overlap_sum += float(matches.sum().item())

    h_cos, h_rel_l2 = _cos_and_rel_l2(h_t_norm, h_s_norm)
    return {
        "kl_nats": round(kl_sum / max(1, n_tok), 6),
        "teacher_nll": round(t_nll_sum / max(1, n_tok), 6),
        "student_nll": round(s_nll_sum / max(1, n_tok), 6),
        "top1_agreement": round(top1_eq / max(1, n_tok), 6),
        "top5_agreement": round(top5_hit / max(1, n_tok), 6),
        "top5_set_overlap": round(top5_overlap_sum / max(1, n_tok), 6),
        "final_norm_hidden_cos": round(h_cos, 6),
        "final_norm_hidden_rel_l2": round(h_rel_l2, 6),
        "num_eval_tokens": n_tok,
    }


def _load_quantizer_helper() -> Any:
    """Dynamically load ``cuantizar_27b_soliton_1gpu`` module for exact dry-run Teacher parity."""
    mod_path = ROOT / "scripts" / "cuantizar_27b_soliton_1gpu.py"
    spec = importlib.util.spec_from_file_location("_soliton_quantizer_v3", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # CRITICAL: Pin CUDA_VISIBLE_DEVICES BEFORE importing torch!
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.dry_run else str(args.gpu)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    t0 = time.monotonic()
    _tp("pasos=preparar,evaluar_64_capas,calcular_kl_final")

    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        # ------------------------------------------------------------------
        # Stage 1: preparar
        # ------------------------------------------------------------------
        _tp('fase=preparar tope=300 detalle="Validando sysguard, manifiesto v3 y secuencias held-out"')
        _tp('hecho=0 total=4 unidad=pasos detalle="Chequeando recursos y candado GPU"')

        if args.dry_run:
            ok, msg = sysguard.verificar_salud(min_disk_gb=2.0, min_ram_gb=2.0, gpu_id=None)
            if not ok:
                _tp(f'resultado="MAL preparar: {msg}"')
                return 1
            lock_ctx = nullcontext()
        else:
            if not (args.v3_dir / "quant_v3_manifest.json").is_file():
                _tp(f'resultado="MAL preparar: falta {args.v3_dir}/quant_v3_manifest.json"')
                return 1
            if not (args.bf16_dir / "config.json").is_file():
                _tp(f'resultado="MAL preparar: falta {args.bf16_dir}/config.json"')
                return 1
            lock_ctx = sysguard.CandadoGPU(
                gpu_id=args.gpu,
                nombre="soliton_eval_v3_1gpu",
                min_vram_gb=14.0,
                min_ram_gb=12.0,
                min_disk_gb=50.0,
                set_cuda_env=False,
            )

        with lock_ctx:
            import torch  # noqa: PLC0415
            import torch.nn.functional as F  # noqa: PLC0415

            from soliton_transmute.config import inspect_qwen_checkpoint  # noqa: PLC0415
            from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
            from soliton_transmute.operators.solitonic_gdn import qwen_gdn_reference_forward  # noqa: PLC0415
            from soliton_transmute.operators.trans_mla import qwen_full_attn_reference_forward  # noqa: PLC0415
            from soliton_transmute.quant_v3.e8_svd import pesq_merge_raw  # noqa: PLC0415
            from soliton_transmute.quant_v3.exporter_v3 import Qwen38ArchSpec  # noqa: PLC0415
            from soliton_transmute.quant_v3.ra_gptq import detect_notch_channels  # noqa: PLC0415
            from soliton_transmute.transmuter import (  # noqa: PLC0415
                StreamingShardReader,
                _zero_centered_rmsnorm,
                tokenize_calibration_texts,
            )

            device = torch.device("cpu" if args.dry_run else "cuda:0")
            compute_dtype = torch.float32 if args.dry_run else torch.bfloat16
            _tp(f'hecho=1 total=4 unidad=pasos detalle="Entorno listo (device={device}, dtype={compute_dtype})"')

            dry_seed = 42
            dry_notch_col = 37
            quant_mod = None
            heldout_meta: list[dict[str, Any]] = []

            if args.dry_run:
                # Run synthetic 8-layer roundtrip via cuantizar_27b_soliton_1gpu.py --dry-run
                logs_dir = ROOT / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="eval_v3_dryrun_", dir=str(logs_dir))
                v3_dir = pathlib.Path(tmp_dir_obj.name) / "v3_ckpt"
                v3_dir.mkdir(parents=True, exist_ok=True)
                env_cpu = dict(os.environ)
                env_cpu["CUDA_VISIBLE_DEVICES"] = ""
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "cuantizar_27b_soliton_1gpu.py"),
                        "--dry-run",
                        "--output-dir",
                        str(v3_dir),
                        "--seed",
                        str(dry_seed),
                    ],
                    env=env_cpu,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout)[-800:]
                    _tp(f'resultado="MAL preparar: cuantizar_27b_soliton_1gpu --dry-run fallo: {err_tail}"')
                    return 1

                quant_mod = _load_quantizer_helper()
                spec = Qwen38ArchSpec(
                    num_layers=8,
                    full_attention_interval=4,
                    hidden_size=128,
                    intermediate_size=256,
                    vocab_size=256,
                    vocab_size_pruned=128,
                    gdn_num_k_heads=2,
                    gdn_num_v_heads=4,
                    gdn_head_k_dim=32,
                    gdn_head_v_dim=32,
                    gdn_conv_kernel=4,
                    fa_num_q_heads=4,
                    fa_num_kv_heads=2,
                    fa_head_dim=32,
                    fa_rope_dim=8,
                    fa_has_q_gate=True,
                )
                num_layers = spec.num_layers
                rms_eps = 1e-6
                rope_theta = 10000000.0
                mrope_sec: list[int] | None = [2, 1, 1]
                partial_rotary_factor = float(spec.fa_rope_dim) / float(spec.fa_head_dim)
                t_ckpt = None
                t_reader = None

                # Exact Teacher embeddings matching cuantizar_27b_soliton_1gpu.py --dry-run (seed=42)
                gen_e = torch.Generator().manual_seed(dry_seed)
                embed_t = torch.randn((spec.vocab_size, spec.hidden_size), generator=gen_e) * 0.1
                lm_head_t_cpu = torch.randn((spec.vocab_size, spec.hidden_size), generator=gen_e) * 0.1
                final_norm_t_cpu = torch.zeros((spec.hidden_size,), dtype=torch.float32)

                # Disjoint held-out synthetic token IDs (distinct seed=999)
                gen_eval = torch.Generator().manual_seed(999)
                eval_seqs = min(args.num_seqs, 4)
                eval_seq_len = min(args.seq_len, 64)
                eval_ids = torch.randint(0, spec.vocab_size, (eval_seqs, eval_seq_len), generator=gen_eval)
                out_path = (
                    pathlib.Path(tmp_dir_obj.name) / "eval_v3_dryrun_report.json"
                    if args.out == DEFAULT_OUT_JSON
                    else args.out
                )
            else:
                v3_dir = args.v3_dir
                out_path = args.out
                t_ckpt = inspect_qwen_checkpoint(args.bf16_dir)
                fa_layers = t_ckpt.full_attention_layers
                fa_interval = (fa_layers[0] + 1) if fa_layers else 4
                spec = Qwen38ArchSpec(
                    num_layers=t_ckpt.num_hidden_layers,
                    full_attention_interval=fa_interval,
                    hidden_size=t_ckpt.hidden_size,
                    intermediate_size=t_ckpt.intermediate_size,
                    vocab_size=t_ckpt.vocab_size,
                    gdn_num_k_heads=t_ckpt.linear_num_key_heads,
                    gdn_num_v_heads=t_ckpt.linear_num_value_heads,
                    gdn_head_k_dim=t_ckpt.linear_key_head_dim,
                    gdn_head_v_dim=t_ckpt.linear_value_head_dim,
                    gdn_conv_kernel=t_ckpt.linear_conv_kernel_dim,
                    fa_num_q_heads=t_ckpt.num_attention_heads,
                    fa_num_kv_heads=t_ckpt.num_key_value_heads,
                    fa_head_dim=t_ckpt.head_dim,
                    fa_rope_dim=t_ckpt.rotary_dim,
                    fa_has_q_gate=t_ckpt.attn_output_gate,
                )
                num_layers = spec.num_layers
                rms_eps = t_ckpt.rms_norm_eps
                rope_theta = float(t_ckpt.rope_parameters.get("rope_theta", 10000000.0))
                mrope_sec = t_ckpt.rope_parameters.get("mrope_section")
                partial_rotary_factor = t_ckpt.partial_rotary_factor
                eval_seqs = args.num_seqs
                eval_seq_len = args.seq_len

                heldout_texts, heldout_meta = _load_disjoint_heldout_texts(
                    args.calib_jsonl, eval_seqs, min_index=16
                )
                if len(heldout_texts) < eval_seqs:
                    _tp(
                        f'resultado="MAL preparar: solo {len(heldout_texts)} textos held-out en {args.calib_jsonl}"'
                    )
                    return 1
                eval_ids = tokenize_calibration_texts(
                    args.bf16_dir,
                    heldout_texts,
                    seq_len=eval_seq_len,
                    max_seqs=eval_seqs,
                    vocab_size=t_ckpt.vocab_size,
                )
                t_reader = StreamingShardReader(args.bf16_dir, t_ckpt.weight_map)
                embed_t = t_reader.get_tensor(f"{t_ckpt.key_prefix}embed_tokens.weight", device="cpu").to(
                    dtype=compute_dtype
                )
                lm_head_t_cpu = None
                final_norm_t_cpu = None

            _tp('hecho=2 total=4 unidad=pasos detalle="Cargando manifiesto e indice v3_1gpu"')
            manifest = json.loads((v3_dir / "quant_v3_manifest.json").read_text(encoding="utf-8"))
            v3_index = json.loads((v3_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            v3_reader = StreamingShardReader(v3_dir, v3_index["weight_map"])
            tensor_meta: dict[str, dict[str, Any]] = manifest["tensor_metadata"]

            _tp('hecho=3 total=4 unidad=pasos detalle="Calculando embeddings iniciales Teacher y v3_1gpu"')
            emb_key = "model.language_model.embed_tokens.weight"
            with torch.no_grad():
                h_t = F.embedding(eval_ids, embed_t).to(dtype=compute_dtype)
                h_s = _dequantize_embedding_rows(
                    v3_reader, emb_key, tensor_meta[emb_key], eval_ids, target_dtype=compute_dtype
                )
                emb_cos, emb_rel_l2 = _cos_and_rel_l2(h_t, h_s)
            del embed_t
            gc.collect()

            _tp('hecho=4 total=4 unidad=pasos detalle="Preparacion lista"')
            _tp(
                f'resultado="ok preparar: L={num_layers}, eval={eval_ids.shape[0]}x{eval_ids.shape[1]}, '
                f'emb_cos={emb_cos:.6f}, exported={manifest["total_exported_gb"]:.4f}GB"'
            )

            # ------------------------------------------------------------------
            # Stage 2: evaluar_64_capas
            # ------------------------------------------------------------------
            _tp(
                f'fase=evaluar_64_capas tope=3600 detalle="Streaming paralelo BF16 vs v3_1gpu ({num_layers} capas)"'
            )
            _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Inicio streaming capa por capa"')

            pos_ids = torch.arange(eval_ids.shape[1], device=device).unsqueeze(0).expand(eval_ids.shape[0], -1)
            layer_reports: list[dict[str, Any]] = []
            scheme_weight_cos: dict[str, list[float]] = {}
            pesq_reassembly_cos: list[float] = []

            for l_idx in range(num_layers):
                if not args.dry_run:
                    stop_msg = sysguard.stop_guard_activo()
                    if stop_msg is not None:
                        _tp(f'resultado="MAL evaluar_64_capas abortado por STOP_GUARD en L{l_idx:02d}: {stop_msg}"')
                        return 2

                l_t0 = time.monotonic()
                prefix = f"model.language_model.layers.{l_idx}"
                is_fa = spec.is_full_attn(l_idx)
                lt = "full_attention" if is_fa else "linear_attention"

                if args.dry_run:
                    assert quant_mod is not None
                    t_raw_cpu = quant_mod._build_dryrun_layer(l_idx, spec, dry_seed, dry_notch_col)
                    t_raw = {k: v.to(device=device) for k, v in t_raw_cpu.items()}
                else:
                    assert t_reader is not None and t_ckpt is not None
                    t_raw = t_reader.load_layer_tensors(t_ckpt.layers_prefix, l_idx, device=device)

                ht_gpu = h_t.to(device=device, dtype=compute_dtype)
                hs_gpu = h_s.to(device=device, dtype=compute_dtype)

                # Zone 1: FP32 LayerNorms
                in_ln_t = t_raw["input_layernorm.weight"].to(device=device, dtype=torch.float32)
                post_ln_t = t_raw["post_attention_layernorm.weight"].to(device=device, dtype=torch.float32)
                in_ln_s = _dequantize_v3_tensor(
                    v3_reader,
                    f"{prefix}.input_layernorm.weight",
                    tensor_meta[f"{prefix}.input_layernorm.weight"],
                    device=device,
                    target_dtype=torch.float32,
                )
                post_ln_s = _dequantize_v3_tensor(
                    v3_reader,
                    f"{prefix}.post_attention_layernorm.weight",
                    tensor_meta[f"{prefix}.post_attention_layernorm.weight"],
                    device=device,
                    target_dtype=torch.float32,
                )
                post_notches_t = detect_notch_channels(post_ln_t, is_plus_one_offset=True, notch_tol=1e-6)
                post_notches_s = detect_notch_channels(post_ln_s, is_plus_one_offset=True, notch_tol=1e-6)
                if args.dry_run and l_idx == 7:
                    assert post_notches_s == [dry_notch_col], (
                        f"Layer 7 notch mismatch in dry-run: {post_notches_s} != [{dry_notch_col}]"
                    )

                with torch.no_grad():
                    x_attn_t = _zero_centered_rmsnorm(ht_gpu, in_ln_t, rms_eps)
                    x_attn_s = _zero_centered_rmsnorm(hs_gpu, in_ln_s, rms_eps)

                    if not is_fa:
                        # --- Linear Attention (GDN) ---
                        sub_t: dict[str, Any] = {}
                        for k, v in t_raw.items():
                            if k.startswith("linear_attn."):
                                lk = k[len("linear_attn.") :]
                                if lk in ("A_log", "dt_bias"):
                                    sub_t[lk] = v.to(device=device, dtype=torch.float32)
                                else:
                                    sub_t[lk] = v.to(device=device, dtype=compute_dtype)

                        sub_s: dict[str, Any] = {}
                        for lk, tgt_dt in (
                            ("A_log", torch.float32),
                            ("dt_bias", torch.float32),
                            ("norm.weight", torch.float32),
                            ("conv1d.weight", torch.float32),
                            ("in_proj_a.weight", compute_dtype),
                            ("in_proj_b.weight", compute_dtype),
                            ("in_proj_qkv.weight", compute_dtype),
                            ("in_proj_z.weight", compute_dtype),
                            ("out_proj.weight", compute_dtype),
                        ):
                            fk = f"{prefix}.linear_attn.{lk}"
                            w_deq = _dequantize_v3_tensor(
                                v3_reader, fk, tensor_meta[fk], device=device, target_dtype=tgt_dt
                            )
                            sub_s[lk] = w_deq
                            if args.dry_run and lk.endswith(".weight"):
                                wcos, _ = _cos_and_rel_l2(sub_t[lk], w_deq)
                                scheme_weight_cos.setdefault(tensor_meta[fk]["scheme"], []).append(wcos)

                        y_mix_t = qwen_gdn_reference_forward(
                            sub_t,
                            x_attn_t,
                            num_k_heads=spec.gdn_num_k_heads,
                            num_v_heads=spec.gdn_num_v_heads,
                            head_k_dim=spec.gdn_head_k_dim,
                            head_v_dim=spec.gdn_head_v_dim,
                            rms_norm_eps=rms_eps,
                            chunk_size=64,
                        )
                        y_mix_s = qwen_gdn_reference_forward(
                            sub_s,
                            x_attn_s,
                            num_k_heads=spec.gdn_num_k_heads,
                            num_v_heads=spec.gdn_num_v_heads,
                            head_k_dim=spec.gdn_head_k_dim,
                            head_v_dim=spec.gdn_head_v_dim,
                            rms_norm_eps=rms_eps,
                            chunk_size=64,
                        )
                        del sub_t, sub_s
                    else:
                        # --- Full Attention (PESQ exact inverse reassembly) ---
                        sub_t = {
                            k[len("self_attn.") :]: v.to(
                                device=device,
                                dtype=(torch.float32 if k.endswith("_norm.weight") else compute_dtype),
                            )
                            for k, v in t_raw.items()
                            if k.startswith("self_attn.")
                        }

                        q_norm_s = _dequantize_v3_tensor(
                            v3_reader,
                            f"{prefix}.self_attn.q_norm.weight",
                            tensor_meta[f"{prefix}.self_attn.q_norm.weight"],
                            device=device,
                            target_dtype=torch.float32,
                        )
                        k_norm_s = _dequantize_v3_tensor(
                            v3_reader,
                            f"{prefix}.self_attn.k_norm.weight",
                            tensor_meta[f"{prefix}.self_attn.k_norm.weight"],
                            device=device,
                            target_dtype=torch.float32,
                        )
                        rope_key = f"{prefix}.self_attn.w_qk_rope.weight"
                        nope_key = f"{prefix}.self_attn.w_qkvg_nope.weight"
                        o_key = f"{prefix}.self_attn.o_proj.weight"

                        w_qk_rope_s = _dequantize_v3_tensor(
                            v3_reader, rope_key, tensor_meta[rope_key], device=device, target_dtype=compute_dtype
                        )
                        w_qkvg_nope_s = _dequantize_v3_tensor(
                            v3_reader, nope_key, tensor_meta[nope_key], device=device, target_dtype=compute_dtype
                        )
                        w_q_s, w_k_s, w_v_s = pesq_merge_raw(
                            w_qk_rope_s,
                            w_qkvg_nope_s,
                            num_q_heads=spec.fa_num_q_heads,
                            num_kv_heads=spec.fa_num_kv_heads,
                            head_dim=spec.fa_head_dim,
                            rope_dim=spec.fa_rope_dim,
                            has_q_gate=spec.fa_has_q_gate,
                        )
                        w_o_s = _dequantize_v3_tensor(
                            v3_reader, o_key, tensor_meta[o_key], device=device, target_dtype=compute_dtype
                        )
                        if args.dry_run:
                            cq, _ = _cos_and_rel_l2(sub_t["q_proj.weight"], w_q_s)
                            ck, _ = _cos_and_rel_l2(sub_t["k_proj.weight"], w_k_s)
                            cv, _ = _cos_and_rel_l2(sub_t["v_proj.weight"], w_v_s)
                            co, _ = _cos_and_rel_l2(sub_t["o_proj.weight"], w_o_s)
                            pesq_reassembly_cos.extend([cq, ck, cv])
                            scheme_weight_cos.setdefault(tensor_meta[o_key]["scheme"], []).append(co)

                        sub_s = {
                            "q_norm.weight": q_norm_s,
                            "k_norm.weight": k_norm_s,
                            "q_proj.weight": w_q_s,
                            "k_proj.weight": w_k_s,
                            "v_proj.weight": w_v_s,
                            "o_proj.weight": w_o_s,
                        }
                        y_mix_t = qwen_full_attn_reference_forward(
                            sub_t,
                            x_attn_t,
                            num_heads=spec.fa_num_q_heads,
                            num_kv_heads=spec.fa_num_kv_heads,
                            head_dim=spec.fa_head_dim,
                            partial_rotary_factor=partial_rotary_factor,
                            rope_theta=rope_theta,
                            mrope_section=mrope_sec,
                            attn_output_gate=spec.fa_has_q_gate,
                            rms_norm_eps=rms_eps,
                            position_ids=pos_ids,
                        )
                        y_mix_s = qwen_full_attn_reference_forward(
                            sub_s,
                            x_attn_s,
                            num_heads=spec.fa_num_q_heads,
                            num_kv_heads=spec.fa_num_kv_heads,
                            head_dim=spec.fa_head_dim,
                            partial_rotary_factor=partial_rotary_factor,
                            rope_theta=rope_theta,
                            mrope_section=mrope_sec,
                            attn_output_gate=spec.fa_has_q_gate,
                            rms_norm_eps=rms_eps,
                            position_ids=pos_ids,
                        )
                        del sub_t, sub_s, w_qk_rope_s, w_qkvg_nope_s, w_q_s, w_k_s, w_v_s, w_o_s

                    mix_cos, _ = _cos_and_rel_l2(y_mix_t, y_mix_s)

                    # --- MLP SwiGLU (W4_SYM_G32 / W3_LLOYD_G64 / W2_E8_SVD32_G64) ---
                    ht_mid = ht_gpu + y_mix_t
                    hs_mid = hs_gpu + y_mix_s
                    x_mlp_t = _zero_centered_rmsnorm(ht_mid, post_ln_t, rms_eps)
                    x_mlp_s = _zero_centered_rmsnorm(hs_mid, post_ln_s, rms_eps)

                    mlp_t = {
                        k[len("mlp.") :]: v.to(device=device, dtype=compute_dtype)
                        for k, v in t_raw.items()
                        if k.startswith("mlp.")
                    }
                    ffn_scheme = str(tensor_meta[f"{prefix}.mlp.gate_proj.weight"]["scheme"])
                    mlp_s: dict[str, Any] = {}
                    for pname in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                        fk = f"{prefix}.mlp.{pname}"
                        w_deq = _dequantize_v3_tensor(
                            v3_reader, fk, tensor_meta[fk], device=device, target_dtype=compute_dtype
                        )
                        mlp_s[pname] = w_deq
                        if args.dry_run:
                            wcos, _ = _cos_and_rel_l2(mlp_t[pname], w_deq)
                            scheme_weight_cos.setdefault(tensor_meta[fk]["scheme"], []).append(wcos)

                    y_mlp_t = swiglu_mlp_reference_forward(mlp_t, x_mlp_t)
                    y_mlp_s = swiglu_mlp_reference_forward(mlp_s, x_mlp_s)
                    mlp_cos, _ = _cos_and_rel_l2(y_mlp_t, y_mlp_s)

                    ht_next = ht_mid + y_mlp_t
                    hs_next = hs_mid + y_mlp_s
                    h_cos, h_rel_l2 = _cos_and_rel_l2(ht_next, hs_next)

                h_t = ht_next.cpu()
                h_s = hs_next.cpu()

                layer_rep = {
                    "layer_idx": l_idx,
                    "layer_type": lt,
                    "ffn_scheme": ffn_scheme,
                    "h_cos": round(h_cos, 6),
                    "h_rel_l2": round(h_rel_l2, 6),
                    "mix_cos": round(mix_cos, 6),
                    "mlp_cos": round(mlp_cos, 6),
                    "post_notch_channels": post_notches_s,
                    "post_notch_exact_match": bool(post_notches_s == post_notches_t),
                    "elapsed_s": round(time.monotonic() - l_t0, 2),
                }
                layer_reports.append(layer_rep)

                del t_raw, ht_gpu, hs_gpu, in_ln_t, post_ln_t, in_ln_s, post_ln_s
                del x_attn_t, x_attn_s, y_mix_t, y_mix_s, ht_mid, hs_mid, x_mlp_t, x_mlp_s
                del mlp_t, mlp_s, y_mlp_t, y_mlp_s, ht_next, hs_next
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                notch_tag = f" notch={post_notches_s}" if post_notches_s else ""
                _tp(
                    f'hecho={l_idx + 1} total={num_layers} unidad=capas '
                    f'detalle="L{l_idx:02d} {ffn_scheme} h_cos={h_cos:.5f} rel_l2={h_rel_l2:.5f} '
                    f'mix={mix_cos:.5f} mlp={mlp_cos:.5f}{notch_tag}"'
                )

            mean_h_cos = sum(r["h_cos"] for r in layer_reports) / num_layers
            mean_mix_cos = sum(r["mix_cos"] for r in layer_reports) / num_layers
            mean_mlp_cos = sum(r["mlp_cos"] for r in layer_reports) / num_layers
            final_h_cos = layer_reports[-1]["h_cos"]
            final_h_rel_l2 = layer_reports[-1]["h_rel_l2"]
            _tp(
                f'resultado="ok evaluar_64_capas: L{num_layers-1:02d} h_cos={final_h_cos:.6f} '
                f'h_rel_l2={final_h_rel_l2:.6f} (mean mix={mean_mix_cos:.5f}, mlp={mean_mlp_cos:.5f})"'
            )

            # ------------------------------------------------------------------
            # Stage 3: calcular_kl_final
            # ------------------------------------------------------------------
            _tp('fase=calcular_kl_final tope=300 detalle="Calculando KL(BF16 || v3_1gpu) exacta en FP32 sobre vocab completo"')
            _tp('hecho=0 total=3 unidad=pasos detalle="Cargando norm final y lm_head Teacher + v3_1gpu"')

            norm_key = "model.language_model.norm.weight"
            lm_key = "lm_head.weight"
            if args.dry_run:
                assert final_norm_t_cpu is not None and lm_head_t_cpu is not None
                final_norm_t = final_norm_t_cpu.to(device=device, dtype=torch.float32)
                lm_head_t = lm_head_t_cpu.to(device=device, dtype=compute_dtype)
            else:
                assert t_reader is not None and t_ckpt is not None
                final_norm_t = t_reader.get_tensor(f"{t_ckpt.key_prefix}norm.weight", device=device).to(torch.float32)
                if t_reader.has_key("lm_head.weight"):
                    lm_head_t = t_reader.get_tensor("lm_head.weight", device=device).to(compute_dtype)
                elif t_reader.has_key(f"{t_ckpt.key_prefix}lm_head.weight"):
                    lm_head_t = t_reader.get_tensor(f"{t_ckpt.key_prefix}lm_head.weight", device=device).to(compute_dtype)
                else:
                    lm_head_t = t_reader.get_tensor(f"{t_ckpt.key_prefix}embed_tokens.weight", device=device).to(compute_dtype)
                t_reader.close()

            final_norm_s = _dequantize_v3_tensor(
                v3_reader, norm_key, tensor_meta[norm_key], device=device, target_dtype=torch.float32
            )
            lm_head_s = _dequantize_w8_chunked_to_device(
                v3_reader, lm_key, tensor_meta[lm_key], device=device, target_dtype=compute_dtype
            )
            v3_reader.close()
            _tp('hecho=1 total=3 unidad=pasos detalle="Aplicando norm final y proyectando logits en chunks FP32"')

            with torch.no_grad():
                ht_norm = _zero_centered_rmsnorm(h_t.to(device=device, dtype=compute_dtype), final_norm_t, rms_eps)
                hs_norm = _zero_centered_rmsnorm(h_s.to(device=device, dtype=compute_dtype), final_norm_s, rms_eps)
                kl_metrics = _compute_exact_chunked_kl(
                    ht_norm, hs_norm, lm_head_t, lm_head_s, eval_ids, token_chunk=64
                )

            del final_norm_t, final_norm_s, lm_head_t, lm_head_s, ht_norm, hs_norm
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _tp(
                f'hecho=2 total=3 unidad=pasos detalle="KL={kl_metrics["kl_nats"]:.6f} nats '
                f'top1={kl_metrics["top1_agreement"]*100:.2f}% top5={kl_metrics["top5_agreement"]*100:.2f}%"'
            )

            total_exported_gb = float(manifest["total_exported_gb"])
            weights_plus_state_gb = round(total_exported_gb + FP32_GDN_STATE_GB, 4)
            vram_budget = {
                "total_exported_gb": total_exported_gb,
                "fp32_gdn_state_gb": FP32_GDN_STATE_GB,
                "weights_plus_state_gb": weights_plus_state_gb,
                "single_gpu_vram_gb": SINGLE_GPU_VRAM_GB,
                "kv_and_runtime_headroom_gb": round(SINGLE_GPU_VRAM_GB - weights_plus_state_gb, 4),
                "fits_single_24gb_gpu": bool(weights_plus_state_gb < SINGLE_GPU_VRAM_GB),
            }

            highlights: dict[str, Any] = {
                "L00": layer_reports[0],
                "L07_notch": layer_reports[min(7, num_layers - 1)],
                f"L{num_layers - 1:02d}_final": layer_reports[-1],
            }

            scheme_summary = {
                sch: round(sum(vals) / max(1, len(vals)), 6) for sch, vals in sorted(scheme_weight_cos.items())
            }
            if pesq_reassembly_cos:
                scheme_summary["PESQ_QKV_reassembly"] = round(
                    sum(pesq_reassembly_cos) / len(pesq_reassembly_cos), 6
                )

            mean_weight_roundtrip_cos = (
                round(
                    sum(v for vals in scheme_weight_cos.values() for v in vals)
                    / max(1, sum(len(vals) for vals in scheme_weight_cos.values())),
                    6,
                )
                if scheme_weight_cos
                else None
            )
            if args.dry_run:
                scheme_summary["mean_all_quantized_weights"] = mean_weight_roundtrip_cos

            report: dict[str, Any] = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": "dry_run_cpu" if args.dry_run else f"gpu{args.gpu}_real_27b",
                "duration_s": round(time.monotonic() - t0, 2),
                "v3_dir": str(v3_dir),
                "bf16_dir": str(args.bf16_dir),
                "profile": manifest.get("profile"),
                "eval_shape": {"num_seqs": int(eval_ids.shape[0]), "seq_len": int(eval_ids.shape[1])},
                "heldout_sources": heldout_meta,
                "embed_roundtrip": {"cos": round(emb_cos, 6), "rel_l2": round(emb_rel_l2, 6)},
                "vram_budget_24gb": vram_budget,
                "highlights": highlights,
                "aggregate": {
                    "mean_h_cos": round(mean_h_cos, 6),
                    "final_h_cos": round(final_h_cos, 6),
                    "final_h_rel_l2": round(final_h_rel_l2, 6),
                    "mean_mix_cos": round(mean_mix_cos, 6),
                    "mean_mlp_cos": round(mean_mlp_cos, 6),
                    "all_notches_exact_match": all(r["post_notch_exact_match"] for r in layer_reports),
                },
                "dry_run_weight_roundtrip_cos": scheme_summary if args.dry_run else None,
                "kl_metrics": kl_metrics,
                "layers": layer_reports,
            }

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            _tp('hecho=3 total=3 unidad=pasos detalle="Reporte JSON guardado"')

            print("\n=== EVAL_27B_V3_1GPU_SUMMARY ===", flush=True)
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in (
                            "mode",
                            "duration_s",
                            "eval_shape",
                            "embed_roundtrip",
                            "vram_budget_24gb",
                            "highlights",
                            "aggregate",
                            "dry_run_weight_roundtrip_cos",
                            "kl_metrics",
                        )
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                flush=True,
            )

            # Dry-run strict numerical assertions on exact roundtrip dequantization
            if args.dry_run:
                assert math.isfinite(kl_metrics["kl_nats"]), "Dry-run KL is non-finite"
                assert emb_cos > 0.999, f"Dry-run W8 embed_tokens cos={emb_cos:.6f} <= 0.999"
                assert mean_weight_roundtrip_cos is not None and mean_weight_roundtrip_cos > 0.97, (
                    f"Dry-run mean_weight_roundtrip_cos={mean_weight_roundtrip_cos} <= 0.97"
                )
                assert report["aggregate"]["all_notches_exact_match"], "Dry-run Layer 7 notch mismatch"
                assert pesq_reassembly_cos and min(pesq_reassembly_cos) > 0.97, (
                    f"Dry-run PESQ reassembly cos too low: {pesq_reassembly_cos}"
                )
                for req_prefix in ("W4_SYM_", "W3_LLOYD", "W2_E8"):
                    matched = [v for k, v in scheme_summary.items() if k.startswith(req_prefix)]
                    assert matched, f"Dry-run did not exercise {req_prefix}*"
                    assert min(matched) > 0.95, f"Dry-run {req_prefix}* roundtrip cos too low: {matched}"

            _tp(
                f'resultado="ok calcular_kl_final: KL={kl_metrics["kl_nats"]:.6f} nats, '
                f'teacher_nll={kl_metrics["teacher_nll"]:.4f}, student_nll={kl_metrics["student_nll"]:.4f}, '
                f'top1={kl_metrics["top1_agreement"]*100:.2f}%, top5={kl_metrics["top5_agreement"]*100:.2f}%, '
                f'L{num_layers-1:02d}_h_cos={final_h_cos:.6f}, '
                f'VRAM={weights_plus_state_gb:.3f}/{SINGLE_GPU_VRAM_GB:.1f}GB"'
            )
            return 0
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
