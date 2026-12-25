#!/usr/bin/env python3
"""GPU-1 accelerated streaming ``idiotSavant v3 Solitonico`` quantizer for Qwen3.8-27B (~12.8 GB).

Streams all 64 layers of ``Qwen3.8-27B`` BF16 one layer at a time on GPU 1 under
``sysguard.CandadoGPU(gpu_id=1, ...)`` (never touching GPU 0) using real multi-regime
``calib_v3`` activations (``outputs/calib_v3_27b.jsonl``):

- **Zone 1 (FP32 / FP16 / W8)**:
  - LayerNorms, ``A_log``, ``dt_bias``, ``conv1d``, ``q_norm``, ``k_norm`` in ``FP32``.
  - GDN ``in_proj_a`` / ``in_proj_b`` in ``W16_FP16`` (``single_gpu_equilibrado``) with
    **3-step scalar Newton FP32 ``dt_bias`` drift zeroing** (``max|drift| < 1e-6``).
  - Full-Attention **PESQ RoPE W8 splitter**: ``w_qk_rope`` (``[1792, 5120]``) in ``W8_SYM_PC``.
  - Explicit **Layer 7 ``g[3994]==0`` RMSNorm notch protection** via pre-weight ``H_n`` rule.
- **Zone 2 (RA-GPTQ W4)**:
  - Lyapunov residence-time weighted ``RA-GPTQ`` (``O(T*H_v)`` ``omega_t``) on GDN transport
    projections and Full-Attention ``w_qkvg_nope`` / ``o_proj`` (``L63`` reinforced to ``W8_SYM_PC``),
    bit-packed 2x4-bit into ``uint8``.
- **Zone 3 (Mixed-Precision FFN SwiGLU)**:
  - 4 boundary FFNs (``{0, 1, 62, 63}``): ``W4_SYM_G32`` RA-GPTQ (bit-packed).
  - 30 mid/exterior FFNs: ``W3_LLOYD_G64`` optimal Gaussian 3-bit (bit-packed 8x3b -> 3B, 3.25 bpw).
  - 30 deep GDN FFNs: ``W2_E8_SVD32_G64`` Bound-State Top-32 SVD FP16 + Hadamard E8P 2-bit (2.38 bpw).
- **Zone 4 (Vocab)**:
  - ``embed_tokens`` & ``lm_head`` in ``W8_SYM_PC`` (``single_gpu_equilibrado``).

Produces a self-contained ~12.85 GB checkpoint with sharded ``.safetensors``,
``model.safetensors.index.json``, ``quant_v3_manifest.json``, ``config.json``, and tokenizer files.

Supports ``--dry-run`` (100% CPU, zero GPU access, scaled 8-layer hybrid checkpoint with
synthetic Layer 7 notch channel exercising every quantization path + lossless unpack checks).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_SRC_27B = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
DEFAULT_OUT_DIR = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_QUANT_V3_OUT",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_soliton_v3_1gpu",
    )
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cuantizador streaming GPU-1 idiotSavant v3 Solitonico para Qwen3.8-27B (~12.8 GB)."
    )
    p.add_argument(
        "--profile",
        type=str,
        default="single_gpu_equilibrado",
        choices=("single_gpu_equilibrado", "tp2_w4a8_soliton", "single_gpu_ultracompacto"),
        help="Perfil de cuantizacion v3 (default: single_gpu_equilibrado ~12.85 GB).",
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_SRC_27B,
        help="Directorio del checkpoint Qwen3.8-27B BF16 fuente.",
    )
    p.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help=f"Directorio de salida (default: {DEFAULT_OUT_DIR}, o temp en --dry-run).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help=f"Corpus estratificado calib_v3 JSONL (default: {DEFAULT_CALIB_JSONL}).",
    )
    p.add_argument(
        "--calib-seqs",
        type=int,
        default=8,
        help="Numero de secuencias estratificadas de calibracion (default: 8).",
    )
    p.add_argument(
        "--calib-seq-len",
        type=int,
        default=512,
        help="Longitud por secuencia de calibracion (default: 512 -> 4096 tokens).",
    )
    p.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.0,
        help="Tamano maximo por shard .safetensors en GB decimales (default: 4.0).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista (default: 42).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Verificacion 100% CPU en modelo hibrido sintetico de 8 capas (incluye notch L7).",
    )
    return p.parse_args(argv)


def _load_stratified_calib_texts(
    jsonl_path: pathlib.Path,
    num_seqs: int,
) -> list[str]:
    """Load stratified multi-regime texts (50% code / 30% think / 20% spatial) from ``calib_v3`` JSONL."""
    if not jsonl_path.is_file():
        return []
    by_regime: dict[str, list[str]] = {"agentic_code": [], "long_think": [], "multimodal_spatial": []}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            reg = str(rec.get("regime", "agentic_code"))
            txt = str(rec.get("text", ""))
            if txt:
                by_regime.setdefault(reg, []).append(txt)

    # Exact largest-remainder stratification matching 50/30/20
    n_code = max(1, round(num_seqs * 0.50))
    n_think = max(1, round(num_seqs * 0.30))
    n_spatial = max(0, num_seqs - n_code - n_think)
    if num_seqs >= 3 and n_spatial == 0:
        n_code = max(1, n_code - 1)
        n_spatial = 1

    out: list[str] = []
    for reg, want in (("agentic_code", n_code), ("long_think", n_think), ("multimodal_spatial", n_spatial)):
        pool = by_regime.get(reg, [])
        if pool:
            for i in range(want):
                out.append(pool[i % len(pool)])
    return out[:num_seqs]


def _quant_w8_sym_pc(w: Any, device: Any) -> tuple[Any, Any, Any]:
    """Symmetric per-channel W8 quantization on ``device`` returning ``(q_i8_cpu, s_fp16_cpu, deq_dev)``."""
    import torch

    wf = w.to(device=device, dtype=torch.float32)
    max_abs = wf.abs().amax(dim=1)
    scale = torch.clamp(max_abs / 127.0, min=1e-12).to(torch.float16)
    s32 = scale.float().unsqueeze(1)
    q = torch.clamp(torch.round(wf / s32), -127.0, 127.0).to(torch.int8)
    deq = q.float() * s32
    return q.cpu().contiguous(), scale.cpu().contiguous(), deq


def _quant_w8_sym_pc_chunked(w: Any, device: Any, chunk_rows: int = 32768) -> tuple[Any, Any]:
    """Memory-bounded per-channel W8 quantization for giant vocab matrices ``[248320, 5120]``."""
    import torch

    out_f, in_f = w.shape
    q_out = torch.empty((out_f, in_f), dtype=torch.int8, device="cpu")
    s_out = torch.empty((out_f,), dtype=torch.float16, device="cpu")
    for r0 in range(0, out_f, chunk_rows):
        r1 = min(r0 + chunk_rows, out_f)
        chunk = w[r0:r1].to(device=device, dtype=torch.float32)
        max_abs = chunk.abs().amax(dim=1)
        scale = torch.clamp(max_abs / 127.0, min=1e-12).to(torch.float16)
        q = torch.clamp(torch.round(chunk / scale.float().unsqueeze(1)), -127.0, 127.0).to(torch.int8)
        q_out[r0:r1] = q.cpu()
        s_out[r0:r1] = scale.cpu()
    return q_out.contiguous(), s_out.contiguous()


def _unit_rmsnorm(x: Any, eps: float) -> Any:
    """Pre-weight unit-normalized RMSNorm activation ``n = x / sqrt(mean(x^2) + eps)``."""
    import torch

    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class _StreamingShardWriter:
    """Streams quantized tensors into bounded-size ``.safetensors`` shards."""

    def __init__(self, out_dir: pathlib.Path, max_shard_bytes: int, profile: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self.profile = profile
        self._buf: dict[str, Any] = {}
        self._buf_bytes = 0
        self.shards: list[str] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0
        self.total_tensors = 0

    def add(self, tensors: dict[str, Any]) -> None:
        for k, v in tensors.items():
            t = v.detach().cpu().contiguous()
            nb = t.numel() * t.element_size()
            if self._buf and (self._buf_bytes + nb > self.max_shard_bytes):
                self.flush()
            self._buf[k] = t
            self._buf_bytes += nb
            self.total_bytes += nb
            self.total_tensors += 1

    def flush(self) -> None:
        from safetensors.torch import save_file

        if not self._buf:
            return
        idx = len(self.shards) + 1
        fname = f"model-{idx:05d}.safetensors"
        save_file(
            self._buf,
            str(self.out_dir / fname),
            metadata={"format": "pt", "profile": self.profile, "quantizer": "idiotSavant_v3_solitonico"},
        )
        for k in self._buf:
            self.weight_map[k] = fname
        self.shards.append(fname)
        self._buf = {}
        self._buf_bytes = 0


def _build_dryrun_layer(
    layer_idx: int,
    spec: Any,
    seed: int,
    notch_col: int,
) -> dict[str, Any]:
    """Synthetic 8-layer hybrid checkpoint block including exact Layer 7 ``g[notch]==0``."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 131)
    d = spec.hidden_size
    d_ff = spec.intermediate_size

    def _rn(shape: tuple[int, ...], scale: float = 0.04) -> Any:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

    post_ln = torch.zeros((d,), dtype=torch.float32)
    if layer_idx == 7:
        # Exact RMSNorm_{+1} notch: 1.0 + (-1.0) == 0.0 (mirrors Qwen3.8-27B L7 channel #3994!)
        post_ln[notch_col] = -1.0

    blk: dict[str, Any] = {
        "input_layernorm.weight": torch.zeros((d,), dtype=torch.float32),
        "post_attention_layernorm.weight": post_ln,
        "mlp.gate_proj.weight": _rn((d_ff, d)),
        "mlp.up_proj.weight": _rn((d_ff, d)),
        "mlp.down_proj.weight": _rn((d, d_ff)),
    }
    if spec.is_full_attn(layer_idx):
        blk.update(
            {
                "self_attn.q_norm.weight": torch.zeros((spec.fa_head_dim,), dtype=torch.float32),
                "self_attn.k_norm.weight": torch.zeros((spec.fa_head_dim,), dtype=torch.float32),
                "self_attn.q_proj.weight": _rn((spec.fa_q_proj_out, d)),
                "self_attn.k_proj.weight": _rn((spec.fa_kv_proj_out, d)),
                "self_attn.v_proj.weight": _rn((spec.fa_kv_proj_out, d)),
                "self_attn.o_proj.weight": _rn((d, spec.fa_num_q_heads * spec.fa_head_dim)),
            }
        )
    else:
        blk.update(
            {
                "linear_attn.A_log": torch.linspace(-4.0, -0.5, spec.gdn_num_v_heads, dtype=torch.float32),
                "linear_attn.dt_bias": torch.linspace(-1.5, 0.5, spec.gdn_num_v_heads, dtype=torch.float32),
                "linear_attn.norm.weight": torch.ones((spec.gdn_head_v_dim,), dtype=torch.float32),
                "linear_attn.conv1d.weight": _rn((spec.gdn_qkv_dim, 1, spec.gdn_conv_kernel), scale=0.25),
                "linear_attn.in_proj_a.weight": _rn((spec.gdn_num_v_heads, d), scale=0.06),
                "linear_attn.in_proj_b.weight": _rn((spec.gdn_num_v_heads, d), scale=0.06),
                "linear_attn.in_proj_qkv.weight": _rn((spec.gdn_qkv_dim, d), scale=0.04),
                "linear_attn.in_proj_z.weight": _rn((spec.gdn_v_dim, d), scale=0.04),
                "linear_attn.out_proj.weight": _rn((d, spec.gdn_v_dim), scale=0.04),
            }
        )
    return blk


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    # Pin GPU BEFORE importing torch (NEVER touch GPU 0!)
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    t0 = time.monotonic()
    _tp("pasos=verificar_salud_y_calib,cuantizar_embeddings,cuantizar_capas,finalizar_artefactos")

    # ------------------------------------------------------------------
    # Stage 1: verificar_salud_y_calib
    # ------------------------------------------------------------------
    _tp('fase=verificar_salud_y_calib tope=180 detalle="Chequeando sysguard y cargando calib_v3"')
    _tp('hecho=0 total=3 unidad=pasos detalle="Consultando sysguard"')
    if args.dry_run:
        ok, msg = sysguard.verificar_salud(min_disk_gb=2.0, min_ram_gb=2.0, gpu_id=None)
    else:
        ok, msg = sysguard.verificar_salud(
            min_disk_gb=70.0,
            min_ram_gb=12.0,
            gpu_id=1,
            min_vram_gb=14.0,
        )
    if not ok:
        _tp(f'resultado="MAL verificar_salud_y_calib: {msg}"')
        return 1
    if not args.dry_run and not (args.model_dir / "config.json").is_file():
        _tp(f'resultado="MAL verificar_salud_y_calib: falta {args.model_dir}/config.json"')
        return 1
    _tp(f'hecho=1 total=3 unidad=pasos detalle="{msg}"')

    lock_ctx = (
        nullcontext()
        if args.dry_run
        else sysguard.CandadoGPU(
            gpu_id=1,
            nombre="soliton_quant_27b_v3",
            min_vram_gb=14.0,
            min_ram_gb=12.0,
            min_disk_gb=70.0,
        )
    )

    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    if args.output_dir is not None:
        out_dir = args.output_dir
    elif args.dry_run:
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="soliton_quant_v3_dryrun_")
        out_dir = pathlib.Path(tmp_dir_obj.name)
    else:
        out_dir = DEFAULT_OUT_DIR

    try:
        with lock_ctx:
            import torch  # noqa: PLC0415
            import torch.nn.functional as F  # noqa: PLC0415

            from soliton_transmute.config import inspect_qwen_checkpoint  # noqa: PLC0415
            from soliton_transmute.operators.solitonic_gdn import (  # noqa: PLC0415
                causal_depthwise_conv1d,
                inverse_free_bbp_wy_chunk_rule,
                l2norm,
            )
            from soliton_transmute.operators.trans_mla import (  # noqa: PLC0415
                apply_partial_rotary_pos_emb,
                compute_partial_mrope_cos_sin,
            )
            from soliton_transmute.quant_v3.e8_svd import (  # noqa: PLC0415
                pack_symmetric_int4,
                pack_uint3,
                pesq_split_raw,
                quantize_bound_state_e8_svd,
                quantize_lloyd_max_3bit,
                unpack_symmetric_int4,
                unpack_uint3,
            )
            from soliton_transmute.quant_v3.exporter_v3 import (  # noqa: PLC0415
                Qwen38ArchSpec,
                build_quant_plan,
                estimate_profile_budget,
            )
            from soliton_transmute.quant_v3.ra_gptq import (  # noqa: PLC0415
                build_lyapunov_hessian,
                compute_lyapunov_weights,
                detect_notch_channels,
                ra_gptq_quantize,
                zero_dt_bias_drift,
            )
            from soliton_transmute.transmuter import (  # noqa: PLC0415
                DEFAULT_CALIB_TEXTS,
                StreamingShardReader,
                _copy_tokenizer_and_aux_files,
                tokenize_calibration_texts,
            )

            device = torch.device("cpu" if args.dry_run else "cuda:0")  # cuda:0 == physical GPU 1
            compute_dtype = torch.float32 if args.dry_run else torch.bfloat16

            calib_texts = _load_stratified_calib_texts(args.calib_jsonl, args.calib_seqs)
            if not calib_texts:
                calib_texts = list(DEFAULT_CALIB_TEXTS[: args.calib_seqs])
            _tp(f'hecho=2 total=3 unidad=pasos detalle="Corpus calib_v3 cargado ({len(calib_texts)} secuencias)"')

            dry_notch_col = 37
            if args.dry_run:
                # 8 layers (6 GDN + 2 Full-Attn, L7 = full_attention with exact g[37]==0 notch!)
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
                calib_seqs = 2
                calib_seq_len = 64
                rope_theta = 10000000.0
                mrope_sec = [2, 1, 1]
                rms_eps = 1e-6
                ckpt = None
                reader = None
                gen_e = torch.Generator().manual_seed(args.seed)
                embed_w = torch.randn((spec.vocab_size, spec.hidden_size), generator=gen_e) * 0.1
                lm_head_w = torch.randn((spec.vocab_size, spec.hidden_size), generator=gen_e) * 0.1
                final_norm_w = torch.zeros((spec.hidden_size,), dtype=torch.float32)
                calib_ids = torch.randint(0, spec.vocab_size, (calib_seqs, calib_seq_len), generator=gen_e)
                base_cfg_dict: dict[str, Any] = {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "text_config": {
                        "hidden_size": spec.hidden_size,
                        "intermediate_size": spec.intermediate_size,
                        "num_hidden_layers": spec.num_layers,
                        "vocab_size": spec.vocab_size,
                    },
                }
            else:
                ckpt = inspect_qwen_checkpoint(args.model_dir)
                fa_layers = ckpt.full_attention_layers
                fa_interval = (fa_layers[0] + 1) if fa_layers else 4
                spec = Qwen38ArchSpec(
                    num_layers=ckpt.num_hidden_layers,
                    full_attention_interval=fa_interval,
                    hidden_size=ckpt.hidden_size,
                    intermediate_size=ckpt.intermediate_size,
                    vocab_size=ckpt.vocab_size,
                    gdn_num_k_heads=ckpt.linear_num_key_heads,
                    gdn_num_v_heads=ckpt.linear_num_value_heads,
                    gdn_head_k_dim=ckpt.linear_key_head_dim,
                    gdn_head_v_dim=ckpt.linear_value_head_dim,
                    gdn_conv_kernel=ckpt.linear_conv_kernel_dim,
                    fa_num_q_heads=ckpt.num_attention_heads,
                    fa_num_kv_heads=ckpt.num_key_value_heads,
                    fa_head_dim=ckpt.head_dim,
                    fa_rope_dim=ckpt.rotary_dim,
                    fa_has_q_gate=ckpt.attn_output_gate,
                )
                calib_seqs = args.calib_seqs
                calib_seq_len = args.calib_seq_len
                rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
                mrope_sec = ckpt.rope_parameters.get("mrope_section")
                rms_eps = ckpt.rms_norm_eps
                calib_ids = tokenize_calibration_texts(
                    args.model_dir,
                    calib_texts,
                    seq_len=calib_seq_len,
                    max_seqs=calib_seqs,
                    vocab_size=ckpt.vocab_size,
                )
                reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
                embed_w = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device="cpu")
                lm_head_w = reader.get_tensor("lm_head.weight", device="cpu")
                final_norm_w = reader.get_tensor(f"{ckpt.key_prefix}norm.weight", device="cpu")
                base_cfg_dict = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))

            plan = build_quant_plan(args.profile, spec, vocab_size=spec.vocab_size, include_vision=False, include_mtp=False)
            plan_map = {item.name: item for item in plan}
            budget = estimate_profile_budget(
                args.profile, spec, vocab_size=spec.vocab_size, include_vision=False, include_mtp=False
            )

            _tp('hecho=3 total=3 unidad=pasos detalle="Plan v3 construido"')
            _tp(
                f'resultado="ok verificar_salud_y_calib: perfil={args.profile} '
                f'L={spec.num_layers} budget={budget.total_gb:.3f}GB ({budget.effective_bpw:.3f}bpw) '
                f'calib={calib_seqs}x{calib_seq_len}"'
            )

            # ------------------------------------------------------------------
            # Stage 2: cuantizar_embeddings (Zone 4 + Zone 1 final norm)
            # ------------------------------------------------------------------
            max_shard_bytes = int(args.max_shard_gb * 1e9)
            writer = _StreamingShardWriter(out_dir, max_shard_bytes=max_shard_bytes, profile=args.profile)
            tensor_metadata: dict[str, dict[str, Any]] = {}

            _tp('fase=cuantizar_embeddings tope=300 detalle="Cuantizando embed_tokens, lm_head y norm final"')
            _tp('hecho=0 total=3 unidad=tensores detalle="Extrayendo activaciones iniciales"')

            with torch.no_grad():
                h_cur = F.embedding(calib_ids, embed_w).to(compute_dtype)

            embed_scheme = plan_map["model.language_model.embed_tokens.weight"].scheme
            if embed_scheme == "BF16":
                writer.add({"model.language_model.embed_tokens.weight": embed_w.to(torch.bfloat16)})
                tensor_metadata["model.language_model.embed_tokens.weight"] = {"scheme": "BF16", "shape": list(embed_w.shape)}
            else:
                q_emb, s_emb = _quant_w8_sym_pc_chunked(embed_w, device=device)
                writer.add(
                    {
                        "model.language_model.embed_tokens.qweight": q_emb,
                        "model.language_model.embed_tokens.scales": s_emb,
                    }
                )
                tensor_metadata["model.language_model.embed_tokens.weight"] = {
                    "scheme": "W8_SYM_PC",
                    "bits": 8,
                    "shape": list(embed_w.shape),
                }
            del embed_w
            _tp('hecho=1 total=3 unidad=tensores detalle="embed_tokens cuantizado"')

            head_scheme = plan_map["lm_head.weight"].scheme
            if head_scheme == "BF16":
                writer.add({"lm_head.weight": lm_head_w.to(torch.bfloat16)})
                tensor_metadata["lm_head.weight"] = {"scheme": "BF16", "shape": list(lm_head_w.shape)}
            else:
                q_head, s_head = _quant_w8_sym_pc_chunked(lm_head_w, device=device)
                writer.add({"lm_head.qweight": q_head, "lm_head.scales": s_head})
                tensor_metadata["lm_head.weight"] = {
                    "scheme": "W8_SYM_PC",
                    "bits": 8,
                    "shape": list(lm_head_w.shape),
                }
            del lm_head_w
            _tp('hecho=2 total=3 unidad=tensores detalle="lm_head cuantizado"')

            writer.add({"model.language_model.norm.weight": final_norm_w.to(torch.float32)})
            tensor_metadata["model.language_model.norm.weight"] = {"scheme": "FP32", "shape": list(final_norm_w.shape)}
            del final_norm_w
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _tp('hecho=3 total=3 unidad=tensores detalle="Zone 4 + norm final listos"')
            _tp(
                f'resultado="ok cuantizar_embeddings: {writer.total_bytes / 1e9:.3f} GB acumulados"'
            )

            # ------------------------------------------------------------------
            # Stage 3: cuantizar_capas (streaming 1 layer at a time on GPU 1)
            # ------------------------------------------------------------------
            num_layers = spec.num_layers
            _tp(
                f'fase=cuantizar_capas tope=7200 detalle="Cuantizando {num_layers} capas en streaming ({args.profile})"'
            )
            _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Inicio streaming"')

            layer_summaries: list[dict[str, Any]] = []
            notch_layers_protected: list[dict[str, Any]] = []
            dt_bias_drifts: list[dict[str, Any]] = []
            e8_snrs: list[float] = []
            lloyd_snrs: list[float] = []
            ra_gptq_rel_errs: list[float] = []

            hk = spec.gdn_num_k_heads
            hv = spec.gdn_num_v_heads
            dk = spec.gdn_head_k_dim
            dv = spec.gdn_head_v_dim
            key_dim = hk * dk
            value_dim = hv * dv

            def _quantize_w4_ragptq_packed(
                full_name: str,
                weight: Any,
                hessian: Any,
                group_size: int,
                notch_chs: list[int] | None = None,
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                res = ra_gptq_quantize(
                    weight,
                    hessian,
                    bits=4,
                    group_size=group_size,
                    notch_channels=notch_chs,
                    device=device,
                )
                packed = pack_symmetric_int4(res.qweight.cpu())
                if args.dry_run:
                    assert torch.equal(unpack_symmetric_int4(packed), res.qweight.cpu()), "INT4 pack roundtrip mismatch"
                base = full_name[:-7] if full_name.endswith(".weight") else full_name
                ra_gptq_rel_errs.append(res.rel_frob_error)
                return (
                    {
                        f"{base}.qweight_packed": packed,
                        f"{base}.scales": res.scales.to(torch.float16).cpu().contiguous(),
                    },
                    {
                        "scheme": f"W4_SYM_G{res.group_size}",
                        "bits": 4,
                        "packed": "int4_2per_uint8",
                        "group_size": res.group_size,
                        "shape": list(weight.shape),
                        "ra_gptq": True,
                        "rel_frob_error": round(res.rel_frob_error, 6),
                        "notch_channels": list(res.notch_channels),
                    },
                )

            for l_idx in range(num_layers):
                l_t0 = time.monotonic()
                prefix = f"model.language_model.layers.{l_idx}"
                if args.dry_run:
                    raw = _build_dryrun_layer(l_idx, spec, args.seed, dry_notch_col)
                else:
                    assert reader is not None and ckpt is not None
                    raw = reader.load_layer_tensors(ckpt.layers_prefix, l_idx, device=device)

                h_gpu = h_cur.to(device=device, dtype=compute_dtype)
                in_ln_w = raw["input_layernorm.weight"].to(device=device, dtype=compute_dtype)
                post_ln_w = raw["post_attention_layernorm.weight"].to(device=device, dtype=compute_dtype)

                # Zone 1: LayerNorms always FP32
                writer.add(
                    {
                        f"{prefix}.input_layernorm.weight": in_ln_w.float(),
                        f"{prefix}.post_attention_layernorm.weight": post_ln_w.float(),
                    }
                )
                tensor_metadata[f"{prefix}.input_layernorm.weight"] = {"scheme": "FP32", "shape": list(in_ln_w.shape)}
                tensor_metadata[f"{prefix}.post_attention_layernorm.weight"] = {"scheme": "FP32", "shape": list(post_ln_w.shape)}

                layer_info: dict[str, Any] = {
                    "layer_idx": l_idx,
                    "layer_type": "full_attention" if spec.is_full_attn(l_idx) else "linear_attention",
                }

                with torch.no_grad():
                    # Pre-weight unit-normalized activation n_attn + post-weight x_attn
                    n_attn = _unit_rmsnorm(h_gpu, rms_eps)
                    x_attn = (n_attn * (1.0 + in_ln_w.float())).to(compute_dtype)

                    if not spec.is_full_attn(l_idx):
                        # ------------------ GDN Layer ------------------
                        w_qkv = raw["linear_attn.in_proj_qkv.weight"].to(device=device, dtype=compute_dtype)
                        w_z = raw["linear_attn.in_proj_z.weight"].to(device=device, dtype=compute_dtype)
                        w_b = raw["linear_attn.in_proj_b.weight"].to(device=device, dtype=compute_dtype)
                        w_a = raw["linear_attn.in_proj_a.weight"].to(device=device, dtype=compute_dtype)
                        w_conv = raw["linear_attn.conv1d.weight"].to(device=device, dtype=compute_dtype)
                        a_log = raw["linear_attn.A_log"].to(device=device, dtype=torch.float32)
                        dt_bias = raw["linear_attn.dt_bias"].to(device=device, dtype=torch.float32)
                        norm_w = raw["linear_attn.norm.weight"].to(device=device, dtype=compute_dtype)
                        w_out = raw["linear_attn.out_proj.weight"].to(device=device, dtype=compute_dtype)

                        # Reference BF16/FP32 GDN forward + exact Lyapunov weights omega_t
                        mixed_qkv = F.linear(x_attn, w_qkv).transpose(1, 2)
                        mixed_qkv = causal_depthwise_conv1d(mixed_qkv, w_conv, activation="silu").transpose(1, 2)
                        q_raw, k_raw, v_raw = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
                        q_4d = q_raw.reshape(calib_seqs, calib_seq_len, hk, dk)
                        k_4d = k_raw.reshape(calib_seqs, calib_seq_len, hk, dk)
                        v_4d = v_raw.reshape(calib_seqs, calib_seq_len, hv, dv)
                        if hk != hv:
                            rep = hv // hk
                            q_4d = q_4d.repeat_interleave(rep, dim=2)
                            k_4d = k_4d.repeat_interleave(rep, dim=2)
                        q_h = l2norm(q_4d.transpose(1, 2).float(), dim=-1, eps=1e-6) * (dk**-0.5)
                        k_h = l2norm(k_4d.transpose(1, 2).float(), dim=-1, eps=1e-6)
                        v_h = v_4d.transpose(1, 2).float()

                        a_bf16 = F.linear(x_attn, w_a).float()
                        b_bf16 = F.linear(x_attn, w_b).float()
                        g_bth = -a_log.exp() * F.softplus(a_bf16 + dt_bias)  # [B, T, H_v]
                        beta_bth = torch.sigmoid(b_bf16)  # [B, T, H_v]
                        g_bht = g_bth.transpose(1, 2).contiguous()
                        beta_bht = beta_bth.transpose(1, 2).contiguous()

                        core_out, _ = inverse_free_bbp_wy_chunk_rule(q_h, k_h, v_h, g_bht, beta_bht, chunk_size=64)
                        core_bthd = core_out.transpose(1, 2).to(compute_dtype)
                        z_bthd = F.linear(x_attn, w_z).reshape(calib_seqs, calib_seq_len, hv, dv)
                        xf_g = core_bthd.reshape(-1, dv).float()
                        xn_g = norm_w * (xf_g * torch.rsqrt(xf_g.pow(2).mean(dim=-1, keepdim=True) + rms_eps)).to(compute_dtype)
                        x_out = (xn_g * F.silu(z_bthd.reshape(-1, dv).float())).to(compute_dtype).reshape(calib_seqs, calib_seq_len, value_dim)
                        y_mix = F.linear(x_out, w_out)

                        # Compute exact O(T * H_v) Lyapunov weights omega_t per sequence
                        omega_list = []
                        alpha_bth = torch.exp(g_bth)
                        q_bthd = q_h.transpose(1, 2)  # [B, T, H_v, d_k]
                        for b_i in range(calib_seqs):
                            om_i = compute_lyapunov_weights(
                                alpha_bth[b_i], beta_bth[b_i], q_bthd[b_i], normalize=True, dtype=torch.float32
                            )
                            omega_list.append(om_i)
                        omega_flat = torch.cat(omega_list, dim=0)  # [B*T]

                        # Zone 1: in_proj_a/b (W16_FP16 or W8_SYM_PC) + Newton dt_bias zeroing
                        ab_scheme = plan_map[f"{prefix}.linear_attn.in_proj_a.weight"].scheme
                        if ab_scheme == "W8_SYM_PC":
                            qa, sa, w_a_deq = _quant_w8_sym_pc(w_a, device=device)
                            qb, sb, _ = _quant_w8_sym_pc(w_b, device=device)
                            writer.add(
                                {
                                    f"{prefix}.linear_attn.in_proj_a.qweight": qa,
                                    f"{prefix}.linear_attn.in_proj_a.scales": sa,
                                    f"{prefix}.linear_attn.in_proj_b.qweight": qb,
                                    f"{prefix}.linear_attn.in_proj_b.scales": sb,
                                }
                            )
                            tensor_metadata[f"{prefix}.linear_attn.in_proj_a.weight"] = {"scheme": "W8_SYM_PC", "shape": list(w_a.shape)}
                            tensor_metadata[f"{prefix}.linear_attn.in_proj_b.weight"] = {"scheme": "W8_SYM_PC", "shape": list(w_b.shape)}
                        else:
                            w_a_fp16 = w_a.to(torch.float16)
                            w_b_fp16 = w_b.to(torch.float16)
                            w_a_deq = w_a_fp16.float()
                            writer.add(
                                {
                                    f"{prefix}.linear_attn.in_proj_a.weight": w_a_fp16,
                                    f"{prefix}.linear_attn.in_proj_b.weight": w_b_fp16,
                                }
                            )
                            tensor_metadata[f"{prefix}.linear_attn.in_proj_a.weight"] = {"scheme": "W16_FP16", "shape": list(w_a.shape)}
                            tensor_metadata[f"{prefix}.linear_attn.in_proj_b.weight"] = {"scheme": "W16_FP16", "shape": list(w_b.shape)}

                        a_quant = F.linear(x_attn.float(), w_a_deq.float())
                        dt_cal = zero_dt_bias_drift(a_quant, g_bth, a_log, dt_bias, num_steps=3, device=device)
                        dt_bias_drifts.append(
                            {
                                "layer_idx": l_idx,
                                "init_max_abs_drift": float(dt_cal.initial_mean_drift.abs().max().item()),
                                "final_max_abs_drift": dt_cal.max_abs_drift,
                            }
                        )
                        layer_info["dt_bias_final_max_drift"] = dt_cal.max_abs_drift

                        writer.add(
                            {
                                f"{prefix}.linear_attn.A_log": a_log,
                                f"{prefix}.linear_attn.dt_bias": dt_cal.dt_bias_new,
                                f"{prefix}.linear_attn.norm.weight": norm_w.float(),
                                f"{prefix}.linear_attn.conv1d.weight": w_conv.float(),
                            }
                        )
                        for k_z1, t_z1 in (
                            ("A_log", a_log),
                            ("dt_bias", dt_cal.dt_bias_new),
                            ("norm.weight", norm_w),
                            ("conv1d.weight", w_conv),
                        ):
                            tensor_metadata[f"{prefix}.linear_attn.{k_z1}"] = {"scheme": "FP32", "shape": list(t_z1.shape)}

                        # Zone 2: Lyapunov-weighted RA-GPTQ on in_proj_qkv, in_proj_z, out_proj
                        h_attn, meta_h_attn = build_lyapunov_hessian(
                            x_attn,
                            omega_flat,
                            layer_idx=l_idx,
                            rmsnorm_weight=in_ln_w,
                            pre_weight_n=n_attn,
                            is_plus_one_offset=True,
                            notch_tol=1e-6,
                            device=device,
                        )
                        h_out, _ = build_lyapunov_hessian(x_out, omega_flat, device=device)
                        in_notches = list(meta_h_attn["notch_channels"])  # type: ignore[arg-type]

                        for proj_name, proj_w, proj_h, proj_notch in (
                            ("in_proj_qkv.weight", w_qkv, h_attn, in_notches),
                            ("in_proj_z.weight", w_z, h_attn, in_notches),
                            ("out_proj.weight", w_out, h_out, []),
                        ):
                            full_k = f"{prefix}.linear_attn.{proj_name}"
                            sch = plan_map[full_k].scheme
                            if sch == "W3_LLOYD_G64":
                                rl = quantize_lloyd_max_3bit(proj_w, group_size=min(64, proj_w.shape[1]), device=device)
                                packed3 = pack_uint3(rl.qcodes.cpu())
                                base = full_k[:-7]
                                writer.add({f"{base}.qcodes_packed": packed3, f"{base}.scales": rl.scales.cpu()})
                                tensor_metadata[full_k] = {
                                    "scheme": sch,
                                    "bits": 3,
                                    "packed": "uint3_8in3bytes",
                                    "snr_db": round(rl.snr_db, 3),
                                    "shape": list(proj_w.shape),
                                }
                            else:
                                gs = int(sch.split("_G")[1]) if "_G" in sch else 64
                                td, tm = _quantize_w4_ragptq_packed(full_k, proj_w, proj_h, gs, proj_notch)
                                writer.add(td)
                                tensor_metadata[full_k] = tm

                        del w_qkv, w_z, w_b, w_a, w_conv, a_log, dt_bias, norm_w, w_out
                        del mixed_qkv, q_h, k_h, v_h, core_out, z_bthd, x_out, h_attn, h_out, omega_flat
                        det_mix = f"GDN dt_drift={dt_cal.max_abs_drift:.1e}"
                    else:
                        # ------------------ Full-Attention Layer (PESQ) ------------------
                        w_q = raw["self_attn.q_proj.weight"].to(device=device, dtype=compute_dtype)
                        w_k = raw["self_attn.k_proj.weight"].to(device=device, dtype=compute_dtype)
                        w_v = raw["self_attn.v_proj.weight"].to(device=device, dtype=compute_dtype)
                        w_o = raw["self_attn.o_proj.weight"].to(device=device, dtype=compute_dtype)
                        q_norm_w = raw["self_attn.q_norm.weight"].to(device=device, dtype=compute_dtype)
                        k_norm_w = raw["self_attn.k_norm.weight"].to(device=device, dtype=compute_dtype)

                        # Reference Full-Attention SDPA forward to obtain y_mix & x_o
                        q_out = F.linear(x_attn, w_q)
                        if spec.fa_has_q_gate:
                            q_raw, gate = torch.chunk(
                                q_out.view(calib_seqs, calib_seq_len, spec.fa_num_q_heads, spec.fa_head_dim * 2),
                                2,
                                dim=-1,
                            )
                            gate = gate.reshape(calib_seqs, calib_seq_len, spec.fa_num_q_heads * spec.fa_head_dim)
                        else:
                            q_raw = q_out.view(calib_seqs, calib_seq_len, spec.fa_num_q_heads, spec.fa_head_dim)
                            gate = None

                        k_raw = F.linear(x_attn, w_k).view(calib_seqs, calib_seq_len, spec.fa_num_kv_heads, spec.fa_head_dim)
                        v_raw = F.linear(x_attn, w_v).view(calib_seqs, calib_seq_len, spec.fa_num_kv_heads, spec.fa_head_dim)
                        q_n = (_unit_rmsnorm(q_raw, rms_eps) * (1.0 + q_norm_w.float())).to(compute_dtype).transpose(1, 2)
                        k_n = (_unit_rmsnorm(k_raw, rms_eps) * (1.0 + k_norm_w.float())).to(compute_dtype).transpose(1, 2)
                        v_n = v_raw.transpose(1, 2)
                        pos_ids = torch.arange(calib_seq_len, device=device).unsqueeze(0).expand(calib_seqs, -1)
                        cos, sin = compute_partial_mrope_cos_sin(
                            pos_ids,
                            rotary_dim=spec.fa_rope_dim,
                            rope_theta=rope_theta,
                            mrope_section=mrope_sec,
                            dtype=compute_dtype,
                        )
                        q_n, k_n = apply_partial_rotary_pos_emb(q_n, k_n, cos, sin)
                        n_rep = spec.fa_num_q_heads // spec.fa_num_kv_heads
                        k_rep = k_n[:, :, None, :, :].expand(calib_seqs, spec.fa_num_kv_heads, n_rep, calib_seq_len, spec.fa_head_dim).reshape(calib_seqs, spec.fa_num_q_heads, calib_seq_len, spec.fa_head_dim)
                        v_rep = v_n[:, :, None, :, :].expand(calib_seqs, spec.fa_num_kv_heads, n_rep, calib_seq_len, spec.fa_head_dim).reshape(calib_seqs, spec.fa_num_q_heads, calib_seq_len, spec.fa_head_dim)
                        x_o = F.scaled_dot_product_attention(q_n, k_rep, v_rep, is_causal=True)
                        x_o = x_o.transpose(1, 2).contiguous().reshape(calib_seqs, calib_seq_len, spec.fa_num_q_heads * spec.fa_head_dim)
                        if gate is not None:
                            x_o = x_o * torch.sigmoid(gate)
                        y_mix = F.linear(x_o, w_o)

                        # Zone 1: q_norm & k_norm in FP32
                        writer.add(
                            {
                                f"{prefix}.self_attn.q_norm.weight": q_norm_w.float(),
                                f"{prefix}.self_attn.k_norm.weight": k_norm_w.float(),
                            }
                        )
                        tensor_metadata[f"{prefix}.self_attn.q_norm.weight"] = {"scheme": "FP32", "shape": list(q_norm_w.shape)}
                        tensor_metadata[f"{prefix}.self_attn.k_norm.weight"] = {"scheme": "FP32", "shape": list(k_norm_w.shape)}

                        # PESQ Split: w_qk_rope (W8_SYM_PC) + w_qkvg_nope (RA-GPTQ W4 or W8 on L63)
                        w_qk_rope, w_qkvg_nope = pesq_split_raw(
                            w_q,
                            w_k,
                            w_v,
                            num_q_heads=spec.fa_num_q_heads,
                            num_kv_heads=spec.fa_num_kv_heads,
                            head_dim=spec.fa_head_dim,
                            rope_dim=spec.fa_rope_dim,
                            has_q_gate=spec.fa_has_q_gate,
                        )
                        q_rope, s_rope, _ = _quant_w8_sym_pc(w_qk_rope, device=device)
                        writer.add(
                            {
                                f"{prefix}.self_attn.w_qk_rope.qweight": q_rope,
                                f"{prefix}.self_attn.w_qk_rope.scales": s_rope,
                            }
                        )
                        tensor_metadata[f"{prefix}.self_attn.w_qk_rope.weight"] = {
                            "scheme": "W8_SYM_PC",
                            "pesq_role": "rope_w8_shielded",
                            "shape": list(w_qk_rope.shape),
                        }

                        h_attn, meta_h_attn = build_lyapunov_hessian(
                            x_attn,
                            omega=None,
                            layer_idx=l_idx,
                            rmsnorm_weight=in_ln_w,
                            pre_weight_n=n_attn,
                            is_plus_one_offset=True,
                            notch_tol=1e-6,
                            device=device,
                        )
                        h_o, _ = build_lyapunov_hessian(x_o, omega=None, device=device)
                        in_notches = list(meta_h_attn["notch_channels"])  # type: ignore[arg-type]

                        nope_key = f"{prefix}.self_attn.w_qkvg_nope.weight"
                        nope_sch = plan_map[nope_key].scheme
                        if nope_sch == "W8_SYM_PC":
                            qn, sn, _ = _quant_w8_sym_pc(w_qkvg_nope, device=device)
                            writer.add({f"{prefix}.self_attn.w_qkvg_nope.qweight": qn, f"{prefix}.self_attn.w_qkvg_nope.scales": sn})
                            tensor_metadata[nope_key] = {"scheme": "W8_SYM_PC", "shape": list(w_qkvg_nope.shape)}
                        elif nope_sch == "W3_LLOYD_G64":
                            rl = quantize_lloyd_max_3bit(w_qkvg_nope, group_size=min(64, w_qkvg_nope.shape[1]), device=device)
                            writer.add(
                                {
                                    f"{prefix}.self_attn.w_qkvg_nope.qcodes_packed": pack_uint3(rl.qcodes.cpu()),
                                    f"{prefix}.self_attn.w_qkvg_nope.scales": rl.scales.cpu(),
                                }
                            )
                            tensor_metadata[nope_key] = {"scheme": nope_sch, "bits": 3, "packed": "uint3_8in3bytes", "shape": list(w_qkvg_nope.shape)}
                        else:
                            gs = int(nope_sch.split("_G")[1]) if "_G" in nope_sch else 64
                            td, tm = _quantize_w4_ragptq_packed(nope_key, w_qkvg_nope, h_attn, gs, in_notches)
                            writer.add(td)
                            tensor_metadata[nope_key] = tm

                        o_key = f"{prefix}.self_attn.o_proj.weight"
                        o_sch = plan_map[o_key].scheme
                        if o_sch == "W8_SYM_PC":
                            qo, so, _ = _quant_w8_sym_pc(w_o, device=device)
                            writer.add({f"{prefix}.self_attn.o_proj.qweight": qo, f"{prefix}.self_attn.o_proj.scales": so})
                            tensor_metadata[o_key] = {"scheme": "W8_SYM_PC", "shape": list(w_o.shape)}
                        elif o_sch == "W3_LLOYD_G64":
                            rl = quantize_lloyd_max_3bit(w_o, group_size=min(64, w_o.shape[1]), device=device)
                            writer.add(
                                {
                                    f"{prefix}.self_attn.o_proj.qcodes_packed": pack_uint3(rl.qcodes.cpu()),
                                    f"{prefix}.self_attn.o_proj.scales": rl.scales.cpu(),
                                }
                            )
                            tensor_metadata[o_key] = {"scheme": o_sch, "bits": 3, "packed": "uint3_8in3bytes", "shape": list(w_o.shape)}
                        else:
                            gs = int(o_sch.split("_G")[1]) if "_G" in o_sch else 64
                            td, tm = _quantize_w4_ragptq_packed(o_key, w_o, h_o, gs, [])
                            writer.add(td)
                            tensor_metadata[o_key] = tm

                        del w_q, w_k, w_v, w_o, q_norm_w, k_norm_w, w_qk_rope, w_qkvg_nope, q_n, k_n, v_n, x_o, h_attn, h_o
                        det_mix = f"FA PESQ(RoPE=W8,NoPE={nope_sch})"

                    # ------------------ Zone 3: MLP SwiGLU (with Layer 7 H_n notch rule) ------------------
                    h_mid = h_gpu + y_mix
                    n_mlp = _unit_rmsnorm(h_mid, rms_eps)
                    x_mlp = (n_mlp * (1.0 + post_ln_w.float())).to(compute_dtype)

                    w_gate = raw["mlp.gate_proj.weight"].to(device=device, dtype=compute_dtype)
                    w_up = raw["mlp.up_proj.weight"].to(device=device, dtype=compute_dtype)
                    w_down = raw["mlp.down_proj.weight"].to(device=device, dtype=compute_dtype)

                    x_down = (F.silu(F.linear(x_mlp, w_gate).float()) * F.linear(x_mlp, w_up).float()).to(compute_dtype)
                    y_mlp = F.linear(x_down, w_down)
                    h_cur = (h_mid + y_mlp).cpu()

                    # Explicit Layer 7 g[3994]==0 notch protection via H_n rule
                    post_notches = detect_notch_channels(post_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
                    if l_idx == 7 or post_notches:
                        notch_layers_protected.append(
                            {
                                "layer_idx": l_idx,
                                "notch_channels": post_notches,
                                "h_n_rule_active": True,
                            }
                        )
                    h_mlp, meta_h_mlp = build_lyapunov_hessian(
                        x_mlp,
                        omega=None,
                        layer_idx=l_idx,
                        rmsnorm_weight=post_ln_w,
                        pre_weight_n=n_mlp,
                        is_plus_one_offset=True,
                        notch_tol=1e-6,
                        device=device,
                    )
                    n_tok = float(max(1, calib_seqs * calib_seq_len))
                    cov_mlp = h_mlp / n_tok

                    ffn_scheme = plan_map[f"{prefix}.mlp.gate_proj.weight"].scheme
                    layer_info["ffn_scheme"] = ffn_scheme
                    layer_info["post_notch_channels"] = post_notches

                    if ffn_scheme == "W3_LLOYD_G64":
                        for p_name, p_w in (
                            ("gate_proj.weight", w_gate),
                            ("up_proj.weight", w_up),
                            ("down_proj.weight", w_down),
                        ):
                            full_k = f"{prefix}.mlp.{p_name}"
                            base = full_k[:-7]
                            rl = quantize_lloyd_max_3bit(p_w, group_size=min(64, p_w.shape[1]), device=device)
                            packed3 = pack_uint3(rl.qcodes.cpu())
                            if args.dry_run:
                                assert torch.equal(unpack_uint3(packed3), rl.qcodes.cpu()), "UINT3 pack roundtrip mismatch"
                            writer.add({f"{base}.qcodes_packed": packed3, f"{base}.scales": rl.scales.cpu()})
                            lloyd_snrs.append(rl.snr_db)
                            tensor_metadata[full_k] = {
                                "scheme": ffn_scheme,
                                "bits": 3,
                                "packed": "uint3_8in3bytes",
                                "group_size": rl.group_size,
                                "hadamard_block": rl.hadamard_block,
                                "bpw": rl.bpw,
                                "snr_db": round(rl.snr_db, 3),
                                "shape": list(p_w.shape),
                            }
                        det_ffn = f"FFN=W3_LLOYD(SNR={lloyd_snrs[-1]:.2f}dB)"
                    elif ffn_scheme.startswith("W2_E8"):
                        rank = int(ffn_scheme.split("SVD")[1].split("_")[0]) if "SVD" in ffn_scheme else 0
                        # Build down_proj covariance on demand (FP32 on CUDA for 17408x17408 speed)
                        xd_flat = x_down.reshape(-1, x_down.shape[-1]).float()
                        cov_down = (xd_flat.T @ xd_flat) / n_tok
                        del xd_flat
                        for p_name, p_w, p_cov in (
                            ("gate_proj.weight", w_gate, cov_mlp),
                            ("up_proj.weight", w_up, cov_mlp),
                            ("down_proj.weight", w_down, cov_down),
                        ):
                            full_k = f"{prefix}.mlp.{p_name}"
                            base = full_k[:-7]
                            eff_r = min(rank, min(p_w.shape) // 4) if rank > 0 else 0
                            re = quantize_bound_state_e8_svd(
                                p_w,
                                cov_x=p_cov,
                                rank=eff_r,
                                group_size=min(64, p_w.shape[1]),
                                device=device,
                            )
                            out_t = {
                                f"{base}.e8_idx": re.cb_idx.cpu(),
                                f"{base}.e8_sign": re.sign_bits.cpu(),
                                f"{base}.scales": re.scales.cpu(),
                            }
                            if re.b_r is not None and re.a_r is not None:
                                out_t[f"{base}.svd_b"] = re.b_r.cpu()
                                out_t[f"{base}.svd_a"] = re.a_r.cpu()
                            writer.add(out_t)
                            e8_snrs.append(re.snr_db)
                            tensor_metadata[full_k] = {
                                "scheme": ffn_scheme,
                                "bits": 2,
                                "svd_rank": re.rank,
                                "group_size": re.group_size,
                                "hadamard_block": re.hadamard_block,
                                "bpw": round(re.bpw, 4),
                                "snr_db": round(re.snr_db, 3),
                                "shape": list(p_w.shape),
                            }
                        del cov_down
                        det_ffn = f"FFN={ffn_scheme}(SNR={e8_snrs[-1]:.2f}dB)"
                    else:
                        # Boundary FFNs: W4_SYM_G32 / W4_SYM_G64 / W4_SYM_G128 via RA-GPTQ
                        gs = int(ffn_scheme.split("_G")[1]) if "_G" in ffn_scheme else 64
                        xd_flat = x_down.reshape(-1, x_down.shape[-1]).float()
                        h_down = xd_flat.T @ xd_flat
                        del xd_flat
                        for p_name, p_w, p_h, p_n in (
                            ("gate_proj.weight", w_gate, h_mlp, post_notches),
                            ("up_proj.weight", w_up, h_mlp, post_notches),
                            ("down_proj.weight", w_down, h_down, []),
                        ):
                            full_k = f"{prefix}.mlp.{p_name}"
                            td, tm = _quantize_w4_ragptq_packed(full_k, p_w, p_h, gs, p_n)
                            writer.add(td)
                            tensor_metadata[full_k] = tm
                        del h_down
                        det_ffn = f"FFN={ffn_scheme}(RA-GPTQ)"

                layer_info["elapsed_s"] = round(time.monotonic() - l_t0, 2)
                layer_info["cum_gb"] = round(writer.total_bytes / 1e9, 4)
                layer_summaries.append(layer_info)

                del raw, h_gpu, in_ln_w, post_ln_w, n_attn, x_attn, y_mix, h_mid, n_mlp, x_mlp
                del w_gate, w_up, w_down, x_down, y_mlp, h_mlp, cov_mlp
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                _tp(
                    f'hecho={l_idx + 1} total={num_layers} unidad=capas '
                    f'detalle="L{l_idx:02d} {det_mix} {det_ffn} ({writer.total_bytes / 1e9:.2f}GB, {layer_info["elapsed_s"]:.1f}s)"'
                )

            if reader is not None:
                reader.close()
            gc.collect()
            _tp(
                f'resultado="ok cuantizar_capas: {num_layers} capas exportadas ({writer.total_bytes / 1e9:.3f} GB)"'
            )

            # ------------------------------------------------------------------
            # Stage 4: finalizar_artefactos
            # ------------------------------------------------------------------
            _tp('fase=finalizar_artefactos tope=180 detalle="Guardando shards finales, indice, manifiesto y config.json"')
            _tp('hecho=0 total=4 unidad=archivos detalle="Volcando ultimo shard safetensors"')
            writer.flush()
            _tp(f'hecho=1 total=4 unidad=archivos detalle="{len(writer.shards)} shards escritos"')

            index_path = out_dir / "model.safetensors.index.json"
            index_data = {
                "metadata": {
                    "total_size": writer.total_bytes,
                    "profile": args.profile,
                    "quantizer": "idiotSavant_v3_solitonico",
                    "packed_int4": "int4_2per_uint8",
                    "packed_uint3": "uint3_8in3bytes",
                },
                "weight_map": writer.weight_map,
            }
            index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
            _tp('hecho=2 total=4 unidad=archivos detalle="model.safetensors.index.json escrito"')

            manifest_data = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": "dry_run_cpu" if args.dry_run else "gpu1_real_27b",
                "profile": args.profile,
                "src_dir": str(args.model_dir),
                "output_dir": str(out_dir),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "shards": writer.shards,
                "total_exported_bytes": writer.total_bytes,
                "total_exported_gb": round(writer.total_bytes / 1e9, 4),
                "total_exported_tensors": writer.total_tensors,
                "budget_summary": asdict(budget),
                "notch_layers_protected": notch_layers_protected,
                "dt_bias_newton_summary": {
                    "num_gdn_layers": len(dt_bias_drifts),
                    "max_init_drift": max((d["init_max_abs_drift"] for d in dt_bias_drifts), default=0.0),
                    "max_final_drift": max((d["final_max_abs_drift"] for d in dt_bias_drifts), default=0.0),
                },
                "quality_summary": {
                    "mean_lloyd_3bit_snr_db": round(sum(lloyd_snrs) / max(1, len(lloyd_snrs)), 3) if lloyd_snrs else None,
                    "mean_e8_svd_snr_db": round(sum(e8_snrs) / max(1, len(e8_snrs)), 3) if e8_snrs else None,
                    "mean_ra_gptq_rel_frob_err": round(sum(ra_gptq_rel_errs) / max(1, len(ra_gptq_rel_errs)), 6)
                    if ra_gptq_rel_errs
                    else None,
                },
                "layers": layer_summaries,
                "tensor_metadata": tensor_metadata,
            }
            manifest_path = out_dir / "quant_v3_manifest.json"
            manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")
            _tp('hecho=3 total=4 unidad=archivos detalle="quant_v3_manifest.json escrito"')

            base_cfg_dict["soliton_quant_v3"] = {
                "profile": args.profile,
                "quantizer": "idiotSavant_v3_solitonico",
                "packed_int4": "int4_2per_uint8",
                "packed_uint3": "uint3_8in3bytes",
                "pesq_rope_w8": True,
                "layer7_notch_h_n_protected": True,
                "newton_dt_bias_zeroed": True,
                "total_exported_gb": round(writer.total_bytes / 1e9, 4),
                "shards": len(writer.shards),
            }
            (out_dir / "config.json").write_text(json.dumps(base_cfg_dict, indent=2), encoding="utf-8")
            if not args.dry_run:
                _copy_tokenizer_and_aux_files(args.model_dir, out_dir)
            _tp('hecho=4 total=4 unidad=archivos detalle="config.json y tokenizer listos"')

            _tp(
                f'resultado="ok finalizar_artefactos: {out_dir} ({writer.total_bytes / 1e9:.4f} GB, '
                f'{len(writer.shards)} shards, budget={budget.total_gb:.4f} GB, '
                f'notches={len(notch_layers_protected)}, max_dt_drift={manifest_data["dt_bias_newton_summary"]["max_final_drift"]:.2e})"'
            )
            print("\n=== QUANT_27B_V3_SUMMARY ===", flush=True)
            print(
                json.dumps(
                    {
                        k: manifest_data[k]
                        for k in (
                            "mode",
                            "profile",
                            "elapsed_s",
                            "shards",
                            "total_exported_gb",
                            "total_exported_tensors",
                            "notch_layers_protected",
                            "dt_bias_newton_summary",
                            "quality_summary",
                        )
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
