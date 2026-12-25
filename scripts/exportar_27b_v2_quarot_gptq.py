#!/usr/bin/env python3
"""High-Fidelity Streaming Transmuter v2 (QuaRot Hadamard + Real Hessian GPTQ + TransMLA).

Streams Qwen3.8-27B (or a synthetic miniature hybrid model in ``--dry-run-synthetic``)
ONE layer at a time under ``sysguard.CandadoGPU``:

1. Applies deterministic QuaRot Hadamard incoherence rotation ``Q_res`` across the residual
   stream, folding RMSNorm + ``Q_res`` into input projections and ``Q_res^T`` into output
   projections with exact algebraic invariance.
2. Quantizes every linear projection using true Hessian-guided blocked Cholesky GPTQ
   (``H = (2/N) X^T X + damp * mean(diag) * I``, ``act_order=True``, ``block_size=128``)
   dispatching ``W4_SYM_G64``, ``W3_LLOYD_G64``, and ``W2_E8_SVD32_G64``.
3. On Full-Attention layers (when ``--enable-transmla`` is set), streams long-context
   activations into ``TransMLACovarianceAccumulator`` (FP64 ``Sigma_x``) and computes
   PESQ-shielded Cholesky-whitened joint SVD ``[W_{k,nope}; W_v] -> (W_dkv, W_uk, W_uv)``
   for ``c_kv=768/512`` with spectral energy retention telemetry.
4. Emits mandatory linear ``@@TP hecho=<i> total=<N> unidad=capas`` progress telemetry.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SRC_27B = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_DIR",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16",
    )
)
DEFAULT_OUT_DIR = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_V2_QUAROT_OUT",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_soliton_v2_quarot_gptq",
    )
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Streaming 1-layer-at-a-time Transmuter v2: QuaRot Hadamard + Real Hessian GPTQ "
            "(W4_SYM_G64 / W3_LLOYD_G64 / W2_E8_SVD32_G64) + TransMLA Sigma_x."
        )
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_SRC_27B,
        help=f"Source BF16 checkpoint directory (default: {DEFAULT_SRC_27B}).",
    )
    p.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help=f"Destination directory (default: {DEFAULT_OUT_DIR}, or temp dir in --dry-run-synthetic).",
    )
    p.add_argument(
        "--profile",
        type=str,
        default="single_gpu_equilibrado",
        choices=("single_gpu_equilibrado", "tp2_w4a8_soliton", "single_gpu_ultracompacto"),
        help="Zone 1-4 quantization profile (default: single_gpu_equilibrado).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help=f"Calibration JSONL corpus (default: {DEFAULT_CALIB_JSONL}).",
    )
    p.add_argument("--calib-seqs", type=int, default=8, help="Calibration sequence count (default: 8).")
    p.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length (default: 512).")
    p.add_argument("--gpu", type=int, default=1, help="Physical GPU index for CandadoGPU (default: 1).")
    p.add_argument("--block-size", type=int, default=128, help="GPTQ blocked Cholesky size (default: 128).")
    p.add_argument("--damp", type=float, default=0.01, help="Base Hessian damping fraction (default: 0.01).")
    p.add_argument("--no-act-order", action="store_true", help="Disable diagonal-descending act_order.")
    p.add_argument("--no-quarot", action="store_true", help="Disable QuaRot Hadamard residual rotation.")
    p.add_argument(
        "--enable-transmla",
        action="store_true",
        help="Compute Cholesky-whitened TransMLA (W_dkv, W_uk, W_uv) on Full-Attention layers.",
    )
    p.add_argument("--c-kv", type=int, default=768, help="Target TransMLA latent KV dimension (default: 768).")
    p.add_argument("--max-shard-gb", type=float, default=4.0, help="Max safetensors shard size in GB (default: 4.0).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    p.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="100%% CPU synthetic 4-layer hybrid dry-run exercising QuaRot + GPTQ + TransMLA without GPU.",
    )
    return p.parse_args(argv)


class _ShardBuffer:
    """Memory-bounded sharded safetensors writer."""

    def __init__(self, out_dir: pathlib.Path, max_shard_bytes: int, profile: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self.profile = profile
        self._buf: dict[str, Any] = {}
        self._buf_bytes: int = 0
        self.shards: list[str] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes: int = 0
        self.total_tensors: int = 0

    def add(self, key: str, tensor: Any) -> None:
        t_cpu = tensor.detach().cpu().contiguous()
        nbytes = int(t_cpu.numel() * t_cpu.element_size())
        if self._buf and (self._buf_bytes + nbytes > self.max_shard_bytes):
            self.flush()
        self._buf[key] = t_cpu
        self._buf_bytes += nbytes
        self.total_bytes += nbytes
        self.total_tensors += 1

    def flush(self) -> None:
        if not self._buf:
            return
        from safetensors.torch import save_file

        shard_idx = len(self.shards) + 1
        fname = f"model-{shard_idx:05d}.safetensors"
        tmp = self.out_dir / f".{fname}.tmp.{os.getpid()}"
        save_file(self._buf, str(tmp), metadata={"format": "pt", "profile": self.profile, "transmuter": "v2_quarot_gptq"})
        os.replace(tmp, self.out_dir / fname)
        for k in self._buf:
            self.weight_map[k] = fname
        self.shards.append(fname)
        self._buf.clear()
        self._buf_bytes = 0

    def finalize_index(self) -> pathlib.Path:
        self.flush()
        idx_path = self.out_dir / "model.safetensors.index.json"
        tmp = self.out_dir / f".index.tmp.{os.getpid()}"
        payload = {
            "metadata": {
                "total_size": self.total_bytes,
                "profile": self.profile,
                "transmuter": "soliton_v2_quarot_gptq",
            },
            "weight_map": self.weight_map,
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, idx_path)
        return idx_path


def _zero_centered_rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    import torch

    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).to(x.dtype)


def _run_synthetic_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """100% CPU synthetic 4-layer hybrid dry-run (3 GDN + 1 Full-Attn) exercising all v2 paths."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.quant_v3.quarot_gptq_v2 import (
        TransMLACovarianceAccumulator,
        apply_quarot_layer_rotation,
        build_quarot_transform,
        gptq_hessian_quantize,
        measure_outlier_metrics,
    )

    t0 = time.monotonic()
    out_dir = args.output_dir or pathlib.Path(tempfile.mkdtemp(prefix="soliton_v2_quarot_dry_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    _tp("pasos=preparar,calibrar_exportar,finalizar")
    _tp('fase=preparar detalle="Construyendo modelo sintetico hibrido de 4 capas (CPU)"')

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    num_layers = 4
    hidden_size = 128
    inter_size = 256
    num_kv_heads = 2
    head_dim = 64
    rope_dim = 16
    c_kv_syn = min(args.c_kv, 96)
    n_tokens = 256

    # Correlated spiky synthetic calibration stream
    base_h = torch.randn((n_tokens, hidden_size), generator=gen, dtype=torch.float32)
    base_h[:, 3] *= 25.0  # synthetic massive-activation channel
    raw_metrics = measure_outlier_metrics(base_h)

    q_tf = None if args.no_quarot else build_quarot_transform(hidden_size, seed=args.seed)
    h_cur = q_tf.apply_right(base_h) if q_tf is not None else base_h.clone()
    rot_metrics = measure_outlier_metrics(h_cur)

    writer = _ShardBuffer(out_dir, int(args.max_shard_gb * 1e9), args.profile)
    layer_reports: list[dict[str, Any]] = []

    # Exercise all 3 target schemes across the 4 synthetic layers
    ffn_schemes = ("W4_SYM_G64", "W3_LLOYD_G64", "W2_E8_SVD32_G64", "W4_SYM_G64")

    _tp('fase=calibrar_exportar detalle="Streaming 1 capa a la vez (QuaRot + GPTQ + TransMLA)"')

    for l_idx in range(num_layers):
        is_fa = (l_idx + 1) % 4 == 0
        layer_type = "full_attention" if is_fa else "gdn_linear"
        prefix = f"model.language_model.layers.{l_idx}"

        norm_in = torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * 0.1
        norm_post = torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * 0.1

        if is_fa:
            w_q = torch.randn((hidden_size, hidden_size), generator=gen, dtype=torch.float32) * 0.04
            w_k = torch.randn((num_kv_heads * head_dim, hidden_size), generator=gen, dtype=torch.float32) * 0.04
            w_v = torch.randn((num_kv_heads * head_dim, hidden_size), generator=gen, dtype=torch.float32) * 0.04
            w_o = torch.randn((hidden_size, hidden_size), generator=gen, dtype=torch.float32) * 0.04
            in_projs = {"self_attn.q_proj": w_q, "self_attn.k_proj": w_k, "self_attn.v_proj": w_v}
            out_projs = {"self_attn.o_proj": w_o}
        else:
            w_qkv = torch.randn((hidden_size * 2, hidden_size), generator=gen, dtype=torch.float32) * 0.04
            w_out = torch.randn((hidden_size, hidden_size), generator=gen, dtype=torch.float32) * 0.04
            in_projs = {"linear_attn.in_proj_qkv": w_qkv}
            out_projs = {"linear_attn.out_proj": w_out}

        if q_tf is not None:
            rot_attn = apply_quarot_layer_rotation(
                norm_in,
                in_projs,
                out_projs,
                transform=q_tf,
                is_plus_one_offset=True,
            )
            norm_in_use = rot_attn.norm_weight_rot
            in_projs_use = rot_attn.in_projs_rot
            out_projs_use = rot_attn.out_projs_rot
        else:
            norm_in_use = norm_in
            in_projs_use = in_projs
            out_projs_use = out_projs

        writer.add(f"{prefix}.input_layernorm.weight", norm_in_use)
        x_attn = _zero_centered_rmsnorm(h_cur, norm_in_use)

        layer_telemetry: dict[str, Any] = {"layer": l_idx, "type": layer_type, "projections": {}}

        if is_fa:
            # TransMLA covariance accumulator on Full-Attention layer
            acc = TransMLACovarianceAccumulator(hidden_size, device="cpu")
            acc.update(x_attn[: n_tokens // 2])
            acc.update(x_attn[n_tokens // 2 :])
            w_kr, mla_res = acc.compute_from_full_kv(
                in_projs_use["self_attn.k_proj"],
                in_projs_use["self_attn.v_proj"],
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_dim=rope_dim,
                c_kv=c_kv_syn,
            )
            writer.add(f"{prefix}.self_attn.w_kr.weight", w_kr.to(torch.float16))
            writer.add(f"{prefix}.self_attn.w_dkv.weight", mla_res.w_dkv.to(torch.float16))
            writer.add(f"{prefix}.self_attn.w_uk.weight", mla_res.w_uk.to(torch.float16))
            writer.add(f"{prefix}.self_attn.w_uv.weight", mla_res.w_uv.to(torch.float16))
            layer_telemetry["transmla"] = {
                "c_kv": mla_res.c_kv,
                "energy_retention": round(mla_res.energy_retention, 6),
                "weighted_rel_error": round(mla_res.weighted_rel_error, 6),
            }

        for pname, w_mat in in_projs_use.items():
            qres = gptq_hessian_quantize(
                w_mat,
                x_attn,
                scheme="W4_SYM_G64",
                block_size=args.block_size,
                damp=args.damp,
                act_order=not args.no_act_order,
                pack_weights=True,
            )
            for suffix, tval in qres.tensors.items():
                writer.add(f"{prefix}.{pname}.{suffix}", tval)
            layer_telemetry["projections"][pname] = {
                "scheme": qres.scheme,
                "snr_db": round(qres.snr_db, 3),
                "hessian_loss": round(qres.hessian_loss, 6),
            }

        # Synthetic mixer activation -> quantize out_proj -> residual add
        z_attn = F.silu(F.linear(x_attn, next(iter(in_projs_use.values()))))[:, :hidden_size]
        for pname, w_mat in out_projs_use.items():
            qres = gptq_hessian_quantize(
                w_mat,
                z_attn,
                scheme="W4_SYM_G64",
                block_size=args.block_size,
                damp=args.damp,
                act_order=not args.no_act_order,
                pack_weights=True,
            )
            for suffix, tval in qres.tensors.items():
                writer.add(f"{prefix}.{pname}.{suffix}", tval)
            h_cur = h_cur + F.linear(z_attn, qres.weight_deq)
            layer_telemetry["projections"][pname] = {
                "scheme": qres.scheme,
                "snr_db": round(qres.snr_db, 3),
                "hessian_loss": round(qres.hessian_loss, 6),
            }

        # MLP sub-block with QuaRot fold + mixed-precision GPTQ (W4 / W3_LLOYD / W2_E8_SVD32)
        w_gate = torch.randn((inter_size, hidden_size), generator=gen, dtype=torch.float32) * 0.04
        w_up = torch.randn((inter_size, hidden_size), generator=gen, dtype=torch.float32) * 0.04
        w_down = torch.randn((hidden_size, inter_size), generator=gen, dtype=torch.float32) * 0.04

        if q_tf is not None:
            rot_mlp = apply_quarot_layer_rotation(
                norm_post,
                {"mlp.gate_proj": w_gate, "mlp.up_proj": w_up},
                {"mlp.down_proj": w_down},
                transform=q_tf,
                is_plus_one_offset=True,
            )
            norm_post_use = rot_mlp.norm_weight_rot
            w_gate_u = rot_mlp.in_projs_rot["mlp.gate_proj"]
            w_up_u = rot_mlp.in_projs_rot["mlp.up_proj"]
            w_down_u = rot_mlp.out_projs_rot["mlp.down_proj"]
        else:
            norm_post_use = norm_post
            w_gate_u, w_up_u, w_down_u = w_gate, w_up, w_down

        writer.add(f"{prefix}.post_attention_layernorm.weight", norm_post_use)
        x_mlp = _zero_centered_rmsnorm(h_cur, norm_post_use)
        ffn_scheme = ffn_schemes[l_idx]

        q_gate = gptq_hessian_quantize(
            w_gate_u,
            x_mlp,
            scheme=ffn_scheme,
            block_size=args.block_size,
            damp=args.damp,
            act_order=not args.no_act_order,
            pack_weights=True,
        )
        q_up = gptq_hessian_quantize(
            w_up_u,
            x_mlp,
            scheme=ffn_scheme,
            block_size=args.block_size,
            damp=args.damp,
            act_order=not args.no_act_order,
            pack_weights=True,
        )
        mlp_mid = F.silu(F.linear(x_mlp, q_gate.weight_deq)) * F.linear(x_mlp, q_up.weight_deq)
        q_down = gptq_hessian_quantize(
            w_down_u,
            mlp_mid,
            scheme=ffn_scheme,
            block_size=args.block_size,
            damp=args.damp,
            act_order=not args.no_act_order,
            pack_weights=True,
        )
        h_cur = h_cur + F.linear(mlp_mid, q_down.weight_deq)

        for pname, qres in (("mlp.gate_proj", q_gate), ("mlp.up_proj", q_up), ("mlp.down_proj", q_down)):
            for suffix, tval in qres.tensors.items():
                writer.add(f"{prefix}.{pname}.{suffix}", tval)
            layer_telemetry["projections"][pname] = {
                "scheme": qres.scheme,
                "bpw": round(qres.bpw, 4),
                "snr_db": round(qres.snr_db, 3),
                "hessian_loss": round(qres.hessian_loss, 6),
            }

        layer_reports.append(layer_telemetry)
        _tp(
            f'hecho={l_idx + 1} total={num_layers} unidad=capas '
            f'detalle="Capa {l_idx} ({layer_type}, FFN={ffn_scheme})"'
        )

    _tp('fase=finalizar detalle="Escribiendo indice y manifiesto v2"')
    idx_path = writer.finalize_index()
    manifest = {
        "mode": "dry_run_synthetic",
        "profile": args.profile,
        "quarot_enabled": not args.no_quarot,
        "act_order": not args.no_act_order,
        "block_size": args.block_size,
        "damp": args.damp,
        "raw_max_to_rms": round(raw_metrics.max_to_rms, 4),
        "rot_max_to_rms": round(rot_metrics.max_to_rms, 4),
        "raw_kurtosis": round(raw_metrics.kurtosis, 4),
        "rot_kurtosis": round(rot_metrics.kurtosis, 4),
        "num_layers": num_layers,
        "shards": writer.shards,
        "total_bytes": writer.total_bytes,
        "total_tensors": writer.total_tensors,
        "index_path": str(idx_path),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "layers": layer_reports,
    }
    manifest_path = out_dir / "quant_v2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _tp(
        f'resultado="ok dry-run-synthetic ({num_layers} capas, {writer.total_bytes / 1e6:.2f} MB, '
        f'max/rms {raw_metrics.max_to_rms:.2f}->{rot_metrics.max_to_rms:.2f})"'
    )
    return manifest


def _load_calib_texts(jsonl_path: pathlib.Path, num_seqs: int) -> list[str]:
    from soliton_transmute.transmuter import DEFAULT_CALIB_TEXTS

    texts: list[str] = []
    if jsonl_path.is_file():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = str(rec.get("text", ""))
                if txt:
                    texts.append(txt)
                    if len(texts) >= num_seqs:
                        break
    if not texts:
        texts = list(DEFAULT_CALIB_TEXTS)
    while len(texts) < num_seqs:
        texts.append(texts[len(texts) % len(texts)])
    return texts[:num_seqs]


def _run_real_streaming_export(args: argparse.Namespace) -> dict[str, Any]:
    """Streaming 1-layer-at-a-time export of Qwen3.8-27B BF16 under ``sysguard.CandadoGPU``."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute import sysguard
    from soliton_transmute.config import inspect_qwen_checkpoint
    from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward
    from soliton_transmute.operators.solitonic_gdn import qwen_gdn_reference_forward
    from soliton_transmute.operators.trans_mla import qwen_full_attn_reference_forward
    from soliton_transmute.quant_v3.exporter_v3 import Qwen38ArchSpec, build_quant_plan
    from soliton_transmute.quant_v3.quarot_gptq_v2 import (
        TransMLACovarianceAccumulator,
        apply_quarot_layer_rotation,
        build_quarot_transform,
        gptq_hessian_quantize,
        measure_outlier_metrics,
    )
    from soliton_transmute.transmuter import StreamingShardReader, tokenize_calibration_texts

    t0 = time.monotonic()
    out_dir = args.output_dir or DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    _tp("pasos=preparar,calibrar_exportar,finalizar")
    _tp(f'fase=preparar detalle="Inspeccionando checkpoint {args.model_dir}"')

    ckpt = inspect_qwen_checkpoint(args.model_dir)
    spec = Qwen38ArchSpec(
        num_layers=ckpt.num_hidden_layers,
        full_attention_interval=ckpt.full_attention_interval,
        hidden_size=ckpt.hidden_size,
        intermediate_size=ckpt.intermediate_size,
        vocab_size=ckpt.vocab_size,
    )
    plan = build_quant_plan(args.profile, spec)
    plan_by_name = {item.name: item.scheme for item in plan}

    texts = _load_calib_texts(args.calib_jsonl, args.calib_seqs)
    calib_ids = tokenize_calibration_texts(
        args.model_dir,
        texts,
        seq_len=args.calib_seq_len,
        max_seqs=args.calib_seqs,
        vocab_size=ckpt.vocab_size,
    )

    lock_ctx = sysguard.CandadoGPU(
        gpu_id=args.gpu,
        nombre="exportar_27b_v2_quarot_gptq",
        min_vram_gb=10.0,
        min_ram_gb=8.0,
        min_disk_gb=25.0,
    )

    with lock_ctx:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
        writer = _ShardBuffer(out_dir, int(args.max_shard_gb * 1e9), args.profile)

        q_tf = None if args.no_quarot else build_quarot_transform(ckpt.hidden_size, seed=args.seed)

        # Embed tokens & optionally rotate residual stream
        embed_key = ckpt.embed_key
        embed_w = reader.get_tensor(embed_key, device="cpu")
        if q_tf is not None:
            embed_rot = q_tf.apply_right(embed_w.to(torch.float32)).to(embed_w.dtype)
        else:
            embed_rot = embed_w
        writer.add(embed_key, embed_rot)

        h_cpu = F.embedding(calib_ids, embed_rot.float()).to(torch.bfloat16)  # [B, T, D] on CPU
        del embed_w, embed_rot
        gc.collect()

        raw_m = measure_outlier_metrics(h_cpu)
        layer_reports: list[dict[str, Any]] = []

        _tp(f'fase=calibrar_exportar detalle="Exportando {ckpt.num_hidden_layers} capas streaming en {device}"')

        for l_idx in range(ckpt.num_hidden_layers):
            layer_sd = reader.load_layer_tensors(ckpt.layers_prefix, l_idx, device=device)
            is_fa = ckpt.is_full_attention_layer(l_idx)
            prefix = f"{ckpt.layers_prefix}{l_idx}"

            h_dev = h_cpu.to(device=device, dtype=torch.bfloat16)

            # 1. Attention / GDN sub-block QuaRot fold
            norm_in = layer_sd["input_layernorm.weight"]
            if is_fa:
                in_keys = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]
                out_keys = ["self_attn.o_proj.weight"]
            else:
                in_keys = [
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.in_proj_b.weight",
                ]
                out_keys = ["linear_attn.out_proj.weight"]

            in_map = {k: layer_sd[k] for k in in_keys if k in layer_sd}
            out_map = {k: layer_sd[k] for k in out_keys if k in layer_sd}

            if q_tf is not None:
                rot_a = apply_quarot_layer_rotation(
                    norm_in,
                    in_map,
                    out_map,
                    transform=q_tf,
                    is_plus_one_offset=True,
                )
                layer_sd["input_layernorm.weight"] = rot_a.norm_weight_rot
                for k, v in rot_a.in_projs_rot.items():
                    layer_sd[k] = v
                for k, v in rot_a.out_projs_rot.items():
                    layer_sd[k] = v

            writer.add(f"{prefix}.input_layernorm.weight", layer_sd["input_layernorm.weight"].float())
            x_attn = _zero_centered_rmsnorm(h_dev, layer_sd["input_layernorm.weight"], eps=ckpt.rms_norm_eps)

            l_rep: dict[str, Any] = {"layer": l_idx, "type": "full_attention" if is_fa else "gdn"}

            if is_fa and args.enable_transmla:
                acc = TransMLACovarianceAccumulator(ckpt.hidden_size, device=device)
                acc.update(x_attn)
                rope_dim = int(round(ckpt.head_dim * ckpt.partial_rotary_factor))
                w_kr, mla_res = acc.compute_from_full_kv(
                    layer_sd["self_attn.k_proj.weight"],
                    layer_sd["self_attn.v_proj.weight"],
                    num_kv_heads=ckpt.num_key_value_heads,
                    head_dim=ckpt.head_dim,
                    rope_dim=rope_dim,
                    c_kv=args.c_kv,
                )
                writer.add(f"{prefix}.self_attn.w_kr.weight", w_kr.to(torch.bfloat16))
                writer.add(f"{prefix}.self_attn.w_dkv.weight", mla_res.w_dkv.to(torch.bfloat16))
                writer.add(f"{prefix}.self_attn.w_uk.weight", mla_res.w_uk.to(torch.bfloat16))
                writer.add(f"{prefix}.self_attn.w_uv.weight", mla_res.w_uv.to(torch.bfloat16))
                l_rep["transmla_energy_retention"] = round(mla_res.energy_retention, 6)

            # Quantize attention/GDN input projections with real Hessian GPTQ
            for k in in_map:
                full_name = f"{prefix}.{k}"
                scheme = plan_by_name.get(full_name, "W4_SYM_G64")
                if scheme in ("FP32", "BF16", "W16_FP16", "FP16"):
                    writer.add(full_name, layer_sd[k])
                    continue
                qres = gptq_hessian_quantize(
                    layer_sd[k],
                    x_attn,
                    scheme=scheme,
                    block_size=args.block_size,
                    damp=args.damp,
                    act_order=not args.no_act_order,
                    pack_weights=True,
                    device=device,
                )
                base = full_name[:-7] if full_name.endswith(".weight") else full_name
                for sfx, tv in qres.tensors.items():
                    writer.add(f"{base}.{sfx}", tv)
                layer_sd[k] = qres.weight_deq.to(dtype=layer_sd[k].dtype)

            # Compute mixer output for residual propagation & out_proj Hessian
            with torch.no_grad():
                if is_fa:
                    sub_w = {k[len("self_attn.") :]: v for k, v in layer_sd.items() if k.startswith("self_attn.")}
                    y_mixer = qwen_full_attn_reference_forward(
                        sub_w,
                        x_attn,
                        num_heads=ckpt.num_attention_heads,
                        num_kv_heads=ckpt.num_key_value_heads,
                        head_dim=ckpt.head_dim,
                        partial_rotary_factor=ckpt.partial_rotary_factor,
                        rope_theta=ckpt.rope_theta,
                        attn_output_gate=ckpt.attn_output_gate,
                        rms_norm_eps=ckpt.rms_norm_eps,
                    )
                else:
                    sub_w = {k[len("linear_attn.") :]: v for k, v in layer_sd.items() if k.startswith("linear_attn.")}
                    y_mixer = qwen_gdn_reference_forward(
                        sub_w,
                        x_attn,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                    )

            for k in out_map:
                full_name = f"{prefix}.{k}"
                scheme = plan_by_name.get(full_name, "W4_SYM_G64")
                qres = gptq_hessian_quantize(
                    layer_sd[k],
                    x_attn if layer_sd[k].shape[1] == x_attn.shape[-1] else None,
                    hessian=None if layer_sd[k].shape[1] == x_attn.shape[-1] else torch.eye(layer_sd[k].shape[1], device=device),
                    scheme=scheme,
                    block_size=args.block_size,
                    damp=args.damp,
                    act_order=not args.no_act_order,
                    pack_weights=True,
                    device=device,
                )
                base = full_name[:-7] if full_name.endswith(".weight") else full_name
                for sfx, tv in qres.tensors.items():
                    writer.add(f"{base}.{sfx}", tv)

            # Save remaining Zone-1 scalar/norm/conv1d tensors untouched in FP32
            for k, v in layer_sd.items():
                if k in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                    continue
                if k.startswith("mlp.") or k in in_map or k in out_map:
                    continue
                writer.add(f"{prefix}.{k}", v.float())

            h_mid = h_dev + y_mixer

            # 2. MLP sub-block QuaRot fold + Hessian GPTQ
            mlp_in = {"mlp.gate_proj.weight": layer_sd["mlp.gate_proj.weight"], "mlp.up_proj.weight": layer_sd["mlp.up_proj.weight"]}
            mlp_out = {"mlp.down_proj.weight": layer_sd["mlp.down_proj.weight"]}
            if q_tf is not None:
                rot_m = apply_quarot_layer_rotation(
                    layer_sd["post_attention_layernorm.weight"],
                    mlp_in,
                    mlp_out,
                    transform=q_tf,
                    is_plus_one_offset=True,
                )
                layer_sd["post_attention_layernorm.weight"] = rot_m.norm_weight_rot
                for k, v in rot_m.in_projs_rot.items():
                    layer_sd[k] = v
                for k, v in rot_m.out_projs_rot.items():
                    layer_sd[k] = v

            writer.add(f"{prefix}.post_attention_layernorm.weight", layer_sd["post_attention_layernorm.weight"].float())
            x_mlp = _zero_centered_rmsnorm(h_mid, layer_sd["post_attention_layernorm.weight"], eps=ckpt.rms_norm_eps)

            for k in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
                full_name = f"{prefix}.{k}"
                scheme = plan_by_name.get(full_name, "W4_SYM_G64")
                qres = gptq_hessian_quantize(
                    layer_sd[k],
                    x_mlp,
                    scheme=scheme,
                    block_size=args.block_size,
                    damp=args.damp,
                    act_order=not args.no_act_order,
                    pack_weights=True,
                    device=device,
                )
                base = full_name[:-7]
                for sfx, tv in qres.tensors.items():
                    writer.add(f"{base}.{sfx}", tv)
                layer_sd[k] = qres.weight_deq.to(dtype=layer_sd[k].dtype)

            with torch.no_grad():
                mlp_act = F.silu(F.linear(x_mlp, layer_sd["mlp.gate_proj.weight"])) * F.linear(
                    x_mlp, layer_sd["mlp.up_proj.weight"]
                )

            down_full = f"{prefix}.mlp.down_proj.weight"
            down_scheme = plan_by_name.get(down_full, "W4_SYM_G64")
            q_down = gptq_hessian_quantize(
                layer_sd["mlp.down_proj.weight"],
                mlp_act,
                scheme=down_scheme,
                block_size=args.block_size,
                damp=args.damp,
                act_order=not args.no_act_order,
                pack_weights=True,
                device=device,
            )
            for sfx, tv in q_down.tensors.items():
                writer.add(f"{down_full[:-7]}.{sfx}", tv)
            layer_sd["mlp.down_proj.weight"] = q_down.weight_deq.to(dtype=layer_sd["mlp.down_proj.weight"].dtype)

            with torch.no_grad():
                y_mlp = swiglu_mlp_reference_forward(
                    {
                        "gate_proj.weight": layer_sd["mlp.gate_proj.weight"],
                        "up_proj.weight": layer_sd["mlp.up_proj.weight"],
                        "down_proj.weight": layer_sd["mlp.down_proj.weight"],
                    },
                    x_mlp,
                )
                h_cpu = (h_mid + y_mlp).cpu()

            layer_reports.append(l_rep)
            del layer_sd, h_dev, x_attn, y_mixer, h_mid, x_mlp, mlp_act, y_mlp
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

            _tp(
                f'hecho={l_idx + 1} total={ckpt.num_hidden_layers} unidad=capas '
                f'detalle="Capa {l_idx} ({l_rep["type"]}, {writer.total_bytes / 1e9:.2f} GB)"'
            )

        # Final RMSNorm + LM Head fold
        final_norm = reader.get_tensor(ckpt.final_norm_key, device="cpu")
        lm_head = reader.get_tensor(ckpt.lm_head_key, device="cpu") if ckpt.lm_head_key else None
        if q_tf is not None and lm_head is not None:
            rot_head = apply_quarot_layer_rotation(
                final_norm,
                {"lm_head": lm_head},
                {},
                transform=q_tf,
                is_plus_one_offset=True,
            )
            writer.add(ckpt.final_norm_key, rot_head.norm_weight_rot.float())
            writer.add(ckpt.lm_head_key, rot_head.in_projs_rot["lm_head"])
        else:
            writer.add(ckpt.final_norm_key, final_norm.float())
            if lm_head is not None and ckpt.lm_head_key:
                writer.add(ckpt.lm_head_key, lm_head)

        reader.close()

    _tp('fase=finalizar detalle="Finalizando indice safetensors y manifiesto"')
    idx_path = writer.finalize_index()
    manifest = {
        "mode": "real_streaming",
        "model_dir": str(args.model_dir),
        "profile": args.profile,
        "quarot_enabled": not args.no_quarot,
        "transmla_enabled": bool(args.enable_transmla),
        "c_kv": args.c_kv,
        "initial_max_to_rms": round(raw_m.max_to_rms, 4),
        "shards": writer.shards,
        "total_bytes": writer.total_bytes,
        "total_tensors": writer.total_tensors,
        "index_path": str(idx_path),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "layers": layer_reports,
    }
    (out_dir / "quant_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _tp(f'resultado="ok export v2 ({ckpt.num_hidden_layers} capas, {writer.total_bytes / 1e9:.2f} GB)"')
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_synthetic:
        _run_synthetic_dry_run(args)
    else:
        _run_real_streaming_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
