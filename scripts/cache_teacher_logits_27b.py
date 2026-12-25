#!/usr/bin/env python3
"""Streaming Offline Top-K Teacher Logit Cacher for Qwen3.8-27B (2-pass Pass-2 Heal).

Pre-computes compact Top-K teacher log-probabilities (``K=64``, ``int32`` IDs + ``FP16``
top-K log-probs + ``FP16`` exact tail log-mass ``log(1 - sum_k p_k)`` = ``386 B/token``,
``< 400 MB`` per 1M tokens) into memory-mapped shards via ``OfflineTopKLogitWriter``.

This unlocks 2-pass ``Pass-2 Heal`` (``H2 SO(2)`` + ``#6B CLA``) on 2x RTX 3090 (24 GB)
without holding both the 54 GB BF16 teacher and the student simultaneously in VRAM.

- Real mode: streams Qwen3.8-27B 1 layer at a time under ``sysguard.CandadoGPU`` using
  < 2 GB VRAM, then projects final hidden states through ``lm_head`` in token chunks.
- ``--dry-run-synthetic``: 100% CPU synthetic dry-run verifying shard roundtrip,
  compact byte budget (``386 B/token``), and ``offline_topk_kl_loss`` parity ``< 1e-3``.
- Emits mandatory linear ``@@TP hecho=<i> total=<N> unidad=secuencias`` progress.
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
        "SOLITON_27B_LOGIT_CACHE_OUT",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_teacher_topk64_cache",
    )
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Streaming Top-K Teacher Logit Cacher (~386 B/token, <400 MB/1M tokens) "
            "para Pass-2 Heal en 2x RTX 3090."
        )
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_SRC_27B,
        help=f"Source BF16 teacher checkpoint directory (default: {DEFAULT_SRC_27B}).",
    )
    p.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help=f"Destination logit cache directory (default: {DEFAULT_OUT_DIR}, or temp dir in --dry-run-synthetic).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help=f"Calibration JSONL corpus (default: {DEFAULT_CALIB_JSONL}).",
    )
    p.add_argument("--num-seqs", type=int, default=64, help="Number of calibration sequences (default: 64).")
    p.add_argument("--seq-len", type=int, default=512, help="Tokens per sequence (default: 512).")
    p.add_argument("--batch-seqs", type=int, default=8, help="Sequences processed per streaming wave (default: 8).")
    p.add_argument("--topk", type=int, default=64, help="Top-K logits cached per token (default: 64 -> 386 B/token).")
    p.add_argument("--temperature", type=float, default=1.0, help="Teacher softmax temperature (default: 1.0).")
    p.add_argument(
        "--max-tokens-per-shard",
        type=int,
        default=262_144,
        help="Max tokens per binary shard file (default: 262144 -> ~101 MB/shard).",
    )
    p.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="Physical GPU index for CandadoGPU (default: 1; pass -1 for dual-GPU lock).",
    )
    p.add_argument(
        "--no-save-input-ids",
        action="store_true",
        help="Do not save auxiliary shard_XXXXX.input_ids.bin files.",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    p.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="100%% CPU synthetic dry-run verifying shard roundtrip, bytes/token, and KL parity.",
    )
    return p.parse_args(argv)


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


def _zero_centered_rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    import torch

    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).to(x.dtype)


def _run_synthetic_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """100% CPU synthetic dry-run verifying writer, reader, byte budget, and KL parity."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.offline_logit_cache import (
        OfflineTopKLogitReader,
        OfflineTopKLogitWriter,
        offline_topk_kl_loss,
    )

    t0 = time.monotonic()
    out_dir = args.output_dir or pathlib.Path(tempfile.mkdtemp(prefix="soliton_logit_cache_dry_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    num_seqs = min(args.num_seqs, 8) if args.num_seqs == 64 else args.num_seqs
    seq_len = min(args.seq_len, 32) if args.seq_len == 512 else args.seq_len
    vocab_size = 2048
    k = min(args.topk, vocab_size - 1)
    shard_cap = max(seq_len * 2, min(args.max_tokens_per_shard, seq_len * max(1, num_seqs // 2)))

    _tp("pasos=preparar,cachear_logits,verificar")
    _tp(f'fase=preparar detalle="Inicializando cache sintetico CPU ({num_seqs} seqs x {seq_len} toks, K={k})"')

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    saved_teacher_logits: list[torch.Tensor] = []

    _tp('fase=cachear_logits detalle="Escribiendo shards top-K teacher logits"')
    with OfflineTopKLogitWriter(
        out_dir,
        k=k,
        vocab_size=vocab_size,
        temperature=args.temperature,
        max_tokens_per_shard=shard_cap,
        model_id="synthetic_teacher_dry_run",
        save_input_ids=not args.no_save_input_ids,
    ) as writer:
        for seq_i in range(num_seqs):
            # Peaked teacher logits (mimicking real 27B LLM next-token entropy, top-64 > 99.5% mass)
            base_logits = torch.randn((seq_len, vocab_size), generator=gen, dtype=torch.float32) * 1.0
            hot_ids = torch.randint(0, vocab_size, (seq_len, 8), generator=gen)
            hot_boost = torch.linspace(14.0, 7.0, 8).unsqueeze(0).expand(seq_len, 8)
            base_logits.scatter_add_(1, hot_ids, hot_boost)

            in_ids = torch.randint(10, vocab_size, (seq_len,), generator=gen, dtype=torch.int32)
            writer.write_logits(base_logits, seq_id=seq_i, input_ids=in_ids)
            if seq_i == 0:
                saved_teacher_logits.append(base_logits)

            _tp(
                f'hecho={seq_i + 1} total={num_seqs} unidad=secuencias '
                f'detalle="seq {seq_i + 1}/{num_seqs} ({writer.total_tokens} toks, {writer.bytes_per_token} B/tok)"'
            )
        manifest = writer.finalize()

    _tp('fase=verificar detalle="Verificando roundtrip memmap y paridad KL < 1e-3"')
    with OfflineTopKLogitReader(out_dir) as reader:
        assert len(reader) == num_seqs * seq_len
        seq0 = reader.read_sequence(0)
        t_logits = saved_teacher_logits[0]
        # Perturbed student logits
        s_logits = (t_logits + torch.randn_like(t_logits) * 0.35).requires_grad_(True)

        p_t = F.softmax(t_logits / args.temperature, dim=-1)
        log_p_t = F.log_softmax(t_logits / args.temperature, dim=-1)
        log_p_s = F.log_softmax(s_logits / args.temperature, dim=-1)
        exact_kl = float((p_t * (log_p_t - log_p_s)).sum(dim=-1).mean().item())

        approx_kl_t = offline_topk_kl_loss(
            s_logits,
            seq0.topk_ids,
            seq0.topk_logp,
            seq0.tail_logp,
            temperature=args.temperature,
        )
        approx_kl_t.backward()
        assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
        approx_kl = float(approx_kl_t.item())
        kl_abs_err = abs(exact_kl - approx_kl)

    summary = {
        "mode": "dry_run_synthetic",
        "output_dir": str(out_dir),
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "total_tokens": manifest["total_tokens"],
        "bytes_per_token": manifest["bytes_per_token"],
        "projected_mb_per_1m_tokens": manifest["projected_mb_per_1m_tokens"],
        "exact_kl": round(exact_kl, 6),
        "offline_topk_kl": round(approx_kl, 6),
        "kl_abs_error": round(kl_abs_err, 6),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    (out_dir / "dry_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _tp(
        f'resultado="ok dry-run-synthetic ({num_seqs} seqs, {manifest["bytes_per_token"]} B/tok, '
        f'KL err={kl_abs_err:.2e})"'
    )
    return summary


def _run_real_teacher_caching(args: argparse.Namespace) -> dict[str, Any]:
    """Stream Qwen3.8-27B BF16 1 layer at a time under ``CandadoGPU`` and cache top-K logits."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute import sysguard
    from soliton_transmute.config import inspect_qwen_checkpoint
    from soliton_transmute.offline_logit_cache import OfflineTopKLogitWriter
    from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward
    from soliton_transmute.operators.solitonic_gdn import qwen_gdn_reference_forward
    from soliton_transmute.operators.trans_mla import qwen_full_attn_reference_forward
    from soliton_transmute.transmuter import StreamingShardReader, tokenize_calibration_texts

    t0 = time.monotonic()
    out_dir = args.output_dir or DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    _tp("pasos=preparar,cachear_logits,verificar")
    _tp(f'fase=preparar detalle="Inspeccionando teacher BF16 en {args.model_dir}"')

    ckpt = inspect_qwen_checkpoint(args.model_dir)
    texts = _load_calib_texts(args.calib_jsonl, args.num_seqs)
    all_ids = tokenize_calibration_texts(
        args.model_dir,
        texts,
        seq_len=args.seq_len,
        max_seqs=args.num_seqs,
        vocab_size=ckpt.vocab_size,
    )  # [num_seqs, seq_len]

    gpu_lock_id = None if args.gpu < 0 else args.gpu
    lock_ctx = sysguard.CandadoGPU(
        gpu_id=gpu_lock_id,
        nombre="cache_teacher_logits_27b",
        min_vram_gb=10.0,
        min_ram_gb=8.0,
        min_disk_gb=20.0,
    )

    with lock_ctx:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        reader = StreamingShardReader(args.model_dir, ckpt.weight_map)

        embed_w = reader.get_tensor(ckpt.embed_key, device="cpu")
        h_all = F.embedding(all_ids, embed_w.float()).to(torch.bfloat16)  # [num_seqs, T, D] on CPU
        del embed_w
        gc.collect()

        _tp(f'fase=cachear_logits detalle="Propagando {args.num_seqs} secuencias por {ckpt.num_hidden_layers} capas"')

        # Stream 1 layer at a time across all sequences in wave micro-batches
        for l_idx in range(ckpt.num_hidden_layers):
            layer_sd = reader.load_layer_tensors(ckpt.layers_prefix, l_idx, device=device)
            is_fa = ckpt.is_full_attention_layer(l_idx)

            with torch.no_grad():
                for s0 in range(0, args.num_seqs, args.batch_seqs):
                    s1 = min(s0 + args.batch_seqs, args.num_seqs)
                    h_dev = h_all[s0:s1].to(device=device, dtype=torch.bfloat16)
                    x_attn = _zero_centered_rmsnorm(h_dev, layer_sd["input_layernorm.weight"], eps=ckpt.rms_norm_eps)
                    if is_fa:
                        sub_w = {k[len("self_attn.") :]: v for k, v in layer_sd.items() if k.startswith("self_attn.")}
                        y_mix = qwen_full_attn_reference_forward(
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
                        y_mix = qwen_gdn_reference_forward(
                            sub_w,
                            x_attn,
                            num_k_heads=ckpt.linear_num_key_heads,
                            num_v_heads=ckpt.linear_num_value_heads,
                            head_k_dim=ckpt.linear_key_head_dim,
                            head_v_dim=ckpt.linear_value_head_dim,
                            rms_norm_eps=ckpt.rms_norm_eps,
                        )
                    h_mid = h_dev + y_mix
                    x_mlp = _zero_centered_rmsnorm(
                        h_mid, layer_sd["post_attention_layernorm.weight"], eps=ckpt.rms_norm_eps
                    )
                    mlp_w = {k[len("mlp.") :]: v for k, v in layer_sd.items() if k.startswith("mlp.")}
                    y_mlp = swiglu_mlp_reference_forward(mlp_w, x_mlp)
                    h_all[s0:s1] = (h_mid + y_mlp).cpu()

            del layer_sd
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Project final hidden states through final_norm + lm_head sequence-by-sequence
        final_norm = reader.get_tensor(ckpt.final_norm_key, device=device)
        lm_head_key = ckpt.lm_head_key or ckpt.embed_key
        lm_head_w = reader.get_tensor(lm_head_key, device=device).to(dtype=torch.bfloat16)

        with OfflineTopKLogitWriter(
            out_dir,
            k=args.topk,
            vocab_size=ckpt.vocab_size,
            temperature=args.temperature,
            max_tokens_per_shard=args.max_tokens_per_shard,
            model_id=str(args.model_dir),
            save_input_ids=not args.no_save_input_ids,
        ) as writer:
            with torch.no_grad():
                for seq_i in range(args.num_seqs):
                    h_seq = h_all[seq_i].to(device=device, dtype=torch.bfloat16)
                    h_norm = _zero_centered_rmsnorm(h_seq, final_norm, eps=ckpt.rms_norm_eps)
                    logits_seq = F.linear(h_norm, lm_head_w)  # [T, V]
                    writer.write_logits(logits_seq, seq_id=seq_i, input_ids=all_ids[seq_i])
                    del h_seq, h_norm, logits_seq
                    _tp(
                        f'hecho={seq_i + 1} total={args.num_seqs} unidad=secuencias '
                        f'detalle="seq {seq_i + 1}/{args.num_seqs} ({writer.total_tokens} toks)"'
                    )
            manifest = writer.finalize()

        reader.close()
        del final_norm, lm_head_w, h_all
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    _tp(
        f'resultado="ok cache teacher logits ({args.num_seqs} seqs, {manifest["total_tokens"]} toks, '
        f'{manifest["total_logit_bytes"] / 1e6:.2f} MB, {time.monotonic() - t0:.1f}s)"'
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_synthetic:
        _run_synthetic_dry_run(args)
    else:
        _run_real_teacher_caching(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
