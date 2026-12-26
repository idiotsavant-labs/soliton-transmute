#!/usr/bin/env python3
"""Streaming CLI exporter for Apple Silicon MLX Soliton-Core checkpoints.

Wraps `soliton_transmute.mlx_backend.exporter_mlx`:
  - Emits `config.json` + `soliton_mlx_manifest.json` matching the chosen Apple Silicon profile
    (`apple_mlx_compact`, `apple_mlx_balanced`, `apple_mlx_hq`, `apple_mlx_q8`).
  - Streams Hugging Face safetensors shards layer-by-layer (low RAM) and packs linear weights
    using `pack_mlx_affine_linear` (2/3/4/6/8-bit affine `uint32` + optional rank-32 Bound-State SVD),
    while keeping Zone 1 scalar invariants (`A_log`, `dt_bias`, `conv1d`, `norm`, `in_proj_a/b`) protected.
  - Supports `--dry-run` for instant plan/manifest verification with zero weight writing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from soliton_transmute.mlx_backend.exporter_mlx import (  # noqa: E402
    VALID_APPLE_MLX_PROFILES,
    build_mlx_config_dict,
    build_mlx_manifest_dict,
    pack_mlx_affine_linear,
)
from soliton_transmute.mlx_backend.hybrid_cache import (  # noqa: E402
    APPLE_SILICON_SPECS,
    estimate_apple_silicon_profile,
)


def _find_model_config(model_dir: Path) -> dict[str, Any]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        merged = dict(cfg)
        merged.update(cfg["text_config"])
        return merged
    return cfg


def _layer_quant_spec(
    tensor_name: str,
    quant_map: dict[str, Any],
    default_bits: int,
    default_group: int,
) -> dict[str, Any] | None:
    """Resolve per-tensor MLX quantization config (None => keep unquantized FP16/BF16/FP32)."""
    if not tensor_name.endswith(".weight"):
        return None
    mod_name = tensor_name[: -len(".weight")]
    # Strip language_model. prefix for VL checkpoints (e.g. Qwen3.5-4B)
    norm_mod = mod_name.replace("model.language_model.", "model.")

    # Zone 1 protected norms, conv1d, A_log, dt_bias, visual encoder
    protected_suffixes = (
        "layernorm",
        "norm",
        "conv1d",
        "A_log",
        "dt_bias",
    )
    if norm_mod.startswith("model.visual.") or any(norm_mod.endswith(s) for s in protected_suffixes):
        return None

    for key in (norm_mod, mod_name):
        if key in quant_map:
            entry = quant_map[key]
            if entry is False:
                return None
            if isinstance(entry, dict):
                return entry

    return {"bits": default_bits, "group_size": default_group}


def export_mlx_streaming(
    model_dir: Path,
    out_dir: Path,
    *,
    profile: str,
    apple_gen: str,
    mla_c_kv_dim: int,
    k_rope_mode: str,
    swa_window: int,
    max_layers: int | None,
    dry_run: bool,
) -> dict[str, Any]:
    cfg = _find_model_config(model_dir)
    num_layers = int(cfg.get("num_hidden_layers", 32))
    if max_layers is not None:
        num_layers = min(num_layers, int(max_layers))
    hidden_size = int(cfg.get("hidden_size", 2560))
    intermediate_size = int(cfg.get("intermediate_size", 9216))
    vocab_size = int(cfg.get("vocab_size", 248_320))

    swa_layers = tuple(i for i in range(num_layers) if (i + 1) % 4 == 0)[: max(1, num_layers // 16)]
    mlx_cfg = build_mlx_config_dict(
        profile=profile,
        apple_gen=apple_gen,
        mla_c_kv_dim=mla_c_kv_dim,
        mla_k_norm_absorbed=True,
        swa_window=swa_window,
        swa_zone1_layers=swa_layers,
        num_layers=num_layers,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    mlx_manifest = build_mlx_manifest_dict(
        profile=profile,
        apple_gen=apple_gen,
        mla_c_kv_dim=mla_c_kv_dim,
        k_rope_mode=k_rope_mode,
        swa_window=swa_window,
        swa_zone1_layers=swa_layers,
    )

    shards = sorted(model_dir.glob("*.safetensors"))
    print("@@TP pasos=plan,export_weights,manifest", flush=True)
    print(f'@@TP fase=plan tope=60 detalle="Planificando export MLX {profile} ({apple_gen})"', flush=True)
    print(
        f"  [plan] model={model_dir.name} | L={num_layers} D={hidden_size} I={intermediate_size} V={vocab_size} | "
        f"shards={len(shards)} | profile={profile} | apple_gen={apple_gen} | dry_run={dry_run}",
        flush=True,
    )
    for chip in ("m1_pro_32gb", "m3_max_36gb", "m4_pro_24gb"):
        if chip in APPLE_SILICON_SPECS:
            est = estimate_apple_silicon_profile(
                chip,
                quant_profile=profile,
                context_len=16384,
                k_rope_mode=k_rope_mode,
                c_kv_dim=mla_c_kv_dim,
            )
            print(
                f"  [est] {chip}: total={est.total_mem_gb:.2f} GB (fits_wired={est.fits_default_wired}) | "
                f"est_tok_s={est.tok_s_low:.1f}-{est.tok_s_high:.1f}",
                flush=True,
            )
    print('@@TP hecho=1 total=1 unidad=planes detalle="Plan MLX listo"', flush=True)

    if dry_run:
        print('@@TP fase=export_weights tope=60 detalle="Dry-run: omitiendo escritura de pesos"', flush=True)
        print('@@TP hecho=1 total=1 unidad=shards detalle="Dry-run OK"', flush=True)
        print('@@TP fase=manifest tope=60 detalle="Dry-run: verificando JSON de config y manifest"', flush=True)
        _ = json.dumps(mlx_cfg)
        _ = json.dumps(mlx_manifest)
        print('@@TP hecho=1 total=1 unidad=archivos detalle="JSON valido (dry-run)"', flush=True)
        print(f'@@TP resultado="ok dry-run MLX {profile} ({num_layers}L, {len(shards)} shards)"', flush=True)
        return {"dry_run": True, "num_layers": num_layers, "shards": len(shards), "profile": profile}

    import torch
    from safetensors.torch import safe_open, save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_dtype = torch.float16 if apple_gen == "m1_m2" else torch.bfloat16
    quant_map = mlx_cfg["quantization"]
    default_bits = int(quant_map["bits"])
    default_group = int(quant_map["group_size"])

    print(f'@@TP fase=export_weights tope=3600 detalle="Empaquetando {len(shards)} shards MLX ({profile})"', flush=True)
    t0 = time.perf_counter()
    weight_map: dict[str, str] = {}
    total_quant_tensors = 0
    total_fp_tensors = 0
    total_bytes = 0

    for s_idx, shard_path in enumerate(shards, 1):
        out_tensors: dict[str, torch.Tensor] = {}
        out_shard_name = f"model-{s_idx:05d}-of-{len(shards):05d}.safetensors"
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for name in sf.keys():
                # Skip layers beyond max_layers if requested
                if ".layers." in name:
                    after = name.split(".layers.", 1)[1]
                    l_str = after.split(".", 1)[0]
                    if l_str.isdigit() and int(l_str) >= num_layers:
                        continue
                tensor = sf.get_tensor(name)
                qspec = _layer_quant_spec(name, quant_map, default_bits, default_group)
                if (
                    qspec is not None
                    and tensor.ndim == 2
                    and tensor.shape[1] % int(qspec.get("group_size", default_group)) == 0
                ):
                    bits = int(qspec.get("bits", default_bits))
                    gsz = int(qspec.get("group_size", default_group))
                    svd_r = int(qspec.get("svd_rank", 0))
                    packed = pack_mlx_affine_linear(
                        tensor,
                        bits=bits,
                        group_size=gsz,
                        dtype=runtime_dtype,
                        svd_rank=svd_r,
                    )
                    base = name[: -len(".weight")]
                    for sub_k, sub_t in packed.items():
                        full_k = f"{base}.{sub_k}"
                        out_tensors[full_k] = sub_t.contiguous()
                        weight_map[full_k] = out_shard_name
                        total_bytes += sub_t.numel() * sub_t.element_size()
                    total_quant_tensors += 1
                else:
                    out_t = tensor.to(torch.float32 if tensor.ndim == 1 else runtime_dtype).contiguous()
                    out_tensors[name] = out_t
                    weight_map[name] = out_shard_name
                    total_bytes += out_t.numel() * out_t.element_size()
                    total_fp_tensors += 1

        if out_tensors:
            save_file(out_tensors, str(out_dir / out_shard_name))
        print(
            f'@@TP hecho={s_idx} total={len(shards)} unidad=shards '
            f'detalle="{out_shard_name} ({total_bytes / (1024**3):.2f} GiB)"',
            flush=True,
        )

    print('@@TP fase=manifest tope=60 detalle="Escribiendo config.json, index y soliton_mlx_manifest.json"', flush=True)
    (out_dir / "config.json").write_text(json.dumps(mlx_cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "soliton_mlx_manifest.json").write_text(json.dumps(mlx_manifest, indent=2) + "\n", encoding="utf-8")
    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    print('@@TP hecho=1 total=1 unidad=archivos detalle="Manifests escritos"', flush=True)

    elapsed_s = time.perf_counter() - t0
    print(
        f'@@TP resultado="ok Export MLX {profile}: {total_bytes / (1024**3):.2f} GiB '
        f'({total_quant_tensors} quant + {total_fp_tensors} fp) en {elapsed_s:.1f}s"',
        flush=True,
    )
    return {
        "dry_run": False,
        "out_dir": str(out_dir),
        "total_bytes": total_bytes,
        "quant_tensors": total_quant_tensors,
        "fp_tensors": total_fp_tensors,
        "elapsed_s": elapsed_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Streaming CLI exporter for Apple Silicon MLX Soliton-Core models")
    ap.add_argument("--model", type=Path, required=True, help="Local HF Qwen3.5 checkpoint directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for MLX Soliton checkpoint")
    ap.add_argument("--profile", choices=list(VALID_APPLE_MLX_PROFILES), default="apple_mlx_balanced")
    ap.add_argument("--apple-gen", choices=("m1_m2", "m3_m4"), default="m1_m2")
    ap.add_argument("--mla-c-kv-dim", type=int, default=512)
    ap.add_argument("--k-rope-mode", choices=("fp16", "q8"), default="fp16")
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Validate plan & manifests without writing weights")
    args = ap.parse_args()

    export_mlx_streaming(
        args.model,
        args.out_dir,
        profile=args.profile,
        apple_gen=args.apple_gen,
        mla_c_kv_dim=args.mla_c_kv_dim,
        k_rope_mode=args.k_rope_mode,
        swa_window=args.swa_window,
        max_layers=args.max_layers,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
