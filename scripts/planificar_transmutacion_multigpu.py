#!/usr/bin/env python3
"""Planificador y simulador CLI del Transmutador Distribuido Multi-GPU Soliton (27B-671B+).

Ejemplos:
  python scripts/planificar_transmutacion_multigpu.py --model deepseek-250b-moe --gpus 24,24
  python scripts/planificar_transmutacion_multigpu.py --model deepseek-671b-moe --gpus 24,24,32 --json
  python scripts/planificar_transmutacion_multigpu.py --model deepseek-250b-moe --gpus 24,24,24 --dry-run-exec
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
from typing import Any

import torch

# Permitir ejecucion directa sin instalacion editable
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from soliton_transmute.distributed import (  # noqa: E402
    HardwareTopology,
    LayerSpec,
    LazyShardIndex,
    ModelArchSpec,
    MultiGPUTransmuteOrchestrator,
    plan_transmutation,
)


def _resolve_model(model_arg: str) -> ModelArchSpec:
    p = pathlib.Path(model_arg)
    if p.exists():
        return ModelArchSpec.from_hf_config(p)
    return ModelArchSpec.preset(model_arg)


def _run_synthetic_dry_run(
    model: ModelArchSpec,
    topology: HardwareTopology,
    *,
    target_bits: float,
    relay_mode: str,
) -> dict[str, Any]:
    """Ejecuta una transmutacion out-of-core sintetica multi-worker (Dense + MoE) con @@TP."""
    torch.manual_seed(2026)
    num_workers = topology.num_gpus
    vram_weights = topology.vram_weights()
    quant_bits = 3 if target_bits <= 3.3 else 4

    # Construir un modelo sintetico representativo (4 capas: 1 Dense + 3 MoE si es MoE, o 4 Dense)
    hidden = 64
    inter = 96
    moe_inter = 48
    num_experts = 16 if model.is_moe else 0
    num_layers = 4
    num_seqs = 8
    seq_len = 8

    # Indice sintetico de 2 shards (2 capas por shard -> peak_active_shards == 1)
    weight_map: dict[str, str] = {}
    shard_sizes: dict[str, int] = {}
    layers: list[LayerSpec] = []

    for lidx in range(num_layers):
        shard_name = f"model-{(lidx // 2) + 1:05d}-of-00002.safetensors"
        shard_sizes[shard_name] = 4_900_000_000
        if model.is_moe and lidx >= 1:
            experts = []
            for e in range(num_experts):
                weight_map[f"model.layers.{lidx}.mlp.experts.{e}.gate_proj.weight"] = shard_name
                weight_map[f"model.layers.{lidx}.mlp.experts.{e}.up_proj.weight"] = shard_name
                weight_map[f"model.layers.{lidx}.mlp.experts.{e}.down_proj.weight"] = shard_name
                experts.append(
                    {
                        "gate_proj": torch.randn(moe_inter, hidden) * 0.05,
                        "up_proj": torch.randn(moe_inter, hidden) * 0.05,
                        "down_proj": torch.randn(hidden, moe_inter) * 0.05,
                    }
                )
            router_w = torch.randn(num_experts, hidden) * 0.1
            layers.append(
                LayerSpec(
                    layer_index=lidx,
                    layer_type="moe",
                    moe_experts=experts,
                    router_weight=router_w,
                    top_k=2,
                    bits=quant_bits,
                    group_size=32,
                )
            )
        else:
            weight_map[f"model.layers.{lidx}.mlp.gate_proj.weight"] = shard_name
            weight_map[f"model.layers.{lidx}.mlp.up_proj.weight"] = shard_name
            weight_map[f"model.layers.{lidx}.mlp.down_proj.weight"] = shard_name
            layers.append(
                LayerSpec(
                    layer_index=lidx,
                    layer_type="dense",
                    dense_weights={
                        "gate_proj": torch.randn(inter, hidden) * 0.05,
                        "up_proj": torch.randn(inter, hidden) * 0.05,
                        "down_proj": torch.randn(hidden, inter) * 0.05,
                    },
                    bits=quant_bits,
                    group_size=32,
                )
            )

    shard_index = LazyShardIndex(weight_map, shard_sizes_bytes=shard_sizes)
    x0 = torch.randn(num_seqs, seq_len, hidden, dtype=torch.float32)

    # En CPU siempre usamos N hilos worker sin asignar VRAM (CUDA_VISIBLE_DEVICES="" seguro)
    devices = [torch.device("cpu")] * num_workers
    orchestrator = MultiGPUTransmuteOrchestrator(
        devices=devices,
        vram_weights=vram_weights,
        micro_batch_size=4,
        emit_tp=True,
    )

    with tempfile.TemporaryDirectory(prefix="soliton_multigpu_dryrun_") as tmpdir:
        res = orchestrator.run_layer_pipeline(
            layers,
            x0,
            checkpoint_dir=tmpdir,
            relay_mode=relay_mode,
            shard_index=shard_index,
        )
        return {
            "dry_run_status": "ok",
            "workers": num_workers,
            "vram_weights": [round(w, 4) for w in vram_weights],
            "completed_layers": res["completed_layers"],
            "relay_mode": relay_mode,
            "quant_bits": quant_bits,
            "shard_stats": res["shard_stats"],
            "final_activation_norm": round(float(res["final_activations"].norm().item()), 6),
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Planificador y dry-run del Transmutador Distribuido Multi-GPU Soliton (27B-671B+)."
    )
    p.add_argument(
        "--model",
        default="deepseek-250b-moe",
        help="Preset (deepseek-250b-moe | deepseek-671b-moe | dense-250b | qwen3.8-27b) o ruta a config.json",
    )
    p.add_argument(
        "--gpus",
        default="24,24",
        help="Lista de VRAM por GPU en GB (ej. 24,24 | 24,24,24 | 24,24,32) o 'auto'",
    )
    p.add_argument("--ram-gb", type=float, default=64.0, help="Host RAM disponible en GB (default: 64)")
    p.add_argument("--disk-gb", type=float, default=250.0, help="Disco libre disponible en GB (default: 250)")
    p.add_argument("--target-bits", type=float, default=3.25, help="Bits objetivo por peso (default: 3.25)")
    p.add_argument("--calib-tokens", type=int, default=131072, help="Tokens de calibracion Pass-1 (default: 131072)")
    p.add_argument("--no-pull-evict", action="store_true", help="Desactivar pull-evict en el calculo de disco")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emitir plan completo en JSON")
    p.add_argument(
        "--dry-run-exec",
        action="store_true",
        help="Ejecutar simulacion end-to-end multi-worker (Dense + MoE) con progreso lineal @@TP",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = _resolve_model(args.model)
    topology = HardwareTopology.parse_gpu_spec(
        args.gpus,
        host_ram_gb=args.ram_gb,
        free_disk_gb=args.disk_gb,
    )
    plan = plan_transmutation(
        model,
        topology,
        target_bits=args.target_bits,
        calib_tokens=args.calib_tokens,
        pull_evict=not args.no_pull_evict,
    )

    dry_run_summary: dict[str, Any] | None = None
    if args.dry_run_exec:
        dry_run_summary = _run_synthetic_dry_run(
            model,
            topology,
            target_bits=args.target_bits,
            relay_mode=plan.relay_mode,
        )

    if args.as_json:
        out: dict[str, Any] = {"plan": plan.to_dict()}
        if dry_run_summary is not None:
            out["dry_run"] = dry_run_summary
        print(json.dumps(out, indent=2))
    else:
        print(plan.format_report())
        if dry_run_summary is not None:
            print("")
            print("=== Dry-Run Multi-Worker Execution Summary ===")
            print(json.dumps(dry_run_summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
