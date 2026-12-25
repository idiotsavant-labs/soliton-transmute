#!/usr/bin/env python3
"""Streaming layer-by-layer conversion of orcarouter/Qwen3.8-27B-Uncensored BF16
into Soliton-Core Profile A (`bridge`) on GPU 1 under sysguard + testspane-run.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

# Pin GPU 1 BEFORE importing torch so GPU 0 is never touched or initialized
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute import sysguard  # noqa: E402

SRC_27B = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
DST_27B = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_BRIDGE_OUT",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_soliton_bridge_bf16",
    )
)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def main() -> int:
    _tp("pasos=verificar_salud,convertir_27b,verificar_salida")
    _tp('fase=verificar_salud tope=60 detalle="Verificando disco >= 90G, RAM >= 12G y GPU 1 libre"')
    _tp('hecho=0 total=1 unidad=chequeos detalle="Consultando sysguard"')
    ok, msg = sysguard.verificar_salud(min_disk_gb=90.0, min_ram_gb=12.0, gpu_id=1, min_vram_gb=14.0)
    if not ok:
        _tp(f'resultado="MAL verificar_salud: {msg}"')
        return 1
    if not (SRC_27B / "config.json").is_file():
        _tp(f'resultado="MAL verificar_salud: falta {SRC_27B}/config.json"')
        return 1
    _tp(f'hecho=1 total=1 unidad=chequeos detalle="{msg}"')
    _tp(f'resultado="ok verificar_salud: {msg}"')

    from soliton_transmute.config import TransmuteRecipe, inspect_qwen_checkpoint  # noqa: PLC0415
    from soliton_transmute.transmuter import convert_checkpoint  # noqa: PLC0415

    ckpt = inspect_qwen_checkpoint(SRC_27B)
    recipe = TransmuteRecipe.profile_bridge(ckpt)
    # 27B Profile A: preserve D=5120 & L=64, c_kv=512 TransMLA+PESQ,
    # 50% shared SwiGLU core + 8 micro-experts top-2, H:16->48 exact key decoupling,
    # exact step-0 SO(2)^64 + BBP/GL + Darboux-Split
    recipe.mla_c_kv_dim = 512
    recipe.moe_shared_ratio = 0.50
    recipe.moe_num_experts = 8
    recipe.moe_top_k = 2
    recipe.gdn_decouple_key_heads = True

    _tp('fase=convertir_27b tope=10800 detalle="Transmutando 64 capas 27B BF16 -> Soliton-Core Bridge (GPU 1)"')
    report = convert_checkpoint(
        SRC_27B,
        DST_27B,
        recipe=recipe,
        device="cuda:0",  # Physical GPU 1
        gpu_id=1,
        manage_gpu_lock=True,
        emit_tp=True,
        calib_num_seqs=6,
    )

    agg = report.get("aggregate", {})
    _tp(
        f'resultado="ok convertir_27b: gdn_cos={agg.get("mean_gdn_cos", 0):.6f} '
        f'mla_cos={agg.get("mean_mla_cos", 0):.6f} mlp_cos={agg.get("mean_mlp_cos", 0):.6f} '
        f'size={agg.get("total_checkpoint_gb", 0):.2f}GB"'
    )

    _tp('fase=verificar_salida tope=120 detalle="Verificando safetensors y config.json de salida"')
    _tp('hecho=0 total=2 unidad=archivos detalle="Validando config.json"')
    cfg_ok = (DST_27B / "config.json").is_file()
    _tp('hecho=1 total=2 unidad=archivos detalle="Validando model.safetensors.index.json"')
    idx_path = DST_27B / "model.safetensors.index.json"
    idx_ok = idx_path.is_file()
    n_shards = 0
    if idx_ok:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(idx.get("weight_map", {}).values()))
        n_shards = len(shards)
        faltan = [s for s in shards if not (DST_27B / s).is_file()]
        if faltan:
            _tp(f'resultado="MAL verificar_salida: faltan {len(faltan)} shards"')
            return 1
    _tp('hecho=2 total=2 unidad=archivos detalle="Salida verificada"')
    if not (cfg_ok and idx_ok):
        _tp('resultado="MAL verificar_salida: faltan archivos de salida"')
        return 1
    _tp(f'resultado="ok verificar_salida: {n_shards} shards completos en {DST_27B}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
