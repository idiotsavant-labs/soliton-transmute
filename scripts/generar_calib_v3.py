#!/usr/bin/env python3
"""CLI wrapper to generate persistent stratified ``calib_v3`` corpus (100% CPU).

Builds 128 stratified multi-regime sequences strictly from locally cached HuggingFace
datasets (50% agentic coding, 30% long ``<think>`` HLE/GPQA, 20% multimodal/spatial
geometry) and saves them to ``outputs/calib_v3_27b.jsonl`` alongside a summary manifest.
Emits linear ``@@TP hecho=<val> total=<max> unidad=<unit>`` telemetry in every stage.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from dataclasses import asdict
from typing import Sequence

# Enforce 100% CPU execution (never touch GPU 0 or GPU 1)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute.quant_v3.calib_v3 import (  # noqa: E402
    DEFAULT_HF_HUB_CACHE,
    REGIME_RATIOS,
    CalibV3Config,
    build_calib_v3,
)

DEFAULT_OUT_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generador CPU-only del corpus estratificado calib_v3 (50/30/20)."
    )
    p.add_argument(
        "--num-samples",
        type=int,
        default=128,
        help="Numero total de muestras estratificadas a construir (default: 128).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista de muestreo y empaquetado (default: 42).",
    )
    p.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUT_JSONL,
        help=f"Ruta del archivo JSONL de salida (default: {DEFAULT_OUT_JSONL}).",
    )
    p.add_argument(
        "--hub-dir",
        type=pathlib.Path,
        default=DEFAULT_HF_HUB_CACHE,
        help="Directorio local de cache HuggingFace hub.",
    )
    p.add_argument(
        "--max-rows-per-file",
        type=int,
        default=256,
        help="Maximo de filas leidas por archivo fuente (default: 256).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.monotonic()

    _tp("pasos=construir_corpus,guardar")

    # Stage 1: construir_corpus
    cfg = CalibV3Config(
        hub_dir=args.hub_dir,
        num_samples=args.num_samples,
        seed=args.seed,
        ratios=dict(REGIME_RATIOS),
        max_rows_per_file=args.max_rows_per_file,
        pack_long_sequences=True,
        emit_tp=True,
        phase_name="construir_corpus",
        allow_synthetic_fallback=False,
    )
    samples = build_calib_v3(cfg)

    by_regime: dict[str, int] = {}
    tokens_by_regime: dict[str, int] = {}
    sources_seen: set[str] = set()
    for s in samples:
        by_regime[s.regime] = by_regime.get(s.regime, 0) + 1
        tokens_by_regime[s.regime] = tokens_by_regime.get(s.regime, 0) + s.est_tokens
        sources_seen.update(s.source_datasets)

    total_tokens = sum(tokens_by_regime.values())
    _tp(
        f'resultado="ok construir_corpus: {len(samples)} muestras '
        f'(code={by_regime.get("agentic_code", 0)}, think={by_regime.get("long_think", 0)}, '
        f'spatial={by_regime.get("multimodal_spatial", 0)}, ~{total_tokens:,} tok)"'
    )

    # Stage 2: guardar
    out_jsonl = pathlib.Path(args.output)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_jsonl.with_name(out_jsonl.stem + "_manifest.json")

    _tp(f'fase=guardar tope=120 detalle="Escribiendo {out_jsonl.name} y manifiesto"')
    n_total = len(samples)
    bytes_written = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for idx, s in enumerate(samples, start=1):
            line = json.dumps(asdict(s), ensure_ascii=False) + "\n"
            f.write(line)
            bytes_written += len(line.encode("utf-8"))
            if idx % 8 == 0 or idx == n_total:
                _tp(
                    f'hecho={idx} total={n_total} unidad=lineas '
                    f'detalle="{bytes_written / 1e6:.2f} MB escritos"'
                )

    summary = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "seed": args.seed,
        "num_samples": n_total,
        "counts_by_regime": by_regime,
        "ratios_actual": {k: round(v / max(1, n_total), 4) for k, v in by_regime.items()},
        "est_tokens_by_regime": tokens_by_regime,
        "total_est_tokens": total_tokens,
        "jsonl_path": str(out_jsonl),
        "jsonl_bytes": bytes_written,
        "sources_used": sorted(sources_seen),
    }
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    _tp(
        f'resultado="ok guardar: {out_jsonl} ({bytes_written / 1e6:.2f} MB, '
        f'{len(sources_seen)} datasets locales)"'
    )
    print("\n=== CALIB_V3_27B_SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
