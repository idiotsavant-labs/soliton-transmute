#!/usr/bin/env python3
"""CPU-only testspane runner for ``soliton_transmute.quant_v3`` unit tests.

Emits linear ``@@TP hecho=i total=N unidad=casos`` progress and exact numerical metrics
for every test case. Strictly isolates from GPUs via ``CUDA_VISIBLE_DEVICES=""``.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

# Enforce 100% CPU isolation before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tests.test_quant_v3 import ALL_TESTS  # noqa: E402


def main() -> int:
    total = len(ALL_TESTS)
    print("@@TP pasos=unit_tests", flush=True)
    print(f'@@TP fase=unit_tests tope=600 detalle="Corriendo {total} casos quant_v3 en CPU"', flush=True)
    print(f'@@TP hecho=0 total={total} unidad=casos detalle="Inicio"', flush=True)

    passed = 0
    failed = 0
    all_metrics: dict[str, object] = {}

    for idx, (name, fn) in enumerate(ALL_TESTS, start=1):
        t0 = time.perf_counter()
        try:
            metrics = fn()
            dt = time.perf_counter() - t0
            passed += 1
            all_metrics[name] = {"status": "ok", "elapsed_s": round(dt, 3), "metrics": metrics}
            print(
                f'@@TP hecho={idx} total={total} unidad=casos detalle="ok {name} ({dt:.2f}s)"',
                flush=True,
            )
            print(f'@@TP resultado="ok {name}: {json.dumps(metrics, ensure_ascii=False)}"', flush=True)
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            failed += 1
            all_metrics[name] = {"status": "MAL", "elapsed_s": round(dt, 3), "error": str(exc)}
            print(
                f'@@TP hecho={idx} total={total} unidad=casos detalle="MAL {name} ({dt:.2f}s)"',
                flush=True,
            )
            print(f'@@TP resultado="MAL {name}: {exc}"', flush=True)
            traceback.print_exc()

    print("\n=== QUANT_V3_METRICS_SUMMARY ===", flush=True)
    print(json.dumps(all_metrics, indent=2, ensure_ascii=False), flush=True)
    if failed > 0:
        print(f'@@TP resultado="MAL {passed}/{total} casos pasaron ({failed} fallaron)"', flush=True)
        return 1
    print(f'@@TP resultado="ok {passed}/{total} casos quant_v3 pasaron en CPU"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
