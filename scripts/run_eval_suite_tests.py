#!/usr/bin/env python3
"""Ejecutor instrumentado @@TP para la suite unitaria eval_suite (100% CPU).

Disenado para ejecutarse bajo:
    testspane-run --nombre "soliton-eval-suite-unit" --pasos "unit_tests" \
      --tope 600 --silencio 120 -- \
      /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
      /home/usuario/proyectos/soliton-transmute/scripts/run_eval_suite_tests.py
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import unittest

# Regla dura: 100% CPU, cero acceso a GPU 0 o GPU 1
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tests import test_eval_suite  # noqa: E402


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _aplanar_suite(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    casos: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            casos.extend(_aplanar_suite(item))
        else:
            casos.append(item)
    return casos


def main() -> int:
    t_inicio = time.monotonic()
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(test_eval_suite)
    casos = _aplanar_suite(suite)
    total = len(casos)

    _tp("pasos=unit_tests")
    _tp(f'fase=unit_tests tope=600 detalle="Corriendo {total} casos unitarios eval_suite (CPU)"')
    _tp(f'hecho=0 total={total} unidad=casos detalle="Inicio suite"')

    pasados = 0
    fallos: list[tuple[str, str]] = []

    for idx, caso in enumerate(casos, start=1):
        nombre = caso.id().split(".")[-1]
        res = unittest.TestResult()
        t0 = time.monotonic()
        caso.run(res)
        dt_ms = (time.monotonic() - t0) * 1000.0

        if res.wasSuccessful():
            pasados += 1
            print(f"[PASS] {nombre} ({dt_ms:.1f} ms)", flush=True)
            _tp(f'hecho={idx} total={total} unidad=casos detalle="PASS {nombre} ({dt_ms:.0f}ms)"')
        else:
            traza = ""
            if res.failures:
                traza = res.failures[0][1]
            elif res.errors:
                traza = res.errors[0][1]
            fallos.append((nombre, traza))
            print(f"[FAIL] {nombre} ({dt_ms:.1f} ms)\n{traza}", flush=True)
            _tp(f'hecho={idx} total={total} unidad=casos detalle="FAIL {nombre}"')

    duracion = time.monotonic() - t_inicio
    print("\n=== METRICAS NUMERICAS MEDIDAS ===", flush=True)
    print(json.dumps(test_eval_suite.METRICAS_REGISTRADAS, indent=2, ensure_ascii=False), flush=True)

    if not fallos:
        _tp(f'resultado="ok unit_tests: {pasados}/{total} casos pasaron en {duracion:.2f}s (100% CPU)"')
        return 0

    nombres_fail = ", ".join(n for n, _ in fallos)
    _tp(f'resultado="MAL unit_tests: {len(fallos)}/{total} fallaron ({nombres_fail})"')
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
