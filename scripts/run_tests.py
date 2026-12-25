#!/usr/bin/env python3
"""Unit test runner for soliton-transmute with mandatory linear @@TP progress."""

from __future__ import annotations

import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tests.test_operators import ALL_TESTS  # noqa: E402


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def main() -> int:
    total = len(ALL_TESTS)
    _tp("pasos=unit_tests")
    _tp(f'fase=unit_tests tope=600 detalle="Corriendo {total} tests matematicos"')

    passed = 0
    failed = 0
    t_all = time.monotonic()

    for idx, (name, fn) in enumerate(ALL_TESTS, start=1):
        t0 = time.monotonic()
        _tp(f'hecho={idx - 1} total={total} unidad=casos detalle="Ejecutando {name}"')
        try:
            detail = fn()
            dt = time.monotonic() - t0
            passed += 1
            print(f"[PASS] {name} ({dt:.2f}s): {detail}", flush=True)
            _tp(f'resultado="ok {name} ({dt:.2f}s): {detail}"')
        except Exception as exc:  # noqa: BLE001
            dt = time.monotonic() - t0
            failed += 1
            print(f"[FAIL] {name} ({dt:.2f}s): {exc}", flush=True)
            traceback.print_exc()
            _tp(f'resultado="MAL {name} ({dt:.2f}s): {exc}"')
        _tp(f'hecho={idx} total={total} unidad=casos detalle="{name}"')

    elapsed = time.monotonic() - t_all
    if failed == 0:
        _tp(f'resultado="ok unit_tests: {passed}/{total} pasaron en {elapsed:.2f}s"')
        return 0
    _tp(f'resultado="MAL unit_tests: {passed}/{total} pasaron, {failed} fallaron en {elapsed:.2f}s"')
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
