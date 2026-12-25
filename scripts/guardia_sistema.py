#!/usr/bin/env python3
"""Worker 1 — Guardia continuo del sistema anti-OOM, anti-disco-lleno y anti-colision GPU.

Corre bajo ``testspane-run`` y emite progreso lineal cada 15s.
NUNCA toca ni mata procesos externos (p.ej. broadcast-appliance en GPU 0 o hf-publish-v3).
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import sys
import time

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute import sysguard  # noqa: E402

FIN_SENTINEL = ROOT / ".GUARDIA_FIN"
LOG_JSONL = ROOT / "logs" / "guardia_sistema.jsonl"

MIN_DISK_GB = float(os.environ.get("SOLITON_GUARD_MIN_DISK_GB", "45.0"))
MIN_RAM_GB = float(os.environ.get("SOLITON_GUARD_MIN_RAM_GB", "8.0"))
MAX_TEMP_C = float(os.environ.get("SOLITON_GUARD_MAX_TEMP_C", "86.0"))
INTERVALO_S = float(os.environ.get("SOLITON_GUARD_INTERVAL_S", "15.0"))
TOPE_MIN = float(os.environ.get("SOLITON_GUARD_MAX_MIN", "360.0"))


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _terminar_propios(motivo: str) -> list[int]:
    """Termina unicamente los PIDs registrados en logs/pids_propios.json."""
    matados: list[int] = []
    mi_pid = os.getpid()
    if not sysguard.PIDS_FILE.exists():
        return matados
    try:
        data = json.loads(sysguard.PIDS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return matados
    for pid_str in list(data.keys()):
        pid = int(pid_str)
        if pid == mi_pid:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            matados.append(pid)
        except OSError:
            pass
    return matados


def _leer_dueno_lock(ruta: pathlib.Path) -> str:
    if not ruta.exists():
        return "libre"
    try:
        txt = ruta.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return txt[0][:60] if txt else "libre"
    except OSError:
        return "?"


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    LOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
    if FIN_SENTINEL.exists():
        FIN_SENTINEL.unlink()

    _tp("pasos=vigilar")
    _tp(f'fase=vigilar tope={int(TOPE_MIN * 60)} detalle="Anti-OOM / disco >= {MIN_DISK_GB:.0f}G / arbitraje GPU"')

    t0 = time.monotonic()
    alertas_consecutivas = 0

    while True:
        if FIN_SENTINEL.exists():
            _tp(f'hecho={TOPE_MIN:.1f} total={TOPE_MIN:.1f} unidad=min detalle="Fin solicitado limpiamente"')
            _tp('resultado="ok guardia finalizada sin incidentes"')
            return 0

        m = sysguard.leer_metricas_sistema()
        elapsed_min = min((time.monotonic() - t0) / 60.0, TOPE_MIN)
        gpus = m.get("gpus", [])
        g0 = next((g for g in gpus if g.get("index") == 0), {})
        g1 = next((g for g in gpus if g.get("index") == 1), {})
        g0_u = g0.get("used_mib", 0.0) / 1024.0
        g1_u = g1.get("used_mib", 0.0) / 1024.0
        t0_c = g0.get("temp_c", 0.0)
        t1_c = g1.get("temp_c", 0.0)

        lock_vllm = _leer_dueno_lock(sysguard.VLLM_GPU_LOCK)
        lock_g1 = _leer_dueno_lock(ROOT / ".gpu1.lock")

        registro = {
            **m,
            "elapsed_min": round(elapsed_min, 2),
            "lock_vllm": lock_vllm,
            "lock_gpu1": lock_g1,
        }
        with LOG_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

        motivos: list[str] = []
        if m["disk_free_gb"] < MIN_DISK_GB:
            motivos.append(f"DISCO={m['disk_free_gb']:.1f}G<{MIN_DISK_GB:.0f}G")
        if m["mem_avail_gb"] < MIN_RAM_GB:
            motivos.append(f"RAM_LIBRE={m['mem_avail_gb']:.1f}G<{MIN_RAM_GB:.0f}G")
        if t0_c > MAX_TEMP_C or t1_c > MAX_TEMP_C:
            motivos.append(f"TEMP={t0_c:.0f}/{t1_c:.0f}C>{MAX_TEMP_C:.0f}C")

        detalle = (
            f"RAM_lib={m['mem_avail_gb']:.1f}G DSK_lib={m['disk_free_gb']:.1f}G "
            f"GPU0={g0_u:.1f}/24G GPU1={g1_u:.1f}/24G T={t0_c:.0f}/{t1_c:.0f}C"
        )
        _tp(f'hecho={elapsed_min:.2f} total={TOPE_MIN:.1f} unidad=min detalle="{detalle}"')

        if motivos:
            alertas_consecutivas += 1
            if alertas_consecutivas >= 2:
                motivo_str = "; ".join(motivos)
                sysguard.STOP_SENTINEL.write_text(
                    f"{time.strftime('%F %T')} {motivo_str}\n", encoding="utf-8"
                )
                matados = _terminar_propios(motivo_str)
                _tp(f'resultado="MAL guardia disparo proteccion: {motivo_str} (pids_propios={matados})"')
                return 2
        else:
            alertas_consecutivas = 0

        if elapsed_min >= TOPE_MIN:
            _tp('resultado="ok guardia completo ventana de vigilancia sin incidentes"')
            return 0

        time.sleep(INTERVALO_S)


if __name__ == "__main__":
    raise SystemExit(main())
