#!/usr/bin/env python3
"""Worker 2 — Descarga paralela (CPU/red, 0 GPU) con progreso lineal @@TP.

Etapa 1: Qwen/Qwen3.5-0.8B (~1.6 GB) -> escribe .pilot_ready apenas termina.
Etapa 2: orcarouter/Qwen3.8-27B-Uncensored (~55.6 GB) -> escribe .base27b_ready.
Etapa 3: Verificacion de indices y shards safetensors.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from soliton_transmute import sysguard  # noqa: E402

PILOT_REPO = os.environ.get("SOLITON_PILOT_REPO", "Qwen/Qwen3.5-0.8B")
PILOT_DIR = pathlib.Path(os.environ.get("SOLITON_PILOT_DIR", "/home/usuario/Proyectos/models-cache/qwen3.5_0.8b_bf16"))

BASE27B_REPO = os.environ.get("SOLITON_27B_REPO", "orcarouter/Qwen3.8-27B-Uncensored")
BASE27B_DIR = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)

PILOT_READY = ROOT / ".pilot_ready"
BASE27B_READY = ROOT / ".base27b_ready"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _tamano_repo_gb(repo_id: str, fallback_gb: float) -> float:
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
        total = sum((s.size or 0) for s in (info.siblings or []))
        if total > 0:
            return round(total / 1e9, 2)
    except Exception:  # noqa: BLE001
        pass
    return fallback_gb


def _bytes_en_dir(carpeta: pathlib.Path) -> tuple[int, str]:
    total = 0
    vistos: set[tuple[int, int]] = set()
    ultimo_nombre = ""
    ultimo_mtime = 0.0
    if not carpeta.exists():
        return 0, ""
    for root, _, files in os.walk(carpeta):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in vistos:
                continue
            vistos.add(key)
            total += st.st_size
            if st.st_mtime >= ultimo_mtime:
                ultimo_mtime = st.st_mtime
                ultimo_nombre = fn
    return total, ultimo_nombre


def _descargar_etapa(
    fase: str,
    repo_id: str,
    dest_dir: pathlib.Path,
    fallback_gb: float,
    min_disk_inicio_gb: float,
    tope_s: int,
    max_workers: int = 4,
) -> tuple[bool, str]:
    ok, msg = sysguard.verificar_salud(min_disk_gb=min_disk_inicio_gb, min_ram_gb=10.0)
    if not ok:
        _tp(f'resultado="MAL {fase}: {msg}"')
        return False, msg

    total_gb = _tamano_repo_gb(repo_id, fallback_gb)
    dest_dir.mkdir(parents=True, exist_ok=True)
    _tp(f'fase={fase} tope={tope_s} detalle="Bajando {repo_id} ({total_gb:.2f} GB)"')

    parar = threading.Event()
    error_salud: list[str] = []

    def _monitor() -> None:
        while not parar.is_set():
            b, ult = _bytes_en_dir(dest_dir)
            gb = min(b / 1e9, total_gb)
            dsk_free, _ = sysguard.leer_disco_gb("/")
            det = f"{repo_id.split('/')[-1]} ({ult[:32]}) DSK={dsk_free:.0f}G"
            _tp(f'hecho={gb:.2f} total={total_gb:.2f} unidad=GB detalle="{det}"')
            stop_msg = sysguard.stop_guard_activo()
            if stop_msg is not None or dsk_free < 45.0:
                error_salud.append(stop_msg or f"disco bajo {dsk_free:.1f} GB")
                os.kill(os.getpid(), 15)
                return
            parar.wait(3.0)

    hilo = threading.Thread(target=_monitor, daemon=True)
    hilo.start()
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(dest_dir),
            max_workers=max_workers,
        )
    except Exception as exc:  # noqa: BLE001
        parar.set()
        hilo.join(timeout=5.0)
        _tp(f'resultado="MAL {fase} fallo: {exc}"')
        return False, str(exc)
    finally:
        parar.set()
        hilo.join(timeout=5.0)

    if error_salud:
        _tp(f'resultado="MAL {fase} abortada por guardia: {error_salud[0]}"')
        return False, error_salud[0]

    b_final, _ = _bytes_en_dir(dest_dir)
    gb_final = b_final / 1e9
    _tp(f'hecho={total_gb:.2f} total={total_gb:.2f} unidad=GB detalle="Completo {repo_id} ({gb_final:.2f} GB)"')
    _tp(f'resultado="ok {fase}: {repo_id} listo en {dest_dir} ({gb_final:.2f} GB)"')
    return True, str(dest_dir)


def _verificar_modelo(dest_dir: pathlib.Path) -> tuple[bool, str]:
    cfg = dest_dir / "config.json"
    if not cfg.is_file():
        return False, f"falta config.json en {dest_dir}"
    idx = dest_dir / "model.safetensors.index.json"
    single = dest_dir / "model.safetensors"
    if idx.is_file():
        data = json.loads(idx.read_text(encoding="utf-8"))
        shards = sorted(set(data.get("weight_map", {}).values()))
        faltan = [s for s in shards if not (dest_dir / s).is_file()]
        if faltan:
            return False, f"faltan {len(faltan)} shards en {dest_dir}: {faltan[:3]}"
        return True, f"{len(shards)} shards completos"
    if single.is_file():
        return True, f"model.safetensors ({single.stat().st_size / 1e9:.2f} GB)"
    sfs = list(dest_dir.glob("*.safetensors"))
    if sfs:
        return True, f"{len(sfs)} archivos safetensors"
    return False, f"sin safetensors en {dest_dir}"


def main() -> int:
    sysguard.registrar_pid_propio("descargar_modelos")
    try:
        _tp("pasos=piloto_0.8b,base_27b_bf16,verificar")

        ok1, _ = _descargar_etapa(
            "piloto_0.8b",
            PILOT_REPO,
            PILOT_DIR,
            fallback_gb=1.65,
            min_disk_inicio_gb=60.0,
            tope_s=1800,
            max_workers=4,
        )
        if not ok1:
            return 1

        v1, m1 = _verificar_modelo(PILOT_DIR)
        if not v1:
            _tp(f'resultado="MAL piloto_0.8b verificacion: {m1}"')
            return 1
        PILOT_READY.write_text(f"{PILOT_DIR}\n", encoding="utf-8")

        ok2, _ = _descargar_etapa(
            "base_27b_bf16",
            BASE27B_REPO,
            BASE27B_DIR,
            fallback_gb=55.6,
            min_disk_inicio_gb=95.0,
            tope_s=18000,
            max_workers=4,
        )
        if not ok2:
            return 1

        v2, m2 = _verificar_modelo(BASE27B_DIR)
        if not v2:
            _tp(f'resultado="MAL base_27b_bf16 verificacion: {m2}"')
            return 1
        BASE27B_READY.write_text(f"{BASE27B_DIR}\n", encoding="utf-8")

        _tp('fase=verificar tope=120 detalle="Validando integridad de ambos modelos"')
        _tp('hecho=1 total=2 unidad=modelos detalle="piloto_0.8b OK"')
        _tp('hecho=2 total=2 unidad=modelos detalle="base_27b_bf16 OK"')
        _tp(f'resultado="ok verificar: piloto ({m1}) + 27B BF16 ({m2})"')
        return 0
    finally:
        sysguard.desregistrar_pid_propio()


if __name__ == "__main__":
    raise SystemExit(main())
