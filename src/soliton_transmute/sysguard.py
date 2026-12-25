"""Guardia de recursos del sistema: RAM, disco, temperatura y arbitraje de GPUs.

Reglas duras:
- Nunca tocar ni matar procesos externos (ej. PIDs ajenos en GPU 0).
- Respetar ``/home/usuario/proyectos/vllm-IdiotSavant/datos/t/gpu.lock`` (dual-GPU vLLM)
  y usar candados ``flock`` por GPU (``.gpu1.lock``, ``.gpu0.lock``) para que ningun
  worker propio pise a otro.
"""

from __future__ import annotations

import fcntl
import json
import os
import pathlib
import subprocess
import time
from typing import Any

ROOT_DIR = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
LOGS_DIR = ROOT_DIR / "logs"
STOP_SENTINEL = ROOT_DIR / ".STOP_GUARD"
PIDS_FILE = LOGS_DIR / "pids_propios.json"
PIDS_LOCK = ROOT_DIR / ".pids.lock"
VLLM_GPU_LOCK = pathlib.Path("/home/usuario/proyectos/vllm-IdiotSavant/datos/t/gpu.lock")


class RecursoInsuficienteError(RuntimeError):
    """Se dispara cuando el sistema no cumple los pisos de seguridad."""


def leer_ram_gb() -> tuple[float, float]:
    """Devuelve ``(mem_avail_gb, mem_total_gb)`` en GiB desde /proc/meminfo."""
    info: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                info[parts[0][:-1]] = int(parts[1])
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
    total_kb = info.get("MemTotal", 0)
    return avail_kb / (1024.0 * 1024.0), total_kb / (1024.0 * 1024.0)


def leer_disco_gb(ruta: str | pathlib.Path = "/") -> tuple[float, float]:
    """Devuelve ``(disk_free_gb, disk_total_gb)`` en GB decimales (10^9 B)."""
    st = os.statvfs(str(ruta))
    free_b = st.f_bavail * st.f_frsize
    total_b = st.f_blocks * st.f_frsize
    return free_b / 1e9, total_b / 1e9


def leer_gpus() -> list[dict[str, Any]]:
    """Consulta nvidia-smi y devuelve metricas por GPU y procesos activos."""
    gpus: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in out.strip().splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 8:
                gpus.append(
                    {
                        "index": int(cols[0]),
                        "uuid": cols[1],
                        "name": cols[2],
                        "used_mib": float(cols[3]),
                        "free_mib": float(cols[4]),
                        "total_mib": float(cols[5]),
                        "temp_c": float(cols[6]),
                        "util_pct": float(cols[7]),
                        "apps": [],
                    }
                )
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]

    uuid_map = {g["uuid"]: g for g in gpus}
    try:
        apps_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in apps_out.strip().splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 4 and cols[0] in uuid_map:
                uuid_map[cols[0]]["apps"].append(
                    {
                        "pid": int(cols[1]),
                        "name": cols[2],
                        "used_mib": float(cols[3]),
                    }
                )
    except Exception:  # noqa: BLE001
        pass
    return gpus


def leer_metricas_sistema() -> dict[str, Any]:
    mem_avail, mem_total = leer_ram_gb()
    disk_free, disk_total = leer_disco_gb("/")
    gpus = leer_gpus()
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mem_avail_gb": round(mem_avail, 2),
        "mem_total_gb": round(mem_total, 2),
        "disk_free_gb": round(disk_free, 2),
        "disk_total_gb": round(disk_total, 2),
        "stop_guard": STOP_SENTINEL.exists(),
        "gpus": gpus,
    }


def stop_guard_activo() -> str | None:
    if STOP_SENTINEL.exists():
        try:
            return STOP_SENTINEL.read_text(encoding="utf-8").strip() or "STOP_GUARD presente"
        except OSError:
            return "STOP_GUARD presente"
    return None


def registrar_pid_propio(nombre: str, pid: int | None = None) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    pid = int(pid or os.getpid())
    fd = os.open(str(PIDS_LOCK), os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data: dict[str, Any] = {}
        if PIDS_FILE.exists():
            try:
                data = json.loads(PIDS_FILE.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                data = {}
        # Limpiar PIDs muertos
        vivos: dict[str, Any] = {}
        for k, v in data.items():
            try:
                os.kill(int(k), 0)
                vivos[k] = v
            except OSError:
                pass
        vivos[str(pid)] = {"nombre": nombre, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        PIDS_FILE.write_text(json.dumps(vivos, indent=2), encoding="utf-8")
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def desregistrar_pid_propio(pid: int | None = None) -> None:
    pid = int(pid or os.getpid())
    if not PIDS_FILE.exists():
        return
    fd = os.open(str(PIDS_LOCK), os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            data = json.loads(PIDS_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            data = {}
        data.pop(str(pid), None)
        PIDS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def verificar_salud(
    *,
    min_disk_gb: float = 45.0,
    min_ram_gb: float = 10.0,
    gpu_id: int | None = None,
    min_vram_gb: float = 12.0,
    max_temp_c: float = 83.0,
) -> tuple[bool, str]:
    """Verifica todos los pisos de seguridad antes de lanzar o continuar trabajo."""
    motivo_stop = stop_guard_activo()
    if motivo_stop is not None:
        return False, f"STOP_GUARD activo: {motivo_stop}"

    m = leer_metricas_sistema()
    if m["disk_free_gb"] < min_disk_gb:
        return False, f"disco insuficiente: {m['disk_free_gb']:.1f} GB < {min_disk_gb:.1f} GB"
    if m["mem_avail_gb"] < min_ram_gb:
        return False, f"RAM disponible insuficiente: {m['mem_avail_gb']:.1f} GiB < {min_ram_gb:.1f} GiB"

    if gpu_id is not None:
        g_match = [g for g in m["gpus"] if g.get("index") == gpu_id]
        if not g_match:
            return False, f"GPU {gpu_id} no detectada en nvidia-smi"
        g = g_match[0]
        free_gb = g["free_mib"] / 1024.0
        if free_gb < min_vram_gb:
            return False, f"GPU {gpu_id} VRAM libre {free_gb:.1f} GiB < {min_vram_gb:.1f} GiB"
        if g["temp_c"] > max_temp_c:
            return False, f"GPU {gpu_id} temperatura {g['temp_c']:.0f}C > {max_temp_c:.0f}C"
        # Si es GPU 0 y hay procesos externos ocupando >1 GiB, rechazar por politica estricta
        if gpu_id == 0 and g["used_mib"] > 1024.0:
            pids = [a["pid"] for a in g.get("apps", [])]
            return False, f"GPU 0 ocupada por proceso(s) externo(s) {pids} ({g['used_mib']:.0f} MiB)"

    return True, (
        f"ok RAM={m['mem_avail_gb']:.1f}G DSK={m['disk_free_gb']:.1f}G"
        + ("" if gpu_id is None else f" GPU{gpu_id}_libre={g['free_mib']/1024.0:.1f}G")
    )


def _vllm_lock_libre() -> bool:
    if not VLLM_GPU_LOCK.exists():
        return True
    fd = os.open(str(VLLM_GPU_LOCK), os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


class CandadoGPU:
    """Arbitraje exclusivo por GPU con flock + verificacion nvidia-smi.

    - ``gpu_id=1`` toma ``.gpu1.lock`` y verifica que ``datos/t/gpu.lock`` no este
      retenido por una corrida dual-GPU de vLLM, sin pisar GPU 0.
    - ``gpu_id=None`` (dual-GPU) toma ``datos/t/gpu.lock``, ``.gpu0.lock`` y ``.gpu1.lock``.
    """

    def __init__(
        self,
        gpu_id: int | None,
        nombre: str,
        *,
        min_vram_gb: float = 12.0,
        min_ram_gb: float = 10.0,
        min_disk_gb: float = 45.0,
        timeout_s: float = 1800.0,
        set_cuda_env: bool = True,
    ) -> None:
        self.gpu_id = gpu_id
        self.nombre = nombre
        self.min_vram_gb = min_vram_gb
        self.min_ram_gb = min_ram_gb
        self.min_disk_gb = min_disk_gb
        self.timeout_s = timeout_s
        self.set_cuda_env = set_cuda_env
        self._fds: list[int] = []
        self._prev_cuda_env: str | None = None

    def _lock_file(self, ruta: pathlib.Path, blocking_deadline: float) -> int:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(ruta), os.O_RDWR | os.O_CREAT, 0o664)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(
                    fd,
                    f"{self.nombre} pid={os.getpid()} gpu={self.gpu_id} desde={time.strftime('%F %T')}\n".encode(),
                )
                return fd
            except BlockingIOError:
                if stop_guard_activo() is not None:
                    os.close(fd)
                    raise RecursoInsuficienteError(f"Abortado por STOP_GUARD esperando {ruta}")
                if time.monotonic() >= blocking_deadline:
                    os.close(fd)
                    raise RecursoInsuficienteError(f"Timeout esperando candado {ruta}")
                time.sleep(2.0)

    def __enter__(self) -> "CandadoGPU":
        deadline = time.monotonic() + self.timeout_s
        if self.gpu_id is None:
            # Dual-GPU: tomar candado global vLLM + ambas GPUs
            self._fds.append(self._lock_file(VLLM_GPU_LOCK, deadline))
            self._fds.append(self._lock_file(ROOT_DIR / ".gpu0.lock", deadline))
            self._fds.append(self._lock_file(ROOT_DIR / ".gpu1.lock", deadline))
            for gid in (0, 1):
                ok, msg = verificar_salud(
                    min_disk_gb=self.min_disk_gb,
                    min_ram_gb=self.min_ram_gb,
                    gpu_id=gid,
                    min_vram_gb=self.min_vram_gb,
                )
                if not ok:
                    self.__exit__(None, None, None)
                    raise RecursoInsuficienteError(msg)
        else:
            # Esperar si una corrida dual-GPU de vLLM tiene datos/t/gpu.lock
            while not _vllm_lock_libre():
                if stop_guard_activo() is not None or time.monotonic() >= deadline:
                    raise RecursoInsuficienteError("datos/t/gpu.lock ocupado por corrida vLLM")
                time.sleep(2.0)
            self._fds.append(self._lock_file(ROOT_DIR / f".gpu{self.gpu_id}.lock", deadline))
            ok, msg = verificar_salud(
                min_disk_gb=self.min_disk_gb,
                min_ram_gb=self.min_ram_gb,
                gpu_id=self.gpu_id,
                min_vram_gb=self.min_vram_gb,
            )
            if not ok:
                self.__exit__(None, None, None)
                raise RecursoInsuficienteError(msg)
            if self.set_cuda_env:
                self._prev_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
                os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        registrar_pid_propio(self.nombre)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        desregistrar_pid_propio()
        if self.set_cuda_env and self.gpu_id is not None:
            if self._prev_cuda_env is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = self._prev_cuda_env
        for fd in reversed(self._fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
