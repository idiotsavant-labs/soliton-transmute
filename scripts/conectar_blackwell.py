#!/usr/bin/env python3
"""Helper local para conectarse por SSH/rsync a Google Colab (RTX PRO 6000 Blackwell 96 GB)
a traves del tunel TCP de Pinggy creado por notebooks/colab_blackwell_96gb_pinggy.ipynb.

Ejemplos:
    python3 scripts/conectar_blackwell.py --endpoint rncda-1-2-3-4.a.free.pinggy.link:38241 --check
    python3 scripts/conectar_blackwell.py --endpoint rncda-1-2-3-4.a.free.pinggy.link:38241 --sync
    testspane-run --nombre "blackwell-job" --pasos "run" --tope 7200 -- \\
      python3 scripts/conectar_blackwell.py --endpoint host:port --run "python3 scripts/..."
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shlex
import socket
import subprocess
import sys

DEFAULT_KEY = str(pathlib.Path.home() / ".ssh" / "id_ed25519_colab_blackwell")
REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)


def parse_endpoint(ep: str) -> tuple[str, int]:
    ep = ep.strip()
    for prefix in ("tcp://", "ssh://", "root@"):
        if ep.startswith(prefix):
            ep = ep[len(prefix) :]
    if ":" not in ep:
        raise ValueError(f"Endpoint invalido '{ep}'. Esperado formato host:port (ej: xxx.pinggy.link:41234)")
    host, port_s = ep.rsplit(":", 1)
    return host.strip(), int(port_s.strip())


def _probe_ssh_banner(host: str, port: int, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            data = sock.recv(64)
        return data.startswith(b"SSH-2.0-")
    except OSError:
        return False


def select_active_endpoint(primary: str, backup: str = "") -> tuple[str, int]:
    p_host, p_port = parse_endpoint(primary)
    if not backup or not backup.strip():
        return p_host, p_port
    if _probe_ssh_banner(p_host, p_port, timeout=5.0):
        return p_host, p_port
    print(f"[failover] Endpoint primario {primary} no responde — cambiando a backup {backup}", file=sys.stderr)
    return parse_endpoint(backup)


def ssh_base_args(host: str, port: int, key: str, user: str) -> list[str]:
    return [
        "ssh",
        "-4",
        "-i", key,
        "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=6",
        "-o", "ConnectTimeout=15",
        f"{user}@{host}",
    ]


def run_check(host: str, port: int, key: str, user: str) -> int:
    remote_cmd = (
        "echo '=== HOST ===' && hostname && uname -a && "
        "echo '=== GPU ===' && nvidia-smi --query-gpu=name,memory.used,memory.total,compute_cap,driver_version --format=csv && "
        "echo '=== DISK ===' && df -h / /workspace 2>/dev/null || df -h / && "
        "echo '=== PERSIST ===' && (ls -ld /workspace/persist 2>/dev/null || echo 'no /workspace/persist') && "
        "(test -f /root/.cache/huggingface/token && echo 'HF_TOKEN: OK' || echo 'HF_TOKEN: unset') && "
        "echo '=== RAM ===' && free -h"
    )
    cmd = ssh_base_args(host, port, key, user) + [remote_cmd]
    return subprocess.call(cmd)


def run_sync(host: str, port: int, key: str, user: str, remote_dir: str) -> int:
    mkdir_rc = subprocess.call(ssh_base_args(host, port, key, user) + [f"mkdir -p {shlex.quote(remote_dir)}"])
    if mkdir_rc != 0:
        return mkdir_rc
    ssh_e = (
        f"ssh -4 -i {shlex.quote(key)} -p {port} "
        "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20"
    )
    cmd = [
        "rsync",
        "-azP",
        "--delete",
        "--exclude=.git/",
        "--exclude=outputs/",
        "--exclude=logs/",
        "--exclude=__pycache__/",
        "--exclude=*.pyc",
        "--exclude=.GUARDIA_*",
        "--exclude=.STOP_GUARD",
        "-e", ssh_e,
        f"{REPO_ROOT}/",
        f"{user}@{host}:{remote_dir.rstrip('/')}/",
    ]
    return subprocess.call(cmd)


def run_pull(host: str, port: int, key: str, user: str, remote_src: str, local_dst: str) -> int:
    os.makedirs(local_dst, exist_ok=True)
    ssh_e = (
        f"ssh -4 -i {shlex.quote(key)} -p {port} "
        "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20"
    )
    src = remote_src if remote_src.endswith("/") else remote_src + "/"
    dst = local_dst if local_dst.endswith("/") else local_dst + "/"
    cmd = [
        "rsync",
        "-azPL",
        "--partial",
        "--append-verify",
        "--exclude=__pycache__/",
        "--exclude=*.pyc",
        "-e", ssh_e,
        f"{user}@{host}:{src}",
        dst,
    ]
    return subprocess.call(cmd)


def run_remote(host: str, port: int, key: str, user: str, remote_dir: str, command: str) -> int:
    wrapped = (
        f"mkdir -p {shlex.quote(remote_dir)} /workspace && "
        f"cd {shlex.quote(remote_dir)} && "
        f"set -o pipefail && "
        f"({command}) 2>&1 | tee /workspace/current_job.log"
    )
    cmd = ssh_base_args(host, port, key, user) + ["bash", "-lc", wrapped]
    proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 130


def main() -> int:
    p = argparse.ArgumentParser(description="Conecta esta maquina a Colab Blackwell 96 GB via Pinggy SSH.")
    p.add_argument("--endpoint", required=True, help="host:port primario entregado por Pinggy (ej: xxx.pinggy.link:10698)")
    p.add_argument("--backup-endpoint", default="", help="host:port backup opcional (failover automatico si el primario no responde)")
    p.add_argument("--key", default=DEFAULT_KEY, help=f"Clave privada SSH local (default: {DEFAULT_KEY})")
    p.add_argument("--user", default="root", help="Usuario remoto SSH (default: root)")
    p.add_argument("--remote-dir", default="/workspace/soliton-transmute", help="Directorio remoto de trabajo")
    p.add_argument("--check", action="store_true", help="Verifica SSH, GPU Blackwell, persistencia Drive/HF, RAM y disco")
    p.add_argument("--sync", action="store_true", help="Sincroniza soliton-transmute hacia el Colab remoto")
    p.add_argument("--pull", action="store_true", help="Descarga incrementalmente artefactos/checkpoints desde el Colab remoto")
    p.add_argument("--pull-src", default="/workspace/persist/", help="Directorio remoto a descargar con --pull (default: /workspace/persist/)")
    p.add_argument("--pull-dst", default=os.path.join(REPO_ROOT, "outputs", "blackwell_sync"), help="Directorio local destino para --pull")
    p.add_argument("--run", default="", help="Ejecuta un comando remoto y refleja salida en stdout + /workspace/current_job.log")
    args = p.parse_args()

    if not os.path.exists(args.key):
        print(f"[ERROR] No existe la clave privada {args.key}", file=sys.stderr)
        return 2

    host, port = select_active_endpoint(args.endpoint, args.backup_endpoint)
    if args.check:
        rc = run_check(host, port, args.key, args.user)
        if rc != 0:
            return rc
    if args.sync:
        rc = run_sync(host, port, args.key, args.user, args.remote_dir)
        if rc != 0:
            return rc
    if args.pull:
        rc = run_pull(host, port, args.key, args.user, args.pull_src, args.pull_dst)
        if rc != 0:
            return rc
    if args.run:
        return run_remote(host, port, args.key, args.user, args.remote_dir, args.run)
    if not (args.check or args.sync or args.pull or args.run):
        return run_check(host, port, args.key, args.user)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
