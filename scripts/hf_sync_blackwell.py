#!/usr/bin/env python3
"""Sincronizacion de checkpoints y artefactos de Colab Blackwell 96 GB con HuggingFace Hub (privado por defecto).

Funciona tanto en la maquina local como dentro de Colab (tras `conectar_blackwell.py --sync`).
Lee el token exclusivamente desde `HF_TOKEN` (entorno) o `~/.cache/huggingface/token` (nunca guarda secretos en disco).

Ejemplos:
    HF_TOKEN=... python3 scripts/hf_sync_blackwell.py --repo BlairQ/soliton-blackwell-artifacts --init-only
    python3 scripts/hf_sync_blackwell.py --repo BlairQ/soliton-blackwell-artifacts --push-dir /workspace/persist/checkpoints --path-in-repo checkpoints
    python3 scripts/hf_sync_blackwell.py --repo BlairQ/soliton-blackwell-artifacts --pull-dir /workspace/persist
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def main() -> int:
    p = argparse.ArgumentParser(description="Crea y sincroniza un repositorio privado HuggingFace para artefactos Blackwell.")
    p.add_argument("--repo", required=True, help="Repo ID en HuggingFace (ej: usuario/soliton-blackwell-artifacts)")
    p.add_argument("--repo-type", default="model", choices=["model", "dataset", "space"], help="Tipo de repo HF (default: model)")
    p.add_argument("--public", action="store_true", help="Crear repo publico (por defecto siempre privado)")
    p.add_argument("--init-only", action="store_true", help="Solo crea/verifica el repo remoto y muestra su URL")
    p.add_argument("--push-dir", default="", help="Directorio local a subir con upload_folder")
    p.add_argument("--path-in-repo", default="", help="Subcarpeta destino dentro del repo HF")
    p.add_argument("--commit-message", default="", help="Mensaje de commit en HF Hub")
    p.add_argument("--pull-dir", default="", help="Directorio local donde descargar/reanudar snapshot_download")
    args = p.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[ERROR] Falta huggingface_hub. Instala con: pip install -U huggingface_hub", file=sys.stderr)
        return 2

    token = os.environ.get("HF_TOKEN", "").strip() or None
    api = HfApi(token=token)
    private = not args.public

    if args.init_only or args.push_dir:
        url = api.create_repo(
            repo_id=args.repo,
            repo_type=args.repo_type,
            private=private,
            exist_ok=True,
        )
        vis = "privado" if private else "publico"
        print(f"[ok] Repo {vis} listo: {url}")

    if args.init_only:
        return 0

    if args.push_dir:
        if not os.path.isdir(args.push_dir):
            print(f"[ERROR] No existe el directorio {args.push_dir}", file=sys.stderr)
            return 2
        msg = args.commit_message.strip() or f"blackwell snapshot {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"
        commit = api.upload_folder(
            folder_path=args.push_dir,
            repo_id=args.repo,
            repo_type=args.repo_type,
            path_in_repo=args.path_in_repo.strip("/"),
            commit_message=msg,
            ignore_patterns=[".git/*", "__pycache__/*", "*.pyc", "*.tmp", ".DS_Store"],
        )
        print(f"[ok] Subido {args.push_dir} -> {args.repo}/{args.path_in_repo.strip('/')} ({getattr(commit, 'commit_url', 'ok')})")

    if args.pull_dir:
        os.makedirs(args.pull_dir, exist_ok=True)
        out_path = api.snapshot_download(
            repo_id=args.repo,
            repo_type=args.repo_type,
            local_dir=args.pull_dir,
        )
        print(f"[ok] Descargado/actualizado {args.repo} -> {out_path}")

    if not (args.init_only or args.push_dir or args.pull_dir):
        print("[ERROR] Especifica --init-only, --push-dir o --pull-dir", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
