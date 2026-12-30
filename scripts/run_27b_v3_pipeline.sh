#!/usr/bin/env bash
# 27B de 11 GB para codi-engine, en la carpeta nueva $SOLITON_27B_OUT. No borra ni pisa nada.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${SOLITON_PYTHON:-/home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python}"
exec "$PY" "$REPO/scripts/transmutar.py" --perfil 27b-11gb \
  --modelo "${SOLITON_27B_DIR:-/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16}" \
  --salida "${SOLITON_27B_OUT:?carpeta nueva donde dejar el modelo}" "$@"
