#!/usr/bin/env python3
"""Servidor HTTP local sin dependencias para el Simulador Pareto VRAM Soliton.

Uso:
    python3 scripts/servir_simulador.py [--host 127.0.0.1] [--port 8765]

El simulador tambien funciona abriendo docs/simulador_pareto_vram.html directo
via file:// (HuggingFace soporta CORS incluso con Origin: null), pero este
servidor evita cualquier restriccion local del navegador.
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sirve docs/simulador_pareto_vram.html localmente sin dependencias."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host de escucha (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Puerto HTTP (default: 8765)")
    args = parser.parse_args()

    docs_dir = (Path(__file__).resolve().parent.parent / "docs").resolve()
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)

    url = f"http://{args.host}:{args.port}/simulador_pareto_vram.html"
    print(f"[soliton-simulador] Sirviendo {docs_dir}")
    print(f"[soliton-simulador] Abrir en el navegador: {url}")
    print("[soliton-simulador] Ctrl+C para detener.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[soliton-simulador] Detenido.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
