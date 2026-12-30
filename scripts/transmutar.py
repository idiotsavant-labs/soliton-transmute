#!/usr/bin/env python3
"""Genera un modelo para codi-engine con un solo comando.

    python scripts/transmutar.py --perfil 4b|27b-11gb|27b-18gb --modelo <HF de 16 bits> --salida <carpeta nueva>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from soliton_transmute.perfiles import PERFILES, opciones_de, transmutar  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--perfil", choices=list(PERFILES), required=True)
    p.add_argument("--modelo", type=pathlib.Path)
    p.add_argument("--salida", type=pathlib.Path)
    p.add_argument("--placas", default="0", help="una o dos, separadas por coma (0,1)")
    p.add_argument("--opcion", action="append", default=[], metavar="NOMBRE=VALOR", help="se puede repetir; el valor va en JSON o como texto")
    p.add_argument("--ver-opciones", action="store_true", help="muestra las opciones del perfil y sale")
    p.add_argument("--solo-dflash2", type=pathlib.Path, metavar="BORRADOR", help="agrega el .dflash2 de este borrador a una --salida ya terminada")
    a = p.parse_args()
    if a.ver_opciones:
        print(json.dumps(opciones_de(a.perfil), indent=2, ensure_ascii=False))
        return 0
    if a.salida is None or (a.modelo is None and a.solo_dflash2 is None):
        p.error("faltan --modelo y --salida")
    if a.solo_dflash2:
        from soliton_transmute.perfiles.laterales import exportar_dflash2

        print(exportar_dflash2(a.solo_dflash2, a.salida / f"{PERFILES[a.perfil]['nombre']}.bacodi"))
        return 0
    opciones = {}
    for x in a.opcion:
        k, _, v = x.partition("=")
        try:
            opciones[k] = json.loads(v)
        except ValueError:
            opciones[k] = v
    print(transmutar(a.perfil, a.modelo, a.salida, [int(x) for x in a.placas.split(",")], opciones))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
