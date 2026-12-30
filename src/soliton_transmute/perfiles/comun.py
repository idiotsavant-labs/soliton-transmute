"""Rutas y utilidades que comparten los perfiles."""

from __future__ import annotations

import json
import os
import pathlib
import random
import sys
from typing import Any, Mapping, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[3]
CODI_ENGINE_DIR = pathlib.Path(os.environ.get("CODI_ENGINE_DIR") or ROOT.parent / "codi-engine")
CODI_ENGINE_PYTHON = CODI_ENGINE_DIR / "python"
CALIB_TRAFICO_NPY = pathlib.Path(
    os.environ.get("SOLITON_CALIB_NPY") or "/home/usuario/Proyectos/hf/qwen3.8_27b_idiotSavant_sm_86/reproducir/calib_256x4096.npy"
)

ARCHIVOS_TOKENIZER = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
    "special_tokens_map.json", "added_tokens.json", "generation_config.json", "preprocessor_config.json",
    "processor_config.json", "video_preprocessor_config.json", "LICENSE",
)


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def usar_codi_engine() -> None:
    """Pone codi-engine en sys.path (codi_dev, codi_runtime y tools.train)."""
    for p in (CODI_ENGINE_DIR, CODI_ENGINE_PYTHON):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    site = pathlib.Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site.is_dir() and str(site) not in sys.path:
        sys.path.append(str(site))


def exigir_cuantizador(nombre: str) -> None:
    """Corta antes de empezar si el codi-engine que se usa no tiene ese cuantizador de 4 bits."""
    from codi_dev import quant

    hay = getattr(quant, "W4_QUANTIZERS", ("max",))
    if nombre not in hay:
        raise ValueError(f"cuantizador={nombre!r}: {quant.__file__} solo tiene {', '.join(hay)}. CODI_ENGINE_DIR elige otra copia de codi-engine")


def lista(rutas: str | pathlib.Path | Sequence[str]) -> list[str]:
    return [str(rutas)] if isinstance(rutas, (str, pathlib.Path)) else [str(r) for r in rutas]


def leer_textos(rutas: Sequence[str]) -> list[tuple[str, str]]:
    """[(tipo, texto)] de los JSONL. El tipo es el campo `tipo` de la linea o, si no lo trae, el nombre del archivo."""
    sal = []
    for r in map(pathlib.Path, rutas):
        for linea in r.read_text(encoding="utf-8").splitlines():
            if linea.strip():
                d = json.loads(linea)
                sal.append((str(d.get("tipo") or r.stem), d["text"] if "text" in d else str(d.get("prompt", "")) + str(d.get("completion", ""))))
    return sal


def textos_por_tipo(rutas: Sequence[str], mezcla: Mapping[str, float]) -> dict[str, list[str]]:
    """Los textos de cada tipo de `mezcla` ({tipo: proporcion}). Los tipos que no nombra no se usan."""
    if not all(isinstance(p, (int, float)) and p > 0 for p in mezcla.values()):
        raise ValueError(f"mezcla: cada proporcion tiene que ser un numero mayor que cero, no {dict(mezcla)}")
    textos: dict[str, list[str]] = {t: [] for t in mezcla}
    hay = set()
    for tipo, texto in leer_textos(rutas):
        hay.add(tipo)
        if tipo in textos and texto:
            textos[tipo].append(texto)
    if faltan := [t for t, x in textos.items() if not x]:
        raise ValueError(f"mezcla: no hay textos de {', '.join(faltan)} en {', '.join(rutas) or "calibracion, que esta vacia"}. Hay: {', '.join(sorted(hay)) or "nada"}")
    return textos


def filas_de_mezcla(rutas: Sequence[str], mezcla: Mapping[str, float], tokenizer: Any, muestras: int, largo: int) -> Any:
    """[muestras, largo] ids para los 27B: textos del mismo tipo uno detras de otro, y filas de cada tipo segun `mezcla`, intercaladas.

    `muestras` = 0 usa todas las que alcancen sin repetir texto.
    """
    import numpy as np

    suma, ids = sum(mezcla.values()), {}
    for tipo, textos in textos_por_tipo(rutas, mezcla).items():
        random.Random(0).shuffle(textos)
        ids[tipo] = [i for t in textos for i in tokenizer.encode(t, add_special_tokens=False)]
    muestras = muestras or int(min(len(x) // largo * suma / mezcla[t] for t, x in ids.items()))
    filas = []
    for tipo, x in ids.items():
        n = round(muestras * mezcla[tipo] / suma)
        if not 0 < n <= len(x) // largo:
            raise ValueError(f"mezcla: a {tipo} le tocan {n} filas de {largo} tokens y sus textos dan para {len(x) // largo}")
        filas += [((i + 0.5) / n, x[i * largo : (i + 1) * largo]) for i in range(n)]
    return np.array([x for _, x in sorted(filas, key=lambda f: f[0])], dtype="i4")


def escribir_json(ruta: pathlib.Path, datos: Any) -> None:
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, ruta)


def mascara_respuesta(ids: Any, tokenizer: Any) -> Any:
    """True en las posiciones cuya PROXIMA palabra la escribe el asistente: las unicas donde el KL dice algo."""
    import torch

    ini = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    fin = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    fuera = torch.zeros(ids.shape, dtype=torch.bool)
    for f, fila in enumerate(ids.tolist()):
        dentro = False
        for i in range(len(fila) - 1):
            if fila[max(0, i - len(ini) + 1) : i + 1] == ini:
                dentro = True
            fuera[f, i] = dentro
            if fila[i + 1] == fin:
                dentro = False
    return fuera
