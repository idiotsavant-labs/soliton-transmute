"""`<base>.bacodi.vit`: la torre de vision que codi-engine carga junto a cada modelo.

El motor inserta lo que sale del merger directo en el residuo, sin rotarlo. Si el .bacodi tiene el residuo rotado
(HADAMARD_ROTATED), la ultima lineal del merger tiene que escribir ya en esa base: W' = Q^T W, b' = b Q. La rotacion
se lee del propio .bacodi, asi que torre y modelo no pueden quedar en bases distintas.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any

from soliton_transmute.perfiles.comun import usar_codi_engine


def rotacion_de(bacodi: str | pathlib.Path) -> Any:
    """Q [D, D] en FP64 (h_rotado = h @ Q) del .bacodi, o None si no tiene el residuo rotado."""
    usar_codi_engine()
    import torch
    from codi_dev.format_io import BacodiFile
    from codi_dev.hadamard import apply_q_res, unpack_sign_bitmask

    with BacodiFile(pathlib.Path(bacodi)) as f:
        if not int(f.header.flags) & 1:
            return None
        h = f.hadamard
        d = int(h.hidden_size)
        signos = unpack_sign_bitmask(bytes(h.sign_bitmask), d, dtype=torch.float64)
        ext = torch.from_numpy(h.h_outer_matrix.copy()).double().reshape(h.h_outer_dim, h.h_outer_dim) if h.h_outer_dim else None
    return apply_q_res(torch.eye(d, dtype=torch.float64), signos, ext)


def exportar_vision(modelo: str | pathlib.Path, bacodi: str | pathlib.Path, salida: str | pathlib.Path | None = None) -> pathlib.Path:
    """Escribe el .vit de `bacodi` con la torre de `modelo` (HF en 16 bits, con `model.visual.*`)."""
    usar_codi_engine()
    from codi_runtime import vision as cv

    final = pathlib.Path(salida or f"{bacodi}.vit")
    q = rotacion_de(bacodi)
    leer = cv._load_visual_tensors_from_hf

    def leer_rotado(dir_hf: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg, t = leer(dir_hf)
        w, b = (t[f"model.visual.merger.linear_fc2.{n}"].astype("f8") for n in ("weight", "bias"))
        if w.shape[0] != q.shape[0]:
            raise ValueError(f"La torre de {dir_hf} escribe {w.shape[0]} canales y el modelo tiene {q.shape[0]}")
        t["model.visual.merger.linear_fc2.weight"] = (q.numpy().T @ w).astype("f4")
        t["model.visual.merger.linear_fc2.bias"] = (b @ q.numpy()).astype("f4")
        return cfg, t

    tmp = pathlib.Path(f"{final}.tmp")
    try:
        if q is not None:
            cv._load_visual_tensors_from_hf = leer_rotado
        cv.export_vision_sidecar(str(modelo), tmp)
        os.replace(tmp, final)  # si `final` es un enlace, se reemplaza el enlace
    finally:
        cv._load_visual_tensors_from_hf = leer
        tmp.unlink(missing_ok=True)
    return final


def tiene_vision(modelo: str | pathlib.Path) -> bool:
    import json

    modelo = pathlib.Path(modelo)
    idx = modelo / "model.safetensors.index.json"
    if idx.is_file():
        claves = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    else:
        from safetensors import safe_open

        with safe_open(str(modelo / "model.safetensors"), framework="pt") as f:
            claves = list(f.keys())
    return any("visual." in k for k in claves)
