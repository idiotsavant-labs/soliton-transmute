"""Cuanto se aparta un .bacodi de su modelo de 16 bits, y a que velocidad anda, medido en el motor real.

    python -m soliton_transmute.perfiles.medir --bacodi M.bacodi --modelo HF_16_BITS --salida outputs/ref.json

Los textos quedan en outputs/textos_referencia.npz (las 2 muestras apartadas de la calibracion): todos los modelos se
miden con ese mismo archivo. El KL se toma solo en las posiciones que escribe el asistente.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import time
from typing import Any

import numpy as np

from soliton_transmute.perfiles.comun import CALIB_TRAFICO_NPY, ROOT, escribir_json, mascara_respuesta, tp, usar_codi_engine

TEXTOS = ROOT / "outputs" / "textos_referencia.npz"
APARTADAS = 2


def textos(tokenizer_dir: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """(ids [2, 4096], posiciones de respuesta)."""
    if not TEXTOS.is_file():
        import torch
        from transformers import AutoTokenizer

        ids = np.load(CALIB_TRAFICO_NPY)[:APARTADAS].astype("i4")
        m = mascara_respuesta(torch.from_numpy(ids), AutoTokenizer.from_pretrained(str(tokenizer_dir)))
        TEXTOS.parent.mkdir(exist_ok=True)
        np.savez(TEXTOS, ids=ids, respuesta=m.numpy())
    d = np.load(TEXTOS)
    return d["ids"], d["respuesta"]


def maestro(modelo: pathlib.Path, dev: str = "cuda:0") -> pathlib.Path:
    """Estados finales (ya con la norma) del modelo de 16 bits en las posiciones de respuesta, guardados en outputs/."""
    import torch
    from soliton_transmute.perfiles.nucleo import Modelo, unidad

    ids, resp = textos(modelo)
    clave = hashlib.sha256(ids.tobytes() + str(modelo.resolve()).encode()).hexdigest()[:10]
    ruta = TEXTOS.parent / f"referencia_16bits_{clave}.pt"
    if ruta.is_file():
        return ruta
    m = Modelo(modelo)
    with torch.inference_mode():
        x = m.embed()[torch.from_numpy(ids).long()].to(dev, torch.float32)
        for l in range(m.n):
            w = m.capa(l, dev)
            x = torch.cat([m.paso(l, w, f) for f in x.split(1)])
            tp(f'hecho={l + 1} total={m.n} unidad=capas detalle="modelo de 16 bits"')
        h = unidad(x, m.eps) * m.g_final().to(dev)
        torch.save(h[torch.from_numpy(resp).to(dev)].cpu(), ruta)
    return ruta


def _cabeza(bacodi: pathlib.Path) -> tuple[Any, Any, Any]:
    """(cabeza [V, D] en FP32, norma final o None si va plegada, ids originales de las filas o None)."""
    import torch
    from codi_dev.format_io import BacodiFile
    from codi_dev.soliton_exporter import SolitonBacodiReader, SolitonDtype as D, dequant_codi_w4_g64, repack_w4_p_to_canonical

    with SolitonBacodiReader(bacodi) as r:
        e = r.get_entry("lm_head")
        o, i = e.shape[:2]
        esc = np.frombuffer(r.get_scale_view("lm_head"), "<f2").copy()
        crudo = np.frombuffer(r.get_tensor_view("lm_head"), "u1").copy()
        if e.dtype == D.W8_SYM_PC:
            w = crudo.view("i1").reshape(o, i).astype("f4") * esc.astype("f4").reshape(-1, 1)
        elif e.dtype == D.W4_SYM_G64:
            w = dequant_codi_w4_g64(*repack_w4_p_to_canonical(crudo.reshape(o, i // 2), esc.reshape(o, i // 64)))
        else:
            raise ValueError(f"lm_head en {e.dtype.name}")
        rotado = bool(int(r.header.flags) & 1)
        g = None if rotado else torch.from_numpy(np.frombuffer(r.get_tensor_view("norm.weight"), "<f4").copy())
    with BacodiFile(bacodi) as f:
        v = f.vocab
        ids = np.array(v.act_to_orig, "i8") if v is not None and len(v.act_to_orig) else None
    return torch.from_numpy(w), g, ids


def medir(bacodi: pathlib.Path, modelo: pathlib.Path, tokenizer: str, python_motor: str | None = None) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    usar_codi_engine()
    from codi_runtime import CodiRuntime
    from soliton_transmute.perfiles.nucleo import Modelo, unidad

    ids, resp = textos(modelo)
    tp('fase=referencia tope=3600 detalle="modelo de 16 bits"')
    h_m = torch.load(maestro(modelo))
    torch.cuda.empty_cache()
    libre0 = torch.cuda.mem_get_info()[0]
    tp('fase=motor tope=3600 detalle="un token por vez en codi-engine"')
    e = CodiRuntime(model_path=str(bacodi), tokenizer=tokenizer, backend="cuda", device_index=0, max_slots=1, max_context=8192, auto_mtp=False, auto_vision=False)
    r: dict[str, Any] = {"bacodi": str(bacodi), "bytes": bacodi.stat().st_size, "vram_carga_gib": round((libre0 - torch.cuda.mem_get_info()[0]) / 2**30, 2)}
    h_a, dif = [], []
    for f in range(len(ids)):
        fila = [int(x) for x in ids[f]]
        ult = int(np.nonzero(resp[f])[0].max())
        e.reset_slot(0, restore_prefix=False)
        for i in range(ult + 1):
            e.prefill_slot(0, fila[i : i + 1])
            if resp[f, i]:
                h_a.append(e.copy_slot_x_res(0).copy())
            if i % 512 == 0:
                tp(f'hecho={f * len(fila) + i} total={ids.size} unidad=tokens detalle="texto {f + 1}"')
        e.reset_slot(0, restore_prefix=False)
        e.prefill_slot(0, fila[: ult + 1])
        b = e.copy_slot_x_res(0)
        dif.append(float(np.linalg.norm(b - h_a[-1]) / np.linalg.norm(h_a[-1])))
    r["prefill_vs_de_a_uno_error_rel"] = dif
    t = [int(x) for x in ids.reshape(-1)]
    med = lambda fn, n=5: sorted(fn() for _ in range(n))[n // 2]  # noqa: E731

    def pp(n: int) -> float:
        e.reset_slot(0, restore_prefix=False)
        a = time.perf_counter()
        e.prefill_slot(0, t[:n])
        e.copy_slot_x_res(0)
        return time.perf_counter() - a

    def tg() -> float:
        x, a = 100, time.perf_counter()
        for _ in range(64):
            x = int(e.decode_batch([0], [x])[0])
        return time.perf_counter() - a

    for n in (1024, 4096):
        pp(n)
        r[f"pp{n}_tok_s"] = round(n / med(lambda: pp(n)), 1)
        tg()
        r[f"tg{n}_tok_s"] = round(64 / med(tg), 1)
    r["vram_pico_gib"] = round((libre0 - torch.cuda.mem_get_info()[0]) / 2**30, 2)
    if hasattr(e, "close"):
        e.close()
    del e
    # KL: mismas posiciones, cada modelo con su propia cabeza
    cab, g, act = _cabeza(bacodi)
    m = Modelo(modelo)
    cab_m = m.cabeza().to(torch.float32)[: len(cab) if act is None else None]
    act_t = None if act is None or len(act) == len(cab_m) else torch.from_numpy(act)
    h = unidad(torch.from_numpy(np.stack(h_a)), m.eps) * (1.0 if g is None else g)
    kl = igual = igual_todo = 0.0
    dev = "cuda:0"
    cab, cab_m = cab.to(dev), cab_m.to(dev)
    for i in range(0, len(h), 128):
        a, b = h_m[i : i + 128].to(dev) @ cab_m.T, h[i : i + 128].to(dev) @ cab.T
        gana = a.argmax(-1)
        if act_t is not None:
            a = a[:, act_t.to(dev)]
        igual += float((a.argmax(-1) == b.argmax(-1)).sum())
        igual_todo += float((gana == (b.argmax(-1) if act_t is None else act_t.to(dev)[b.argmax(-1)])).sum())
        a, b = F.log_softmax(a, -1), F.log_softmax(b, -1)
        kl += float((a.exp() * (a - b)).sum())
    r |= {"posiciones": len(h), "kl": kl / len(h), "mismo_token": igual / len(h), "mismo_token_vocabulario_completo": igual_todo / len(h), "vocabulario": len(cab)}
    r |= {"modelo_16_bits": str(modelo), "textos_sha256": hashlib.sha256(TEXTOS.read_bytes()).hexdigest()}
    return r


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bacodi", type=pathlib.Path, required=True)
    p.add_argument("--modelo", type=pathlib.Path, required=True, help="modelo HF de 16 bits contra el que se compara")
    p.add_argument("--tokenizer", default="", help="por defecto, el de --modelo")
    p.add_argument("--salida", type=pathlib.Path, required=True)
    a = p.parse_args()
    r = medir(a.bacodi, a.modelo, a.tokenizer or str(a.modelo))
    escribir_json(a.salida, r)
    print(json.dumps(r, indent=2, ensure_ascii=False), flush=True)
    tp(f'resultado="ok KL={r["kl"]:.4f} mismo token={100 * r["mismo_token"]:.2f}% PP={r["pp4096_tok_s"]:.0f} TG={r["tg1024_tok_s"]:.1f}"')
    os._exit(0)  # el motor deja hilos propios


if __name__ == "__main__":
    raise SystemExit(main())
