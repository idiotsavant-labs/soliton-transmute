"""Que lo que se exporta lo pueda leer codi-engine tal cual: tipo, forma, orden de los pesos y marcas.

Las reglas salen de `upload_named_tensor` (engine_cuda.cpp) y de `launch_gemv` / `launch_gemm_batch`
(kernels/ptx/ptx_launchers.cpp): solo se acepta lo que tiene kernel para de a uno, lote y prefill, y ya viene en el
orden que lee el kernel. W4 sin formato p, W3 sin s4 y W2 sin q se cargan, pero convirtiendose: aca son un error.
"""

from __future__ import annotations

import pathlib
from typing import Any, Sequence

from soliton_transmute.perfiles.comun import usar_codi_engine

_LINEALES = ("gdn.w_qkvz", "gdn.out_proj", "attn.w_q_kr_dkv", "attn.o_proj", "mlp.w_gate_up", "mlp.down_proj")
_FP16 = ("gdn.w_ab", "attn.w_uk_rot", "attn.w_uv_rot")
_FP32 = {
    True: ("gdn.conv1d.weight", "gdn.A_log", "gdn.dt_bias", "gdn.norm.weight"),
    False: ("attn.q_norm.weight", "attn.k_norm.weight"),
}


def problemas(bacodi: str | pathlib.Path) -> list[str]:
    """Lista de lo que el motor no soporta o cargaria convirtiendo; vacia si esta todo bien."""
    usar_codi_engine()
    from codi_dev.soliton_exporter import (
        FLAG_PREPACKED_IMMA_TILE16,
        FLAG_PREPACKED_W4_P,
        SolitonBacodiReader,
        SolitonDtype as D,
        SolitonFlags,
    )

    bacodi = pathlib.Path(bacodi)
    malos: list[str] = []
    with SolitonBacodiReader(bacodi) as r:
        man, flags = r.manifest, int(r.header.flags)
        ent = {e.name: e for e in r.entries}
        rotado = bool(flags & int(SolitonFlags.HADAMARD_ROTATED))
        absorbido = bool(man.get("kv_transmla_absorbed"))

        def lineal(nombre: str, *, con_had: bool = True) -> None:
            e = ent.get(nombre)
            if e is None:
                malos.append(f"falta {nombre}")
                return
            dt, (out_f, in_f) = e.dtype, e.shape[:2]
            had = e.reserved[0] | (e.reserved[1] << 8)
            if dt == D.W4_SYM_G64:
                if out_f % 16 or in_f % 64:
                    malos.append(f"{nombre}: W4 {out_f}x{in_f} no entra en el formato p")
                if not (flags & FLAG_PREPACKED_W4_P and flags & FLAG_PREPACKED_IMMA_TILE16):
                    malos.append(f"{nombre}: W4 sin la marca de formato p")
            elif dt == D.W8_SYM_PC:
                if in_f % 512:
                    malos.append(f"{nombre}: W8 con {in_f} columnas (el kernel rapido pide multiplo de 512)")
            elif dt == D.W3_LLOYD_G64_S4:
                if out_f % 32 or in_f % 256:
                    malos.append(f"{nombre}: W3 s4 {out_f}x{in_f}")
            elif dt == D.W2_E8_SVD32_G64_Q:
                if out_f % 32 or in_f % 64:
                    malos.append(f"{nombre}: W2 q {out_f}x{in_f}")
            else:
                malos.append(f"{nombre}: {D(dt).name} no tiene orden nativo en el motor")
            if f"{nombre}.scales" not in ent:
                malos.append(f"{nombre}: sin escalas")
            if had and (rotado or not con_had or had % 64 or in_f % had):
                malos.append(f"{nombre}: Hadamard de entrada de {had} no aplicable aca")

        def tipo(nombre: str, dt: Any) -> None:
            if nombre not in ent:
                malos.append(f"falta {nombre}")
            elif ent[nombre].dtype != dt:
                malos.append(f"{nombre}: {D(ent[nombre].dtype).name}, se esperaba {D(dt).name}")

        if "embed_tokens" not in ent or ent["embed_tokens"].dtype not in (D.W8_SYM_PC, D.BF16, D.FP16, D.W16_FP16):
            malos.append("embed_tokens: falta o tiene un tipo que el motor no busca por fila")
        lineal("lm_head", con_had=False)
        if rotado and not r.header.hadamard_len:
            malos.append("marca de rotacion sin su seccion")
        if not rotado:
            tipo("norm.weight", D.FP32)
        for l, clase in enumerate(man["layer_types"]):
            gdn, p = clase == "linear_attention", f"layers.{l}."
            for s in _LINEALES:
                if s.startswith("mlp.") or s.startswith("gdn.") == gdn:
                    lineal(p + s)
            for s in _FP32[gdn]:
                tipo(p + s, D.FP32)
            for s in _FP16:
                if s.startswith("gdn.") == gdn:
                    tipo(p + s, D.W16_FP16)
            if not rotado:
                tipo(p + "input_layernorm.weight", D.FP32)
                tipo(p + "post_attention_layernorm.weight", D.FP32)
        if absorbido and int(man.get("mla_c_kv_dim", 0)) == 768 and not pathlib.Path(f"{bacodi}.atnw8").is_file():
            malos.append(f"falta {bacodi.name}.atnw8 (Super-KV)")
        if absorbido and int(man.get("mla_c_kv_dim", 0)) not in (512, 768):
            malos.append(f"Super-KV de {man.get('mla_c_kv_dim')} canales: el motor solo lee 512 y 768")
    return malos


def exigir_compatible(bacodi: str | pathlib.Path, laterales: Sequence[str] = ()) -> None:
    """Falla si el motor no lo puede usar tal cual, o si falta alguno de los archivos `laterales` (".vit", ".mtp"...)."""
    malos = problemas(bacodi) + [f"falta {pathlib.Path(bacodi).name}{x}" for x in laterales if not pathlib.Path(f"{bacodi}{x}").is_file()]
    if malos:
        raise RuntimeError(f"{pathlib.Path(bacodi).name}: codi-engine no lo puede usar como esta:\n  " + "\n  ".join(malos[:20]))
