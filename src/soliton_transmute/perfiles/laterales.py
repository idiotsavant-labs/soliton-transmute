"""Lo que acompana a un .bacodi: .mtp, .dflash2, .meta.json y la pareja HF de 16 bits para entrenar paquetes.

La vision esta en `vision.py`. Todo lo que toca el residuo (vision, MTP, DFlash2) lee la rotacion del propio .bacodi.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Any

from soliton_transmute.perfiles.comun import ARCHIVOS_TOKENIZER, CODI_ENGINE_DIR, escribir_json, usar_codi_engine
from soliton_transmute.perfiles.vision import rotacion_de


# ---------------------------------------------------------------------------------------------------- MTP
def _g_final(bacodi: pathlib.Path) -> Any:
    from codi_dev.format_io import BacodiFile

    with BacodiFile(bacodi) as f:
        return f.hadamard.gamma_final.astype("f8").copy()


def _mtp_en_base(t: dict[str, Any], q: Any, g_cab: Any) -> dict[str, Any]:
    """MTP para una base rotada, con las normas plegadas. Las claves de norma quedan como `peso - 1`.

    La cabeza del modelo ya lleva plegada su norma (W g_cab Q) y la del MTP es otra (g_m). Un diagonal no conmuta con
    Q, asi que el cociente r = g_m / g_cab se mete en el residuo interno del MTP (x' = x r / c): lo aplican las que
    escriben, lo descuentan las que leen, y la norma final queda en la constante c.
    """
    import numpy as np

    t = {k: v.astype("f8") for k, v in t.items()}
    g = lambda k: 1.0 + t[k]  # noqa: E731
    d = q.shape[0]
    r = g("mtp.norm.weight") / g_cab
    c = float(np.median(r))
    r = r / c
    p = "mtp.layers.0."
    escribe = lambda w: q.T @ (w * r[:, None])  # noqa: E731
    lee = lambda w, norma: (w * g(norma) / r) @ q  # noqa: E731
    fc = t["mtp.fc.weight"]
    sal = dict(t)
    sal["mtp.fc.weight"] = escribe(
        np.concatenate([(fc[:, :d] * g("mtp.pre_fc_norm_embedding.weight")) @ q, (fc[:, d:] * g("mtp.pre_fc_norm_hidden.weight")) @ q], 1)
    )
    for n in ("q_proj", "k_proj", "v_proj"):
        sal[f"{p}self_attn.{n}.weight"] = lee(t[f"{p}self_attn.{n}.weight"], p + "input_layernorm.weight")
    for n in ("gate_proj", "up_proj"):
        sal[f"{p}mlp.{n}.weight"] = lee(t[f"{p}mlp.{n}.weight"], p + "post_attention_layernorm.weight")
    for n in ("self_attn.o_proj", "mlp.down_proj"):
        sal[f"{p}{n}.weight"] = escribe(t[f"{p}{n}.weight"])
    for n in ("mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden", p + "input_layernorm", p + "post_attention_layernorm"):
        sal[n + ".weight"] = np.zeros(d)
    sal["mtp.norm.weight"] = np.full(d, c - 1.0)
    return sal


def exportar_mtp(modelo: str | pathlib.Path, bacodi: str | pathlib.Path, salida: str | pathlib.Path | None = None) -> pathlib.Path:
    usar_codi_engine()
    from codi_dev.soliton_exporter import export_codimtp2_sidecar
    from safetensors import safe_open
    from soliton_transmute.config import inspect_qwen_checkpoint

    modelo, bacodi = pathlib.Path(modelo), pathlib.Path(bacodi)
    c = inspect_qwen_checkpoint(modelo)
    t: dict[str, Any] = {}
    for k, archivo in c.weight_map.items():
        if k.startswith("mtp."):
            with safe_open(str(modelo / archivo), framework="pt") as f:
                t[k] = f.get_tensor(k).float().numpy()
    if not t:
        raise ValueError(f"{modelo} no trae pesos mtp.*")
    q = rotacion_de(bacodi)
    if q is not None:
        t = _mtp_en_base(t, q.numpy(), _g_final(bacodi))
    final = pathlib.Path(salida or f"{bacodi}.mtp")
    tmp = pathlib.Path(f"{final}.tmp")
    try:
        export_codimtp2_sidecar(
            {k: v.astype("f4") for k, v in t.items()}, tmp, hidden_size=c.hidden_size, inter_size=c.intermediate_size,
            num_q_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads, head_dim=c.head_dim,
            rotary_dim=int(round(c.head_dim * c.partial_rotary_factor)), attn_output_gate=c.attn_output_gate,
            rope_theta=float(c.rope_parameters.get("rope_theta", 1e7)), rms_eps=c.rms_norm_eps,
        )
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


# ------------------------------------------------------------------------------------------------ DFlash2
def _herramienta_dflash2() -> Any:
    """`tools/export_dflash2.py` de codi-engine. SOLITON_EXPORT_DFLASH2 permite usar el de otra copia."""
    usar_codi_engine()
    ruta = pathlib.Path(os.environ.get("SOLITON_EXPORT_DFLASH2") or CODI_ENGINE_DIR / "tools" / "export_dflash2.py")
    spec = importlib.util.spec_from_file_location("_codi_export_dflash2", ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fc_sin_rotar(origen: pathlib.Path, destino: pathlib.Path, mod: Any) -> None:
    """Copia el borrador con `fc` en coma flotante y en la base original.

    Los borradores en compressed-tensors traen `fc` en la rotacion de su propio modelo (genesis_rotacion), y la
    herramienta solo la pasa a la base del .bacodi cuando la recibe en coma flotante.
    """
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.loads((origen / "config.json").read_text(encoding="utf-8"))
    d, rot = int(cfg["hidden_size"]), cfg["genesis_rotacion"]
    n, signos = int(rot["bloque"]), np.asarray(rot["signos"], dtype="f4")
    with safe_open(str(origen / "model.safetensors"), framework="pt") as f:
        t = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("fc.")}
        w = mod.dequant_ct_w4_g128(f.get_tensor("fc.weight_packed").numpy(), f.get_tensor("fc.weight_scale").float().numpy())
    h = mod.build_normalized_hadamard(n)
    w = (w.reshape(d, -1, n) @ h).reshape(d, -1, d) * signos
    t["fc.weight"] = torch.from_numpy(np.ascontiguousarray(w.reshape(d, -1)))
    save_file(t, str(destino / "model.safetensors"))
    shutil.copyfile(origen / "config.json", destino / "config.json")


def exigir_dflash2_rotado() -> Any:
    """La herramienta de codi-engine, o un error si no sabe exportar para un modelo con el residuo rotado."""
    mod = _herramienta_dflash2()
    if "bacodi" not in inspect.signature(mod.export_dflash2).parameters:
        raise RuntimeError(
            f"{mod.__file__} no sabe exportar DFlash2 para un modelo con el residuo rotado (falta --bacodi). Hay que tener integrado "
            "el DFlash2 rotado en codi-engine, apuntar SOLITON_EXPORT_DFLASH2 a una copia que lo tenga, o pasar dflash2 vacio."
        )
    return mod


def exportar_dflash2(origen: str | pathlib.Path, bacodi: str | pathlib.Path, salida: str | pathlib.Path | None = None) -> pathlib.Path:
    from safetensors import safe_open

    origen, bacodi = pathlib.Path(origen), pathlib.Path(bacodi)
    final = pathlib.Path(salida or f"{bacodi}.dflash2")
    rotado = rotacion_de(bacodi) is not None
    mod = exigir_dflash2_rotado() if rotado else _herramienta_dflash2()
    final.unlink(missing_ok=True)  # nunca escribir a traves de un enlace
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".dflash2_") as tmp:
        with safe_open(str(origen / "model.safetensors"), framework="pt") as f:
            empaquetado = "fc.weight_packed" in f.keys()
        if rotado and empaquetado:
            _fc_sin_rotar(origen, pathlib.Path(tmp), mod)
            origen = pathlib.Path(tmp)
        mod.export_dflash2(origen, final, prepack_imma=True, **({"bacodi": bacodi} if rotado else {}))
    return final


# ----------------------------------------------------------------------------------- pareja HF y .meta.json
def escribir_pareja(modelo: str | pathlib.Path, destino: str | pathlib.Path, factores: dict[str, Any]) -> pathlib.Path:
    """Modelo HF de 16 bits que corresponde a una base Super-KV: el original, con K y V ya factorizadas.

    `factores`: "<capa>.{W_kr,W_dkv,W_uk,W_uv}". Solo se escriben los tensores que cambian; los demas archivos son
    enlaces al original, que no se puede borrar. El archivo nuevo es el ultimo en orden alfabetico: `transformers`
    lee los archivos en ese orden y se queda con el ultimo valor de cada clave.
    """
    import torch
    from safetensors.torch import save_file
    from soliton_transmute.config import inspect_qwen_checkpoint

    modelo, destino = pathlib.Path(modelo).resolve(), pathlib.Path(destino)
    c = inspect_qwen_checkpoint(modelo)
    destino.mkdir(parents=True, exist_ok=True)
    kv, nr = c.num_key_value_heads, int(round(c.head_dim * c.partial_rotary_factor))
    nuevos: dict[str, Any] = {}
    for l in sorted({int(k.split(".")[0]) for k in factores}):
        kr, dkv, uk, uv = (factores[f"{l}.{n}"].double() for n in ("W_kr", "W_dkv", "W_uk", "W_uv"))
        k = torch.cat([kr.view(kv, nr, -1), (uk @ dkv).view(kv, c.head_dim - nr, -1)], 1).flatten(0, 1)
        p = f"{c.layers_prefix}{l}.self_attn."
        nuevos[p + "k_proj.weight"], nuevos[p + "v_proj.weight"] = (x.to(torch.bfloat16).contiguous() for x in (k, uv @ dkv))
    # otro nombre: con un "model.safetensors" en la carpeta, transformers no miraria el indice
    mapa = {k: f"original-{archivo}" for k, archivo in c.weight_map.items()}
    ultimo = "superkv-kv.safetensors"
    for archivo in sorted(set(c.weight_map.values())):
        enlace = destino / f"original-{archivo}"
        enlace.unlink(missing_ok=True)
        enlace.symlink_to((modelo / archivo).resolve())
    save_file(nuevos, str(destino / ultimo), metadata={"format": "pt"})
    # codi-engine guarda los factores con los canales de menor a mayor energia (absorb_superkv los da vuelta)
    eje = {"W_dkv": 0, "W_uk": 1, "W_uv": 1}
    alreves = {k: (v.flip(eje[n]) if (n := k.split(".")[1]) in eje else v) for k, v in factores.items()}
    save_file({k: v.float().contiguous() for k, v in alreves.items()}, str(destino / "superkv.safetensors"))
    mapa |= dict.fromkeys(nuevos, ultimo)
    escribir_json(destino / "model.safetensors.index.json", {"metadata": {}, "weight_map": mapa})
    copiar_tokenizer(modelo, destino)
    return destino


def copiar_tokenizer(modelo: pathlib.Path, destino: pathlib.Path) -> None:
    for n in ARCHIVOS_TOKENIZER:
        if (modelo / n).is_file():
            shutil.copyfile(modelo / n, destino / n)


def escribir_meta(bacodi: str | pathlib.Path, perfil: str, pareja: str, **extra: Any) -> pathlib.Path:
    ruta = pathlib.Path(f"{bacodi}.meta.json")
    escribir_json(ruta, {"profile": perfil, "hf_base": pareja, **extra})
    return ruta
