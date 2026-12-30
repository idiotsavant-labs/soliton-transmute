"""Un modelo HF de 16 bits -> una carpeta lista para codi-engine y para entrenar paquetes en el Studio.

`<salida>/` queda con `<nombre>.bacodi` + `.atnw8 .vit .meta.json` (y `.mtp`, `.dflash2`), la pareja de 16 bits
(`base_superkv/` en el 4B, `hf16/` en los 27B) y `transmute.json` con lo que se uso. Sin paquetes.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
from typing import Any, Callable, Sequence

from soliton_transmute.perfiles.comun import ROOT, escribir_json, exigir_cuantizador, filas_de_mezcla, lista, textos_por_tipo, tp, usar_codi_engine

HF = pathlib.Path("/home/usuario/Proyectos/models-cache")
TEXTOS_4B = ROOT / "outputs" / "calib_v3_27b.jsonl"
PERFILES: dict[str, dict[str, Any]] = {
    "4b": {"nombre": "base-w4_lm8_g64p_superkv", "pareja": "base_superkv", "mtp": True, "dflash2": ""},
    "27b-11gb": {"nombre": "qwen3.8-27b-soliton-11gb", "pareja": "hf16", "mtp": False, "dflash2": str(HF / "qwen3.8_27b_idiotSavant_sm_86_dflash2")},
    "27b-18gb": {"nombre": "qwen3.8-27b-soliton-18gb", "pareja": "hf16", "mtp": False, "dflash2": str(HF / "qwen3.8_27b_idiotSavant_sm_86_dflash2")},
}


@dataclasses.dataclass
class Opciones11gb:
    muestras: int = 64
    largo: int = 2048
    ventana_swa: int = 4096
    calibracion: str | tuple[str, ...] = ""  # un .npy [muestras, largo], o los JSONL de `mezcla`; vacio = la de siempre
    mezcla: dict[str, float] = dataclasses.field(default_factory=dict)  # {tipo: proporcion}: arma las muestras con textos de los JSONL
    cuantizador: str = "max"  # como se redondean los 4 bits; "signed" da menos error y necesita un codi-engine que lo tenga


def _clase(perfil: str) -> type:
    if perfil == "27b-11gb":
        return Opciones11gb
    if perfil == "4b":
        from soliton_transmute.perfiles.p4b import Opciones
    else:
        from soliton_transmute.perfiles.p27b_18gb import Opciones  # type: ignore[assignment]
    return Opciones


def opciones_de(perfil: str) -> dict[str, Any]:
    """Opciones del perfil con su valor por defecto. `dflash2` es la carpeta del borrador entrenado; vacio = sin DFlash2."""
    p = PERFILES[perfil]
    propias = dataclasses.asdict(_clase(perfil)())
    propias.pop("prefijo", None)
    if perfil == "4b":
        propias["datos"] = str(TEXTOS_4B)
    return {"mtp": p["mtp"], "dflash2": p["dflash2"], **propias}


def transmutar(
    perfil: str, modelo: str | pathlib.Path, salida: str | pathlib.Path, placas: Sequence[int] = (0,), opciones: dict[str, Any] | None = None,
    progreso: Callable[[dict[str, str]], None] | None = None, python: str | None = None,
) -> pathlib.Path:
    """Transmuta `modelo` a la carpeta `salida` y devuelve la ruta del .bacodi. Levanta RuntimeError si algo falla.

    Corre en un proceso aparte que solo ve `placas`. Con dos, el 27b-18gb calibra en la segunda y cuantiza en la
    primera; los otros usan la primera. Si `salida` quedo a medias con las mismas opciones, sigue desde ahi; si es otra
    cosa, no la toca. `progreso` recibe los avisos: claves `fase`, `hecho`, `total`, `unidad`, `detalle`, `resultado`.
    """
    if perfil not in PERFILES:
        raise ValueError(f"Perfil {perfil!r}: tiene que ser uno de {', '.join(PERFILES)}")
    conocidas = opciones_de(perfil)
    if sobran := set(opciones or {}) - set(conocidas):
        raise ValueError(f"Opciones que no existen en {perfil}: {', '.join(sorted(sobran))}. Estan: {', '.join(conocidas)}")
    pedido = {"perfil": perfil, "modelo": str(pathlib.Path(modelo).resolve()), "salida": str(pathlib.Path(salida).resolve()), "placas": len(placas)}
    pedido["opciones"] = {**conocidas, **(opciones or {})}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, placas)), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "SOLITON_PLACA": str(placas[0]) if placas else ""}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])])
    cmd = [python or os.environ.get("SOLITON_PYTHON") or sys.executable, "-c", "import json, sys; from soliton_transmute.perfiles.principal import correr; correr(json.loads(sys.argv[1]))", json.dumps(pedido)]
    ultimas: list[str] = []
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as pr:
        try:
            for linea in pr.stdout:  # type: ignore[union-attr]
                ultimas = [*ultimas[-19:], linea.rstrip()]
                if progreso is None:
                    print(linea, end="", flush=True)
                elif linea.startswith("@@TP "):
                    try:
                        progreso(dict(x.split("=", 1) for x in shlex.split(linea[5:]) if "=" in x))
                    except ValueError:
                        pass  # aviso con comillas sin cerrar
        except BaseException:
            pr.terminate()
            raise
    if pr.returncode:
        raise RuntimeError(f"transmutar {perfil} termino con codigo {pr.returncode}:\n" + "\n".join(ultimas))
    return pathlib.Path(pedido["salida"]) / f"{PERFILES[perfil]['nombre']}.bacodi"


# ------------------------------------------------------------------------------------ lo que corre en el proceso
def _preparar(p: dict[str, Any], salida: pathlib.Path, op: dict[str, Any]) -> None:
    """Todo lo que puede fallar por la entrada, antes de gastar horas de placa."""
    import torch

    from soliton_transmute.config import inspect_qwen_checkpoint
    from soliton_transmute.perfiles import laterales
    from soliton_transmute.perfiles.vision import tiene_vision

    modelo = pathlib.Path(p["modelo"])
    usar_codi_engine()
    faltan = [m for m in ("PIL", "xxhash", "transformers", *(["accelerate"] if p["perfil"] == "4b" else [])) if importlib.util.find_spec(m) is None]
    if faltan:
        raise RuntimeError(f"A {sys.executable} le falta: {', '.join(faltan)}")
    if not torch.cuda.is_available():
        raise RuntimeError("Hace falta una placa CUDA")
    marca = salida / "transmute.json"
    receta = json.loads(json.dumps({k: p[k] for k in ("perfil", "modelo", "opciones")}))
    if marca.is_file():
        previa = json.loads(marca.read_text())
        if previa.get("terminado"):
            raise RuntimeError(f"{salida} ya esta terminado: usar otra carpeta")
        if {k: previa.get(k) for k in receta} != receta:
            raise RuntimeError(f"{salida} es de una corrida con otras opciones: usar otra carpeta")
    elif salida.exists() and any(salida.iterdir()):
        raise RuntimeError(f"{salida} tiene cosas que no son de esta corrida: usar otra carpeta")
    exigir_cuantizador(op["cuantizador"])
    textos = lista(op["calibracion"] or op.get("datos") or ())
    if faltan := [t for t in textos if not pathlib.Path(t).is_file()]:
        raise RuntimeError(f"No esta la calibracion: {', '.join(faltan)}")
    if op["mezcla"]:
        textos_por_tipo(textos, op["mezcla"])
    elif p["perfil"] != "4b" and textos and not (len(textos) == 1 and textos[0].endswith(".npy")):
        raise RuntimeError("calibracion: sin mezcla tiene que ser un solo .npy [muestras, largo]")
    if not tiene_vision(modelo):
        raise RuntimeError(f"{modelo} no trae la parte de vision, y todos los perfiles la llevan")
    if op["mtp"] and not any(k.startswith("mtp.") for k in inspect_qwen_checkpoint(modelo).weight_map):
        raise RuntimeError(f"{modelo} no trae MTP: pasar mtp=False")
    if op["dflash2"]:
        if not (pathlib.Path(op["dflash2"]) / "model.safetensors").is_file():
            raise RuntimeError(f"No hay un borrador DFlash2 en {op['dflash2']}")
        if p["perfil"] == "4b" or op.get("rotacion") == "residuo":
            laterales.exigir_dflash2_rotado()
    salida.mkdir(parents=True, exist_ok=True)
    escribir_json(marca, receta)


def _pesos(p: dict[str, Any], op: dict[str, Any], salida: pathlib.Path, bacodi: pathlib.Path) -> None:
    """Escribe el .bacodi, su .atnw8, la pareja de 16 bits y el .meta.json."""
    import numpy as np
    import torch

    from soliton_transmute.perfiles import laterales

    perfil, pareja = p["perfil"], PERFILES[p["perfil"]]["pareja"]
    propias = {k: tuple(v) if isinstance(v, list) else v for k, v in op.items() if k not in ("mtp", "dflash2", "datos")}
    if perfil == "4b":
        from soliton_transmute.perfiles import p4b

        if not pathlib.Path(f"{bacodi}.meta.json").is_file():
            p4b.exportar(p["modelo"], salida, datos_superkv=op["datos"], opciones=p4b.Opciones(**propias), dispositivo="cuda:0")
        return
    if perfil == "27b-18gb":
        from soliton_transmute.perfiles import p27b_18gb

        trabajo = pathlib.Path(f"{bacodi}.trabajo")
        if not bacodi.is_file():
            p27b_18gb.exportar(p["modelo"], bacodi, placas=min(2, p["placas"]), opciones=p27b_18gb.Opciones(**propias))
    else:
        from soliton_transmute.perfiles import p27b_11gb

        trabajo, o = salida / "trabajo", Opciones11gb(**propias)
        if not bacodi.is_file():
            trabajo.mkdir(exist_ok=True)
            cmd = ["--model-dir", p["modelo"], "--out-dir", str(trabajo), "--bacodi-out", str(bacodi), "--eval-out", str(salida / "informe.json")]
            cmd += ["--calib-seqs", str(o.muestras), "--calib-seq-len", str(o.largo), "--swa-window", str(o.ventana_swa)]
            cmd += ["--gpu", os.environ.get("SOLITON_PLACA") or "0", "--min-free-disk-gb", "12", "--skip-codi-vram-probe", "--resume"]
            cmd += ["--w4-quantizer", o.cuantizador]
            if o.mezcla:
                from transformers import AutoTokenizer

                ids = filas_de_mezcla(lista(o.calibracion), o.mezcla, AutoTokenizer.from_pretrained(p["modelo"]), o.muestras, o.largo)
                np.save(trabajo / "calibracion.npy", ids)
            if o.calibracion:
                cmd += ["--calib-npy", str(trabajo / "calibracion.npy" if o.mezcla else lista(o.calibracion)[0])]
            if p27b_11gb.main(cmd):
                raise RuntimeError("La exportacion de 11 GB no termino")
    tp('fase=pareja tope=1800 detalle="modelo de 16 bits para entrenar paquetes"')
    factores = {k: v for f in sorted(trabajo.glob("factores_*.pt")) for k, v in torch.load(f).items()}
    laterales.escribir_pareja(p["modelo"], salida / pareja, factores)
    for n in ("informe.json", "reparto.json", "sensibilidad.json"):
        if (trabajo / n).is_file():
            shutil.copyfile(trabajo / n, salida / n)
    laterales.escribir_meta(bacodi, perfil, pareja)


def correr(p: dict[str, Any]) -> pathlib.Path:
    from soliton_transmute.perfiles import laterales
    from soliton_transmute.perfiles.compat_motor import exigir_compatible
    from soliton_transmute.perfiles.vision import exportar_vision

    perfil, op, salida = p["perfil"], p["opciones"], pathlib.Path(p["salida"])
    bacodi = salida / f"{PERFILES[perfil]['nombre']}.bacodi"
    _preparar(p, salida, op)
    _pesos(p, op, salida, bacodi)
    tp('fase=laterales tope=1800 detalle="vision, MTP y DFlash2"')
    exportar_vision(p["modelo"], bacodi)
    tp('hecho=1 total=3 unidad=archivos detalle="vision"')
    if op["mtp"]:
        laterales.exportar_mtp(p["modelo"], bacodi)
    tp('hecho=2 total=3 unidad=archivos detalle="MTP"')
    if op["dflash2"]:
        laterales.exportar_dflash2(op["dflash2"], bacodi)
    elif perfil == "4b":
        tp('detalle="AVISO: sin .dflash2, falta el borrador entrenado para este modelo"')
        print("AVISO: el 4B queda sin .dflash2. Entrenarlo contra este .bacodi y agregarlo con --solo-dflash2 (ver README).", flush=True)
    tp('hecho=3 total=3 unidad=archivos detalle="DFlash2"')
    exigir_compatible(bacodi, [".vit", ".meta.json", *([".mtp"] if op["mtp"] else []), *([".dflash2"] if op["dflash2"] else [])])
    marca = json.loads((salida / "transmute.json").read_text())
    archivos = {f.name: f.stat().st_size for f in sorted(salida.glob(bacodi.name + "*")) if f.is_file()}
    escribir_json(salida / "transmute.json", {**marca, "terminado": True, "archivos": archivos})
    for t in (pathlib.Path(f"{bacodi}.trabajo"), salida / "trabajo"):  # carpetas de esta corrida
        shutil.rmtree(t, ignore_errors=True)
    tp(f'resultado="ok {perfil}: {bacodi.stat().st_size / 1e9:.2f} GB, compatible con codi-engine"')
    return bacodi

