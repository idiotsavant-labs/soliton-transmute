"""Arnes causal de ablacion F0 (2 x 2) sobre HLE 27B con carga local de datasets.

Diseno experimental F0 (2 x 2):
- Eje A (precision de estado recurrente GDN): ``float16`` vs ``float32``
- Eje B (precision de pesos ``in_proj_a`` / ``in_proj_b``): ``W4`` vs ``BF16``

Carga 100% offline desde ``/home/usuario/.cache/huggingface/hub``:
- ``cais/hle`` (prompts y respuestas de referencia; filtrable a solo texto)
- ``UnipatAI/BabyVision`` (metadatos y distribucion de subtareas)
- ``MathLLMs/MathVision`` (metadatos de splits ``testmini`` y ``test``)

Incluye formateo determinista ``qwen-froggeric-v22.4``, verificacion ``sysguard``,
modo ``--seco`` (100% CPU, sin tocar GPU 0 ni GPU 1) y emision de telemetria
lineal ``@@TP hecho=<val> total=<max> unidad=<unit>`` en cada etapa.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from soliton_transmute import sysguard

HF_HUB_CACHE_DEFAULT = pathlib.Path("/home/usuario/.cache/huggingface/hub")
PLANTILLA_FROGGERIC_VERSION = "qwen-froggeric-v22.4"

SISTEMA_HLE_DEFAULT = (
    "Eres un investigador cientifico experto. Razona con rigor matematico y paso a paso "
    "dentro de <think></think> y entrega al final una respuesta exacta y verificable."
)


def _tp(msg: str, emitir: bool = True) -> None:
    if emitir:
        print(f"@@TP {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Matriz de Ablacion Causal F0 (2 x 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigCeldaF0:
    """Configuracion de una celda de la matriz factorial 2 x 2 de ablacion F0."""

    celda_id: str
    gdn_state_dtype: str  # "float16" | "float32"
    in_proj_ab_precision: str  # "W4" | "BF16"
    hipotesis: str
    variables_entorno: dict[str, str]


MATRIZ_ABLACION_F0: tuple[ConfigCeldaF0, ...] = (
    ConfigCeldaF0(
        celda_id="F0_FP16_W4",
        gdn_state_dtype="float16",
        in_proj_ab_precision="W4",
        hipotesis="Linea base degradada: estado GDN FP16 + proyecciones de compuerta W4.",
        variables_entorno={
            "SOLITON_GDN_STATE_DTYPE": "float16",
            "SOLITON_IN_PROJ_AB_PRECISION": "W4",
        },
    ),
    ConfigCeldaF0(
        celda_id="F0_FP32_W4",
        gdn_state_dtype="float32",
        in_proj_ab_precision="W4",
        hipotesis="Aisla efecto de promover solo el estado recurrente GDN a FP32.",
        variables_entorno={
            "SOLITON_GDN_STATE_DTYPE": "float32",
            "SOLITON_IN_PROJ_AB_PRECISION": "W4",
        },
    ),
    ConfigCeldaF0(
        celda_id="F0_FP16_BF16",
        gdn_state_dtype="float16",
        in_proj_ab_precision="BF16",
        hipotesis="Aisla efecto de preservar in_proj_a/in_proj_b en BF16 sin cuantizar.",
        variables_entorno={
            "SOLITON_GDN_STATE_DTYPE": "float16",
            "SOLITON_IN_PROJ_AB_PRECISION": "BF16",
        },
    ),
    ConfigCeldaF0(
        celda_id="F0_FP32_BF16",
        gdn_state_dtype="float32",
        in_proj_ab_precision="BF16",
        hipotesis="Recuperacion completa: estado GDN FP32 + in_proj_a/b BF16.",
        variables_entorno={
            "SOLITON_GDN_STATE_DTYPE": "float32",
            "SOLITON_IN_PROJ_AB_PRECISION": "BF16",
        },
    ),
)


# ---------------------------------------------------------------------------
# 2. Localizacion y carga offline de datasets HF en cache (Parquet via PyArrow)
# ---------------------------------------------------------------------------


def localizar_snapshot_hf(
    repo_id: str,
    *,
    tipo: str = "datasets",
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
) -> pathlib.Path:
    """Resuelve el directorio ``snapshots/<hash>`` local para un repo HF en cache."""
    carpeta_repo = cache_dir / f"{tipo}--{repo_id.replace('/', '--')}"
    if not carpeta_repo.is_dir():
        raise FileNotFoundError(f"Repositorio HF no encontrado en cache local: {carpeta_repo}")

    ref_main = carpeta_repo / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = carpeta_repo / "snapshots" / rev
        if snap.is_dir():
            return snap

    snaps_dir = carpeta_repo / "snapshots"
    if snaps_dir.is_dir():
        candidatos = sorted(
            (p for p in snaps_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidatos:
            return candidatos[0]

    raise FileNotFoundError(f"Sin snapshots validos bajo {carpeta_repo}")


def _es_columna_binaria_pesada(campo: pa.Field) -> bool:
    """Detecta columnas de imagen/binario pesado para omitirlas en lecturas de metadatos."""
    t = campo.type
    nombre = campo.name.lower()
    if pa.types.is_binary(t) or pa.types.is_large_binary(t) or pa.types.is_fixed_size_binary(t):
        return True
    if pa.types.is_struct(t):
        # HF Image feature suele ser struct<bytes: binary, path: string>
        sub_nombres = {t.field(i).name.lower() for i in range(t.num_fields)}
        if "bytes" in sub_nombres:
            return True
    if nombre in {"image_preview", "rationale_image", "decoded_image"}:
        return True
    return False


@dataclass(frozen=True)
class MuestraHLE:
    """Registro de ``cais/hle`` listo para evaluacion de ablacion F0."""

    id: str
    pregunta: str
    respuesta: str
    tipo_respuesta: str
    categoria: str
    materia: str
    tiene_imagen: bool


@dataclass(frozen=True)
class ResumenDataset:
    """Resumen compacto de verificacion de un dataset Parquet local."""

    repo_id: str
    snapshot_dir: str
    archivos_parquet: tuple[str, ...]
    total_filas: int
    filas_solo_texto: int | None
    columnas: tuple[str, ...]
    distribucion_categorias: dict[str, int] = field(default_factory=dict)
    ejemplos_meta: tuple[dict[str, Any], ...] = ()


def _valor_no_vacio(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip())
    if isinstance(v, (bytes, bytearray)):
        return len(v) > 0
    if isinstance(v, dict):
        return any(_valor_no_vacio(x) for x in v.values())
    return True


def cargar_hle_local(
    *,
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
    solo_texto: bool = True,
    limite: int | None = None,
    semilla: int = 42,
) -> tuple[list[MuestraHLE], ResumenDataset]:
    """Carga ``cais/hle`` directamente desde Parquet local sin trafico de red.

    Omitiendo blobs de imagen en memoria, selecciona unicamente las columnas de
    texto/metadatos (y verifica presencia de imagen cuando corresponde).
    """
    snap = localizar_snapshot_hf("cais/hle", tipo="datasets", cache_dir=cache_dir)
    parquets = sorted(snap.glob("data/*.parquet"))
    if not parquets:
        parquets = sorted(snap.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"Sin archivos .parquet en {snap}")

    pf = pq.ParquetFile(parquets[0])
    schema = pf.schema_arrow
    cols_todas = tuple(schema.names)

    # Leer columnas ligeras de texto/metadatos + 'image' solo si es string/ligera o struct?
    # En cais/hle, 'image' es string data-URI (puede ser grande) o null; leemos solo columnas
    # ligeras y comprobamos nulidad de 'image' por lotes para mantener RAM minima.
    cols_texto = [
        c
        for c in ("id", "question", "answer", "answer_type", "category", "raw_subject")
        if c in cols_todas
    ]
    tiene_col_img = "image" in cols_todas

    muestras_todas: list[MuestraHLE] = []
    n_total = 0
    n_solo_texto = 0
    conteo_cat: Counter[str] = Counter()

    for p_file in parquets:
        pf_i = pq.ParquetFile(p_file)
        cols_leer = list(cols_texto) + (["image"] if tiene_col_img else [])
        for batch in pf_i.iter_batches(batch_size=256, columns=cols_leer):
            datos = batch.to_pydict()
            n_b = batch.num_rows
            for i in range(n_b):
                n_total += 1
                img_val = datos["image"][i] if tiene_col_img else None
                has_img = _valor_no_vacio(img_val)
                if not has_img:
                    n_solo_texto += 1
                cat = str(datos.get("category", ["desconocida"] * n_b)[i] or "desconocida")
                conteo_cat[cat] += 1
                if solo_texto and has_img:
                    continue
                muestras_todas.append(
                    MuestraHLE(
                        id=str(datos.get("id", [f"hle_{n_total}"] * n_b)[i]),
                        pregunta=str(datos.get("question", [""] * n_b)[i] or ""),
                        respuesta=str(datos.get("answer", [""] * n_b)[i] or ""),
                        tipo_respuesta=str(datos.get("answer_type", ["exactMatch"] * n_b)[i] or "exactMatch"),
                        categoria=cat,
                        materia=str(datos.get("raw_subject", [""] * n_b)[i] or ""),
                        tiene_imagen=has_img,
                    )
                )

    if limite is not None and limite < len(muestras_todas):
        rng = random.Random(semilla)
        indices = list(range(len(muestras_todas)))
        rng.shuffle(indices)
        seleccion = [muestras_todas[idx] for idx in sorted(indices[:limite])]
    else:
        seleccion = muestras_todas

    ejemplos = tuple(
        {
            "id": m.id,
            "categoria": m.categoria,
            "materia": m.materia,
            "tipo_respuesta": m.tipo_respuesta,
            "chars_pregunta": len(m.pregunta),
        }
        for m in seleccion[:5]
    )

    resumen = ResumenDataset(
        repo_id="cais/hle",
        snapshot_dir=str(snap),
        archivos_parquet=tuple(p.name for p in parquets),
        total_filas=n_total,
        filas_solo_texto=n_solo_texto,
        columnas=cols_todas,
        distribucion_categorias=dict(conteo_cat.most_common(12)),
        ejemplos_meta=ejemplos,
    )
    return seleccion, resumen


def _cargar_metadatos_generico(
    repo_id: str,
    *,
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
    filtro_archivo: str | None = None,
    limite_muestras: int = 5,
) -> ResumenDataset:
    """Inspecciona metadatos de un dataset Parquet local omitiendo blobs de imagen."""
    snap = localizar_snapshot_hf(repo_id, tipo="datasets", cache_dir=cache_dir)
    parquets = sorted(snap.glob("data/*.parquet"))
    if not parquets:
        parquets = sorted(snap.rglob("*.parquet"))
    if filtro_archivo:
        filtrados = [p for p in parquets if filtro_archivo in p.name]
        if filtrados:
            parquets = filtrados
    if not parquets:
        raise FileNotFoundError(f"Sin archivos .parquet para {repo_id} en {snap}")

    pf0 = pq.ParquetFile(parquets[0])
    schema = pf0.schema_arrow
    cols_todas = tuple(schema.names)
    cols_ligeras = [
        schema.field(i).name
        for i in range(len(schema))
        if not _es_columna_binaria_pesada(schema.field(i))
    ]
    # Evitar columnas de texto gigante de imagen data-URI si existen
    cols_ligeras = [c for c in cols_ligeras if c.lower() != "image"]

    # Detectar columna de categoria/subtarea para distribucion
    col_cat = next(
        (
            c
            for c in ("category", "subtask", "subject", "type", "task", "level")
            if c in cols_ligeras
        ),
        None,
    )

    total_filas = 0
    conteo_cat: Counter[str] = Counter()
    ejemplos: list[dict[str, Any]] = []

    for p_file in parquets:
        pf_i = pq.ParquetFile(p_file)
        total_filas += pf_i.metadata.num_rows
        cols_leer = cols_ligeras[:10] if cols_ligeras else []
        if not cols_leer:
            continue
        tabla = pq.read_table(p_file, columns=cols_leer)
        py_dict = tabla.to_pydict()
        n_rows = tabla.num_rows
        if col_cat and col_cat in py_dict:
            for val in py_dict[col_cat]:
                conteo_cat[str(val)] += 1
        for i in range(min(n_rows, max(0, limite_muestras - len(ejemplos)))):
            rec: dict[str, Any] = {}
            for k in cols_leer:
                v = py_dict[k][i]
                if isinstance(v, str) and len(v) > 120:
                    rec[k] = v[:117] + "..."
                elif isinstance(v, (bytes, bytearray)):
                    rec[k] = f"<bytes:{len(v)}>"
                else:
                    rec[k] = v
            ejemplos.append(rec)

    return ResumenDataset(
        repo_id=repo_id,
        snapshot_dir=str(snap),
        archivos_parquet=tuple(p.name for p in parquets),
        total_filas=total_filas,
        filas_solo_texto=None,
        columnas=cols_todas,
        distribucion_categorias=dict(conteo_cat.most_common(12)),
        ejemplos_meta=tuple(ejemplos),
    )


def cargar_metadatos_babyvision(
    *,
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
    limite_muestras: int = 5,
) -> ResumenDataset:
    """Lee metadatos locales de ``UnipatAI/BabyVision`` sin decodificar imagenes."""
    return _cargar_metadatos_generico(
        "UnipatAI/BabyVision",
        cache_dir=cache_dir,
        limite_muestras=limite_muestras,
    )


def cargar_metadatos_mathvision(
    *,
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
    split: str | None = None,
    limite_muestras: int = 5,
) -> ResumenDataset:
    """Lee metadatos locales de ``MathLLMs/MathVision`` (``testmini`` / ``test``)."""
    return _cargar_metadatos_generico(
        "MathLLMs/MathVision",
        cache_dir=cache_dir,
        filtro_archivo=split,
        limite_muestras=limite_muestras,
    )


# ---------------------------------------------------------------------------
# 3. Formateador de prompts qwen-froggeric-v22.4
# ---------------------------------------------------------------------------


def detectar_plantilla_froggeric_local(
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
) -> pathlib.Path | None:
    """Localiza ``chat_template.jinja`` de ``froggeric/Qwen-Fixed-Chat-Templates`` si existe."""
    try:
        snap = localizar_snapshot_hf(
            "froggeric/Qwen-Fixed-Chat-Templates",
            tipo="models",
            cache_dir=cache_dir,
        )
        p = snap / "chat_template.jinja"
        return p if p.is_file() else None
    except FileNotFoundError:
        return None


def formatear_prompt_froggeric_v22_4(
    pregunta: str,
    *,
    sistema: str = SISTEMA_HLE_DEFAULT,
    enable_thinking: bool = True,
    prefijo_respuesta: str = "",
) -> dict[str, Any]:
    """Formatea un prompt siguiendo el contrato ``qwen-froggeric-v22.4``.

    Respeta los interruptores ``<|think_on|>`` / ``<|think_off|>`` (removiendolos
    del contexto final para que el modelo no los vea), mantiene prefijo canonico
    estable para 100% cache hit de KV y emite el cierre exacto de turno ChatML:
    - Con pensamiento activo: ``<|im_start|>assistant\\n<think>\\n``
    - Sin pensamiento activo: ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``
    """
    thinking = bool(enable_thinking)
    sys_clean = sistema.strip()
    usr_clean = pregunta.strip()

    for texto_flag in (sys_clean, usr_clean):
        if "<|think_off|>" in texto_flag:
            thinking = False
        elif "<|think_on|>" in texto_flag:
            thinking = True

    sys_clean = sys_clean.replace("<|think_off|>", "").replace("<|think_on|>", "").strip()
    usr_clean = usr_clean.replace("<|think_off|>", "").replace("<|think_on|>", "").strip()

    partes: list[str] = []
    if sys_clean:
        partes.append(f"<|im_start|>system\n{sys_clean}<|im_end|>\n")
    partes.append(f"<|im_start|>user\n{usr_clean}<|im_end|>\n")
    partes.append("<|im_start|>assistant\n")
    if thinking:
        partes.append("<think>\n")
    else:
        partes.append("<think>\n\n</think>\n\n")
    if prefijo_respuesta:
        partes.append(prefijo_respuesta)

    prompt = "".join(partes)
    return {
        "template_version": PLANTILLA_FROGGERIC_VERSION,
        "enable_thinking": thinking,
        "prompt": prompt,
        "chars": len(prompt),
        "tokens_estimados": max(1, (len(prompt) + 3) // 4),
    }


# ---------------------------------------------------------------------------
# 4. Ejecutor F0 (--seco en CPU y contrato seguro de GPU 1 para ejecucion viva)
# ---------------------------------------------------------------------------


def ejecutar_seco(
    *,
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
    limite_hle: int = 16,
    semilla: int = 42,
    solo_texto: bool = True,
    emitir_tp: bool = True,
) -> dict[str, Any]:
    """Ejecuta validacion completa en seco (100% CPU, cero GPU) con telemetria @@TP.

    Verifica:
    1. Carga local de ``cais/hle``, ``UnipatAI/BabyVision`` y ``MathLLMs/MathVision``.
    2. Formateo ``qwen-froggeric-v22.4`` sobre las muestras HLE seleccionadas.
    3. Chequeo de salud ``sysguard`` (RAM/disco, sin adquirir candados GPU).
    4. Plan completo de las 4 celdas de la matriz causal F0 (2 x 2).
    """
    t0 = time.monotonic()
    _tp("pasos=cargar_datasets,formatear_prompts,verificar_sysguard,plan_matriz_f0", emitir_tp)

    # Etapa 1: cargar datasets locales
    _tp('fase=cargar_datasets tope=180 detalle="Cargando HLE, BabyVision y MathVision locales"', emitir_tp)
    muestras_hle, res_hle = cargar_hle_local(
        cache_dir=cache_dir, solo_texto=solo_texto, limite=limite_hle, semilla=semilla
    )
    _tp(
        f'hecho=1 total=3 unidad=datasets detalle="cais/hle ({res_hle.total_filas} filas, {res_hle.filas_solo_texto} solo texto)"',
        emitir_tp,
    )
    res_baby = cargar_metadatos_babyvision(cache_dir=cache_dir)
    _tp(
        f'hecho=2 total=3 unidad=datasets detalle="BabyVision ({res_baby.total_filas} filas)"',
        emitir_tp,
    )
    res_math = cargar_metadatos_mathvision(cache_dir=cache_dir)
    _tp(
        f'hecho=3 total=3 unidad=datasets detalle="MathVision ({res_math.total_filas} filas)"',
        emitir_tp,
    )
    _tp(
        f'resultado="ok cargar_datasets: HLE={res_hle.total_filas} BabyVision={res_baby.total_filas} MathVision={res_math.total_filas}"',
        emitir_tp,
    )

    # Etapa 2: formateo de prompts qwen-froggeric-v22.4
    n_fmt = len(muestras_hle)
    plantilla_local = detectar_plantilla_froggeric_local(cache_dir=cache_dir)
    _tp(
        f'fase=formatear_prompts tope=120 detalle="Formateando {n_fmt} prompts con {PLANTILLA_FROGGERIC_VERSION}"',
        emitir_tp,
    )
    prompts_formateados: list[dict[str, Any]] = []
    for idx, m in enumerate(muestras_hle, start=1):
        fmt = formatear_prompt_froggeric_v22_4(m.pregunta, enable_thinking=True)
        prompts_formateados.append(
            {
                "id": m.id,
                "categoria": m.categoria,
                "chars": fmt["chars"],
                "tokens_estimados": fmt["tokens_estimados"],
                "template_version": fmt["template_version"],
            }
        )
        _tp(f'hecho={idx} total={max(1, n_fmt)} unidad=prompts detalle="{m.id}"', emitir_tp)
    _tp(
        f'resultado="ok formatear_prompts: {n_fmt} prompts {PLANTILLA_FROGGERIC_VERSION}"',
        emitir_tp,
    )

    # Etapa 3: sysguard (solo CPU/RAM/disco; gpu_id=None evita tocar GPU 0/1)
    _tp('fase=verificar_sysguard tope=60 detalle="Chequeando pisos RAM/disco via sysguard"', emitir_tp)
    salud_ok, salud_msg = sysguard.verificar_salud(min_disk_gb=20.0, min_ram_gb=4.0, gpu_id=None)
    metricas_sis = sysguard.leer_metricas_sistema()
    _tp(f'hecho=1 total=1 unidad=chequeos detalle="{salud_msg}"', emitir_tp)
    if salud_ok:
        _tp(f'resultado="ok verificar_sysguard: {salud_msg}"', emitir_tp)
    else:
        _tp(f'resultado="MAL verificar_sysguard: {salud_msg}"', emitir_tp)

    # Etapa 4: validacion de las 4 celdas del diseno 2 x 2
    _tp('fase=plan_matriz_f0 tope=60 detalle="Validando matriz factorial 2x2 F0"', emitir_tp)
    plan_celdas: list[dict[str, Any]] = []
    for i, celda in enumerate(MATRIZ_ABLACION_F0, start=1):
        plan_celdas.append(
            {
                **asdict(celda),
                "n_muestras_hle": n_fmt,
                "gpu_asignada_viva": 1,
            }
        )
        _tp(f'hecho={i} total={len(MATRIZ_ABLACION_F0)} unidad=celdas detalle="{celda.celda_id}"', emitir_tp)
    _tp(
        f'resultado="ok plan_matriz_f0: 4 celdas 2x2 validadas ({n_fmt} prompts/celda)"',
        emitir_tp,
    )

    return {
        "modo": "seco",
        "duracion_s": round(time.monotonic() - t0, 3),
        "template_version": PLANTILLA_FROGGERIC_VERSION,
        "plantilla_froggeric_cache": str(plantilla_local) if plantilla_local else None,
        "sysguard_ok": salud_ok,
        "sysguard_msg": salud_msg,
        "mem_avail_gb": metricas_sis.get("mem_avail_gb"),
        "disk_free_gb": metricas_sis.get("disk_free_gb"),
        "datasets": {
            "hle": asdict(res_hle),
            "babyvision": asdict(res_baby),
            "mathvision": asdict(res_math),
        },
        "prompts_muestra": prompts_formateados[:5],
        "n_prompts_formateados": n_fmt,
        "matriz_f0": plan_celdas,
    }


def ejecutar_ablacion_viva(
    evaluador_fn: Callable[[ConfigCeldaF0, MuestraHLE, str], dict[str, Any]],
    *,
    gpu_id: int = 1,
    cache_dir: pathlib.Path = HF_HUB_CACHE_DEFAULT,
    limite_hle: int = 64,
    semilla: int = 42,
    solo_texto: bool = True,
    emitir_tp: bool = True,
) -> dict[str, Any]:
    """Ejecuta la ablacion causal F0 (2 x 2) en vivo estrictamente en GPU 1.

    Bloquea explicitamente ``gpu_id == 0`` (GPU 0 reservada a proceso externo)
    y envuelve toda la corrida en ``sysguard.CandadoGPU(gpu_id=1, ...)``.
    """
    if gpu_id != 1:
        raise ValueError(
            f"Politica estricta: la ablacion F0 solo puede ejecutarse en gpu_id=1 (recibido gpu_id={gpu_id})"
        )

    muestras_hle, res_hle = cargar_hle_local(
        cache_dir=cache_dir, solo_texto=solo_texto, limite=limite_hle, semilla=semilla
    )
    pasos = ",".join(c.celda_id for c in MATRIZ_ABLACION_F0)
    _tp(f"pasos={pasos}", emitir_tp)

    resultados_por_celda: dict[str, Any] = {}
    with sysguard.CandadoGPU(gpu_id=1, nombre="f0_ablation_27b"):
        for celda in MATRIZ_ABLACION_F0:
            _tp(
                f'fase={celda.celda_id} tope=7200 detalle="GDN={celda.gdn_state_dtype} in_proj_ab={celda.in_proj_ab_precision}"',
                emitir_tp,
            )
            prev_env = {k: os.environ.get(k) for k in celda.variables_entorno}
            os.environ.update(celda.variables_entorno)
            registros: list[dict[str, Any]] = []
            aciertos = 0
            try:
                total_m = len(muestras_hle)
                for idx, muestra in enumerate(muestras_hle, start=1):
                    fmt = formatear_prompt_froggeric_v22_4(muestra.pregunta, enable_thinking=True)
                    res_item = evaluador_fn(celda, muestra, fmt["prompt"])
                    ok_item = bool(res_item.get("correcto", False))
                    aciertos += int(ok_item)
                    registros.append({"id": muestra.id, **res_item})
                    _tp(
                        f'hecho={idx} total={max(1, total_m)} unidad=casos detalle="{celda.celda_id} acc={aciertos}/{idx}"',
                        emitir_tp,
                    )
            finally:
                for k, v in prev_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            acc = aciertos / len(muestras_hle) if muestras_hle else 0.0
            resultados_por_celda[celda.celda_id] = {
                "celda": asdict(celda),
                "total": len(muestras_hle),
                "aciertos": aciertos,
                "exactitud": acc,
                "registros": registros,
            }
            _tp(
                f'resultado="ok {celda.celda_id}: {aciertos}/{len(muestras_hle)} ({acc:.3f})"',
                emitir_tp,
            )

    return {
        "modo": "vivo",
        "gpu_id": gpu_id,
        "dataset_hle": asdict(res_hle),
        "resultados": resultados_por_celda,
    }


def _construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Arnes causal de ablacion F0 (2x2) sobre cais/hle con soporte --seco (CPU)."
    )
    p.add_argument(
        "--seco",
        action="store_true",
        help="Modo dry-run 100% CPU: valida loaders, qwen-froggeric-v22.4, sysguard y @@TP sin GPU.",
    )
    p.add_argument(
        "--limite",
        type=int,
        default=16,
        help="Numero de muestras HLE a formatear en modo seco (default: 16).",
    )
    p.add_argument(
        "--semilla",
        type=int,
        default=42,
        help="Semilla determinista de muestreo (default: 42).",
    )
    p.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=HF_HUB_CACHE_DEFAULT,
        help="Ruta a cache local HuggingFace hub.",
    )
    p.add_argument(
        "--incluir-multimodal",
        action="store_true",
        help="Si se especifica, no filtra las muestras con imagen de cais/hle.",
    )
    p.add_argument(
        "--salida-json",
        type=pathlib.Path,
        default=None,
        help="Ruta opcional para guardar el reporte JSON del ensayo.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _construir_parser().parse_args(argv)
    if not args.seco:
        print(
            "Para corrida viva se requiere inyectar un evaluador de inferencia via "
            "ejecutar_ablacion_viva(evaluador_fn, gpu_id=1). Usa --seco para validacion CPU.",
            file=sys.stderr,
        )
        return 2

    res = ejecutar_seco(
        cache_dir=args.cache_dir,
        limite_hle=args.limite,
        semilla=args.semilla,
        solo_texto=not args.incluir_multimodal,
        emitir_tp=True,
    )
    if args.salida_json is not None:
        args.salida_json.parent.mkdir(parents=True, exist_ok=True)
        args.salida_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if res["sysguard_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
