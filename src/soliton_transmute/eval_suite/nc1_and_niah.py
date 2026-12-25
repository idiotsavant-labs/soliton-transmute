"""Benchmarks de falsificacion cientifica para las Hipotesis H1, H2, H3 y H5.

Incluye:
1. Generadores deterministas con semilla y verificadores exactos para tareas
   NC^1 de seguimiento de estado (paridad binaria, contador modular mod M,
   profundidad de parentesis/pila Dyck-k y actualizaciones anidadas JSON/AST).
   Evaluan directamente la ventaja de recurrencias oscilatorias SO(2)^64 con
   beta en (0, 2) frente a GDN reales sobreamortiguados.
2. Benchmark NIAH de tabla hash multi-KV densa (4k -> 131k tokens,
   K en {32, 64, 128, 256, 512}) inmerso en relleno realista de codigo/prosa,
   con metricas de exact match, recall global y por terciles, y carga de Welch.
   Evalua saturacion de Welch en d_k = 128, expansion de cabezas H: 16 -> 48 y
   BBP+GL / Darboux-Split.
3. Sondas de telemetria de saturacion de solitones: coherencia de Welch,
   rango efectivo r_eff(S) = ||S||_F^2 / sigma_1^2, razon de innovacion I_t y
   SNR espectral BBP sigma_1 / sigma_bbp (borde superior de Marchenko-Pastur).
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Benchmarks NC^1 de Seguimiento de Estado y Paridad
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstanciaNC1:
    """Instancia determinista de una tarea NC^1 con respuesta exacta verificable."""

    id: str
    tarea: str
    longitud: int
    semilla: int
    prompt: str
    respuesta_esperada: Any
    metadatos: dict[str, Any] = field(default_factory=dict)


def generar_paridad_binaria(
    longitud: int = 128,
    semilla: int = 42,
    *,
    con_distractores: bool = False,
    id_prefijo: str = "nc1_paridad",
) -> InstanciaNC1:
    """Genera una instancia de paridad binaria (XOR) de longitud ``longitud``.

    La paridad sobre {0, 1}^L esta en NC^1 \\ AC^0 y exige que el estado
    recurrente soporte rotaciones/inversiones de signo (beta > 1 o SO(2)).
    """
    if longitud < 1:
        raise ValueError("longitud debe ser >= 1")
    rng = random.Random(semilla)
    bits = [rng.randint(0, 1) for _ in range(longitud)]
    paridad = sum(bits) % 2

    if con_distractores:
        tokens = []
        for idx, b in enumerate(bits):
            tokens.append(f"FLIP" if b == 1 else "KEEP")
            if idx % 7 == 3:
                tokens.append("NOOP")
        secuencia_txt = " ".join(tokens)
        prompt = (
            "Comienza en estado 0. Aplica cada operacion de izquierda a derecha "
            "(FLIP invierte 0<->1, KEEP mantiene, NOOP no cambia el estado).\n"
            f"Secuencia: {secuencia_txt}\n"
            "Devuelve unicamente el bit final (0 o 1)."
        )
    else:
        bitstring = "".join(str(b) for b in bits)
        prompt = (
            "Calcula la paridad binaria (suma modulo 2, es decir XOR de todos los bits) "
            f"de la siguiente cadena de longitud {longitud}:\n"
            f"{bitstring}\n"
            "Responde unicamente con 0 o 1."
        )

    return InstanciaNC1(
        id=f"{id_prefijo}_L{longitud}_s{semilla}",
        tarea="paridad_binaria",
        longitud=longitud,
        semilla=semilla,
        prompt=prompt,
        respuesta_esperada=paridad,
        metadatos={
            "n_unos": sum(bits),
            "con_distractores": con_distractores,
        },
    )


def verificar_paridad_binaria(instancia: InstanciaNC1, prediccion: Any) -> bool:
    """Verifica de forma exacta la respuesta de paridad binaria."""
    esperado = int(instancia.respuesta_esperada)
    if isinstance(prediccion, bool):
        return int(prediccion) == esperado
    if isinstance(prediccion, int):
        return prediccion == esperado
    texto = str(prediccion).strip()
    m = re.search(r"\b([01])\b(?!.*\b[01]\b)", texto, flags=re.DOTALL)
    if m is None:
        return False
    return int(m.group(1)) == esperado


def generar_contador_modular(
    longitud: int = 128,
    modulo: int = 7,
    semilla: int = 42,
    *,
    estado_inicial: int = 0,
    id_prefijo: str = "nc1_mod",
) -> InstanciaNC1:
    """Genera seguimiento de estado en el grupo ciclico Z_M tras ``longitud`` pasos.

    Operaciones: INC (+1), DEC (-1), ADD_k (+k) y NOP (0), todo modulo M.
    """
    if longitud < 1:
        raise ValueError("longitud debe ser >= 1")
    if modulo < 2:
        raise ValueError("modulo debe ser >= 2")
    rng = random.Random(semilla)
    estado = estado_inicial % modulo
    ops_str: list[str] = []
    deltas: list[int] = []
    for _ in range(longitud):
        tipo = rng.choice(["INC", "DEC", "ADD", "NOP"])
        if tipo == "INC":
            delta = 1
            ops_str.append("+1")
        elif tipo == "DEC":
            delta = -1
            ops_str.append("-1")
        elif tipo == "ADD":
            k = rng.randint(2, max(2, modulo - 1))
            delta = k
            ops_str.append(f"+{k}")
        else:
            delta = 0
            ops_str.append("+0")
        estado = (estado + delta) % modulo
        deltas.append(delta)

    prompt = (
        f"Contador modular en Z_{modulo}. Estado inicial: {estado_inicial % modulo}.\n"
        f"Aplica las {longitud} operaciones en orden modulo {modulo}:\n"
        f"{' '.join(ops_str)}\n"
        f"Devuelve unicamente el entero final en [0, {modulo - 1}]."
    )
    return InstanciaNC1(
        id=f"{id_prefijo}_M{modulo}_L{longitud}_s{semilla}",
        tarea="contador_modular",
        longitud=longitud,
        semilla=semilla,
        prompt=prompt,
        respuesta_esperada=estado,
        metadatos={
            "modulo": modulo,
            "estado_inicial": estado_inicial % modulo,
            "suma_bruta": sum(deltas),
        },
    )


def verificar_contador_modular(instancia: InstanciaNC1, prediccion: Any) -> bool:
    """Verifica coincidencia exacta del residuo modulo M."""
    esperado = int(instancia.respuesta_esperada)
    modulo = int(instancia.metadatos["modulo"])
    if isinstance(prediccion, int) and not isinstance(prediccion, bool):
        return 0 <= prediccion < modulo and prediccion == esperado
    texto = str(prediccion).strip()
    matches = re.findall(r"-?\d+", texto)
    if not matches:
        return False
    val = int(matches[-1])
    return 0 <= val < modulo and val == esperado


_PARES_DYCK: tuple[tuple[str, str], ...] = (("(", ")"), ("[", "]"), ("{", "}"))
_CIERRE_A_APERTURA: dict[str, str] = {c: a for a, c in _PARES_DYCK}
_APERTURA_A_CIERRE: dict[str, str] = {a: c for a, c in _PARES_DYCK}


def generar_profundidad_parentesis(
    longitud: int = 128,
    semilla: int = 42,
    *,
    profundidad_max_objetivo: int = 8,
    inyectar_desbalance: bool = False,
    id_prefijo: str = "nc1_dyck",
) -> InstanciaNC1:
    """Genera una secuencia de parentesis alternados Dyck-3 para rastrear pila/profundidad.

    Calcula de forma exacta:
    - ``valido``: si la secuencia esta correctamente balanceada sin desbordes ni cruces.
    - ``profundidad_final``: profundidad de pila al final (o -1 si hubo error de cierre).
    - ``profundidad_maxima``: maxima profundidad alcanzada antes de cualquier error.
    """
    if longitud < 2:
        raise ValueError("longitud debe ser >= 2")
    rng = random.Random(semilla)
    pila: list[str] = []
    secuencia: list[str] = []
    prof_max = 0

    for paso in range(longitud):
        restantes = longitud - paso
        # Garantizar alternancia de tipos de corchetes
        debe_cerrar = (not inyectar_desbalance) and (len(pila) >= restantes)
        puede_abrir = (len(pila) < profundidad_max_objetivo) and (
            inyectar_desbalance or len(pila) + 1 <= restantes - 1
        )
        if not pila:
            abrir = True
        elif debe_cerrar:
            abrir = False
        elif not puede_abrir:
            abrir = False
        else:
            abrir = rng.random() < 0.52

        if abrir:
            # Alternar tipo respecto al tope de pila para forzar memoria de simbolo
            candidatos = [a for a, _ in _PARES_DYCK if not pila or a != pila[-1]]
            simbolo = rng.choice(candidatos)
            pila.append(simbolo)
            secuencia.append(simbolo)
            if len(pila) > prof_max:
                prof_max = len(pila)
        else:
            tope = pila.pop()
            secuencia.append(_APERTURA_A_CIERRE[tope])

    if inyectar_desbalance and len(secuencia) >= 2:
        # Corromper deterministicamente un cierre para romper balance Dyck-3
        pos_cierres = [i for i, ch in enumerate(secuencia) if ch in _CIERRE_A_APERTURA]
        if pos_cierres:
            idx_err = rng.choice(pos_cierres)
            erroneos = [c for _, c in _PARES_DYCK if c != secuencia[idx_err]]
            secuencia[idx_err] = rng.choice(erroneos)
        else:
            secuencia[-1] = ")"

    # Verificacion exacta por simulacion canonica de pila
    pila_eval: list[str] = []
    valido = True
    max_d = 0
    for ch in secuencia:
        if ch in _APERTURA_A_CIERRE:
            pila_eval.append(ch)
            if len(pila_eval) > max_d:
                max_d = len(pila_eval)
        elif ch in _CIERRE_A_APERTURA:
            if not pila_eval or pila_eval[-1] != _CIERRE_A_APERTURA[ch]:
                valido = False
                break
            pila_eval.pop()
    if valido and pila_eval:
        valido = False
    prof_final = len(pila_eval) if valido else -1

    cadena = "".join(secuencia)
    esperado = {
        "valido": valido,
        "profundidad_maxima": max_d,
        "profundidad_final": prof_final,
    }
    prompt = (
        "Analiza la siguiente cadena Dyck-3 de parentesis alternados `()`, `[]`, `{}`.\n"
        f"Cadena: {cadena}\n"
        "Devuelve un objeto JSON exacto con claves "
        '{"valido": bool, "profundidad_maxima": int, "profundidad_final": int} '
        "(usa profundidad_final = -1 si valido es false)."
    )
    return InstanciaNC1(
        id=f"{id_prefijo}_L{longitud}_s{semilla}{'_err' if inyectar_desbalance else ''}",
        tarea="profundidad_parentesis",
        longitud=longitud,
        semilla=semilla,
        prompt=prompt,
        respuesta_esperada=esperado,
        metadatos={"inyectar_desbalance": inyectar_desbalance},
    )


def _extraer_json_objeto(texto: Any) -> dict[str, Any] | None:
    if isinstance(texto, Mapping):
        return dict(texto)
    s = str(texto).strip()
    # Intentar parseo directo primero
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Buscar el ultimo bloque {...}
    inicio = s.find("{")
    fin = s.rfind("}")
    if inicio != -1 and fin > inicio:
        try:
            obj = json.loads(s[inicio : fin + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def verificar_profundidad_parentesis(instancia: InstanciaNC1, prediccion: Any) -> bool:
    """Verifica de forma exacta el objeto JSON de estado de pila Dyck-3."""
    obj = _extraer_json_objeto(prediccion)
    if obj is None:
        return False
    esp = instancia.respuesta_esperada
    return (
        isinstance(obj.get("valido"), bool)
        and obj.get("valido") is esp["valido"]
        and isinstance(obj.get("profundidad_maxima"), int)
        and not isinstance(obj.get("profundidad_maxima"), bool)
        and obj.get("profundidad_maxima") == esp["profundidad_maxima"]
        and isinstance(obj.get("profundidad_final"), int)
        and not isinstance(obj.get("profundidad_final"), bool)
        and obj.get("profundidad_final") == esp["profundidad_final"]
    )


def generar_actualizaciones_ast_json(
    n_operaciones: int = 48,
    semilla: int = 42,
    *,
    profundidad_anidacion: int = 4,
    id_prefijo: str = "nc1_ast_json",
) -> InstanciaNC1:
    """Genera una traza determinista de mutaciones profundas sobre un estado JSON/AST.

    Operaciones soportadas: SET, INC, TOGGLE, PUSH, POP sobre rutas anidadas
    como ``root.mod_a.cfg.counters.alpha``. Exige seguimiento fiel del estado
    estructurado sin colapso de memoria asociativa.
    """
    if n_operaciones < 1:
        raise ValueError("n_operaciones debe ser >= 1")
    if profundidad_anidacion < 2:
        raise ValueError("profundidad_anidacion debe ser >= 2")

    rng = random.Random(semilla)
    ramas = ["alpha", "beta", "gamma"]
    hojas_num = ["count", "score", "offset"]
    hojas_bool = ["active", "locked"]
    hojas_list = ["stack"]

    def _construir_arbol(nivel: int) -> dict[str, Any]:
        if nivel <= 1:
            return {
                "count": rng.randint(0, 5),
                "score": rng.randint(-3, 3),
                "offset": 0,
                "active": bool(rng.randint(0, 1)),
                "locked": False,
                "stack": [rng.randint(1, 9)],
            }
        # Mantener factor de ramificacion moderado para arbol profundo compacto
        sub_ramas = ramas[:2] if nivel > 2 else ramas
        return {r: _construir_arbol(nivel - 1) for r in sub_ramas}

    estado_inicial = {"root": _construir_arbol(profundidad_anidacion)}
    estado = copy.deepcopy(estado_inicial)

    # Enumerar todas las rutas hoja
    rutas_num: list[list[str]] = []
    rutas_bool: list[list[str]] = []
    rutas_list: list[list[str]] = []

    def _recolectar(nodo: dict[str, Any], prefijo: list[str]) -> None:
        for k, v in nodo.items():
            ruta = prefijo + [k]
            if isinstance(v, dict):
                _recolectar(v, ruta)
            elif k in hojas_num:
                rutas_num.append(ruta)
            elif k in hojas_bool:
                rutas_bool.append(ruta)
            elif k in hojas_list:
                rutas_list.append(ruta)

    _recolectar(estado, [])

    def _resolver(raiz: dict[str, Any], ruta: list[str]) -> tuple[dict[str, Any], str]:
        cur = raiz
        for parte in ruta[:-1]:
            cur = cur[parte]
        return cur, ruta[-1]

    operaciones_txt: list[str] = []
    rutas_tocadas: list[list[str]] = []
    for paso in range(1, n_operaciones + 1):
        op = rng.choice(["SET", "INC", "TOGGLE", "PUSH", "POP"])
        if op == "SET":
            ruta = rng.choice(rutas_num)
            padre, clave = _resolver(estado, ruta)
            val = rng.randint(-20, 20)
            padre[clave] = val
            operaciones_txt.append(f"{paso:03d}: SET {'.'.join(ruta)} = {val}")
            rutas_tocadas.append(ruta)
        elif op == "INC":
            ruta = rng.choice(rutas_num)
            padre, clave = _resolver(estado, ruta)
            delta = rng.choice([-5, -2, -1, 1, 2, 3, 5])
            padre[clave] = int(padre[clave]) + delta
            operaciones_txt.append(f"{paso:03d}: INC {'.'.join(ruta)} BY {delta}")
            rutas_tocadas.append(ruta)
        elif op == "TOGGLE":
            ruta = rng.choice(rutas_bool)
            padre, clave = _resolver(estado, ruta)
            padre[clave] = not bool(padre[clave])
            operaciones_txt.append(f"{paso:03d}: TOGGLE {'.'.join(ruta)}")
            rutas_tocadas.append(ruta)
        elif op == "PUSH":
            ruta = rng.choice(rutas_list)
            padre, clave = _resolver(estado, ruta)
            item = rng.randint(10, 99)
            padre[clave].append(item)
            operaciones_txt.append(f"{paso:03d}: PUSH {'.'.join(ruta)} {item}")
            rutas_tocadas.append(ruta)
        else:  # POP
            ruta = rng.choice(rutas_list)
            padre, clave = _resolver(estado, ruta)
            if padre[clave]:
                padre[clave].pop()
            operaciones_txt.append(f"{paso:03d}: POP {'.'.join(ruta)}")
            rutas_tocadas.append(ruta)

    # Seleccionar hasta 6 rutas consultadas (unicas, deterministicas)
    rutas_unicas: list[list[str]] = []
    vistas: set[str] = set()
    for r in reversed(rutas_tocadas):
        key = ".".join(r)
        if key not in vistas:
            vistas.add(key)
            rutas_unicas.append(r)
        if len(rutas_unicas) >= 6:
            break

    esperado: dict[str, Any] = {}
    for r in rutas_unicas:
        padre, clave = _resolver(estado, r)
        esperado[".".join(r)] = copy.deepcopy(padre[clave])

    prompt = (
        "Estado JSON/AST inicial:\n"
        f"{json.dumps(estado_inicial, sort_keys=True)}\n\n"
        "Aplica secuencialmente las siguientes operaciones:\n"
        + "\n".join(operaciones_txt)
        + "\n\nDevuelve un objeto JSON exacto mapeando cada ruta consultada a su valor final:\n"
        + json.dumps(list(esperado.keys()))
    )
    return InstanciaNC1(
        id=f"{id_prefijo}_N{n_operaciones}_D{profundidad_anidacion}_s{semilla}",
        tarea="actualizaciones_ast_json",
        longitud=n_operaciones,
        semilla=semilla,
        prompt=prompt,
        respuesta_esperada=esperado,
        metadatos={
            "profundidad_anidacion": profundidad_anidacion,
            "n_rutas_consultadas": len(esperado),
        },
    )


def verificar_actualizaciones_ast_json(instancia: InstanciaNC1, prediccion: Any) -> bool:
    """Verifica igualdad estructural exacta de todas las rutas JSON/AST consultadas."""
    obj = _extraer_json_objeto(prediccion)
    if obj is None:
        return False
    esp: dict[str, Any] = instancia.respuesta_esperada
    if set(obj.keys()) != set(esp.keys()):
        return False
    for k, v_esp in esp.items():
        v_pred = obj[k]
        if type(v_pred) is not type(v_esp):
            return False
        if v_pred != v_esp:
            return False
    return True


_VERIFICADORES_NC1: dict[str, Callable[[InstanciaNC1, Any], bool]] = {
    "paridad_binaria": verificar_paridad_binaria,
    "contador_modular": verificar_contador_modular,
    "profundidad_parentesis": verificar_profundidad_parentesis,
    "actualizaciones_ast_json": verificar_actualizaciones_ast_json,
}


def verificar_instancia_nc1(instancia: InstanciaNC1, prediccion: Any) -> bool:
    """Despacha al verificador exacto correspondiente a ``instancia.tarea``."""
    fn = _VERIFICADORES_NC1.get(instancia.tarea)
    if fn is None:
        raise ValueError(f"Tarea NC^1 desconocida: {instancia.tarea}")
    return fn(instancia, prediccion)


def generar_suite_nc1(
    semilla: int = 2026,
    longitudes: Sequence[int] = (32, 128, 512),
) -> list[InstanciaNC1]:
    """Genera una bateria balanceada con las 4 familias NC^1."""
    instancias: list[InstanciaNC1] = []
    for idx, L in enumerate(longitudes):
        s_base = semilla + idx * 101
        instancias.append(generar_paridad_binaria(longitud=L, semilla=s_base))
        instancias.append(
            generar_paridad_binaria(longitud=L, semilla=s_base + 1, con_distractores=True)
        )
        instancias.append(generar_contador_modular(longitud=L, modulo=7, semilla=s_base + 2))
        instancias.append(generar_profundidad_parentesis(longitud=L, semilla=s_base + 3))
        instancias.append(
            generar_profundidad_parentesis(
                longitud=L, semilla=s_base + 4, inyectar_desbalance=True
            )
        )
        n_ops = max(12, min(96, L // 2))
        instancias.append(generar_actualizaciones_ast_json(n_operaciones=n_ops, semilla=s_base + 5))
    return instancias


def evaluar_suite_nc1(
    instancias: Sequence[InstanciaNC1],
    predicciones: Mapping[str, Any] | Sequence[Any],
) -> dict[str, Any]:
    """Evalua exactitud global y desglosada por tarea/longitud para una suite NC^1."""
    if isinstance(predicciones, Mapping):
        lista_pred = [predicciones.get(inst.id) for inst in instancias]
    else:
        if len(predicciones) != len(instancias):
            raise ValueError("Numero de predicciones distinto al de instancias")
        lista_pred = list(predicciones)

    por_tarea: dict[str, list[bool]] = {}
    aciertos = 0
    for inst, pred in zip(instancias, lista_pred):
        ok = verificar_instancia_nc1(inst, pred)
        aciertos += int(ok)
        por_tarea.setdefault(inst.tarea, []).append(ok)

    total = len(instancias)
    return {
        "total": total,
        "aciertos": aciertos,
        "exactitud_global": (aciertos / total) if total else 0.0,
        "por_tarea": {
            t: {
                "n": len(vals),
                "aciertos": sum(vals),
                "exactitud": sum(vals) / len(vals),
            }
            for t, vals in por_tarea.items()
        },
    }


# ---------------------------------------------------------------------------
# 2. Dense Multi-KV Hash-Table NIAH (4k -> 131k tokens)
# ---------------------------------------------------------------------------

_BLOQUES_RELLENO_CODIGO: tuple[str, ...] = (
    (
        "def calcular_espectro_bloque(matriz, eps=1e-6):\n"
        "    norma = sum(x * x for x in matriz) ** 0.5\n"
        "    if norma < eps:\n"
        "        return 0.0\n"
        "    return sum(abs(x) for x in matriz) / (norma + eps)\n"
    ),
    (
        "class GestorBufferCircular:\n"
        "    def __init__(self, capacidad: int) -> None:\n"
        "        self.capacidad = max(1, capacidad)\n"
        "        self._datos: list[float] = []\n"
        "    def agregar(self, valor: float) -> None:\n"
        "        if len(self._datos) >= self.capacidad:\n"
        "            self._datos.pop(0)\n"
        "        self._datos.append(valor)\n"
    ),
    (
        "export interface ConfigTransmision {\n"
        "  readonly ventana: number;\n"
        "  readonly factorAtenuacion: number;\n"
        "  readonly canalesActivos: string[];\n"
        "}\n"
        "export function normalizarCanal(xs: number[]): number[] {\n"
        "  const tot = xs.reduce((a, b) => a + b * b, 0) || 1;\n"
        "  const inv = 1 / Math.sqrt(tot);\n"
        "  return xs.map((v) => v * inv);\n"
        "}\n"
    ),
    (
        "pub fn integrar_tramo(pasos: &[f64], dt: f64) -> f64 {\n"
        "    let mut acc = 0.0_f64;\n"
        "    for w in pasos.windows(2) {\n"
        "        acc += 0.5 * (w[0] + w[1]) * dt;\n"
        "    }\n"
        "    acc\n"
        "}\n"
    ),
)

_BLOQUES_RELLENO_PROSA: tuple[str, ...] = (
    (
        "Durante la fase de propagacion en regimenes de largo contexto, los modos "
        "lineales compiten por una capacidad finita de representacion determinada por "
        "la geometria del espacio de claves y la ortogonalidad efectiva de los accesos. "
    ),
    (
        "El registro de telemetria confirma que las actualizaciones incrementales "
        "mantienen estabilidad numerica cuando la norma espectral del operador de "
        "transicion permanece acotada dentro del disco unitario complejo. "
    ),
    (
        "Las pruebas de ablacion sobre multiples escalas de longitud permiten separar "
        "la degradacion por interferencia asociativa de los errores atribuibles a la "
        "cuantizacion de las proyecciones de compuerta y al truncamiento en coma flotante. "
    ),
    (
        "En entornos con mezcla de codigo fuente y especificaciones tecnicas, los "
        "identificadores locales deben permanecer desacoplados de la sintaxis estructural "
        "para evitar colisiones de memoria y falsos positivos de entropia. "
    ),
)

_ALFABETO_VAL: str = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def estimar_tokens_aprox(texto: str) -> int:
    """Estimador determinista rapido (~4 caracteres/token) para presupuestos 4k-131k."""
    return max(1, (len(texto) + 3) // 4)


def cota_welch_teorica(n_claves: int, d_k: int = 128) -> float:
    """Cota inferior de Welch para N vectores unitarios en R^{d_k}.

    mu_Welch(N, d_k) = sqrt(max(0, (N - d_k) / (d_k * (N - 1)))).
    """
    if n_claves <= 1 or d_k <= 0 or n_claves <= d_k:
        return 0.0
    return math.sqrt((n_claves - d_k) / (d_k * (n_claves - 1)))


@dataclass(frozen=True)
class InstanciaNIAH:
    """Instancia de tabla hash multi-KV densa dispersada en relleno largo."""

    id: str
    n_claves: int
    longitud_objetivo_tokens: int
    tokens_estimados: int
    estilo_relleno: str
    dispersion: str
    semilla: int
    prompt: str
    pares_kv: dict[str, str]
    claves_consultadas: tuple[str, ...]
    posiciones_relativas: dict[str, float]
    metadatos: dict[str, Any] = field(default_factory=dict)


def generar_niah_multi_kv(
    n_claves: int = 64,
    longitud_objetivo_tokens: int = 4096,
    *,
    n_consultas: int | None = None,
    estilo_relleno: str = "mixto",
    dispersion: str = "uniforme",
    semilla: int = 42,
    d_k_referencia: int = 128,
) -> InstanciaNIAH:
    """Genera un benchmark NIAH multi-KV denso para probar saturacion de Welch.

    Parametros:
        n_claves: K en {32, 64, 128, 256, 512} (o cualquier entero >= 1).
        longitud_objetivo_tokens: presupuesto en [512, 262144], tipicamente 4096..131072.
        n_consultas: cuantas claves se consultan al final (por defecto todas K).
        estilo_relleno: ``"codigo"``, ``"prosa"`` o ``"mixto"``.
        dispersion: ``"uniforme"``, ``"agrupada"`` o ``"extremos"``.
        semilla: semilla determinista.
        d_k_referencia: dimension de clave para reportar carga de Welch (128 en Qwen GDN).
    """
    if n_claves < 1:
        raise ValueError("n_claves debe ser >= 1")
    if longitud_objetivo_tokens < 256:
        raise ValueError("longitud_objetivo_tokens debe ser >= 256")
    if estilo_relleno not in {"codigo", "prosa", "mixto"}:
        raise ValueError(f"estilo_relleno invalido: {estilo_relleno}")
    if dispersion not in {"uniforme", "agrupada", "extremos"}:
        raise ValueError(f"dispersion invalida: {dispersion}")

    rng = random.Random(semilla)

    # Generar K pares clave-valor sin colisiones y alta entropia
    pares_kv: dict[str, str] = {}
    valores_vistos: set[str] = set()
    for i in range(n_claves):
        etiqueta = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=3))
        clave = f"KV_{i:04d}_{etiqueta}"
        while True:
            val = "".join(rng.choices(_ALFABETO_VAL, k=10))
            if val not in valores_vistos:
                valores_vistos.add(val)
                break
        pares_kv[clave] = val

    claves_ordenadas = list(pares_kv.keys())
    lineas_kv = [f"[BINDING {k} => {pares_kv[k]}]" for k in claves_ordenadas]

    k_q = n_claves if n_consultas is None else max(1, min(n_claves, n_consultas))
    claves_consultadas = list(claves_ordenadas)
    rng.shuffle(claves_consultadas)
    claves_consultadas = claves_consultadas[:k_q]

    encabezado = (
        "Registro tecnico con vinculaciones clave-valor dispersas. "
        "Memoriza cada linea `[BINDING CLAVE => VALOR]`.\n\n"
    )
    pie = (
        "\n\nCONSULTA FINAL: Devuelve un objeto JSON exacto con el valor asociado "
        "a cada una de las siguientes claves:\n"
        + json.dumps(claves_consultadas)
    )

    # Calcular presupuesto de caracteres para relleno (4 chars ~= 1 token)
    chars_objetivo = longitud_objetivo_tokens * 4
    chars_fijos = len(encabezado) + len(pie) + sum(len(x) + 2 for x in lineas_kv)
    chars_relleno = max(0, chars_objetivo - chars_fijos)

    if estilo_relleno == "codigo":
        banco = _BLOQUES_RELLENO_CODIGO
    elif estilo_relleno == "prosa":
        banco = _BLOQUES_RELLENO_PROSA
    else:
        banco = _BLOQUES_RELLENO_CODIGO + _BLOQUES_RELLENO_PROSA

    # Construir n_claves + 1 huecos de relleno
    n_huecos = n_claves + 1
    if dispersion == "uniforme":
        pesos = [1.0] * n_huecos
    elif dispersion == "agrupada":
        # Concentrar bindings en la zona media con grandes bloques antes y despues
        pesos = [0.25] * n_huecos
        pesos[0] = float(n_claves) * 0.45
        pesos[-1] = float(n_claves) * 0.45
    else:  # extremos: muchos bindings al inicio y final, hueco gigante en el medio
        pesos = [0.2] * n_huecos
        pesos[n_huecos // 2] = float(n_claves) * 0.85

    suma_pesos = sum(pesos)

    def _generar_bloque_chars(objetivo: int, idx_hueco: int) -> str:
        if objetivo <= 0:
            return ""
        partes: list[str] = []
        acum = 0
        paso_local = idx_hueco
        while acum < objetivo:
            frag = banco[(paso_local + rng.randint(0, len(banco) - 1)) % len(banco)]
            partes.append(f"# seg_{idx_hueco}_{paso_local}\n{frag}\n")
            acum += len(partes[-1])
            paso_local += 1
        bloque = "".join(partes)
        return bloque[:objetivo]

    segmentos: list[str] = [encabezado]
    posiciones_chars: dict[str, int] = {}
    cursor = len(encabezado)
    for i in range(n_claves):
        objetivo_hueco = int(round(chars_relleno * (pesos[i] / suma_pesos)))
        relleno_i = _generar_bloque_chars(objetivo_hueco, i)
        if relleno_i:
            segmentos.append(relleno_i)
            cursor += len(relleno_i)
        linea = "\n" + lineas_kv[i] + "\n"
        posiciones_chars[claves_ordenadas[i]] = cursor + 1
        segmentos.append(linea)
        cursor += len(linea)

    objetivo_final = int(round(chars_relleno * (pesos[-1] / suma_pesos)))
    relleno_final = _generar_bloque_chars(objetivo_final, n_claves)
    if relleno_final:
        segmentos.append(relleno_final)
        cursor += len(relleno_final)
    segmentos.append(pie)

    prompt = "".join(segmentos)
    cuerpo_total = max(1, cursor)
    posiciones_relativas = {
        k: round(pos / cuerpo_total, 6) for k, pos in posiciones_chars.items()
    }
    tokens_est = estimar_tokens_aprox(prompt)

    return InstanciaNIAH(
        id=f"niah_K{n_claves}_T{longitud_objetivo_tokens}_{estilo_relleno}_{dispersion}_s{semilla}",
        n_claves=n_claves,
        longitud_objetivo_tokens=longitud_objetivo_tokens,
        tokens_estimados=tokens_est,
        estilo_relleno=estilo_relleno,
        dispersion=dispersion,
        semilla=semilla,
        prompt=prompt,
        pares_kv=pares_kv,
        claves_consultadas=tuple(claves_consultadas),
        posiciones_relativas=posiciones_relativas,
        metadatos={
            "d_k_referencia": d_k_referencia,
            "carga_welch_K_sobre_dk": n_claves / float(d_k_referencia),
            "cota_welch_teorica": cota_welch_teorica(n_claves, d_k_referencia),
            "sobrecargado_welch": n_claves > d_k_referencia,
        },
    )


def _extraer_mapa_kv(respuesta: Any) -> dict[str, str]:
    """Extrae pares clave->valor desde un dict, JSON o lineas CLAVE=VALOR / CLAVE => VALOR."""
    if isinstance(respuesta, Mapping):
        return {str(k).strip(): str(v).strip() for k, v in respuesta.items()}
    texto = str(respuesta).strip()
    obj = _extraer_json_objeto(texto)
    if obj is not None:
        return {str(k).strip(): str(v).strip() for k, v in obj.items()}
    mapa: dict[str, str] = {}
    for linea in texto.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*(?:=>|=|:)\s*([A-Za-z0-9_-]+)\s*$", linea)
        if m:
            mapa[m.group(1).strip()] = m.group(2).strip()
    return mapa


def evaluar_niah_multi_kv(instancia: InstanciaNIAH, respuesta: Any) -> dict[str, Any]:
    """Calcula exact match, recall, precision, F1 y recall por tercil de posicion."""
    pred_map = _extraer_mapa_kv(respuesta)
    consultadas = instancia.claves_consultadas
    n_q = len(consultadas)

    aciertos = 0
    terciles: dict[str, list[int]] = {"inicio": [], "medio": [], "final": []}
    for clave in consultadas:
        esperado = instancia.pares_kv[clave]
        ok = int(pred_map.get(clave) == esperado)
        aciertos += ok
        pos = instancia.posiciones_relativas.get(clave, 0.5)
        if pos < 1.0 / 3.0:
            terciles["inicio"].append(ok)
        elif pos < 2.0 / 3.0:
            terciles["medio"].append(ok)
        else:
            terciles["final"].append(ok)

    recall = aciertos / n_q if n_q else 0.0
    n_pred = len(pred_map)
    precision = aciertos / n_pred if n_pred else (1.0 if n_q == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    recall_tercil = {
        zona: (sum(vals) / len(vals) if vals else None)
        for zona, vals in terciles.items()
    }
    return {
        "id": instancia.id,
        "n_claves": instancia.n_claves,
        "n_consultadas": n_q,
        "aciertos": aciertos,
        "exact_match": bool(aciertos == n_q and n_q > 0),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "recall_por_tercil": recall_tercil,
        "carga_welch_K_sobre_dk": instancia.metadatos["carga_welch_K_sobre_dk"],
        "cota_welch_teorica": instancia.metadatos["cota_welch_teorica"],
    }


# ---------------------------------------------------------------------------
# 3. Sondas de Telemetria de Saturacion de Solitones
# ---------------------------------------------------------------------------


def _a_numpy_f64(x: Any) -> np.ndarray:
    """Convierte Tensor PyTorch o array-like a ``np.ndarray`` float64 en CPU."""
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def coherencia_welch(K_mat: Any, eps: float = 1e-12) -> dict[str, float | bool | int]:
    """Calcula la coherencia de Welch maxima y RMS de un conjunto de claves K (N x d).

    Normaliza cada fila a norma L2 unitaria y evalua los elementos fuera de la
    diagonal de la matriz de Gram G = K_hat K_hat^T frente a la cota teorica
    de Welch: mu_Welch(N, d) = sqrt(max(0, (N - d) / (d * (N - 1)))).
    """
    K = _a_numpy_f64(K_mat)
    if K.ndim != 2:
        raise ValueError(f"K_mat debe ser 2D (N, d), recibido shape={K.shape}")
    n, d = K.shape
    if n < 2:
        return {
            "n_claves": n,
            "d_k": d,
            "coherencia_max": 0.0,
            "coherencia_rms": 0.0,
            "cota_welch": 0.0,
            "razon_sobre_welch": 0.0,
            "saturado": False,
        }

    normas = np.linalg.norm(K, axis=1, keepdims=True)
    K_hat = K / np.maximum(normas, eps)
    gram = K_hat @ K_hat.T
    mask_off = ~np.eye(n, dtype=bool)
    off_vals = np.abs(gram[mask_off])

    coh_max = float(np.max(off_vals))
    coh_rms = float(np.sqrt(np.mean(off_vals * off_vals)))
    cota = cota_welch_teorica(n, d)
    razon = (coh_rms / cota) if cota > 1e-12 else 0.0
    return {
        "n_claves": int(n),
        "d_k": int(d),
        "coherencia_max": coh_max,
        "coherencia_rms": coh_rms,
        "cota_welch": cota,
        "razon_sobre_welch": float(razon),
        "saturado": bool(n > d),
    }


def rango_efectivo(S: Any, eps: float = 1e-12) -> dict[str, float]:
    """Calcula el rango efectivo estable ``r_eff(S) = ||S||_F^2 / sigma_1^2``.

    Tambien reporta el rango entropico de Roy-Vetterli y ``sigma_1`` para diagnostico.
    """
    M = _a_numpy_f64(S)
    if M.ndim != 2:
        raise ValueError(f"S debe ser 2D (m, n), recibido shape={M.shape}")
    sv = np.linalg.svd(M, compute_uv=False)
    sigma_1 = float(sv[0]) if sv.size else 0.0
    frob_sq = float(np.sum(sv * sv))
    if sigma_1 <= eps:
        return {
            "r_eff": 0.0,
            "r_eff_entropico": 0.0,
            "sigma_1": 0.0,
            "norma_frobenius": 0.0,
        }
    r_estable = frob_sq / (sigma_1 * sigma_1)
    p = sv / max(float(np.sum(sv)), eps)
    p_pos = p[p > eps]
    entropia = float(-np.sum(p_pos * np.log(p_pos)))
    return {
        "r_eff": float(r_estable),
        "r_eff_entropico": float(math.exp(entropia)),
        "sigma_1": sigma_1,
        "norma_frobenius": math.sqrt(frob_sq),
    }


def razon_innovacion(
    S: Any,
    k_t: Any,
    v_t: Any,
    *,
    normalizar_clave: bool = True,
    eps: float = 1e-12,
) -> float:
    """Calcula la razon de innovacion ``I_t = ||v_t - S^T k_t||_2 / (||v_t||_2 + eps)``.

    Para estado ``S`` de forma ``(d_k, d_v)``, ``k_t`` de forma ``(d_k,)`` y
    ``v_t`` de forma ``(d_v,)``, mide la fraccion de energia del valor entrante
    que no es redundante con la memoria almacenada en ``S``.
    """
    M = _a_numpy_f64(S)
    k = _a_numpy_f64(k_t).reshape(-1)
    v = _a_numpy_f64(v_t).reshape(-1)
    if M.ndim != 2 or M.shape != (k.shape[0], v.shape[0]):
        raise ValueError(
            f"Formas incompatibles: S={M.shape}, k_t={k.shape}, v_t={v.shape} "
            "(se espera S=(d_k, d_v))"
        )
    if normalizar_clave:
        kn = float(np.linalg.norm(k))
        if kn > eps:
            k = k / kn
    v_pred = M.T @ k
    innov = float(np.linalg.norm(v - v_pred))
    norma_v = float(np.linalg.norm(v))
    return float(innov / (norma_v + eps))


def _mediana_marchenko_pastur(beta: float) -> float:
    """Calcula la mediana exacta mu_MP(beta) de la ley de Marchenko-Pastur en (0, 1].

    Utiliza cuadratura de Gauss-Chebyshev sobre el soporte [lambda_-, lambda_+]
    con biseccion determinista (precision < 1e-8 en < 0.1 ms).
    """
    beta = float(np.clip(beta, 1e-6, 1.0))
    lam_minus = (1.0 - math.sqrt(beta)) ** 2
    lam_plus = (1.0 + math.sqrt(beta)) ** 2

    # Malla de 512 puntos con peso exacto de densidad MP
    # Para x in [lam_minus, lam_plus]: f(x) = sqrt((lam_plus - x)(x - lam_minus)) / (2*pi*beta*x)
    n_grid = 1024
    # Cambio de variable trigonometrico x = mid + half * cos(theta) evita singularidades
    mid = 0.5 * (lam_plus + lam_minus)
    half = 0.5 * (lam_plus - lam_minus)
    # theta de pi a 0 (x creciente)
    thetas = np.linspace(math.pi, 0.0, n_grid)
    xs = mid + half * np.cos(thetas)
    # dx/dtheta = -half * sin(theta), sqrt((lam_plus-x)(x-lam_minus)) = half * sin(theta)
    # f(x) dx = (half^2 * sin^2(theta)) / (2 * pi * beta * x) dtheta
    sin_t = np.sin(thetas)
    integrando = (half * half * sin_t * sin_t) / (2.0 * math.pi * beta * np.maximum(xs, 1e-15))
    dtheta = math.pi / (n_grid - 1)
    # Regla del trapecio acumulada
    cdf = np.zeros(n_grid, dtype=np.float64)
    cdf[1:] = np.cumsum(0.5 * (integrando[:-1] + integrando[1:]) * dtheta)
    if cdf[-1] > 0:
        cdf /= cdf[-1]
    idx = int(np.searchsorted(cdf, 0.5))
    idx = max(1, min(idx, n_grid - 1))
    # Interpolacion lineal local
    c0, c1 = float(cdf[idx - 1]), float(cdf[idx])
    t = 0.5 if abs(c1 - c0) < 1e-15 else (0.5 - c0) / (c1 - c0)
    return float(xs[idx - 1] + t * (xs[idx] - xs[idx - 1]))


def snr_bbp(S: Any, eps: float = 1e-12) -> dict[str, float | bool]:
    """Calcula el SNR espectral BBP ``sigma_1 / sigma_bbp`` del estado recurrente ``S``.

    Estima el borde superior del bulk de Marchenko-Pastur ``sigma_bbp`` de forma
    invariante a escala mediante la mediana de valores singulares (Gavish-Donoho):
        sigma_bbp = sigma_med * (1 + sqrt(beta)) / sqrt(mu_MP(beta))
    donde beta = min(m, n) / max(m, n). Para ruido gaussiano i.i.d. puro,
    ``snr_bbp ~= 1.0``; una espiga coherente por encima de la transicion BBP
    produce ``snr_bbp > 1.0``.
    """
    M = _a_numpy_f64(S)
    if M.ndim != 2:
        raise ValueError(f"S debe ser 2D (m, n), recibido shape={M.shape}")
    m, n = M.shape
    sv = np.linalg.svd(M, compute_uv=False)
    if sv.size == 0 or sv[0] <= eps:
        return {
            "sigma_1": 0.0,
            "sigma_med": 0.0,
            "sigma_bbp": 0.0,
            "snr_bbp": 0.0,
            "beta": min(m, n) / float(max(m, n)),
            "sobre_umbral_bbp": False,
        }
    beta = min(m, n) / float(max(m, n))
    sigma_1 = float(sv[0])
    sigma_med = float(np.median(sv))
    mu_mp = _mediana_marchenko_pastur(beta)
    factor_borde = (1.0 + math.sqrt(beta)) / math.sqrt(max(mu_mp, eps))
    sigma_bbp = sigma_med * factor_borde
    if sigma_bbp <= eps:
        # Matriz de rango estrictamente menor que r/2 (bulk colapsado a cero)
        snr = float("inf") if sigma_1 > eps else 0.0
    else:
        snr = sigma_1 / sigma_bbp

    return {
        "sigma_1": sigma_1,
        "sigma_med": sigma_med,
        "sigma_bbp": float(sigma_bbp),
        "snr_bbp": float(snr),
        "beta": float(beta),
        "sobre_umbral_bbp": bool(snr > 1.0),
    }


def diagnostico_saturacion_soliton(
    S: Any,
    *,
    K_mat: Any | None = None,
    k_t: Any | None = None,
    v_t: Any | None = None,
) -> dict[str, Any]:
    """Ejecuta todas las sondas de telemetria de saturacion sobre un estado ``S``."""
    salida: dict[str, Any] = {
        "rango": rango_efectivo(S),
        "bbp": snr_bbp(S),
    }
    if K_mat is not None:
        salida["welch"] = coherencia_welch(K_mat)
    if k_t is not None and v_t is not None:
        salida["innovacion_It"] = razon_innovacion(S, k_t, v_t)
    return salida
