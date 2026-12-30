"""Perfil `4b`: Qwen/Qwen3.5-4B oficial -> base de codi-engine, con el `prepare-base` del propio codi-engine.

`prepare-base` hace todo (Super-KV con recuperacion, rotacion, GPTQ, exportacion). Lo que se mejora desde aca, sin
tocar codi-engine: las hessianas salen de textos reales y no de 12 pedidos de una linea, se puede pasar a 8 bits la
entrada de atencion (donde van W_kr y W_dkv) y las capas que se elijan, reusar la base Super-KV de otra corrida, y
cuantizar en secuencia, corrigiendo en cada matriz el error que ya arrastran las anteriores.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
from typing import Any, Iterable, Iterator, Sequence

from soliton_transmute.perfiles.comun import escribir_json, exigir_cuantizador, leer_textos, lista, textos_por_tipo, tp, usar_codi_engine

PERFIL = "w4_lm8_g64p_superkv"
OFICIAL = "Qwen/Qwen3.5-4B"
# los que publica Hugging Face en el commit 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
SHA256_OFICIAL = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}


@dataclasses.dataclass
class Opciones:
    prefijo: str = "base"
    vocabulario: int = 0  # 0 = completo; un numero recorta cabeza y embeddings a esa cantidad de tokens
    calibracion: tuple[str, ...] = ()  # JSONL para las hessianas; vacio = los mismos textos que la recuperacion Super-KV
    textos_hessiana: int = 96  # recortes de 1024 tokens de esos textos; 0 = los 12 pedidos cortos de prepare-base
    mezcla: dict[str, float] = dataclasses.field(default_factory=dict)  # {tipo: proporcion}; asi tambien cuentan los textos cortos
    cuantizador: str = "max"  # como se redondean los 4 bits; "signed" da menos error y necesita un codi-engine que lo tenga
    secuencia: bool = False  # cuantizar capa por capa corrigiendo el error arrastrado; la entrada de atencion (Super-KV) no se toca
    base_superkv: str = ""  # carpeta base_superkv/ de otra corrida de este modelo, para no repetir la recuperacion
    atencion_8bits: bool = True  # KL 0,0825 con; la velocidad baja de 247 a 220 tok/s
    capas_8bits: tuple[int, ...] = ()
    pasos: int = 650
    tokens_atomicos: bool = False  # tokens de sintaxis de herramientas, como la base k4-atomic
    origen_no_oficial: bool = False


def comprobar_origen(modelo: str | pathlib.Path) -> None:
    """El 4B tiene que salir del modelo oficial: sus archivos de pesos se comparan por sha256."""
    modelo = pathlib.Path(modelo)
    for nombre, esperado in SHA256_OFICIAL.items():
        ruta = modelo / nombre
        if not ruta.is_file():
            raise ValueError(f"{modelo} no es {OFICIAL}: falta {nombre}. Con origen_no_oficial=True se acepta igual.")
        with open(ruta, "rb") as f:
            real = hashlib.file_digest(f, "sha256").hexdigest()
        if real != esperado:
            raise ValueError(f"{ruta} no es el de {OFICIAL} (sha256 {real[:16]}...). Con origen_no_oficial=True se acepta igual.")


def _tensores(carpeta: pathlib.Path) -> dict[str, Any]:
    """{nombre: funcion que lo lee} del modelo de texto: sin vision, sin MTP y sin los factores Super-KV."""
    from safetensors import safe_open

    sal = {}
    for f in sorted(carpeta.glob("*.safetensors")):
        if f.name != "superkv.safetensors":
            h = safe_open(str(f), "pt")
            sal |= {n.replace("language_model.", ""): (lambda h=h, n=n: h.get_tensor(n)) for n in h.keys() if "visual." not in n and not n.startswith("mtp.")}
    return sal


def comprobar_superkv(base: str | pathlib.Path, modelo: str | pathlib.Path, pasos: int) -> None:
    """`base` tiene que ser una recuperacion terminada de este mismo modelo: solo cambia q, k, v y o de las capas de atencion."""
    import torch

    base = pathlib.Path(base)
    if faltan := [n for n in ("config.json", "superkv.safetensors", "recuperacion.json") if not (base / n).is_file()]:
        raise ValueError(f"{base} no es una base Super-KV terminada: falta {', '.join(faltan)}")
    hechos = json.loads((base / "recuperacion.json").read_text(encoding="utf-8"))["steps"]
    if hechos != pasos:
        raise ValueError(f"{base} se recupero con {hechos} pasos y se piden {pasos}: usar pasos={hechos}")
    a, b = _tensores(pathlib.Path(modelo)), _tensores(base)
    otros = sorted(a.keys() ^ b.keys())
    for n in sorted(a.keys() & b.keys()):
        x, y = a[n](), b[n]()
        # la base se guarda en BF16 y el original trae algunas normas en FP32
        if x.shape != y.shape or not (re.search(r"\.self_attn\.[qkvo]_proj\.weight$", n) or torch.equal(x.to(y.dtype), y)):
            otros.append(n)
    if otros:
        raise ValueError(f"{base} no sale de {modelo}: no coinciden {len(otros)} tensores ({', '.join(otros[:3])}...)")


def _traer_superkv(base: str | pathlib.Path, destino: pathlib.Path) -> None:
    """Trae una base ya recuperada. Los .safetensors van con enlace duro: no ocupan disco y nadie los reescribe."""
    base = pathlib.Path(base)
    destino.mkdir(parents=True, exist_ok=True)
    archivos = [f for f in base.iterdir() if f.is_file()]
    for f in sorted(archivos, key=lambda f: f.name == "recuperacion.json"):  # la marca de terminada, al final
        (destino / f.name).unlink(missing_ok=True)
        try:
            if f.suffix != ".safetensors":
                raise OSError
            os.link(f.resolve(), destino / f.name)
        except OSError:  # los chicos, o si es otro disco
            shutil.copyfile(f, destino / f.name)


def _recortar(textos: Sequence[str], tokenizer: Any, cuantos: int, largo: int, cortos: bool) -> list[list[int]]:
    """<= `cuantos` recortes de `largo` tokens repartidos por todos los textos. Con `cortos`, los textos mas cortos entran enteros."""
    por_texto = -(-cuantos // max(1, len(textos)))
    sal = []
    for t in textos:
        ids = tokenizer.encode(t, add_special_tokens=False)
        hasta = max(len(ids) - largo + 1, 1 if cortos and ids else 0)
        sal += [ids[i : i + largo] for i in range(0, hasta, max(largo, len(ids) // por_texto))][:por_texto]
    return [sal[i * len(sal) // cuantos] for i in range(cuantos)] if len(sal) > cuantos else sal


def _recortes(rutas: Sequence[str], tokenizer: Any, cuantos: int, largo: int = 1024) -> Any:
    """[<= cuantos, largo] ids: recortes repartidos por todos los textos de los JSONL."""
    import torch

    sal = _recortar([t for _, t in leer_textos(rutas)], tokenizer, cuantos, largo, cortos=False)
    if not sal:
        raise ValueError(f"No hay textos de {largo} tokens o mas para calibrar en {', '.join(rutas)}: usar mezcla, que admite textos cortos, o textos_hessiana=0")
    return torch.tensor(sal)


def _mezclados(rutas: Sequence[str], tokenizer: Any, cuantos: int, mezcla: dict[str, float], largo: int = 1024) -> tuple[Any, Any]:
    """(ids, peso), los dos [<= cuantos, largo]: textos sueltos de cada tipo, con relleno a la derecha.

    `peso` es lo que cuenta cada token en las hessianas: cero en el relleno, y en cada tipo la suma sigue su proporcion.
    """
    import torch

    suma, filas = sum(mezcla.values()), []
    for tipo, textos in textos_por_tipo(rutas, mezcla).items():
        r = _recortar(textos, tokenizer, max(1, round(cuantos * mezcla[tipo] / suma)), largo, cortos=True)
        tokens = sum(map(len, r))
        print(f"[calibracion] {tipo}: {len(r)} recortes, {tokens} tokens, {100 * mezcla[tipo] / suma:.0f} % del peso", flush=True)
        filas += [(f, mezcla[tipo] / suma / tokens) for f in r]
    filas.sort(key=lambda f: len(f[0]))  # lotes de largo parecido
    ids, peso = torch.zeros(len(filas), largo, dtype=torch.long), torch.zeros(len(filas), largo)
    for i, (f, p) in enumerate(filas):
        ids[i, : len(f)], peso[i, : len(f)] = torch.tensor(f), p
    return ids, peso / peso[peso > 0].mean()


def _lotes(ids: Any, peso: Any, de: int = 8) -> list[tuple[Any, Any]]:
    """De a `de` filas, sin la parte que es relleno en todas."""
    sal = []
    for x, p in zip(ids.split(de), peso.split(de)):
        n = int((p > 0).sum(1).max())
        sal.append((x[:, :n], p[:, :n]))
    return sal


def _hessianas(modelo: Any, ids: Any, bloques: dict[str, int], dispositivo: str, peso: Any = None) -> dict[str, Any]:
    """Lo mismo que `_calibrate_base_hessians` de prepare-base, de a 8 recortes y sin el bucle por token de la GDN. `peso`: ver `_mezclados`."""
    import torch
    from codi_dev.hadamard import apply_hadamard_blocks, hadamard_pow2
    from tools.train.superkv import _parallel_gdn

    sitios = {
        ".linear_attn.in_proj_qkv": 1, ".linear_attn.out_proj": bloques["had_out_block"], ".self_attn.q_proj": 1,
        ".self_attn.o_proj": bloques["had_o_block"], ".mlp.gate_proj": 1, ".mlp.down_proj": bloques["had_down_block"],
    }
    H: dict[str, Any] = {}
    ganchos = []
    raiz = None  # raiz del peso de cada token del lote
    for nombre, m in modelo.named_modules():
        if hasattr(m, "chunk_gated_delta_rule"):
            m.chunk_gated_delta_rule = _parallel_gdn(m.chunk_gated_delta_rule)
        b = next((b for s, b in sitios.items() if nombre.endswith(s)), 0)
        if not b:
            continue
        h = hadamard_pow2(b, dtype=torch.bfloat16, device=dispositivo) if b > 1 else None

        def sumar(_m: Any, x: Any, nombre: str = nombre, h: Any = h) -> Any:
            r = x[0] if h is None else apply_hadamard_blocks(x[0], h)
            x = r.flatten(0, -2).float()
            if raiz is not None:
                x = x[raiz > 0] * raiz[raiz > 0, None]
            y = (x.T @ x).cpu()
            H[nombre] = H[nombre].add_(y) if nombre in H else y
            return None if h is None else (r,)  # el peso ya esta rotado: sin esto la capa da otra cosa y todas las que siguen se calibran mal

        ganchos.append(m.register_forward_pre_hook(sumar))
    try:
        with torch.no_grad():
            for i, (b, p) in enumerate(_lotes(ids, torch.ones(ids.shape) if peso is None else peso)):
                raiz = None if peso is None else p.flatten().sqrt().to(dispositivo)
                modelo(input_ids=b.to(dispositivo), use_cache=False, logits_to_keep=1)
                tp(f'hecho={min(8 * i + 8, len(ids))} total={len(ids)} unidad=textos detalle="hessianas"')
    finally:
        for g in ganchos:
            g.remove()
    return H


def _corregido(W: Any, S: Any, B: Any) -> Any:
    """El V que minimiza E|V x - y|^2 + lam |V - W|^2, con S = E[x x'] y B = E[y x']; lam es el 3 % de la energia media de x."""
    import torch

    A, W = S.double(), W.double()
    R = B.double() - W @ A
    A.diagonal().add_(0.03 * A.diagonal().mean())
    return (W + torch.cholesky_solve(R.T, torch.linalg.cholesky(A)).T).float()


class _Capa:
    """Una capa del modelo ya rotado, en FP32 y por mitades. `visto` tiene lo ultimo que entro a cada matriz de salida."""

    def __init__(self, base: Any, l: int, bloques: dict[str, int], dispositivo: str) -> None:
        from tools.train.superkv import _parallel_gdn

        self.base, self.hf = base, base.layers[l].float()
        self.gdn = hasattr(self.hf, "linear_attn")
        self.mez = self.hf.linear_attn if self.gdn else self.hf.self_attn
        self.sal, self.baj = self.mez.out_proj if self.gdn else self.mez.o_proj, self.hf.mlp.down_proj
        if self.gdn:
            self.mez.chunk_gated_delta_rule = _parallel_gdn(self.mez.chunk_gated_delta_rule)
        self.visto: dict[Any, Any] = {}
        self.ganchos = [
            self._mirar(m, bloques[b], dispositivo)
            for m, b in ((self.sal, "had_out_block" if self.gdn else "had_o_block"), (self.baj, "had_down_block"))
        ]

    def _mirar(self, m: Any, b: int, dispositivo: str) -> Any:
        import torch
        from codi_dev.hadamard import apply_hadamard_blocks, hadamard_pow2

        h = hadamard_pow2(b, dtype=torch.float32, device=dispositivo) if b > 1 else None

        def gancho(_m: Any, x: Any) -> Any:
            self.visto[m] = x[0] if h is None else apply_hadamard_blocks(x[0], h)
            return (self.visto[m],)  # el peso ya esta rotado

        return m.register_forward_pre_hook(gancho)

    def mezclador(self, h: Any) -> Any:
        """Estado que entra a la capa -> estado antes del MLP."""
        import torch

        x = self.hf.input_layernorm(h)
        if self.gdn:
            return h + self.mez(x)
        pos = torch.arange(h.shape[1], device=h.device).expand(3, len(h), -1)
        return h + self.mez(x, position_embeddings=self.base.rotary_emb(h, pos), attention_mask=None)[0]

    def mlp(self, h: Any) -> Any:
        """Estado antes del MLP -> estado que sale de la capa."""
        return h + self.hf.mlp(self.hf.post_attention_layernorm(h))


class _Secuencia:
    """Cuantiza capa por capa con las entradas que deja lo ya cuantizado (el alumno) y corrige cada matriz para que sus
    estados vuelvan a los del modelo de 16 bits (el maestro). La entrada de atencion (Super-KV) se cuantiza sin corregirla.

    `hessianas()` deja en el modelo los pesos corregidos, todavia de 16 bits, y devuelve las hessianas del alumno: con eso
    el exportador llega a los mismos pesos que uso el alumno.
    """

    def __init__(self, modelo: Any, ids: Any, peso: Any, bloques: dict[str, int], superkv: dict[int, Any], o: Opciones, dispositivo: str) -> None:
        import torch

        self.base, self.bloques, self.superkv, self.o, self.dev = modelo.model, bloques, superkv, o, dispositivo
        peso = torch.ones(ids.shape) if peso is None else peso
        self.lotes = [(b, p.to(dispositivo)) for b, p in _lotes(ids, peso, de=4)]  # en FP32 la GDN pide medio GB por fila

    def _llevar(self, h: Any) -> Any:
        return h.to(self.dev).float()

    def _motor(self, W: Any, H: Any, bits: int) -> Any:
        """Los pesos como los lee el motor."""
        from codi_dev.quant import gptq_quantize

        extra = {} if self.o.cuantizador == "max" else {"w4_quantizer": self.o.cuantizador}
        return gptq_quantize(W, H if bits == 4 else None, bits=bits, group_size=64, actorder=True, **extra)[2]

    def _medir(self, ternas: Iterable[tuple[Any, Any, Any]]) -> tuple[Any, Any]:
        """S = E[x x'] y C = E[y x'] de los lotes (x, y, estado): lo que recibe el alumno, lo que se busca y, si no es None,
        el estado que hace relativo el error de cada token. Los dos, sobre la energia media de x: `gptq_quantize` le pone un
        piso a lo que amortigua, y una hessiana muy chica quedaria amortiguada de mas."""
        S = C = None
        for (_, p), (x, y, estado) in zip(self.lotes, ternas):
            v = p > 0
            r = (p[v] if estado is None else p[v] / estado[v].pow(2).mean(-1)).sqrt()[:, None]
            x, y = x[v] * r, y[v] * r
            S = x.T @ x if S is None else S.addmm_(x.T, x)
            C = y.T @ x if C is None else C.addmm_(y.T, x)
        e = S.diagonal().mean()
        return S.div_(e), C.div_(e)

    def hessianas(self) -> dict[str, Any]:
        self.maestro, self.alumno = [], []
        for b, _ in self.lotes:
            e = self._llevar(self.base.embed_tokens(b.to(self.dev)))
            self.maestro.append(e.half().cpu())
            self.alumno.append(self._motor(e.flatten(0, 1), None, 8).view_as(e).half().cpu())  # el motor los lee en 8 bits
        H: dict[str, Any] = {}
        for l in range(len(self.base.layers)):
            H |= {f"model.layers.{l}.{n}": h for n, h in self._capa(l).items()}
            dif = sum(float((a - m)[p.cpu() > 0].float().pow(2).sum()) for a, m, (_, p) in zip(self.alumno, self.maestro, self.lotes))
            tot = sum(float(m[p.cpu() > 0].float().pow(2).sum()) for m, (_, p) in zip(self.maestro, self.lotes))
            tp(f'hecho={l + 1} total={len(self.base.layers)} unidad=capas detalle="en secuencia, error del estado {100 * (dif / tot) ** 0.5:.1f} %"')
        return H

    def _capa(self, l: int) -> dict[str, Any]:
        import torch

        c, llevar, medir = _Capa(self.base, l, self.bloques, self.dev), self._llevar, self._medir
        bits = 8 if l in self.o.capas_8bits else 4
        nuevos: dict[Any, Any] = {}  # modulo -> lo que va a leer el exportador

        def poner(mods: Sequence[Any], V: Any, S: Any) -> None:
            filas, V = [len(m.weight) for m in mods], V.to(torch.bfloat16)
            for m, v, q in zip(mods, V.split(filas), (V.float() if S is None else self._motor(V.float(), S, bits)).split(filas)):
                nuevos[m], m.weight.data = v, q

        medio = [c.mezclador(llevar(x)).half().cpu() for x in self.maestro]
        despues = [c.mlp(llevar(x)).half().cpu() for x in medio]

        def entradas(norma: Any, alumno: Any, maestro: Any) -> Any:
            return ((norma(llevar(g)), norma(llevar(x)), None) for g, x in zip(alumno, maestro))

        def salidas(mitad: Any, m: Any, alumno: Any, maestro: Any) -> Any:
            """Lo que le falta al alumno para llegar al estado del maestro, con lo que ya venia arrastrando."""
            for g, x in zip(alumno, maestro):
                g, x = llevar(g), llevar(x)
                mitad(g)
                yield c.visto[m], x - g, x

        S_ent, C = medir(entradas(c.hf.input_layernorm, self.alumno, self.maestro))
        if c.gdn:
            mods = [c.mez.in_proj_qkv, c.mez.in_proj_z, c.mez.in_proj_b, c.mez.in_proj_a]
            W = torch.cat([m.weight for m in mods])
            V, n = _corregido(W, S_ent, W @ C), len(mods[0].weight) + len(mods[1].weight)
            poner(mods[:2], V[:n], S_ent)
            poner(mods[2:], V[n:], None)  # van en 16 bits
        else:
            for m, w in self._superkv(l, c.mez, S_ent, 8 if self.o.atencion_8bits else bits).items():
                nuevos[m], m.weight.data = m.weight.data.to(torch.bfloat16), w

        S_sal, C = medir(salidas(c.mezclador, c.sal, self.alumno, medio))
        poner([c.sal], _corregido(c.sal.weight, S_sal, C), S_sal)
        self.alumno = [c.mezclador(llevar(g)).half().cpu() for g in self.alumno]

        gu = [c.hf.mlp.gate_proj, c.hf.mlp.up_proj]
        S_gu, C = medir(entradas(c.hf.post_attention_layernorm, self.alumno, medio))
        W = torch.cat([m.weight for m in gu])
        poner(gu, _corregido(W, S_gu, W @ C), S_gu)

        S_baj, C = medir(salidas(c.mlp, c.baj, self.alumno, despues))
        poner([c.baj], _corregido(c.baj.weight, S_baj, C), S_baj)
        self.alumno, self.maestro = [c.mlp(llevar(g)).half().cpu() for g in self.alumno], despues

        for g in c.ganchos:
            g.remove()
        c.hf.to(torch.bfloat16)
        for m, v in nuevos.items():
            m.weight.data = v
        ent, sal = ("linear_attn.in_proj_qkv", "linear_attn.out_proj") if c.gdn else ("self_attn.q_proj", "self_attn.o_proj")
        return {ent: S_ent.cpu(), sal: S_sal.cpu(), "mlp.gate_proj": S_gu.cpu(), "mlp.down_proj": S_baj.cpu()}

    def _superkv(self, l: int, at: Any, S: Any, bits: int) -> dict[Any, Any]:
        """q, k y v que dan los factores Super-KV cuantizados."""
        import torch
        from codi_dev.exporter import _effective_rmsnorm_weight
        from tools.train.superkv import _FREE_DIM, _KV_HEADS, _PHASE_DIM, SUPERKV_RANK

        w, uk, uv = self.superkv[l]
        n = _KV_HEADS * _PHASE_DIM
        q, kr, dkv = self._motor(w, S, bits).split([len(w) - n - SUPERKV_RANK, n, SUPERKV_RANK])
        libre = (self._motor(uk, None, 8) @ dkv).view(_KV_HEADS, _FREE_DIM, -1) / _effective_rmsnorm_weight(at.k_norm)[_PHASE_DIM:, None]
        k = torch.cat([kr.view(_KV_HEADS, _PHASE_DIM, -1), libre], 1).flatten(0, 1)
        return {at.q_proj: q, at.k_proj: k, at.v_proj: self._motor(uv, None, 8) @ dkv}


@contextlib.contextmanager
def _receta(o: Opciones, datos: Sequence[str], salida: pathlib.Path) -> Iterator[None]:
    """Aplica las opciones a `prepare-base` dentro de este proceso y las deshace al salir."""
    import torch
    from codi_dev import exporter
    from codi_dev.format_io import Dtype
    from tools.train import prepare_base as pb

    recuperar, absorber = pb.transmute_superkv, pb.absorb_superkv
    calibrar, escribir, perfil = pb._calibrate_base_hessians, exporter.export_model_to_bacodi, exporter.PROFILES[PERFIL]
    superkv: dict[int, Any] = {}  # los factores que se van a exportar

    def calibrar_real(modelo: Any, tokenizer: Any, textos: Sequence[str], *, rotate_hadamard: bool, device: str, **bloques: int) -> Any:
        if not o.textos_hessiana or not rotate_hadamard:
            return calibrar(modelo, tokenizer, textos, rotate_hadamard=rotate_hadamard, device=device, **bloques)
        rutas = lista(o.calibracion or datos)
        ids, peso = _mezclados(rutas, tokenizer, o.textos_hessiana, o.mezcla) if o.mezcla else (_recortes(rutas, tokenizer, o.textos_hessiana), None)
        if o.secuencia:
            with torch.no_grad():
                return _Secuencia(modelo, ids, peso, bloques, superkv, o, device).hessianas()
        return _hessianas(modelo, ids, bloques, device, peso)

    def absorber_y_anotar(*a: Any, **k: Any) -> Any:
        superkv.update(r := absorber(*a, **k))
        return r

    def recuperar_una_vez(*a: Any, **k: Any) -> Any:
        """La recuperacion es lo largo: si esta carpeta ya la tiene terminada, no se repite."""
        hecha = salida / "base_superkv" / "recuperacion.json"
        if not hecha.is_file():
            escribir_json(hecha, recuperar(*a, **k))
        return json.loads(hecha.read_text(encoding="utf-8"))

    def escribir_con(*a: Any, **k: Any) -> Any:
        if k.get("profile") == PERFIL and o.capas_8bits:
            k["override_sensitive_layers"] = set(o.capas_8bits)
        return escribir(*a, **k)

    pb._calibrate_base_hessians, exporter.export_model_to_bacodi = calibrar_real, escribir_con
    pb.absorb_superkv = absorber_y_anotar
    pb.transmute_superkv = recuperar_una_vez if o.base_superkv or salida.joinpath("transmute.json").is_file() else recuperar
    if o.atencion_8bits:
        exporter.PROFILES[PERFIL] = {**perfil, "attn_qkvg": Dtype.W8_SYM_PC}
    try:
        yield
    finally:
        pb._calibrate_base_hessians, exporter.export_model_to_bacodi = calibrar, escribir
        pb.transmute_superkv, pb.absorb_superkv = recuperar, absorber
        exporter.PROFILES[PERFIL] = perfil


def exportar(
    modelo: str | pathlib.Path, salida: str | pathlib.Path, *, datos_superkv: str | pathlib.Path | Sequence[str], opciones: Opciones | None = None,
    args_prepare_base: Sequence[str] = (), dispositivo: str = "",
) -> pathlib.Path:
    """Escribe en la carpeta `salida` el .bacodi, .atnw8, .meta.json y base_superkv/. Devuelve la ruta del .bacodi."""
    usar_codi_engine()
    from codi_runtime.hub import paired_hf_base, require_atn_w8
    from tools.train.codi_train import _build_prepare_base_config, build_parser
    from tools.train.prepare_base import prepare_base_model

    o = opciones or Opciones(origen_no_oficial=True, textos_hessiana=0)
    if not o.origen_no_oficial:
        comprobar_origen(modelo)
    exigir_cuantizador(o.cuantizador)
    if (o.calibracion or o.mezcla or o.secuencia) and not o.textos_hessiana:
        raise ValueError("calibracion, mezcla y secuencia necesitan textos_hessiana mayor que 0")
    if o.base_superkv and not (pathlib.Path(salida) / "base_superkv" / "recuperacion.json").is_file():
        if o.tokens_atomicos:
            raise ValueError("base_superkv no se puede reusar con tokens_atomicos: cambian los embeddings")
        comprobar_superkv(o.base_superkv, modelo, o.pasos)
        _traer_superkv(o.base_superkv, pathlib.Path(salida) / "base_superkv")
    datos = lista(datos_superkv)
    cmd = ["prepare-base", "--base", str(modelo), "--output", str(salida), "--profiles", PERFIL, "--superkv-data", *datos]
    if opciones is not None:
        cmd += ["--model-prefix", o.prefijo, "--vocab-max", str(o.vocabulario), "--superkv-steps", str(o.pasos), "--superkv-max-minutes", "0"]
        cmd += ["--atomic-tool-tokens"] * o.tokens_atomicos
        cmd += ["--w4-quantizer", o.cuantizador] * (o.cuantizador != "max")
    if dispositivo:
        cmd += ["--device", dispositivo]
    with _receta(o, datos, pathlib.Path(salida)):
        meta = prepare_base_model(_build_prepare_base_config(build_parser().parse_args([*cmd, *args_prepare_base]), {}))
    bacodi = next(b for b in meta["bacodi_files"] if b.endswith(f"-{PERFIL}.bacodi"))
    require_atn_w8(bacodi)
    pareja, error = paired_hf_base(bacodi)
    if error:
        raise RuntimeError(error)
    print(f"[codi_superkv] {bacodi} (+ .atnw8, .meta.json) | HF pair for packs: {pareja}", flush=True)
    return pathlib.Path(bacodi)
