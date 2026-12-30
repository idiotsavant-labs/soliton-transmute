"""Perfil `27b-18gb`: W4 g64 con hessiana, 8 bits donde duele, Super-KV de 768 canales, listo para codi-engine.

  sensibilidad  cuanto KL agrega cada matriz al pasarla sola a 4 bits (con el modelo de 16 bits alrededor)
  reparto       8 bits fijos en cabeza, embeddings, entradas de atencion y capas sensibles; lo que sobra del
                presupuesto va a las matrices con mas KL por byte
  capas         calibra (pasada de 16 bits) y cuantiza; con dos placas, una hace cada cosa
  armado        junta las capas en el .bacodi sin volver a cuantizar

Cada matriz se cuantiza UNA vez, ya en la base final. Se retoma por capa.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import pathlib
import queue
import shutil
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from soliton_transmute.perfiles.comun import CALIB_TRAFICO_NPY, escribir_json, filas_de_mezcla, lista, mascara_respuesta, tp, usar_codi_engine
from soliton_transmute.perfiles.nucleo import CANALES_KV, Modelo, bloques, comparar, en_base, had, nueva_base, unidad

SENSIBLES = (0, 1, 2, 3, 7, 59, 62, 63)
SITIOS = ("ent", "sal", "gu", "baj")
NOMBRE = {
    True: {"ent": "gdn.w_qkvz", "sal": "gdn.out_proj", "gu": "mlp.w_gate_up", "baj": "mlp.down_proj"},
    False: {"ent": "attn.w_q_kr_dkv", "sal": "attn.o_proj", "gu": "mlp.w_gate_up", "baj": "mlp.down_proj"},
}


@dataclasses.dataclass
class Opciones:
    rotacion: str = "residuo"
    presupuesto_gb: float = 18.0
    calibracion: str | tuple[str, ...] = str(CALIB_TRAFICO_NPY)  # un .npy [muestras, largo], o los JSONL de `mezcla`
    mezcla: dict[str, float] = dataclasses.field(default_factory=dict)  # {tipo: proporcion}: arma las muestras con textos de los JSONL
    cuantizador: str = "max"  # como se redondean los 4 bits; "signed" da menos error y necesita un codi-engine que lo tenga
    muestras: int = 0  # 0 = todas
    largo: int = 4096
    apartadas: int = 2
    ajuste: int = 32  # muestras para corregir el error arrastrado
    guardia: int = 4  # muestras que deciden si la correccion sirve
    largo_ajuste: int = 2048
    muestras_sensibilidad: int = 16
    capas: int | None = None  # solo las primeras: para ensayos
    adelanto: int = 1  # capas calibradas de mas que se guardan en RAM
    lote: int = 2
    sensibles: tuple[int, ...] = SENSIBLES
    corregir: bool = True
    ventana_swa: int = 4096
    capas_swa: tuple[int, ...] = (3, 7, 11)
    min_disco_gb: float = 12.0


# -------------------------------------------------------------------------------------------- tamanos y reparto
def formas(m: Modelo, l: int) -> dict[str, tuple[int, int]]:
    c, d, i = m.c, m.d, m.c.intermediate_size
    if m.gdn(l):
        v = c.linear_num_value_heads * c.linear_value_head_dim
        ent = 2 * c.linear_num_key_heads * c.linear_key_head_dim + 2 * v
    else:
        v = c.num_attention_heads * c.head_dim
        ent = v * (2 if c.attn_output_gate else 1) + c.num_key_value_heads * m.rot + CANALES_KV
    return {"ent": (ent, d), "sal": (d, v), "gu": (2 * i, d), "baj": (d, i)}


def pesa(forma: tuple[int, int], bits: int) -> int:
    o, i = forma
    return o * i + 2 * o if bits == 8 else o * i // 2 + o * i // 32


def repartir(m: Modelo, o: Opciones, kl: dict[str, float]) -> tuple[dict[str, int], dict[str, Any]]:
    """Bits de cada matriz ("<capa>.<sitio>"), y como se gasto el presupuesto."""
    bits: dict[str, int] = {}
    total = 2 * pesa((m.c.vocab_size, m.d), 8)
    candidatas = []
    for l in range(m.n):
        if m.gdn(l):
            total += 4 * m.c.linear_num_value_heads * m.d
        else:
            total += 2 * (m.c.num_key_value_heads * (2 * m.c.head_dim - m.rot)) * CANALES_KV
        for s, f in formas(m, l).items():
            fija = l in o.sensibles or (s == "ent" and not m.gdn(l))
            bits[f"{l}.{s}"] = 8 if fija else 4
            total += pesa(f, bits[f"{l}.{s}"])
            if not fija:
                candidatas.append((kl.get(f"{l}.{s}", 0.0) / (pesa(f, 8) - pesa(f, 4)), pesa(f, 8) - pesa(f, 4), f"{l}.{s}"))
    minimo, tope, subidas = total, int(o.presupuesto_gb * 1e9), []
    for valor, cuesta, clave in sorted(candidatas, reverse=True):
        if valor > 0 and total + cuesta <= tope:
            bits[clave], total = 8, total + cuesta
            subidas.append(clave)
    if minimo > tope:
        raise ValueError(f"El presupuesto de {o.presupuesto_gb} GB no alcanza: con lo fijo en 8 bits son {minimo / 1e9:.2f} GB")
    return bits, {"bytes_minimo": minimo, "bytes_estimado": total, "subidas_a_8_bits": subidas}


# ------------------------------------------------------------------------------------------------ cuantizacion
def cuantizar(W: torch.Tensor, H: torch.Tensor | None, bits: int, cuantizador: str = "max") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from codi_dev.quant import gptq_quantize

    extra = {} if cuantizador == "max" else {"w4_quantizer": cuantizador}
    return gptq_quantize(W, H if bits == 4 else None, bits=bits, group_size=64, actorder=True, **extra)


class Archivo:
    """Tensores de una capa, ya en el formato del .bacodi: un .bin y su indice .json."""

    def __init__(self, ruta: pathlib.Path) -> None:
        self.ruta, self.t, self.datos = ruta, [], []

    def _suma(self, nombre: str, a: np.ndarray, forma: Any, tipo: str, **k: Any) -> None:
        a = np.ascontiguousarray(a)
        self.t.append({"nombre": nombre, "bytes": a.nbytes, "forma": list(forma), "tipo": tipo, **k})
        self.datos.append(a)

    def fp(self, nombre: str, x: torch.Tensor, tipo: str = "FP32") -> None:
        a = x.detach().float().cpu().numpy()
        self._suma(nombre, a if tipo == "FP32" else a.astype("<f2"), a.shape, tipo)

    def cuant(self, nombre: str, q: torch.Tensor, esc: torch.Tensor, bits: int, had_b: int = 0, filas: torch.Tensor | None = None) -> None:
        from codi_dev.quant import pack_w4_sym_from_q
        from codi_dev.soliton_exporter import repack_w4_canonical_to_p

        if filas is not None:
            q, esc = q[filas], esc[filas]
        esc = esc.cpu().numpy().astype("<f2")
        a = q.cpu().numpy()
        if bits == 4:
            a, esc = repack_w4_canonical_to_p(np.frombuffer(pack_w4_sym_from_q(q, 64), "u1").reshape(q.shape[0], -1), esc)
        self._suma(nombre + ".scales", esc, esc.shape, "FP16")
        self._suma(nombre, a, q.shape, "W4_SYM_G64" if bits == 4 else "W8_SYM_PC", escala=nombre + ".scales", had=had_b)

    def guardar(self, **info: Any) -> int:
        tmp = self.ruta.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for a in self.datos:
                f.write(a.tobytes())
        os.replace(tmp, self.ruta)
        escribir_json(self.ruta.with_suffix(".json"), {"tensores": self.t, "info": info})
        return self.ruta.stat().st_size


# ------------------------------------------------------------------------------------------------ calibracion
def _ids(o: Opciones, tokenizer: Any) -> torch.Tensor:
    ids = filas_de_mezcla(lista(o.calibracion), o.mezcla, tokenizer, o.muestras, o.largo) if o.mezcla else np.load(lista(o.calibracion)[0], mmap_mode="r")
    n = min(o.muestras or len(ids), len(ids))
    if n < o.apartadas + o.ajuste + o.guardia:
        raise ValueError(f"Hacen falta al menos {o.apartadas + o.ajuste + o.guardia} muestras de calibracion y hay {n}")
    return torch.from_numpy(np.array(ids[:n, : o.largo])).long()


@torch.inference_mode()
def calibrar(m: Modelo, o: Opciones, ids: torch.Tensor, desde: int, dev: str) -> Iterator[tuple[int, dict[str, Any], Any]]:
    """Por capa: (capa, estados de 16 bits al entrar, hessianas de n_ent, sal, n_mlp y baj). Al final (n, estados, None)."""
    x = torch.empty((*ids.shape, m.d), dtype=torch.bfloat16)
    emb = m.embed()
    for i in range(len(ids)):
        x[i] = emb[ids[i]].to(torch.bfloat16)
    del emb
    a = o.apartadas
    corte = lambda: {"aj": x[a : a + o.ajuste + o.guardia, : o.largo_ajuste].clone(), "ap": x[:a].clone()}  # noqa: E731
    for l in range(m.n):
        w, H = m.capa(l, dev), {}

        def ver(s: str, v: torch.Tensor) -> None:
            v = v.reshape(-1, v.shape[-1]).float()
            if s not in H:
                H[s] = torch.zeros(v.shape[1], v.shape[1], device=dev)
            H[s].addmm_(v.T, v)

        antes = corte() if l >= desde else None
        for i in range(0, len(ids), o.lote):
            b = x[i : i + o.lote].to(dev)
            x[i : i + o.lote] = m.paso(l, w, b, ver=ver if l >= desde and i >= a else None).cpu()
        del w
        if l >= desde:
            total = (len(ids) - a - (a % o.lote and o.lote - a % o.lote)) * ids.shape[1]
            yield l, antes, {s: (h / total).cpu() for s, h in H.items()}
        H.clear()
    yield m.n, corte(), None


def _adelantado(gen: Iterator[Any], cuantas: int) -> Iterator[Any]:
    """Corre `gen` en otro hilo (otra placa) sin adelantarse mas de `cuantas` capas."""
    cola: queue.Queue[Any] = queue.Queue(maxsize=max(1, cuantas))
    parar = threading.Event()

    def poner(v: Any) -> bool:
        while not parar.is_set():
            try:
                cola.put(v, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def correr() -> None:
        try:
            for v in gen:
                if not poner(v):
                    return
            poner(None)
        except BaseException as e:  # noqa: BLE001
            poner(e)

    threading.Thread(target=correr, daemon=True).start()
    try:
        while (v := cola.get()) is not None:
            if isinstance(v, BaseException):
                raise v
            yield v
    finally:
        parar.set()


# ----------------------------------------------------------------------------------------- correccion del error
def corregir(W: torch.Tensor, aj: Iterable[tuple[torch.Tensor, torch.Tensor]], gu: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, float]:
    """W' que, con la entrada del alumno, da lo que W daba con la del maestro. `aj`, `gu`: pares (maestro, alumno).

    Minimos cuadrados con ancla en W. Se queda solo si baja el error en las muestras de guardia, que no participan.
    Devuelve (W', error de guardia con W' / con W).
    """
    d, dev = W.shape[1], W.device

    def suma(pares: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = [torch.zeros(d, d, device=dev) for _ in range(3)]
        n = 0
        for a, b in pares:
            a, b = a.reshape(-1, d).float(), b.reshape(-1, d).float()
            r[0].addmm_(b.T, b)
            r[1].addmm_(a.T, b)
            r[2].addmm_(a.T, a)
            n += len(a)
        return tuple(x / n for x in r)  # type: ignore[return-value]

    S, C, _ = suma(aj)
    Sg, Cg, Mg = suma(gu)
    base = float(((W @ Mg) * W).sum(dtype=torch.float64))
    err = lambda V: float(((V @ Sg) * V).sum(dtype=torch.float64) - 2 * ((W @ Cg) * V).sum(dtype=torch.float64)) + base  # noqa: E731
    e0 = err(W)
    mejor, V_mejor = e0, W
    mu = float(S.diagonal().mean())
    eye = torch.eye(d, device=dev, dtype=torch.float64)
    for lam in (0.01, 0.1, 1.0):
        L, malo = torch.linalg.cholesky_ex(S.double() + lam * mu * eye)
        if int(malo):
            continue
        V = W @ torch.cholesky_solve((C.double() + lam * mu * eye).T, L).T.float()
        e = err(V)
        if e < mejor:
            mejor, V_mejor = e, V
    return V_mejor, (mejor / e0 if e0 > 0 else 1.0)


# --------------------------------------------------------------------------------------------------- una capa
class Cuantizador:
    def __init__(self, m: Modelo, o: Opciones, bits: dict[str, int], dir_capas: pathlib.Path, dev: str) -> None:
        self.m, self.o, self.bits, self.dir, self.dev = m, o, bits, dir_capas, dev
        self.base = nueva_base(o.rotacion, m.d, dev)
        self.lat = torch.block_diag(*[had(64, dev)] * (CANALES_KV // 64))

    def _filas_gu(self) -> torch.Tensor | None:
        b, i = self.base.b_baj, self.m.c.intermediate_size
        if not b:
            return None
        return torch.arange(2 * i).reshape(2, i // b, b).transpose(0, 1).reshape(-1)  # [gate_0; up_0; gate_1; ...]

    def _superkv(self, l: int, w: dict[str, torch.Tensor], H: torch.Tensor) -> dict[str, torch.Tensor]:
        from soliton_transmute.operators.trans_mla import transmute_full_attn_to_mla

        c, g = self.m.c, w["g_ent"]
        nq = c.num_attention_heads * c.head_dim * (2 if c.attn_output_gate else 1)
        nk = c.num_key_value_heads * c.head_dim
        q, k, v = w["ent"].float().split([nq, nk, nk])
        with torch.inference_mode(False), torch.no_grad():
            mla, info = transmute_full_attn_to_mla(
                {
                    "q_proj.weight": q.clone(), "k_proj.weight": k.clone(), "v_proj.weight": v.clone(), "o_proj.weight": w["sal"].float().clone(),
                    "q_norm.weight": w["g_q"].clone() - 1, "k_norm.weight": w["g_k"].clone() - 1,
                },
                (H.clone() * g[:, None] * g).double(), SimpleNamespace(mla_c_kv_dim=CANALES_KV, mla_ridge_scale=1e-4),
                num_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads, head_dim=c.head_dim,
                partial_rotary_factor=c.partial_rotary_factor, attn_output_gate=c.attn_output_gate, rms_norm_eps=c.rms_norm_eps,
            )
            f = {n: getattr(mla, n).weight.data.float() for n in ("W_kr", "W_dkv", "W_uk", "W_uv")}
        torch.save({f"{l}.{n}": x.cpu() for n, x in f.items()}, self.dir / f"factores_{l:02d}.pt")
        self.energia = float(info["retained_energy"])
        return {"ent": torch.cat([q, f["W_kr"], self.lat @ f["W_dkv"]]), "uk": f["W_uk"] @ self.lat.T, "uv": f["W_uv"] @ self.lat.T}

    def capa(self, l: int, xm: dict[str, torch.Tensor], xs: dict[str, torch.Tensor], H: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Cuantiza y escribe la capa; devuelve los estados del alumno al salir y las medidas."""
        m, o, dev, base, t0 = self.m, self.o, self.dev, self.base, time.time()
        gdn, arch = m.gdn(l), Archivo(self.dir / f"capa_{l:02d}.bin")
        info: dict[str, Any] = {"tipo": m.c.layer_types[l], "bits": {s: self.bits[f"{l}.{s}"] for s in SITIOS}, "error_pesos": {}, "correccion": {}}
        w = m.capa(l, dev, torch.float32)
        maestro = dict(w)
        if not gdn:
            w |= self._superkv(l, w, H["ent"].to(dev))
            info["energia_superkv"] = self.energia
            if dev != "cpu":
                torch.cuda.empty_cache()
        w = en_base(base, w, gdn)
        tr = [(xm["aj"][i : i + 4].to(dev).float(), xs["aj"][i : i + 4].to(dev).float()) for i in range(0, len(xm["aj"]), 4)]
        tr += [(xm["ap"][i : i + 1].to(dev).float(), xs["ap"][i : i + 1].to(dev).float()) for i in range(len(xm["ap"]))]
        n_aj, n_gu = o.ajuste // 4, (o.ajuste + o.guardia) // 4
        p = f"layers.{l}."

        def corrige(s: str, par: Callable[[int], Any]) -> None:
            if o.corregir:
                w[s], info["correccion"][s] = corregir(w[s], map(par, range(n_aj)), map(par, range(n_aj, n_gu)))

        def listo(s: str, par: Callable[[int], Any] | None, h: torch.Tensor) -> None:
            """Corrige, cuantiza y guarda la matriz `s`; w[s] queda con los pesos que va a usar el motor."""
            if par is not None:
                corrige(s, par)
            b = self.bits[f"{l}.{s}"]
            q, esc, wq = cuantizar(w[s], h, b, o.cuantizador)
            info["error_pesos"][s] = float((wq - w[s]).norm() / w[s].norm())
            arch.cuant(p + NOMBRE[gdn][s], q, esc, b, base.had_entrada, self._filas_gu() if s == "gu" else None)
            w[s] = wq

        g = w["g_ent"]
        nor = [(unidad(a, m.eps), unidad(b, m.eps)) for a, b in tr]
        listo("ent", lambda i: [base.ent(x, g) for x in nor[i]], base.h_ent(H.pop("ent").to(dev), g))
        if gdn:
            corrige("ab", lambda i: [base.compuerta(x, g) for x in nor[i]])
            w["ab"] = w["ab"].half().float()
            self._dt_bias(w, maestro, nor[:n_aj], g, info)
            arch.fp(p + "gdn.w_ab", w["ab"], "W16_FP16")
            arch.fp(p + "gdn.conv1d.weight", w["conv"].reshape(-1, m.c.linear_conv_kernel_dim))
            for n, k in (("A_log", "A_log"), ("dt_bias", "dt"), ("norm.weight", "norma")):
                arch.fp(p + "gdn." + n, w[k])
        else:
            c, kv, nr = m.c, m.c.num_key_value_heads, m.rot
            w["uk"], w["uv"] = w["uk"].half().float(), w["uv"].half().float()
            arch.fp(p + "attn.w_uk_rot", w["uk"].view(kv, c.head_dim - nr, -1) * w["g_k"][None, nr:, None], "W16_FP16")
            arch.fp(p + "attn.w_uv_rot", w["uv"].view(kv, c.head_dim, -1), "W16_FP16")
            arch.fp(p + "attn.q_norm.weight", w["g_q"])
            arch.fp(p + "attn.k_norm.weight", w["g_k"])

        sm = [m.tronco(l, maestro, a * g) for a, _ in nor]
        ss = [m.tronco(l, w, base.ent(b, g), base.compuerta(b, g)) for _, b in nor]
        del nor
        listo("sal", lambda i: (base.sal(sm[i], gdn), base.sal(ss[i], gdn)), base.h_sal(H.pop("sal").to(dev), gdn))
        tr = [(a + F.linear(x, maestro["sal"]), b + base.vuelta(F.linear(base.sal(y, gdn), w["sal"]))) for (a, b), x, y in zip(tr, sm, ss)]
        del sm, ss
        g = w["g_mlp"]
        listo("gu", lambda i: [base.ent(unidad(x, m.eps), g) for x in tr[i]], base.h_ent(H.pop("gu").to(dev), g))
        tr = [b.cpu() for _, b in tr]
        maestro.clear()
        if dev != "cpu":
            torch.cuda.empty_cache()
        listo("baj", None, base.h_baj(H.pop("baj").to(dev)))
        if o.rotacion == "entradas":
            arch.fp(p + "input_layernorm.weight", w["g_ent"])
            arch.fp(p + "post_attention_layernorm.weight", w["g_mlp"])

        def mlp(x: torch.Tensor) -> torch.Tensor:
            a, u = F.linear(base.ent(unidad(x, m.eps), g), w["gu"]).chunk(2, -1)
            return x + base.vuelta(F.linear(base.baj(F.silu(a) * u), w["baj"]))

        sal = [mlp(b.to(dev)).cpu() for b in tr]
        n = len(xm["ap"])
        info["segundos"] = round(time.time() - t0, 1)
        info["bytes"] = arch.guardar(**info)
        return {"aj": torch.cat(sal[:-n]), "ap": torch.cat(sal[-n:])}, info

    def _dt_bias(self, w: Any, maestro: Any, nor: list[Any], g: torch.Tensor, info: dict[str, Any]) -> None:
        from soliton_transmute.quant_v3.ra_gptq import zero_dt_bias_drift

        vh = self.m.c.linear_num_value_heads
        a = torch.cat([F.linear(self.base.compuerta(b, g), w["ab"][vh:]).reshape(-1, vh) for _, b in nor])
        ref = torch.cat([self.m.decaimiento(maestro, F.linear(x * g, maestro["ab"][vh:])).reshape(-1, vh) for x, _ in nor])
        r = zero_dt_bias_drift(a, ref, w["A_log"], w["dt"], num_steps=3)
        w["dt"], info["deriva_dt_bias"] = r.dt_bias_new.float(), float(r.max_abs_drift)


# ------------------------------------------------------------------------------------------------ sensibilidad
@torch.inference_mode()
def medir_sensibilidad(m: Modelo, o: Opciones, ids: torch.Tensor, tok: Any, dev: str) -> dict[str, Any]:
    """KL que agrega cada matriz sola en 4 bits (GPTQ, en la base final), propagada hasta los logits.

    Una sola pasada: junto al estado limpio viajan los de todas las variantes ya abiertas (2 textos de 1024 tokens).
    """
    a = o.apartadas
    base = nueva_base(o.rotacion, m.d, dev)
    cal = ids[a : a + o.muestras_sensibilidad, : o.largo_ajuste]
    prueba, resp = _con_respuesta(ids[a:], tok)
    emb = m.embed()
    x, y = emb[cal].to(torch.bfloat16), emb[prueba].float()
    del emb
    var: dict[str, torch.Tensor] = {}
    perdida: dict[str, float] = {}
    segundos = []
    for l in range(m.n):
        t0, H = time.time(), {}
        w = m.capa(l, dev, torch.float32)

        def ver(s: str, v: torch.Tensor) -> None:
            v = v.reshape(-1, v.shape[-1]).float()
            H[s] = H[s].addmm_(v.T, v) if s in H else v.T @ v

        x = torch.cat([m.paso(l, w, b.to(dev).float(), ver=ver).to(torch.bfloat16).cpu() for b in x.split(4)])
        claves = list(var)
        for i in range(0, len(claves), 4):  # las variantes de capas anteriores siguen por la capa limpia
            r = m.paso(l, w, torch.cat([var[k] for k in claves[i : i + 4]]).to(dev)).cpu()
            for j, k in enumerate(claves[i : i + 4]):
                var[k] = r[2 * j : 2 * j + 2].clone()
        gdn, e = m.gdn(l), en_base(base, w, m.gdn(l))
        yd = y.to(dev)
        n = cal.numel()
        for s in SITIOS:
            if s == "ent" and not gdn:
                continue  # siempre en 8 bits
            h = H.pop(s) / n
            h = base.h_ent(h, w["g_ent" if s == "ent" else "g_mlp"]) if s in ("ent", "gu") else base.h_sal(h, gdn) if s == "sal" else base.h_baj(h)
            wq = cuantizar(e[s], h, 4, o.cuantizador)[2]
            dif = wq - e[s]
            perdida[f"{l}.{s}"] = float(((dif @ h) * dif).sum() / ((e[s] @ h) * e[s]).sum())
            del h, dif
            var[f"{l}.{s}"] = m.paso(l, {**e, s: wq}, yd, base).cpu()
        y = m.paso(l, w, yd).cpu()
        del w, e, H
        segundos.append(round(time.time() - t0, 1))
        tp(f'hecho={l + 1} total={m.n} unidad=capas detalle="sensibilidad, {segundos[-1]:.0f} s"')
    if dev != "cpu":
        torch.cuda.empty_cache()
    gf, cab = m.g_final().to(dev), m.cabeza().to(dev, torch.float32)
    fin = lambda z: (unidad(z[resp].to(dev), m.eps) * gf)  # noqa: E731
    ref = fin(y)
    kl = {k: max(0.0, comparar(ref, cab, fin(z), cab, dev).kl) for k, z in var.items()}
    return {"kl": kl, "perdida_hessiana": perdida, "posiciones": int(resp.sum()), "segundos_por_capa": segundos, "capas": m.n, "rotacion": o.rotacion}


def _con_respuesta(ids: torch.Tensor, tok: Any, largo: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Los 2 recortes de 1024 tokens (desde el principio) con mas posiciones de respuesta."""
    if tok is None:
        return ids[:2, :largo], torch.ones(2, min(largo, ids.shape[1]), dtype=torch.bool)
    r = mascara_respuesta(ids[:, :largo], tok)
    cuales = r.sum(1).argsort(descending=True)[:2]
    if int(r[cuales].sum()) < 32:
        raise ValueError("Las muestras de calibracion casi no tienen respuestas del asistente: no se puede medir la sensibilidad")
    return ids[cuales, :largo], r[cuales]


# ------------------------------------------------------------------------------------------------------ armado
def _globales(m: Modelo, base: Any, ruta: pathlib.Path, dev: str) -> tuple[Any, Any]:
    """Escribe embeddings, cabeza y norma. Devuelve (embeddings, cabeza) tal como los va a usar el motor, sin rotar."""
    arch = Archivo(ruta)
    r = []
    for nombre, w, g in (("embed_tokens", m.embed(), None), ("lm_head", m.cabeza(), m.g_final())):
        qs, es, ds = [], [], []
        for t in w.split(16384):
            q, e, d = cuantizar(base.w_lee(t.to(dev), None if g is None else g.to(dev)), None, 8)
            qs.append(q.cpu())
            es.append(e.cpu())
            ds.append(d.to(torch.bfloat16).cpu() if g is not None else base.vuelta(d).to(torch.bfloat16).cpu())
        arch.cuant(nombre, torch.cat(qs), torch.cat(es), 8)
        r.append(torch.cat(ds))
    if base.nombre == "entradas":
        arch.fp("norm.weight", m.g_final())
    arch.guardar()
    return r[0], r[1]


def _manifiesto(m: Modelo, o: Opciones) -> dict[str, Any]:
    c, swa = m.c, [l for l in o.capas_swa if l < m.n and not m.gdn(l)]
    return {
        "profile": "soliton_27b_18gb_superkv", "architecture": "soliton_core", "flag_soliton_core": True,
        "hidden_size": m.d, "intermediate_size": c.intermediate_size, "num_layers": m.n, "layer_types": list(c.layer_types[: m.n]),
        "num_attention_heads": c.num_attention_heads, "num_key_value_heads": c.num_key_value_heads, "head_dim": c.head_dim,
        "attn_output_gate": bool(c.attn_output_gate), "partial_rotary_factor": float(c.partial_rotary_factor),
        "rope_theta": float(c.rope_parameters.get("rope_theta", 1e7)), "rms_norm_eps": float(c.rms_norm_eps),
        "linear_num_key_heads": c.linear_num_key_heads, "linear_num_value_heads": c.linear_num_value_heads,
        "linear_key_head_dim": c.linear_key_head_dim, "linear_value_head_dim": c.linear_value_head_dim,
        "linear_conv_kernel_dim": c.linear_conv_kernel_dim, "vocab_size": c.vocab_size, "kv_transmla_absorbed": True,
        "kv_spectral_tiered": True, "mla_c_kv_dim": CANALES_KV, "kv_soliton_mode": "pesq_transmla_spectral",
        "soliton_gdn": {"enabled": True, "chunk_size": 64, "state_dtype": "fp32"},
        "soliton_pesq": {
            "enabled": True, "transmla_absorbed": True, "spectral_tiered": True, "clip4": 0.88, "swa_zone1_layers": swa,
            "swa_zone1_window": o.ventana_swa if swa else 0, "c_kv_dim": CANALES_KV,
        },
        "embed_dtype": "w8_sym_pc", "lm_head_dtype": "w8_sym_pc", "prepacked_imma_tile16": True, "prepacked_w2e8_v5": False, "prepacked_w4_p": True,
    }


def armar(m: Modelo, o: Opciones, base: Any, trabajo: pathlib.Path, salida: pathlib.Path) -> int:
    """Junta los archivos de `trabajo` en el .bacodi y su .atnw8. Los pesos se copian, no se tocan."""
    from codi_dev.exporter import _write_atnw8
    from codi_dev.format_io import HadamardCodiSection
    from codi_dev.hadamard import DEFAULT_SIGN_SEED, pack_sign_bitmask
    from codi_dev.soliton_exporter import (
        FLAG_PREPACKED_IMMA_TILE16, FLAG_PREPACKED_W4_P, FLAG_SOLITON_CORE, SolitonBacodiWriter, SolitonDtype, _pack_hadamard_section, _RawSection,
        pack_hadamard_reserved,
    )

    wr = SolitonBacodiWriter(_manifiesto(m, o), FLAG_SOLITON_CORE | FLAG_PREPACKED_IMMA_TILE16 | FLAG_PREPACKED_W4_P)
    gf = m.g_final().numpy()
    if base.nombre == "residuo":
        ext = base.h_ext.numpy().astype("f4") if base.h_ext is not None else np.empty((0, 0), "f4")
        wr.set_hadamard(HadamardCodiSection(
            hidden_size=m.d, had_down_block=base.b_baj, had_o_block=base.b_sal, had_out_block=base.b_gdn, codi_k=0, sign_seed=DEFAULT_SIGN_SEED,
            rms_norm_eps=float(m.eps), h_outer_dim=len(ext), sign_bitmask=pack_sign_bitmask(base.signos), h_outer_matrix=ext, gamma_final=gf,
        ))
    else:
        wr.hadamard = _RawSection(_pack_hadamard_section(m.d, 0, rms_norm_eps=m.eps, gamma_final=gf), codi_k=0)  # type: ignore[assignment]
    atn = []
    for ruta in [trabajo / "globales.bin", *(trabajo / f"capa_{l:02d}.bin" for l in range(m.n))]:
        datos, pos = np.memmap(ruta, "u1", "r"), 0
        for t in json.loads(ruta.with_suffix(".json").read_text())["tensores"]:
            crudo = datos[pos : pos + t["bytes"]]
            pos += t["bytes"]
            tipo = SolitonDtype[t["tipo"]]
            wr.add_tensor(
                t["nombre"], crudo, tuple(t["forma"]), tipo, group_size=64 if tipo == SolitonDtype.W4_SYM_G64 else 0,
                scale_name=t.get("escala"), reserved=pack_hadamard_reserved(t["had"]) if t.get("had") else b"\0" * 8,
            )
            if t["nombre"].endswith(("w_uk_rot", "w_uv_rot")):
                atn.append(torch.from_numpy(np.frombuffer(crudo, "<f2").reshape(-1, CANALES_KV).copy()))
    tmp = salida.with_name(salida.name + ".tmp")
    try:
        wr.write(tmp)
        lat = [l for l in range(m.n) if not m.gdn(l)]
        if lat:
            _write_atnw8(pathlib.Path(f"{salida}.atnw8"), [(l, atn[2 * i], atn[2 * i + 1]) for i, l in enumerate(lat)])
        os.replace(tmp, salida)
    finally:
        tmp.unlink(missing_ok=True)
    return salida.stat().st_size


# --------------------------------------------------------------------------------------------------- principal
def _espacio(donde: pathlib.Path, hace_falta: float, o: Opciones, que: str) -> None:
    libre = shutil.disk_usage(donde).free
    if libre - hace_falta < o.min_disco_gb * 1e9:
        raise RuntimeError(f"Disco: {que} necesita {hace_falta / 1e9:.1f} GB y tienen que quedar {o.min_disco_gb:.0f} libres; hay {libre / 1e9:.1f}")


def exportar(modelo: str | pathlib.Path, salida: str | pathlib.Path, *, placas: int = 1, opciones: Opciones | None = None, tokenizer: Any = "auto") -> dict[str, Any]:
    """Escribe `salida` (.bacodi) y su .atnw8. Deja en `<salida>.trabajo/` las capas (se borran al armar) y las medidas."""
    usar_codi_engine()
    o = opciones or Opciones()
    salida = pathlib.Path(salida)
    trabajo = pathlib.Path(f"{salida}.trabajo")
    trabajo.mkdir(parents=True, exist_ok=True)
    m = Modelo(modelo, o.capas)
    cuda = torch.cuda.is_available()
    dev_q, dev_c = ("cuda:0" if cuda else "cpu"), (f"cuda:{placas - 1}" if cuda else "cpu")
    if tokenizer == "auto":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(modelo))
    ids, t0 = _ids(o, tokenizer), time.time()

    receta = {"modelo": str(m.ruta.resolve()), **{k: v for k, v in dataclasses.asdict(o).items() if k not in ("adelanto", "lote", "min_disco_gb")}}
    receta = json.loads(json.dumps(receta))
    ruta_receta = trabajo / "receta.json"
    if ruta_receta.is_file() and json.loads(ruta_receta.read_text()) != receta:
        raise RuntimeError(f"{trabajo} es de una corrida con otras opciones: usar otra salida o borrarla")
    escribir_json(ruta_receta, receta)

    ruta_s = trabajo / "sensibilidad.json"
    tp('fase=sensibilidad tope=14400 detalle="KL de cada matriz en 4 bits"')
    if not ruta_s.is_file():
        escribir_json(ruta_s, medir_sensibilidad(m, o, ids, tokenizer, dev_q))
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    sens = json.loads(ruta_s.read_text())
    bits, reparto = repartir(m, o, sens["kl"])
    escribir_json(trabajo / "reparto.json", {"bits": bits, **reparto})
    tp(f'resultado="ok reparto: {reparto["bytes_estimado"] / 1e9:.2f} GB, {len(reparto["subidas_a_8_bits"])} matrices subidas a 8 bits"')

    tp(f'fase=capas tope=43200 detalle="{m.n} capas, rotacion {o.rotacion}"')
    ruta_e = trabajo / "estado.pt"
    with torch.inference_mode():
        cz = Cuantizador(m, o, bits, trabajo, dev_q)
        estado = torch.load(ruta_e) if ruta_e.is_file() else None
        desde = estado["capa"] if estado else 0
        _espacio(trabajo, reparto["bytes_estimado"] * (2 - desde / m.n), o, "las capas y el .bacodi")
        emb, cab = _globales(m, cz.base, trabajo / "globales.bin", dev_q)
        if estado:
            xs = estado["xs"]
        else:
            a = o.apartadas
            xs = {"aj": emb[ids[a : a + o.ajuste + o.guardia, : o.largo_ajuste]].float(), "ap": emb[ids[:a]].float()}
        del emb
    informes = [json.loads((trabajo / f"capa_{l:02d}.json").read_text())["info"] for l in range(desde)]
    gen = calibrar(m if placas < 2 else Modelo(modelo, o.capas), o, ids, desde, dev_c)
    if placas > 1:
        gen = _adelantado(gen, o.adelanto)
    marca = time.time()
    for l, xm, H in gen:
        if H is None:
            break
        with torch.inference_mode():
            xs, info = cz.capa(l, xm, xs, H)
        info["segundos_total"], marca = round(time.time() - marca, 1), time.time()
        informes.append(info)
        torch.save({"capa": l + 1, "xs": xs}, str(ruta_e) + ".tmp")
        os.replace(str(ruta_e) + ".tmp", ruta_e)
        if cuda:
            torch.cuda.empty_cache()
        tp(f'hecho={l + 1} total={m.n} unidad=capas detalle="capa {l} {info["tipo"][:4]} {info["segundos_total"]:.0f} s"')

    with torch.inference_mode():
        resp = mascara_respuesta(ids[: o.apartadas], tokenizer) if tokenizer is not None else torch.ones(o.apartadas, ids.shape[1], dtype=torch.bool)
        hm = unidad(xm["ap"][resp], m.eps) * m.g_final()
        ha = unidad(xs["ap"][resp], m.eps)
        ha = ha.to(dev_q) @ cz.base.q if o.rotacion == "residuo" else ha * m.g_final()
        e = comparar(hm, m.cabeza().to(dev_q, torch.float32), ha, cab.to(dev_q, torch.float32), dev_q)
        deriva = float((xs["ap"] - xm["ap"].float()).norm() / xm["ap"].float().norm())
    tp(f'resultado="ok capas: KL {e.kl:.4f}, mismo token {100 * e.mismo:.2f}% en {e.n} posiciones apartadas"')
    tp('fase=armado tope=3600 detalle="escribiendo el .bacodi"')
    tam = armar(m, o, cz.base, trabajo, salida)
    factores = {k: v for f in sorted(trabajo.glob("factores_*.pt")) for k, v in torch.load(f).items()}
    informe = {
        "perfil": "27b-18gb", "bacodi": str(salida), "bytes": tam, "segundos": round(time.time() - t0, 1), "opciones": receta, "reparto": reparto,
        "kl_apartadas": e.kl, "mismo_token_apartadas": e.mismo, "posiciones": e.n, "deriva_del_estado": deriva, "capas": informes,
        "sensibilidad": sens["kl"], "perdida_hessiana": sens["perdida_hessiana"], "segundos_sensibilidad": sens["segundos_por_capa"],
    }
    escribir_json(trabajo / "informe.json", informe)
    for f in [ruta_e, trabajo / "globales.bin", *trabajo.glob("capa_*.bin")]:
        f.unlink(missing_ok=True)
    tp(f'resultado="ok armado: {tam / 1e9:.2f} GB"')
    return {**informe, "factores": factores}
