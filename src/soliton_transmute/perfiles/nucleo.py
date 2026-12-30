"""Capas de Qwen3.5 / 3.8 evaluadas de a una, y las dos bases en que codi-engine acepta los pesos.

Base "residuo" (como el 4B): todo el residuo multiplicado por Q = diag(s)(H20 x H_2^k), con las normas plegadas en
las lineales. Base "entradas" (como el 27B de 11 GB): residuo sin tocar, cada lineal lee su entrada por bloques H256.
`Base.ent/sal/baj` llevan una activacion a lo que ve la lineal; los pesos "efectivos" son los que la multiplican.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from typing import Any

import torch
import torch.nn.functional as F

from soliton_transmute.operators.solitonic_gdn import causal_depthwise_conv1d, inverse_free_bbp_wy_chunk_rule, l2norm
from soliton_transmute.operators.trans_mla import apply_partial_rotary_pos_emb, compute_partial_mrope_cos_sin
from soliton_transmute.perfiles.comun import usar_codi_engine

CANALES_KV = 768


def had(n: int, dev: Any = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).to(dev, dtype)


def bloques(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    if h.shape[0] == 1:
        return x
    return (x.reshape(-1, h.shape[0]) @ h.to(x.dtype)).reshape(x.shape)


def bloques2(H: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """h H h por bloques, para una hessiana."""
    return bloques(bloques(H, h).T.contiguous(), h)


def unidad(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Modelo:
    """Checkpoint HF en 16 bits, leido por capa."""

    def __init__(self, ruta: str | pathlib.Path, capas: int | None = None) -> None:
        from soliton_transmute.config import inspect_qwen_checkpoint
        from soliton_transmute.transmuter import StreamingShardReader

        self.ruta = pathlib.Path(ruta)
        self.c = inspect_qwen_checkpoint(ruta)
        self.lector = StreamingShardReader(ruta, self.c.weight_map)
        self.n = min(capas or self.c.num_hidden_layers, self.c.num_hidden_layers)
        self.d, self.eps = self.c.hidden_size, self.c.rms_norm_eps
        self.pre = self.c.layers_prefix.removesuffix("layers.")
        self.rot = int(round(self.c.head_dim * self.c.partial_rotary_factor))

    def gdn(self, l: int) -> bool:
        return self.c.layer_types[l] == "linear_attention"

    def tensor(self, k: str) -> torch.Tensor:
        return self.lector.get_tensor(k)

    def embed(self) -> torch.Tensor:
        return self.tensor(self.pre + "embed_tokens.weight")

    def cabeza(self) -> torch.Tensor:
        return self.embed() if self.c.tie_word_embeddings or not self.lector.has_key("lm_head.weight") else self.tensor("lm_head.weight")

    def g_final(self) -> torch.Tensor:
        return 1.0 + self.tensor(self.pre + "norm.weight").float()

    def capa(self, l: int, dev: Any, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        """Pesos de la capa, juntados como los multiplica el motor: ent [qkv;z] o [q;k;v], ab [b;a], sal, gu, baj."""
        t = self.lector.load_layer_tensors(self.c.layers_prefix, l, device=dev)
        f = lambda *ks: torch.cat([t[k + ".weight"] for k in ks]).to(dtype)  # noqa: E731
        w = {
            "g_ent": 1.0 + t["input_layernorm.weight"].float(), "g_mlp": 1.0 + t["post_attention_layernorm.weight"].float(),
            "gu": f("mlp.gate_proj", "mlp.up_proj"), "baj": f("mlp.down_proj"),
        }
        if self.gdn(l):
            p = "linear_attn."
            w |= {"ent": f(p + "in_proj_qkv", p + "in_proj_z"), "ab": f(p + "in_proj_b", p + "in_proj_a"), "sal": f(p + "out_proj")}
            w |= {"conv": t[p + "conv1d.weight"].float(), "A_log": t[p + "A_log"].float(), "dt": t[p + "dt_bias"].float(), "norma": t[p + "norm.weight"].float()}
        else:
            p = "self_attn."
            w |= {"ent": f(p + "q_proj", p + "k_proj", p + "v_proj"), "sal": f(p + "o_proj")}
            w |= {"g_q": 1.0 + t[p + "q_norm.weight"].float(), "g_k": 1.0 + t[p + "k_norm.weight"].float()}
        return w

    # ---- las dos mitades de una capa; `a` es la entrada ya normalizada tal como la ve la lineal ----
    def tronco(self, l: int, w: dict[str, torch.Tensor], a: torch.Tensor, ab: torch.Tensor | None = None) -> torch.Tensor:
        """Entrada -> lo que lee la lineal de salida (GDN u atencion). `ab`: entrada de las compuertas si no es `a`."""
        return self._gdn(w, a, a if ab is None else ab) if self.gdn(l) else self._atn(w, a)

    def _gdn(self, w: dict[str, torch.Tensor], a: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        c, (b, t, _) = self.c, a.shape
        kh, vh, kd, vd = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
        y = F.linear(a, w["ent"])
        z = y[..., 2 * kh * kd + vh * vd :]
        m = causal_depthwise_conv1d(y[..., : 2 * kh * kd + vh * vd].transpose(1, 2), w["conv"].to(y.dtype), activation="silu").transpose(1, 2)
        q, k, v = m.split([kh * kd, kh * kd, vh * vd], -1)
        q, k = (x.reshape(b, t, kh, kd).repeat_interleave(vh // kh, 2).transpose(1, 2).float() for x in (q, k))
        q, k = l2norm(q, dim=-1, eps=1e-6) * kd**-0.5, l2norm(k, dim=-1, eps=1e-6)
        r = F.linear(ab, w["ab"]).float()
        beta, g = torch.sigmoid(r[..., :vh]).transpose(1, 2), self.decaimiento(w, r[..., vh:]).transpose(1, 2)
        o, _ = inverse_free_bbp_wy_chunk_rule(q, k, v.reshape(b, t, vh, vd).transpose(1, 2).float(), g, beta, chunk_size=64)
        o = w["norma"] * unidad(o.transpose(1, 2), c.rms_norm_eps)
        return (o * F.silu(z.float()).reshape(b, t, vh, vd)).reshape(b, t, vh * vd).to(a.dtype)

    @staticmethod
    def decaimiento(w: dict[str, torch.Tensor], r_a: torch.Tensor) -> torch.Tensor:
        return -w["A_log"].exp() * F.softplus(r_a + w["dt"])

    def _atn(self, w: dict[str, torch.Tensor], a: torch.Tensor) -> torch.Tensor:
        c, (b, t, _) = self.c, a.shape
        h, kv, d, nr = c.num_attention_heads, c.num_key_value_heads, c.head_dim, self.rot
        y = F.linear(a, w["ent"])
        nq = 2 * h * d if c.attn_output_gate else h * d
        q = y[..., :nq].reshape(b, t, h, -1)
        q, puerta = q[..., :d], (q[..., d:] if c.attn_output_gate else None)
        r = y[..., nq:]
        if "uk" in w:  # Super-KV: [W_kr; W_dkv]
            lat = r[..., kv * nr :]
            k = torch.cat([r[..., : kv * nr].reshape(b, t, kv, nr), F.linear(lat, w["uk"]).reshape(b, t, kv, d - nr)], -1)
            v = F.linear(lat, w["uv"]).reshape(b, t, kv, d)
        else:
            k, v = r[..., : kv * d].reshape(b, t, kv, d), r[..., kv * d :].reshape(b, t, kv, d)
        q, k = (unidad(q, c.rms_norm_eps) * w["g_q"]).to(a.dtype), (unidad(k, c.rms_norm_eps) * w["g_k"]).to(a.dtype)
        cos, sin = compute_partial_mrope_cos_sin(
            torch.arange(t, device=a.device)[None].expand(b, -1), rotary_dim=nr, rope_theta=float(c.rope_parameters.get("rope_theta", 1e7)),
            mrope_section=c.rope_parameters.get("mrope_section"), dtype=a.dtype,
        )
        q, k = apply_partial_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        k, v = k.repeat_interleave(h // kv, 1), v.transpose(1, 2).repeat_interleave(h // kv, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
        if puerta is not None:
            o = o * torch.sigmoid(puerta)
        return o.reshape(b, t, h * d)

    def paso(self, l: int, w: dict[str, torch.Tensor], x: torch.Tensor, base: "Base | None" = None, ver: Any = None) -> torch.Tensor:
        """Una capa entera sobre el residuo SIN rotar. `ver(sitio, activacion)` recibe n_ent, sal, n_mlp y baj."""
        dt = w["gu"].dtype
        b = base or _IDENTIDAD
        n = unidad(x, self.eps)
        if ver:
            ver("ent", n)
        s = self.tronco(l, w, b.ent(n, w["g_ent"]).to(dt), b.compuerta(n, w["g_ent"]).to(dt))
        if ver:
            ver("sal", s)
        x = x + b.vuelta(F.linear(b.sal(s, self.gdn(l)), w["sal"])).to(x.dtype)
        n = unidad(x, self.eps)
        if ver:
            ver("gu", n)
        g, u = F.linear(b.ent(n, w["g_mlp"]).to(dt), w["gu"]).chunk(2, -1)
        m = F.silu(g) * u
        if ver:
            ver("baj", m)
        return x + b.vuelta(F.linear(b.baj(m), w["baj"])).to(x.dtype)


class Base:
    """Pesos y activaciones tal como los ve una lineal del motor. La base nula es la del modelo original."""

    nombre = "original"
    had_entrada = 0  # el Hadamard por tensor que el motor aplica (reserved del .bacodi)

    def ent(self, n: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return n * g

    compuerta = ent

    def sal(self, s: torch.Tensor, gdn: bool) -> torch.Tensor:
        return s

    def baj(self, m: torch.Tensor) -> torch.Tensor:
        return m

    def vuelta(self, y: torch.Tensor) -> torch.Tensor:
        return y


_IDENTIDAD = Base()


class BaseEntradas(Base):
    nombre, had_entrada, b_baj, b_sal, b_gdn = "entradas", 256, 0, 0, 0

    def __init__(self, d: int, dev: Any) -> None:
        self.h = had(256, dev)

    def ent(self, n: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return bloques(n * g, self.h)

    def compuerta(self, n: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return n * g

    def sal(self, s: torch.Tensor, gdn: bool) -> torch.Tensor:
        return bloques(s, self.h)

    def baj(self, m: torch.Tensor) -> torch.Tensor:
        return bloques(m, self.h)

    def w_ent(self, w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return bloques(w.float(), self.h)

    def w_compuerta(self, w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return w.float()

    def w_sal(self, w: torch.Tensor, gdn: bool) -> torch.Tensor:
        return bloques(w.float(), self.h)

    def w_baj(self, w: torch.Tensor) -> torch.Tensor:
        return bloques(w.float(), self.h)

    def h_ent(self, H: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return bloques2(H * g[:, None] * g, self.h)

    def h_sal(self, H: torch.Tensor, gdn: bool) -> torch.Tensor:
        return bloques2(H, self.h)

    h_baj = lambda self, H: bloques2(H, self.h)  # noqa: E731

    def w_lee(self, w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:  # embeddings (g=None) y cabeza
        return w.float()


class BaseResiduo(Base):
    nombre = "residuo"

    # con Super-KV el motor no aplica Hadamard en la entrada de las salidas de GDN y atencion (SUPERKV_HAD_BLOCKS): bloque 1
    def __init__(self, d: int, dev: Any, b_baj: int = 512, b_sal: int = 1, b_gdn: int = 1) -> None:
        usar_codi_engine()
        from codi_dev.hadamard import build_q_res

        q, self.signos, self.h_ext = build_q_res(d)
        self.q, self.q64 = q.to(dev, torch.float32), q.to(dev)
        self.b_baj, self.b_sal, self.b_gdn = b_baj, b_sal, b_gdn
        self.hb, self.hs, self.hg = had(b_baj, dev), had(b_sal, dev), had(b_gdn, dev)

    def ent(self, n: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return n.float() @ self.q

    compuerta = ent

    def sal(self, s: torch.Tensor, gdn: bool) -> torch.Tensor:
        return bloques(s, self.hg if gdn else self.hs)

    def baj(self, m: torch.Tensor) -> torch.Tensor:
        return bloques(m, self.hb)

    def vuelta(self, y: torch.Tensor) -> torch.Tensor:
        return y.float() @ self.q.T

    def _porfilas(self, w: torch.Tensor) -> torch.Tensor:
        return torch.cat([(p.double() @ self.q64).float() for p in w.split(8192)])

    def w_ent(self, w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self._porfilas(w.float() * g)

    w_compuerta = w_ent

    def w_sal(self, w: torch.Tensor, gdn: bool) -> torch.Tensor:
        return bloques((self.q64.T @ w.double()).float(), self.hg if gdn else self.hs)

    def w_baj(self, w: torch.Tensor) -> torch.Tensor:
        return bloques((self.q64.T @ w.double()).float(), self.hb)

    def h_ent(self, H: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.q.T @ H @ self.q

    def h_sal(self, H: torch.Tensor, gdn: bool) -> torch.Tensor:
        return bloques2(H, self.hg if gdn else self.hs)

    def h_baj(self, H: torch.Tensor) -> torch.Tensor:
        return bloques2(H, self.hb)

    def w_lee(self, w: torch.Tensor, g: torch.Tensor | None) -> torch.Tensor:
        return self._porfilas(w.float() if g is None else w.float() * g)


def nueva_base(nombre: str, d: int, dev: Any) -> Any:
    if nombre not in ("residuo", "entradas"):
        raise ValueError(f"rotacion {nombre!r}: se espera 'residuo' o 'entradas'")
    return (BaseResiduo if nombre == "residuo" else BaseEntradas)(d, dev)


def en_base(base: Any, w: dict[str, torch.Tensor], gdn: bool) -> dict[str, torch.Tensor]:
    """Los pesos de `Modelo.capa` pasados a FP32 en `base`, sin cuantizar."""
    r = dict(w)
    r["ent"], r["gu"] = base.w_ent(w["ent"], w["g_ent"]), base.w_ent(w["gu"], w["g_mlp"])
    r["sal"], r["baj"] = base.w_sal(w["sal"], gdn), base.w_baj(w["baj"])
    if gdn:
        r["ab"] = base.w_compuerta(w["ab"], w["g_ent"])
    return r


@dataclasses.dataclass
class Error:
    """KL(maestro || alumno) por posicion, y si elige el mismo token."""

    kl: float
    mismo: float
    n: int


@torch.inference_mode()
def comparar(h_m: torch.Tensor, cab_m: torch.Tensor, h_a: torch.Tensor, cab_a: torch.Tensor, dev: Any) -> Error:
    """h_*: estados ya con la norma final, [n, D]; cab_*: [V, D] en su dispositivo."""
    kl = ig = 0.0
    for i in range(0, len(h_m), 128):
        a = F.log_softmax((h_m[i : i + 128].to(dev, cab_m.dtype) @ cab_m.T).float(), -1)
        b = F.log_softmax((h_a[i : i + 128].to(dev, cab_a.dtype) @ cab_a.T).float(), -1)
        kl += float((a.exp() * (a - b)).sum())
        ig += float((a.argmax(-1) == b.argmax(-1)).sum())
    return Error(kl / max(1, len(h_m)), ig / max(1, len(h_m)), len(h_m))
