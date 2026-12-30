"""CPU checks of the codi-engine profiles (needs codi-engine: CODI_ENGINE_DIR or a sibling checkout)."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CODI = Path(os.environ.get("CODI_ENGINE_DIR") or ROOT.parent / "codi-engine")
sys.path.insert(0, str(ROOT / "src"))
if not (CODI / "tools" / "train" / "superkv.py").is_file():
    pytest.skip(f"no Super-KV codi-engine in {CODI}", allow_module_level=True)

from soliton_transmute.perfiles import opciones_de, p4b, principal, transmutar  # noqa: E402
from soliton_transmute.perfiles import p27b_18gb as p18  # noqa: E402
from soliton_transmute.perfiles.comun import exigir_cuantizador, filas_de_mezcla, usar_codi_engine  # noqa: E402
from soliton_transmute.perfiles.compat_motor import exigir_compatible, problemas  # noqa: E402
from soliton_transmute.perfiles.laterales import _mtp_en_base, escribir_pareja  # noqa: E402

usar_codi_engine()
from codi_dev import quant  # noqa: E402
from codi_dev.format_io import BacodiFile, Dtype  # noqa: E402

con_signed = pytest.mark.skipif("signed" not in getattr(quant, "W4_QUANTIZERS", ()), reason=f"{CODI} no tiene el cuantizador signed")


def _guardar_chico(ruta: Path, **cambios) -> Path:
    spec = importlib.util.spec_from_file_location("_codi_superkv_base", CODI / "tests" / "test_superkv_base.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.save_tiny_model(ruta, **cambios)
    return ruta


@pytest.fixture(scope="module")
def chico(tmp_path_factory) -> Path:
    return _guardar_chico(tmp_path_factory.mktemp("hf"), hidden_size=1024)


def _mezcla(ruta: Path) -> str:
    """Prosa larga y pedidos cortos, con su tipo."""
    filas = [{"tipo": "prosa", "text": f"{i} " + "the quick brown fox jumps over the lazy dog " * 30} for i in range(12)]
    filas += [{"tipo": "llamadas", "prompt": f"set volume to {i}", "completion": f", done {i * 7}" * (1 + i % 3)} for i in range(12)]
    ruta.write_text("".join(json.dumps(f) + "\n" for f in filas))
    return str(ruta)


def _escalas_w4(ruta: Path) -> np.ndarray:
    with BacodiFile(ruta) as f:
        return np.concatenate([np.frombuffer(f.get_scale_view(e.name), "<f2") for e in f.entries if e.dtype == Dtype.W4_SYM_G64])


@pytest.fixture(scope="module")
def opciones(tmp_path_factory) -> dict:
    ids = tmp_path_factory.mktemp("cal") / "ids.npy"
    np.save(ids, np.random.default_rng(0).integers(0, 60, (12, 64), dtype="i4"))
    return dict(calibracion=str(ids), largo=64, largo_ajuste=64, ajuste=4, guardia=4, muestras_sensibilidad=4, sensibles=(0,), min_disco_gb=0.0, presupuesto_gb=1.0)


@pytest.mark.parametrize("rotacion", ["residuo", "entradas"])
def test_18gb_punta_a_punta(chico, opciones, tmp_path, rotacion, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    a = p18.exportar(chico, tmp_path / "a.bacodi", opciones=p18.Opciones(**opciones, rotacion=rotacion), tokenizer=None)
    assert np.isfinite(a["kl_apartadas"]) and a["bytes"] == (tmp_path / "a.bacodi").stat().st_size
    # el modelo de prueba es mas angosto que lo que pide el kernel rapido de W8; todo lo demas tiene que estar bien
    assert [x for x in problemas(tmp_path / "a.bacodi") if "multiplo de 512" not in x] == []
    with pytest.raises(RuntimeError, match=r"a\.bacodi\.vit"):
        exigir_compatible(tmp_path / "a.bacodi", [".vit"])

    # con dos placas la calibracion va en otro hilo: mismo resultado
    p18.exportar(chico, tmp_path / "c.bacodi", placas=2, opciones=p18.Opciones(**opciones, rotacion=rotacion), tokenizer=None)
    assert (tmp_path / "a.bacodi").read_bytes() == (tmp_path / "c.bacodi").read_bytes()

    # cortar despues de la primera capa y seguir da el mismo archivo
    capa, vistas = p18.Cuantizador.capa, []

    def cortar(self, l, *x):
        if len(vistas) == 1:
            vistas.append("corte")
            raise KeyboardInterrupt
        vistas.append(l)
        return capa(self, l, *x)

    monkeypatch.setattr(p18.Cuantizador, "capa", cortar)
    with pytest.raises(KeyboardInterrupt):
        p18.exportar(chico, tmp_path / "b.bacodi", opciones=p18.Opciones(**opciones, rotacion=rotacion), tokenizer=None)
    p18.exportar(chico, tmp_path / "b.bacodi", opciones=p18.Opciones(**opciones, rotacion=rotacion), tokenizer=None)
    assert vistas.count(0) == 1
    assert (tmp_path / "a.bacodi").read_bytes() == (tmp_path / "b.bacodi").read_bytes()


def _modelo_27b() -> SimpleNamespace:
    c = SimpleNamespace(
        intermediate_size=17408, linear_num_value_heads=48, linear_value_head_dim=128, linear_num_key_heads=16, linear_key_head_dim=128,
        num_attention_heads=24, num_key_value_heads=4, head_dim=256, attn_output_gate=True, vocab_size=248320,
    )
    return SimpleNamespace(c=c, d=5120, n=64, rot=64, gdn=lambda l: l % 4 != 3)


def test_reparto_del_18gb():
    m, o = _modelo_27b(), p18.Opciones()
    kl = {f"{l}.{s}": 1.0 + (l == 30) for l in range(64) for s in p18.SITIOS}
    bits, r = p18.repartir(m, o, kl)
    assert all(bits[f"{l}.{s}"] == 8 for l in o.sensibles for s in p18.SITIOS)
    assert all(bits[f"{l}.ent"] == 8 for l in range(3, 64, 4))  # W_kr y W_dkv van en esa matriz
    assert r["bytes_minimo"] < r["bytes_estimado"] <= 18e9 and bits["30.sal"] == 8
    with pytest.raises(ValueError, match="no alcanza"):
        p18.repartir(m, p18.Opciones(presupuesto_gb=12), kl)


def test_corregir_no_empeora_y_corrige():
    gen = torch.Generator().manual_seed(0)
    W, a = torch.randn(8, 32, generator=gen), torch.randn(4096, 32, generator=gen)
    b = a @ (torch.eye(32) + 0.1 * torch.randn(32, 32, generator=gen))
    V, r = p18.corregir(W, [(a[:3000], b[:3000])], [(a[3000:], b[3000:])])
    assert r < 0.2 and float((b @ V.T - a @ W.T).norm()) < 0.5 * float((b @ W.T - a @ W.T).norm())
    V, r = p18.corregir(W, [(a[:3000], a[:3000])], [(a[3000:], a[3000:])])
    assert torch.equal(V, W) and r == 1.0


def test_mtp_en_la_base_rotada_da_los_mismos_logits():
    """Con normas RMS reales: el cociente de normas solo deja un factor por token, que no cambia el orden de los logits."""
    rng, d, i = np.random.default_rng(1), 32, 48
    q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    g_cab, p = 1 + 0.2 * rng.standard_normal(d), "mtp.layers.0."
    t = {"mtp.fc.weight": rng.standard_normal((d, 2 * d))}
    for n in ("mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden", p + "input_layernorm", p + "post_attention_layernorm", "mtp.norm"):
        t[n + ".weight"] = 0.2 * rng.standard_normal(d)
    for n in ("q_proj", "k_proj", "v_proj"):
        t[f"{p}self_attn.{n}.weight"] = rng.standard_normal((d, d))
    t |= {p + "self_attn.o_proj.weight": rng.standard_normal((d, d)), p + "mlp.down_proj.weight": rng.standard_normal((d, i))}
    t |= {p + "mlp.gate_proj.weight": rng.standard_normal((i, d)), p + "mlp.up_proj.weight": rng.standard_normal((i, d))}
    unidad = lambda x: x / np.sqrt((x**2).mean())  # noqa: E731

    def pasar(t, e, h):
        g = lambda k: 1 + t[k + ".weight"]  # noqa: E731
        x = t["mtp.fc.weight"] @ np.concatenate([unidad(e) * g("mtp.pre_fc_norm_embedding"), unidad(h) * g("mtp.pre_fc_norm_hidden")])
        return x, g("mtp.norm")

    e, h = rng.standard_normal(d), rng.standard_normal(d)
    r = _mtp_en_base(t, q, g_cab)
    x, g = pasar(t, e, h)
    y, c = pasar(r, e @ q, h @ q)
    cab = rng.standard_normal((100, d))
    a, b = cab @ (x * g), ((cab * g_cab) @ q) @ (y * c)
    np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-9)
    # lo que leen las capas internas es lo mismo que sin rotar
    for n, norma in (("self_attn.k_proj", "input_layernorm"), ("mlp.up_proj", "post_attention_layernorm")):
        np.testing.assert_allclose(r[f"{p}{n}.weight"] @ y, t[f"{p}{n}.weight"] @ (x * (1 + t[f"{p}{norma}.weight"])), rtol=1e-9, atol=1e-9)


def test_pareja_carga_en_transformers_con_k_y_v_nuevas(chico, tmp_path):
    from transformers import AutoModelForCausalLM

    if not (chico / "model.safetensors.index.json").is_file():  # un solo archivo: darle indice
        from safetensors import safe_open

        with safe_open(str(chico / "model.safetensors"), "pt") as f:
            mapa = dict.fromkeys(f.keys(), "model.safetensors")
        (tmp_path / "hf").mkdir()
        for f in chico.iterdir():
            (tmp_path / "hf" / f.name).symlink_to(f)
        chico = tmp_path / "hf"
        (chico / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": mapa}))
    d = AutoModelForCausalLM.from_pretrained(chico).config.get_text_config().hidden_size
    gen = torch.Generator().manual_seed(0)
    fac = {"3.W_kr": (256, d), "3.W_dkv": (768, d), "3.W_uk": (768, 768), "3.W_uv": (1024, 768)}
    fac = {k: torch.randn(s, generator=gen) for k, s in fac.items()}
    par = escribir_pareja(chico, tmp_path / "par", fac)
    at = AutoModelForCausalLM.from_pretrained(par, dtype=torch.float32).model.layers[3].self_attn
    v = fac["3.W_uv"] @ fac["3.W_dkv"]
    assert float((at.v_proj.weight - v).norm() / v.norm()) < 0.01
    k = at.k_proj.weight.view(4, 256, -1)
    assert float((k[:, :64].flatten(0, 1) - fac["3.W_kr"]).norm() / fac["3.W_kr"].norm()) < 0.01


def test_entradas_invalidas(tmp_path):
    with pytest.raises(ValueError, match="Perfil"):
        transmutar("9b", "x", tmp_path)
    with pytest.raises(ValueError, match="cabeza_4bits"):
        transmutar("4b", "x", tmp_path, opciones={"cabeza_4bits": True})
    with pytest.raises(ValueError, match="no es Qwen/Qwen3.5-4B"):
        p4b.comprobar_origen(tmp_path)
    assert opciones_de("4b")["mtp"] and not opciones_de("27b-11gb")["mtp"] and not opciones_de("27b-18gb")["mtp"]


def test_no_toca_carpetas_ajenas(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    (tmp_path / "algo").write_text("mio")
    p = {"perfil": "27b-18gb", "modelo": "x", "opciones": opciones_de("27b-18gb")}
    with pytest.raises(RuntimeError, match="no son de esta corrida"):
        principal._preparar(p, tmp_path, p["opciones"])
    assert [f.name for f in tmp_path.iterdir()] == ["algo"]


@pytest.mark.parametrize("perfil", ["27b-11gb", "27b-18gb"])
def test_calibracion_de_los_27b_se_controla_antes_de_empezar(perfil, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    datos, npy = _mezcla(tmp_path / "m.jsonl"), str(tmp_path / "ids.npy")
    Path(npy).write_bytes(b"")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}')  # un modelo sin vision

    def error(**op) -> str:
        with pytest.raises((RuntimeError, ValueError)) as e:
            principal._preparar({"perfil": perfil, "modelo": str(tmp_path), "opciones": {**opciones_de(perfil), **op}}, tmp_path / "sal", {**opciones_de(perfil), **op})
        return str(e.value)

    assert "No esta la calibracion: no.npy" in error(calibracion="no.npy")
    assert "un solo .npy" in error(calibracion=datos) and "un solo .npy" in error(calibracion=[npy, npy])
    assert "no hay textos de pros" in error(calibracion=[datos], mezcla={"pros": 1})
    assert "solo tiene max" in error(cuantizador="otro")
    # lo que esta bien pasa este control y se corta recien en el siguiente
    assert all("no trae la parte de vision" in error(**bien) for bien in ({"calibracion": [npy]}, {"calibracion": npy}, {"calibracion": [datos], "mezcla": {"prosa": 1, "llamadas": 2}}))
    assert not (tmp_path / "sal").exists()


def test_4b_hessianas_iguales_a_las_de_prepare_base(chico, tmp_path):
    from tools.train.prepare_base import _calibrate_base_hessians
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(chico)
    datos = tmp_path / "t.jsonl"
    datos.write_text("".join(json.dumps({"text": f"{i} the quick brown fox " * 9}) + "\n" for i in range(12)))
    ids = p4b._recortes([str(datos)], tok, 10, largo=64)
    assert ids.shape == (10, 64) and len({tuple(f) for f in ids.tolist()}) == 10
    bloques = {"had_down_block": 512, "had_o_block": 1, "had_out_block": 1}
    m = AutoModelForCausalLM.from_pretrained(chico, dtype=torch.float32).eval()
    vieja = _calibrate_base_hessians(m, tok, [tok.decode(f) for f in ids.tolist()], **bloques, rotate_hadamard=True, device="cpu")
    nueva = p4b._hessianas(m, ids, bloques, "cpu")
    assert vieja.keys() == nueva.keys()
    for k, h in vieja.items():
        assert float((nueva[k] - h).norm() / h.norm()) < 1e-2, k


def test_filas_de_mezcla(tmp_path):
    tok = SimpleNamespace(encode=lambda t, add_special_tokens: [int(x) for x in t.split()])
    a, b = tmp_path / "a.jsonl", tmp_path / "prosa.jsonl"
    a.write_text("".join(json.dumps({"tipo": "llamadas", "prompt": f"{i} ", "completion": f"{i}"}) + "\n" for i in range(1, 41)))  # 80 tokens
    b.write_text("".join(json.dumps({"text": f"{i} " * 9}) + "\n" for i in range(101, 111)))  # sin tipo: el nombre del archivo
    rutas = [str(a), str(b)]
    ids = filas_de_mezcla(rutas, {"llamadas": 2, "prosa": 1}, tok, 9, 8)
    assert ids.shape == (9, 8)
    de_llamadas = (ids < 100).all(1)
    assert de_llamadas.sum() == 6 and (ids[~de_llamadas] > 100).all()
    assert all(de_llamadas[i : i + 3].sum() == 2 for i in (0, 3, 6))  # intercaladas: las primeras muestras ya tienen la proporcion
    assert np.unique(ids[de_llamadas], return_counts=True)[1].max() == 2  # ningun texto se repite
    assert len(filas_de_mezcla(rutas, {"llamadas": 1}, tok, 0, 8)) == 10  # 0 = todas las que alcancen
    with pytest.raises(ValueError, match="prosa le tocan 12 filas de 8 tokens y sus textos dan para 11"):
        filas_de_mezcla(rutas, {"prosa": 1}, tok, 12, 8)
    with pytest.raises(ValueError, match="no hay textos de pros .*Hay: llamadas, prosa"):
        filas_de_mezcla(rutas, {"pros": 1}, tok, 1, 8)
    with pytest.raises(ValueError, match="mayor que cero"):
        filas_de_mezcla(rutas, {"prosa": 0}, tok, 1, 8)


def test_4b_mezcla_con_textos_cortos(chico, tmp_path):
    """Con relleno, de a lotes y con pesos da lo mismo que cada texto solo; y cada tipo pesa lo que se pide."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok, datos = AutoTokenizer.from_pretrained(chico), _mezcla(tmp_path / "m.jsonl")
    ids, peso = p4b._mezclados([datos], tok, 12, {"prosa": 1, "llamadas": 3}, largo=64)
    largos = (peso > 0).sum(1).tolist()
    assert ids.shape == peso.shape == (12, 64) and largos == sorted(largos) and largos[0] < 40 and largos.count(64) == 3
    suma = [float(peso[[i for i, n in enumerate(largos) if (n == 64) == es]].sum()) for es in (True, False)]
    assert suma[1] == pytest.approx(3 * suma[0], rel=1e-4)

    bloques = {"had_down_block": 512, "had_o_block": 1, "had_out_block": 1}
    m = AutoModelForCausalLM.from_pretrained(chico, dtype=torch.float32).eval()
    juntas = p4b._hessianas(m, ids, bloques, "cpu", peso)
    solas: dict = {}
    for i, n in enumerate(largos):
        for k, h in p4b._hessianas(m, ids[i : i + 1, :n], bloques, "cpu").items():
            solas[k] = solas.get(k, 0) + float(peso[i, 0]) * h
    for k, h in solas.items():
        assert float((juntas[k] - h).norm() / h.norm()) < 1e-3, k


@pytest.fixture(scope="module")
def base_4b(tmp_path_factory) -> dict:
    """Un 4B de prueba ya transmutado como hoy, con su recuperacion Super-KV."""
    d = tmp_path_factory.mktemp("base4b")
    hf, datos = _guardar_chico(d / "hf"), _mezcla(d / "m.jsonl")
    (d / "a").mkdir()
    (d / "a" / "transmute.json").write_text("{}")
    opciones = dict(origen_no_oficial=True, textos_hessiana=8, pasos=1)
    comunes = dict(datos_superkv=datos, args_prepare_base=["--n-calib", "2"], dispositivo="cpu")
    return dict(hf=hf, comunes=comunes, opciones=opciones, bacodi=p4b.exportar(hf, d / "a", opciones=p4b.Opciones(**opciones), **comunes))


def _tensores(ruta: Path) -> dict[str, bytes]:
    with BacodiFile(ruta) as f:
        return {e.name: bytes(f.get_tensor_view(e.name)) for e in f.entries}


@con_signed
def test_4b_reuso_mezcla_y_secuencia(base_4b, tmp_path, monkeypatch):
    from tools.train import prepare_base as pb

    def no(*_a, **_k):
        raise AssertionError("repitio la recuperacion")

    monkeypatch.setattr(pb, "transmute_superkv", no)
    vieja, usados = base_4b["bacodi"].parent / "base_superkv", {}
    capa = p4b._Capa.__init__

    def espiar(self, base, l, *x):
        capa(self, base, l, *x)
        a, quitar = self.hf, self.ganchos[0].remove
        # lo ultimo antes de volver a 16 bits: los pesos con los que paso el alumno
        self.ganchos[0] = SimpleNamespace(remove=lambda: (usados.update({(l, n): m.weight.data.clone() for n, m in a.named_modules() if isinstance(m, torch.nn.Linear)}), quitar()))

    monkeypatch.setattr(p4b._Capa, "__init__", espiar)
    o = p4b.Opciones(**base_4b["opciones"], mezcla={"prosa": 1, "llamadas": 1}, cuantizador="signed", secuencia=True, base_superkv=str(vieja))
    b = p4b.exportar(base_4b["hf"], tmp_path / "b", opciones=o, **base_4b["comunes"])

    nueva = tmp_path / "b" / "base_superkv"
    assert {f.name for f in nueva.iterdir()} == {f.name for f in vieja.iterdir()}
    for f in nueva.iterdir():  # los pesos no ocupan disco dos veces; lo demas es copia
        assert f.samefile(vieja / f.name) == (f.suffix == ".safetensors") and f.read_bytes() == (vieja / f.name).read_bytes()
    assert json.loads((tmp_path / "b" / "base_meta.json").read_text())["w4_quantizer"] == "signed"
    assert _escalas_w4(base_4b["bacodi"]).min() > 0 > _escalas_w4(b).min()

    # el Super-KV no se toca: entrada de atencion y factores, byte por byte como en la otra corrida
    antes, ahora = _tensores(base_4b["bacodi"]), _tensores(b)
    iguales = {n for n in antes if antes[n] == ahora[n]}
    assert {f"layers.3.attn.{n}" for n in ("w_q_kr_dkv", "w_uk_rot", "w_uv_rot", "q_norm.weight", "k_norm.weight")} | {"embed_tokens"} <= iguales
    assert not any(n.endswith(("w_qkvz", "w_ab", "out_proj", "o_proj", "w_gate_up", "down_proj")) for n in iguales)

    # lo que quedo en el archivo es lo que uso el alumno
    with BacodiFile(b) as f:
        for l in range(4):
            baj = _dequant(f, f"layers.{l}.mlp.down_proj")
            assert float((usados[l, "mlp.down_proj"] == baj).float().mean()) > 0.999
            if l < 3:
                q, z = usados[l, "linear_attn.in_proj_qkv"], usados[l, "linear_attn.in_proj_z"]
                assert float((torch.cat([q, z]) == _dequant(f, f"layers.{l}.gdn.w_qkvz")).float().mean()) > 0.999


def _dequant(f: BacodiFile, nombre: str) -> torch.Tensor:
    from codi_dev.soliton_exporter import repack_w4_p_to_canonical

    filas, n = f.get_entry(nombre).logical_shape()
    q, s = np.frombuffer(f.get_tensor_view(nombre), "u1").reshape(filas, n // 2), np.frombuffer(f.get_scale_view(nombre), "<f2").reshape(filas, n // 64)
    q, s = repack_w4_p_to_canonical(q, s)
    return quant.unpack_tensor(q.tobytes(), s.tobytes(), (filas, n), Dtype.W4_SYM_G64).float()


@pytest.fixture
def secuencia(base_4b):
    """Corre la secuencia: (modelo, objeto, hessianas que devuelve, las del modelo de 16 bits de una sola pasada)."""
    from codi_dev.hadamard import DEFAULT_SIGN_SEED, rotate_qwen35_model
    from tools.train.superkv import SUPERKV_HAD_BLOCKS, absorb_superkv
    from transformers import AutoModelForCausalLM, AutoTokenizer

    par = base_4b["bacodi"].parent / "base_superkv"
    ids, peso = p4b._mezclados([base_4b["comunes"]["datos_superkv"]], AutoTokenizer.from_pretrained(par), 12, {"prosa": 1, "llamadas": 1}, largo=256)

    def correr():
        m = AutoModelForCausalLM.from_pretrained(par, dtype=torch.bfloat16).eval()
        kv = absorb_superkv(m, par, DEFAULT_SIGN_SEED)
        rotate_qwen35_model(m, seed=DEFAULT_SIGN_SEED, **SUPERKV_HAD_BLOCKS)
        de_una = p4b._hessianas(copy.deepcopy(m).float(), ids, SUPERKV_HAD_BLOCKS, "cpu", peso)
        with torch.no_grad():
            s = p4b._Secuencia(m, ids, peso, SUPERKV_HAD_BLOCKS, kv, p4b.Opciones(**base_4b["opciones"]), "cpu")
            H = s.hessianas()
        assert H.keys() == de_una.keys() and all(p.dtype == torch.bfloat16 for p in m.parameters())
        return m, s, H, de_una

    return correr


def test_4b_secuencia_sin_cuantizar_es_el_modelo(secuencia, monkeypatch):
    """Si nada se redondea, capa por capa da las mismas entradas que el modelo entero y no hay nada que corregir."""
    monkeypatch.setattr(p4b._Secuencia, "_motor", lambda self, W, H, bits: W)
    originales, corregido = [], p4b._corregido

    def anotar(W, S, B):
        V = corregido(W, S, B)
        originales.append(float((V - W).norm() / W.norm()))
        return V

    monkeypatch.setattr(p4b, "_corregido", anotar)
    _, _, H, de_una = secuencia()
    for n, h in H.items():
        if n.endswith(("in_proj_qkv", "q_proj", "gate_proj")):  # las otras dos pesan cada token por el estado al que se suman
            x = de_una[n] / de_una[n].diagonal().mean()
            assert float((h - x).norm() / x.norm()) < 0.005, n
    assert len(originales) == 3 * 4 + 3 and max(originales) < 0.03  # los estados se guardan en 16 bits: el 0 exacto no se llega a ver


def test_4b_secuencia_corrige_lo_que_arrastra(secuencia, monkeypatch):
    """Con la correccion, el estado que sale de la ultima capa queda mas cerca del de 16 bits que sin ella."""

    def error() -> float:
        _, s, _, _ = secuencia()
        return sum(float((a.float() - x.float())[p > 0].norm()) for a, x, (_, p) in zip(s.alumno, s.maestro, s.lotes))

    con = error()
    monkeypatch.setattr(p4b, "_corregido", lambda W, S, B: W)
    assert con < 0.8 * error()


def test_4b_base_superkv_de_otro_modelo(base_4b, tmp_path):
    from safetensors.torch import load_file, save_file

    base = base_4b["bacodi"].parent / "base_superkv"
    p4b.comprobar_superkv(base, base_4b["hf"], pasos=1)
    with pytest.raises(ValueError, match="usar pasos=1"):
        p4b.comprobar_superkv(base, base_4b["hf"], pasos=650)
    with pytest.raises(ValueError, match="falta superkv.safetensors, recuperacion.json"):
        p4b.comprobar_superkv(base_4b["hf"], base_4b["hf"], pasos=1)
    otro = tmp_path / "otro"
    otro.mkdir()
    t = load_file(base_4b["hf"] / "model.safetensors")
    # el checkpoint oficial trae las normas de la GDN en FP32 y la base queda en BF16: es el mismo modelo
    normas = [n for n in t if n.endswith("linear_attn.norm.weight")]
    save_file({**t, **{n: t[n].float() * (1 + 2**-12) for n in normas}}, otro / "model.safetensors")
    assert normas and not torch.equal(load_file(otro / "model.safetensors")[normas[0]], t[normas[0]].float())
    p4b.comprobar_superkv(base, otro, pasos=1)
    cual = next(n for n in t if n.endswith("layers.2.mlp.up_proj.weight"))
    t[cual][0, 0] += 1
    save_file(t, otro / "model.safetensors")
    with pytest.raises(ValueError, match=r"no coinciden 1 tensores \(.*layers\.2\.mlp\.up_proj\.weight"):
        p4b.comprobar_superkv(base, otro, pasos=1)
    o = p4b.Opciones(**{**base_4b["opciones"], "tokens_atomicos": True}, base_superkv=str(base))
    with pytest.raises(ValueError, match="tokens_atomicos"):
        p4b.exportar(base_4b["hf"], tmp_path / "x", opciones=o, **base_4b["comunes"])


def test_opciones_que_no_van_juntas(base_4b, tmp_path, monkeypatch):
    for k in ({"secuencia": True}, {"mezcla": {"prosa": 1}}, {"calibracion": ("x",)}):
        with pytest.raises(ValueError, match="textos_hessiana mayor que 0"):
            p4b.exportar(base_4b["hf"], tmp_path / "x", opciones=p4b.Opciones(origen_no_oficial=True, textos_hessiana=0, **k), **base_4b["comunes"])
    monkeypatch.delattr(quant, "W4_QUANTIZERS", raising=False)
    exigir_cuantizador("max")
    with pytest.raises(ValueError, match="solo tiene max"):
        exigir_cuantizador("signed")


@con_signed
def test_18gb_mezcla_y_cuantizador(chico, opciones, tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(p18, "mascara_respuesta", lambda ids, _tok: torch.ones(ids.shape, dtype=torch.bool))
    monkeypatch.setattr(p18, "repartir", lambda m, _o, _kl: ({f"{l}.{s}": 4 for l in range(m.n) for s in p18.SITIOS}, {"bytes_estimado": 0, "subidas_a_8_bits": []}))
    datos, tok = _mezcla(tmp_path / "m.jsonl"), AutoTokenizer.from_pretrained(chico)
    o = {**opciones, "calibracion": (datos,), "mezcla": {"prosa": 3, "llamadas": 1}, "muestras": 12, "largo": 32, "largo_ajuste": 32, "capas": 2}
    assert torch.equal(p18._ids(p18.Opciones(**o), tok), torch.from_numpy(filas_de_mezcla([datos], o["mezcla"], tok, 12, 32)).long())
    perdida = {}
    for c in ("max", "signed"):
        r = p18.exportar(chico, tmp_path / f"{c}.bacodi", opciones=p18.Opciones(**o, cuantizador=c), tokenizer=tok)
        perdida[c] = sum(r["perdida_hessiana"].values())
        assert (_escalas_w4(tmp_path / f"{c}.bacodi").min() < 0) == (c == "signed") and np.isfinite(r["kl_apartadas"])
    assert perdida["signed"] < 0.9 * perdida["max"]
