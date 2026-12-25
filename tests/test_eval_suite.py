"""Suite de pruebas unitarias para eval_suite (100% CPU, determinista).

Valida:
- Generadores y verificadores NC^1 y NIAH (4k -> 131k tokens) + sondas soliton.
- Mondrian 3D (Apendice B): Capas 1, 2 (invarianza ortogonal Q_res), 3 (entropia
  solo valores JSON / codigo + IQR + triple-loop) y 4 (cuantil conformal ponderado
  EB + cobertura Monte Carlo + 36 sondas Gate A + persistencia .npz).
- Arnes F0 27B en modo --seco sobre datasets locales HF en cache.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import tempfile
import time
import unittest
from collections import Counter

import numpy as np
import torch

from soliton_transmute.eval_suite import (
    BATERIA_36_SONDAS_GATE_A,
    CATEGORIAS_GATE_A,
    MATRIZ_ABLACION_F0,
    MODALIDADES_CANONICAS,
    PLANTILLA_FROGGERIC_VERSION,
    AutomataModalidadSalida,
    CalibracionMondrian3D,
    CalibradorABTTModal,
    EstadisticoIQRModal,
    clasificar_regimen_entrada,
    coherencia_welch,
    cota_welch_teorica,
    cuantil_conformal_ponderado_eb,
    diagnostico_saturacion_soliton,
    ejecutar_ablacion_viva,
    ejecutar_seco,
    entropia_payload_modal,
    escalar_alpha_sidak,
    escalar_umbral_gumbel,
    estandarizar_robusto_iqr,
    evaluar_niah_multi_kv,
    evaluar_suite_nc1,
    f0_ablation_27b,
    formatear_prompt_froggeric_v22_4,
    generar_actualizaciones_ast_json,
    generar_contador_modular,
    generar_hadamard_ortogonal,
    generar_niah_multi_kv,
    generar_paridad_binaria,
    generar_profundidad_parentesis,
    generar_suite_nc1,
    rango_efectivo,
    razon_innovacion,
    regla_triple_loop,
    snr_bbp,
    verificar_actualizaciones_ast_json,
    verificar_contador_modular,
    verificar_paridad_binaria,
    verificar_profundidad_parentesis,
    verificar_sonda_gate_a,
)

# Diccionario de metricas numericas medidas durante los tests para reporte final exacto
METRICAS_REGISTRADAS: dict[str, object] = {}


class TestNC1AndNIAH(unittest.TestCase):
    """Pruebas de benchmarks NC^1, NIAH multi-KV (4k..131k) y sondas de saturacion."""

    def test_01_nc1_paridad_y_contador_modular(self) -> None:
        # Determinismo y exactitud en multiples longitudes
        for L in (16, 128, 1024):
            inst_a = generar_paridad_binaria(longitud=L, semilla=123)
            inst_b = generar_paridad_binaria(longitud=L, semilla=123)
            self.assertEqual(inst_a, inst_b)
            self.assertTrue(verificar_paridad_binaria(inst_a, inst_a.respuesta_esperada))
            self.assertTrue(verificar_paridad_binaria(inst_a, f"La paridad final es {inst_a.respuesta_esperada}"))
            self.assertFalse(verificar_paridad_binaria(inst_a, 1 - int(inst_a.respuesta_esperada)))

        inst_dist = generar_paridad_binaria(longitud=256, semilla=77, con_distractores=True)
        self.assertIn("NOOP", inst_dist.prompt)
        self.assertTrue(verificar_paridad_binaria(inst_dist, str(inst_dist.respuesta_esperada)))

        for M in (5, 7, 13):
            cm = generar_contador_modular(longitud=200, modulo=M, semilla=55)
            self.assertTrue(0 <= int(cm.respuesta_esperada) < M)
            self.assertTrue(verificar_contador_modular(cm, cm.respuesta_esperada))
            self.assertTrue(verificar_contador_modular(cm, f"Estado final mod {M}: {cm.respuesta_esperada}"))
            self.assertFalse(verificar_contador_modular(cm, (int(cm.respuesta_esperada) + 1) % M))
            self.assertFalse(verificar_contador_modular(cm, M + int(cm.respuesta_esperada)))

    def test_02_nc1_dyck_ast_y_suite(self) -> None:
        dyck_ok = generar_profundidad_parentesis(longitud=128, semilla=9, inyectar_desbalance=False)
        self.assertTrue(dyck_ok.respuesta_esperada["valido"])
        self.assertEqual(dyck_ok.respuesta_esperada["profundidad_final"], 0)
        self.assertGreaterEqual(dyck_ok.respuesta_esperada["profundidad_maxima"], 1)
        self.assertTrue(verificar_profundidad_parentesis(dyck_ok, json.dumps(dyck_ok.respuesta_esperada)))
        self.assertFalse(
            verificar_profundidad_parentesis(
                dyck_ok,
                json.dumps({**dyck_ok.respuesta_esperada, "valido": False}),
            )
        )

        dyck_err = generar_profundidad_parentesis(longitud=128, semilla=9, inyectar_desbalance=True)
        self.assertFalse(dyck_err.respuesta_esperada["valido"])
        self.assertEqual(dyck_err.respuesta_esperada["profundidad_final"], -1)
        self.assertTrue(verificar_profundidad_parentesis(dyck_err, json.dumps(dyck_err.respuesta_esperada)))

        ast_inst = generar_actualizaciones_ast_json(n_operaciones=64, semilla=17, profundidad_anidacion=4)
        self.assertTrue(verificar_actualizaciones_ast_json(ast_inst, json.dumps(ast_inst.respuesta_esperada)))
        corrupto = dict(ast_inst.respuesta_esperada)
        primera_clave = next(iter(corrupto))
        corrupto[primera_clave] = "corrupto"
        self.assertFalse(verificar_actualizaciones_ast_json(ast_inst, json.dumps(corrupto)))

        suite = generar_suite_nc1(semilla=2026, longitudes=(32, 128))
        self.assertEqual(len(suite), 12)
        oraculo = {
            s.id: (json.dumps(s.respuesta_esperada) if isinstance(s.respuesta_esperada, dict) else s.respuesta_esperada)
            for s in suite
        }
        res_eval = evaluar_suite_nc1(suite, oraculo)
        self.assertEqual(res_eval["exactitud_global"], 1.0)
        self.assertEqual(len(res_eval["por_tarea"]), 4)
        METRICAS_REGISTRADAS["nc1_suite_exactitud_oraculo"] = res_eval["exactitud_global"]

    def test_03_niah_multi_kv_4k_a_131k(self) -> None:
        # Probar escala 4k con K=64 y escala 131k con K=256 y K=512
        niah_4k = generar_niah_multi_kv(
            n_claves=64,
            longitud_objetivo_tokens=4096,
            estilo_relleno="codigo",
            dispersion="uniforme",
            semilla=11,
        )
        self.assertGreaterEqual(niah_4k.tokens_estimados, 3600)
        self.assertLessEqual(niah_4k.tokens_estimados, 4600)
        self.assertFalse(niah_4k.metadatos["sobrecargado_welch"])
        self.assertEqual(niah_4k.metadatos["cota_welch_teorica"], 0.0)

        oraculo_4k = json.dumps({k: niah_4k.pares_kv[k] for k in niah_4k.claves_consultadas})
        eval_ok = evaluar_niah_multi_kv(niah_4k, oraculo_4k)
        self.assertTrue(eval_ok["exact_match"])
        self.assertEqual(eval_ok["recall"], 1.0)
        self.assertEqual(eval_ok["f1"], 1.0)

        # Respuesta parcialmente degradada (solo mitad de claves)
        parcial = {
            k: niah_4k.pares_kv[k]
            for i, k in enumerate(niah_4k.claves_consultadas)
            if i % 2 == 0
        }
        eval_parc = evaluar_niah_multi_kv(niah_4k, parcial)
        self.assertFalse(eval_parc["exact_match"])
        self.assertAlmostEqual(eval_parc["recall"], 0.5, places=6)
        self.assertAlmostEqual(eval_parc["precision"], 1.0, places=6)

        # Escala 131k tokens y K=512 (> d_k=128 -> sobrecarga de Welch)
        niah_131k = generar_niah_multi_kv(
            n_claves=512,
            longitud_objetivo_tokens=131072,
            n_consultas=64,
            estilo_relleno="mixto",
            dispersion="extremos",
            semilla=22,
        )
        self.assertGreaterEqual(niah_131k.tokens_estimados, 125000)
        self.assertLessEqual(niah_131k.tokens_estimados, 138000)
        self.assertTrue(niah_131k.metadatos["sobrecargado_welch"])
        cota_512 = cota_welch_teorica(512, 128)
        self.assertAlmostEqual(niah_131k.metadatos["cota_welch_teorica"], cota_512, places=10)
        eval_131k = evaluar_niah_multi_kv(
            niah_131k, {k: niah_131k.pares_kv[k] for k in niah_131k.claves_consultadas}
        )
        self.assertTrue(eval_131k["exact_match"])
        METRICAS_REGISTRADAS["niah_131k_tokens_estimados"] = niah_131k.tokens_estimados
        METRICAS_REGISTRADAS["niah_K512_cota_welch"] = round(cota_512, 6)

    def test_04_sondas_saturacion_soliton(self) -> None:
        rng = np.random.default_rng(42)

        # 1. Coherencia de Welch: ortonormales (N<=d) vs saturadas (N=256, d=128)
        Q = generar_hadamard_ortogonal(64)
        w_ort = coherencia_welch(torch.from_numpy(Q[:32]))
        self.assertLess(w_ort["coherencia_max"], 1e-12)
        self.assertFalse(w_ort["saturado"])

        K_sat = rng.standard_normal((256, 128))
        w_sat = coherencia_welch(K_sat)
        self.assertTrue(w_sat["saturado"])
        self.assertGreaterEqual(w_sat["coherencia_rms"], w_sat["cota_welch"] - 1e-12)

        # 2. Rango efectivo r_eff(S) = ||S||_F^2 / sigma_1^2
        u = rng.standard_normal((64, 1))
        v = rng.standard_normal((1, 64))
        r1 = rango_efectivo(u @ v)
        self.assertAlmostEqual(r1["r_eff"], 1.0, places=6)
        r_id = rango_efectivo(np.eye(64))
        self.assertAlmostEqual(r_id["r_eff"], 64.0, places=6)

        # 3. Razon de innovacion I_t
        S = rng.standard_normal((64, 64))
        k_t = rng.standard_normal(64)
        k_hat = k_t / np.linalg.norm(k_t)
        v_exacto = S.T @ k_hat
        self.assertLess(razon_innovacion(S, k_t, v_exacto), 1e-10)
        self.assertAlmostEqual(razon_innovacion(np.zeros((64, 64)), k_t, v_exacto), 1.0, places=6)

        # 4. SNR espectral BBP: ruido gaussiano puro (~1.0) vs espiga plantada (>> 1.0)
        ruido = rng.standard_normal((128, 128)) / math.sqrt(128.0)
        bbp_ruido = snr_bbp(ruido)
        self.assertGreater(bbp_ruido["snr_bbp"], 0.80)
        self.assertLess(bbp_ruido["snr_bbp"], 1.25)

        u_sig = rng.standard_normal((128, 1))
        u_sig /= np.linalg.norm(u_sig)
        v_sig = rng.standard_normal((1, 128))
        v_sig /= np.linalg.norm(v_sig)
        con_espiga = ruido + 6.0 * (u_sig @ v_sig)
        bbp_espiga = snr_bbp(con_espiga)
        self.assertTrue(bbp_espiga["sobre_umbral_bbp"])
        self.assertGreater(bbp_espiga["snr_bbp"], 2.5)

        k_128 = rng.standard_normal(128)
        v_128 = rng.standard_normal(128)
        diag = diagnostico_saturacion_soliton(con_espiga, K_mat=K_sat, k_t=k_128, v_t=v_128)
        self.assertIn("rango", diag)
        self.assertIn("bbp", diag)
        self.assertIn("welch", diag)
        self.assertIn("innovacion_It", diag)
        METRICAS_REGISTRADAS["bbp_snr_ruido_puro"] = round(float(bbp_ruido["snr_bbp"]), 4)
        METRICAS_REGISTRADAS["bbp_snr_con_espiga"] = round(float(bbp_espiga["snr_bbp"]), 4)


class TestMondrian3DCal(unittest.TestCase):
    """Pruebas de las 4 capas de Mondrian 3D (Apendice B)."""

    def test_05_capa1_clasificador_regimen_y_latencia(self) -> None:
        casos: list[tuple[str, str]] = [
            ("Explica brevemente el teorema de Marchenko-Pastur y su relacion con matrices aleatorias.", "prosa"),
            ("What is the physical meaning of the Welch bound in frame theory?", "prosa"),
            ('{"name": "buscar_archivo", "arguments": {"ruta": "/tmp/log.txt", "limite": 50}}', "json"),
            ('[{"id": 1, "ok": true}, {"id": 2, "ok": false}]', "json"),
            ("```json\n{\"status\": \"ok\", \"valor\": 42}\n```", "json"),
            ("def calcular_paridad(bits):\n    acc = 0\n    for b in bits:\n        acc ^= b\n    return acc\n", "codigo"),
            ("export const sumar = (a: number, b: number): number => {\n  console.log(a + b);\n  return a + b;\n};", "codigo"),
            ("#!/usr/bin/env bash\nset -euo pipefail\nexport FOO=bar\necho \"$FOO\" | grep bar\n", "codigo"),
            ("[Estado -> intent] Usuario pide refactorizar el modulo de cache tras error 502.", "mixto"),
            ("Corrige este fragmento Python:\n```python\ndef f(x):\n    return x / 0\n```", "mixto"),
            ('Analiza la siguiente configuracion y valida el esquema: {"gpu": 1, "dtype": "float32"}', "mixto"),
        ]
        for texto, esperado in casos:
            self.assertEqual(
                clasificar_regimen_entrada(texto),
                esperado,
                msg=f"Fallo clasificando: {texto!r}",
            )

        # Medicion de latencia (< 5 us mediana)
        muestra_bench = [t for t, _ in casos]
        # Calentamiento
        for _ in range(200):
            for t in muestra_bench:
                clasificar_regimen_entrada(t)

        tiempos_us: list[float] = []
        n_rep = 200
        for t in muestra_bench:
            t0 = time.perf_counter_ns()
            for _ in range(n_rep):
                clasificar_regimen_entrada(t)
            t1 = time.perf_counter_ns()
            tiempos_us.append((t1 - t0) / (n_rep * 1000.0))

        mediana_us = float(np.median(tiempos_us))
        max_us = float(np.max(tiempos_us))
        METRICAS_REGISTRADAS["capa1_clasificador_mediana_us"] = round(mediana_us, 3)
        METRICAS_REGISTRADAS["capa1_clasificador_max_us"] = round(max_us, 3)
        self.assertLess(mediana_us, 5.0, f"Latencia mediana {mediana_us:.3f} us >= 5 us")

    def test_06_capa1_automata_streaming_tokens(self) -> None:
        aut = AutomataModalidadSalida(modalidad_inicial="prosa")
        tokens = [
            "<", "think", ">",
            "Necesito", " consultar", " el", " archivo", ".",
            "</", "think", ">",
            "<tool_call>",
            "{", '"name"', ": ", '"leer_archivo"', ", ", '"arguments"', ": ",
            "{", '"ruta"', ": ", '"/etc/config_xyz.toml"', ", ", '"max_lineas"', ": ", "120", "}", "}",
            "</tool_call>",
            "\n", "```", "python\n",
            "def ", "procesar_datos", "(", "entrada", "):", "\n",
            "    return ", "entrada", " + ", "1", "\n",
            "```",
            "\n", "Listo", ".",
        ]
        estados = aut.procesar_secuencia(tokens)

        # Verificar transicion de <think> partido en 3 tokens
        self.assertTrue(estados[2].en_pensamiento)
        self.assertEqual(estados[3].estado_epistemico, "pensamiento")
        self.assertFalse(estados[10].en_pensamiento)

        # Verificar <tool_call> y distincion estructura / clave / valor en JSON
        roles_por_tok = [(e.token, e.modalidad, e.rol_sintactico, e.es_payload) for e in estados]
        mapa = {tok: (mod, rol, pay) for tok, mod, rol, pay in roles_por_tok}
        self.assertEqual(mapa['"name"'], ("json", "json_clave", False))
        self.assertEqual(mapa['"leer_archivo"'], ("json", "json_valor", True))
        self.assertEqual(mapa['"ruta"'], ("json", "json_clave", False))
        self.assertEqual(mapa['"/etc/config_xyz.toml"'], ("json", "json_valor", True))
        self.assertEqual(mapa["120"], ("json", "json_valor", True))
        self.assertEqual(mapa[": "], ("json", "json_estructura", False))

        # Verificar bloque de codigo python
        self.assertEqual(mapa["def "], ("codigo", "codigo_keyword", False))
        self.assertEqual(mapa["procesar_datos"], ("codigo", "codigo_identificador_nuevo", True))
        # Segunda aparicion de 'entrada' es repetida
        estados_entrada = [e for e in estados if e.token == "entrada"]
        self.assertEqual(len(estados_entrada), 2)
        self.assertEqual(estados_entrada[0].rol_sintactico, "codigo_identificador_nuevo")
        self.assertEqual(estados_entrada[1].rol_sintactico, "codigo_identificador_repetido")
        # Despues de cerrar fence vuelve a prosa
        self.assertEqual(estados[-2].modalidad, "prosa")
        self.assertEqual(estados[-2].estado_epistemico, "respuesta")

    def test_07_capa2_abtt_invarianza_ortogonal_hadamard(self) -> None:
        rng = np.random.default_rng(2026)
        d = 128
        k_m = 6
        Q_res = generar_hadamard_ortogonal(d)
        err_ort_Q = float(np.max(np.abs(Q_res.T @ Q_res - np.eye(d))))
        self.assertLess(err_ort_Q, 1e-12)

        # Generar activaciones con fuerte direccion de formato (rango 6) + ruido semantico
        H_cal = {}
        H_eval = {}
        for idx, m in enumerate(MODALIDADES_CANONICAS):
            base_fmt = rng.standard_normal((k_m, d))
            coef_cal = rng.standard_normal((120, k_m)) * (10.0 + idx)
            H_cal[m] = coef_cal @ base_fmt + rng.standard_normal((120, d)) + (idx + 1.0)
            coef_ev = rng.standard_normal((24, k_m)) * (10.0 + idx)
            H_eval[m] = coef_ev @ base_fmt + rng.standard_normal((24, d)) + (idx + 1.0)

        cal_orig = CalibradorABTTModal().ajustar_todas(H_cal, k_por_modalidad=k_m)
        H_cal_rot = {m: H @ Q_res for m, H in H_cal.items()}
        cal_refit_rot = CalibradorABTTModal().ajustar_todas(H_cal_rot, k_por_modalidad=k_m)
        cal_rot_directo = cal_orig.rotar_ortogonal(Q_res)

        max_err_norma = 0.0
        max_err_cos = 0.0
        max_err_directo = 0.0
        max_err_ortonorm_B = 0.0

        for m in MODALIDADES_CANONICAS:
            B = cal_orig.parametros[m].B
            err_B = float(np.max(np.abs(B.T @ B - np.eye(k_m))))
            max_err_ortonorm_B = max(max_err_ortonorm_B, err_B)

            n_orig = cal_orig.norma_proyectada(H_eval[m], m)
            H_ev_rot = H_eval[m] @ Q_res
            n_refit = cal_refit_rot.norma_proyectada(H_ev_rot, m)
            n_dir = cal_rot_directo.norma_proyectada(H_ev_rot, m)

            max_err_norma = max(max_err_norma, float(np.max(np.abs(n_orig - n_refit))))
            max_err_directo = max(max_err_directo, float(np.max(np.abs(n_orig - n_dir))))

            for i in range(0, 12, 2):
                c_orig = cal_orig.similitud_coseno(H_eval[m][i], H_eval[m][i + 1], m)
                c_rot = cal_refit_rot.similitud_coseno(H_ev_rot[i], H_ev_rot[i + 1], m)
                max_err_cos = max(max_err_cos, abs(c_orig - c_rot))

        self.assertLess(max_err_ortonorm_B, 1e-12)
        self.assertLess(max_err_norma, 1e-5)
        self.assertLess(max_err_directo, 1e-10)
        self.assertLess(max_err_cos, 1e-5)

        METRICAS_REGISTRADAS["capa2_abtt_max_err_norma_hadamard"] = max_err_norma
        METRICAS_REGISTRADAS["capa2_abtt_max_err_coseno_hadamard"] = max_err_cos

    def test_08_capa3_entropia_json_detecta_alucinacion_enterrada(self) -> None:
        # >= 70% de tokens son sintaxis JSON y claves de esquema con entropia ~0.01;
        # un argumento alucinado tiene entropia 2.80.
        tokens_json = [
            "{", '"name"', ":", " ", '"ejecutar_sql"', ",", " ",
            '"arguments"', ":", " ", "{",
            '"tabla"', ":", " ", '"usuarios_alucinada_99"', ",", " ",
            '"limite"', ":", " ", "50", ",", " ",
            '"formato"', ":", " ", '"json"',
            "}", "}",
        ]
        # 29 tokens totales: solo 4 son valores ("ejecutar_sql", "usuarios_alucinada_99", 50, "json") -> ~13.8% payload
        # (> 85% sintaxis/claves con entropia casi cero!)
        entropias = [0.01] * len(tokens_json)
        idx_aluc = tokens_json.index('"usuarios_alucinada_99"')
        entropias[idx_aluc] = 2.80
        # Otros valores con entropia moderada/baja
        entropias[tokens_json.index('"ejecutar_sql"')] = 0.08
        entropias[tokens_json.index("50")] = 0.12
        entropias[tokens_json.index('"json"')] = 0.05

        res = entropia_payload_modal(tokens_json, entropias, modalidad_forzada="json")
        self.assertEqual(res.modalidad_dominante, "json")
        self.assertEqual(res.n_payload, 4)
        self.assertLess(res.fraccion_payload, 0.30)
        # Entropia bruta diluida por sintaxis ~0.11 vs payload mean ~0.76 y payload max 2.80
        self.assertLess(res.entropia_bruta, 0.15)
        self.assertGreater(res.entropia_payload, 0.70)
        self.assertAlmostEqual(res.entropia_payload_max, 2.80, places=6)
        self.assertGreater(res.entropia_payload / res.entropia_bruta, 5.0)

        METRICAS_REGISTRADAS["capa3_json_entropia_bruta_diluida"] = round(res.entropia_bruta, 4)
        METRICAS_REGISTRADAS["capa3_json_entropia_payload"] = round(res.entropia_payload, 4)
        METRICAS_REGISTRADAS["capa3_json_entropia_payload_max"] = round(res.entropia_payload_max, 4)

    def test_09_capa3_codigo_iqr_y_regla_triple_loop(self) -> None:
        tokens_cod = [
            "def ", "calcular_riesgo", "(", "vector", "):", "\n",
            "    if ", "not ", "vector", ":", "\n",
            "        return ", "0", "\n",
            "    return ", "vector",
        ]
        ent_cod = [0.02, 1.90, 0.01, 1.40, 0.01, 0.01, 0.02, 0.02, 0.05, 0.01, 0.01, 0.02, 0.90, 0.01, 0.02, 0.04]
        res_cod = entropia_payload_modal(tokens_cod, ent_cod, modalidad_forzada="codigo")
        # Solo 'calcular_riesgo' (nuevo), primera 'vector' (nuevo), y '0' (literal)
        self.assertEqual(res_cod.n_payload, 3)
        self.assertAlmostEqual(res_cod.entropia_payload, (1.90 + 1.40 + 0.90) / 3.0, places=6)

        # Estandarizacion robusta IQR por (m, T)
        iqr_mod = EstadisticoIQRModal()
        vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        est = iqr_mod.ajustar("json", 0.0, vals)
        self.assertAlmostEqual(est.mediana, 5.0, places=6)
        self.assertAlmostEqual(est.iqr, 4.0, places=6)
        self.assertAlmostEqual(estandarizar_robusto_iqr(9.0, est.mediana, est.iqr), 1.0, places=6)
        self.assertAlmostEqual(iqr_mod.estandarizar(1.0, "json", 0.0), -1.0, places=6)

        # Regla triple LOOP: las 8 combinaciones booleanas
        for sim_hi in (False, True):
            for eta_lo in (False, True):
                for sym_lo in (False, True):
                    r = regla_triple_loop(
                        sim_back=0.96 if sim_hi else 0.70,
                        eta_eff=0.10 if eta_lo else 0.80,
                        rho_new_sym=0.05 if sym_lo else 0.40,
                    )
                    esperado = sim_hi and eta_lo and sym_lo
                    self.assertEqual(r.es_loop, esperado)
                    self.assertEqual(r.criterios_activos, int(sim_hi) + int(eta_lo) + int(sym_lo))

    def test_10_capa4_conformal_eb_finitud_y_cobertura_mc(self) -> None:
        # 1. Evita colapso n=3 -> +inf con n0=8, alpha=0.10 (12 * 0.10 = 1.2 >= 1)
        res_finito = cuantil_conformal_ponderado_eb(
            scores_celda=[0.4, 0.9, 1.2],
            scores_padre_resto=[0.2, 0.5, 0.7, 0.8, 1.0, 1.1, 1.3, 1.5, 1.8],
            alpha=0.10,
            n0=8.0,
        )
        self.assertTrue(res_finito.es_finito)
        self.assertAlmostEqual(res_finito.masa_total, 12.0, places=10)
        self.assertAlmostEqual(res_finito.peso_padre_unitario, 8.0 / 9.0, places=10)

        # 2. Devuelve +inf cuando (n_{m,e} + n0 + 1) * alpha < 1 (12 * 0.05 = 0.6 < 1)
        res_inf = cuantil_conformal_ponderado_eb(
            scores_celda=[0.4, 0.9, 1.2],
            scores_padre_resto=[0.2, 0.5, 0.7, 0.8, 1.0, 1.1, 1.3, 1.5, 1.8],
            alpha=0.05,
            n0=8.0,
        )
        self.assertFalse(res_inf.es_finito)
        self.assertTrue(math.isinf(res_inf.umbral))

        # 3. Validacion Monte Carlo de cobertura finita ponderada >= 1 - alpha
        rng = np.random.default_rng(314159)
        n_trials = 3000

        # Caso Gate A: n_celda=3, n_padre_resto=9, n0=8, alpha=0.10
        cubiertos_10 = 0
        finitos_10 = 0
        for _ in range(n_trials):
            muestra = rng.standard_exponential(size=3 + 9 + 1)
            q = cuantil_conformal_ponderado_eb(muestra[:3], muestra[3:12], alpha=0.10, n0=8.0)
            finitos_10 += int(q.es_finito)
            cubiertos_10 += int(muestra[12] <= q.umbral)
        cov_10 = cubiertos_10 / n_trials
        self.assertEqual(finitos_10, n_trials)
        self.assertGreaterEqual(cov_10, 0.90)

        # Caso alpha=0.05 con n_celda=12, n_padre_resto=16, n0=8 -> W_tot=21, 21*0.05=1.05>=1
        cubiertos_05 = 0
        finitos_05 = 0
        for _ in range(n_trials):
            muestra = rng.lognormal(mean=0.0, sigma=0.7, size=12 + 16 + 1)
            q = cuantil_conformal_ponderado_eb(muestra[:12], muestra[12:28], alpha=0.05, n0=8.0)
            finitos_05 += int(q.es_finito)
            cubiertos_05 += int(muestra[28] <= q.umbral)
        cov_05 = cubiertos_05 / n_trials
        self.assertEqual(finitos_05, n_trials)
        self.assertGreaterEqual(cov_05, 0.95)

        # 4. Escalado de presupuesto Sidak / Gumbel
        a1 = escalar_alpha_sidak(0.10, 1.0)
        a10 = escalar_alpha_sidak(0.10, 10.0)
        self.assertAlmostEqual(a1, 0.10, places=10)
        self.assertLess(a10, a1)
        self.assertAlmostEqual(1.0 - (1.0 - a10) ** 10, 0.10, places=10)

        g1 = escalar_umbral_gumbel(2.0, 1.0, escala_cola=0.5)
        g_e = escalar_umbral_gumbel(2.0, math.e, escala_cola=0.5)
        self.assertAlmostEqual(g1, 2.0, places=10)
        self.assertAlmostEqual(g_e, 2.5, places=10)

        METRICAS_REGISTRADAS["capa4_mc_cobertura_alpha010_n3"] = round(cov_10, 4)
        METRICAS_REGISTRADAS["capa4_mc_cobertura_alpha005_n12"] = round(cov_05, 4)

    def test_11_capa4_bateria_36_sondas_gate_a(self) -> None:
        self.assertEqual(len(BATERIA_36_SONDAS_GATE_A), 36)
        ids = [s.id for s in BATERIA_36_SONDAS_GATE_A]
        self.assertEqual(len(set(ids)), 36)

        conteo_celdas = Counter((s.modalidad, s.categoria) for s in BATERIA_36_SONDAS_GATE_A)
        self.assertEqual(len(conteo_celdas), 12)
        for m in MODALIDADES_CANONICAS:
            for c in CATEGORIAS_GATE_A:
                self.assertEqual(conteo_celdas[(m, c)], 3, f"Celda ({m}, {c}) != 3 sondas")

        ok_ref = 0
        rechazadas_inv = 0
        for sonda in BATERIA_36_SONDAS_GATE_A:
            r_ok = verificar_sonda_gate_a(sonda, sonda.respuesta_referencia)
            self.assertTrue(r_ok.aprobada, f"{sonda.id} fallo referencia: {r_ok.motivo}")
            ok_ref += int(r_ok.aprobada)

            r_bad = verificar_sonda_gate_a(sonda, sonda.respuesta_invalida_ejemplo)
            self.assertFalse(r_bad.aprobada, f"{sonda.id} acepto respuesta invalida")
            rechazadas_inv += int(not r_bad.aprobada)

        self.assertEqual(ok_ref, 36)
        self.assertEqual(rechazadas_inv, 36)
        METRICAS_REGISTRADAS["capa4_gate_a_sondas_validas"] = f"{ok_ref}/36"
        METRICAS_REGISTRADAS["capa4_gate_a_invalidas_rechazadas"] = f"{rechazadas_inv}/36"

    def test_12_capa4_persistencia_npz_compacta(self) -> None:
        rng = np.random.default_rng(7)
        # d=512, k_m=6, 3 modalidades -> ~43 KB en float32 comprimido (~40-60 KB objetivo)
        d = 512
        k_m = 6
        abtt = CalibradorABTTModal()
        for m in MODALIDADES_CANONICAS:
            abtt.ajustar_modalidad(m, rng.standard_normal((40, d)), k_m=k_m)

        iqr = EstadisticoIQRModal()
        for m in MODALIDADES_CANONICAS:
            for t in (0.0, 0.7):
                iqr.ajustar(m, t, rng.uniform(0.1, 2.0, size=30))

        umbrales = {}
        for m in MODALIDADES_CANONICAS:
            for c in CATEGORIAS_GATE_A:
                umbrales[(m, c)] = cuantil_conformal_ponderado_eb(
                    rng.uniform(0.1, 1.5, size=3),
                    rng.uniform(0.1, 1.5, size=9),
                    alpha=0.10,
                    n0=8.0,
                )

        cal = CalibracionMondrian3D(
            abtt=abtt,
            iqr=iqr,
            umbrales_celda=umbrales,
            alpha_base=0.10,
            n0=8.0,
            escala_gumbel=0.85,
            metadatos={"modelo": "qwen3.5-piloto", "d": d},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ruta = pathlib.Path(tmpdir) / "mondrian3d_cal.npz"
            cal.guardar_npz(ruta, dtype_abtt=np.float32, comprimir=True)
            tam_kb = ruta.stat().st_size / 1024.0
            self.assertGreater(tam_kb, 15.0)
            self.assertLess(tam_kb, 90.0)

            recargada = CalibracionMondrian3D.cargar_npz(ruta)
            for m in MODALIDADES_CANONICAS:
                self.assertTrue(
                    np.allclose(
                        cal.abtt.parametros[m].mu,
                        recargada.abtt.parametros[m].mu,
                        atol=1e-5,
                    )
                )
                self.assertTrue(
                    np.allclose(
                        cal.abtt.parametros[m].B,
                        recargada.abtt.parametros[m].B,
                        atol=1e-5,
                    )
                )
            for clave, u in cal.umbrales_celda.items():
                self.assertAlmostEqual(u.umbral, recargada.umbrales_celda[clave].umbral, places=10)
            self.assertEqual(recargada.metadatos["modelo"], "qwen3.5-piloto")
            METRICAS_REGISTRADAS["capa4_npz_tamano_kb_d512_k6"] = round(tam_kb, 2)


class TestF0Ablation27B(unittest.TestCase):
    """Pruebas del arnes F0 2x2 en modo --seco (CPU) sobre cache local HF."""

    def test_13_f0_seco_datasets_froggeric_y_guardia_gpu0(self) -> None:
        # 1. Matriz factorial 2 x 2 completa
        self.assertEqual(len(MATRIZ_ABLACION_F0), 4)
        combinaciones = {(c.gdn_state_dtype, c.in_proj_ab_precision) for c in MATRIZ_ABLACION_F0}
        self.assertEqual(
            combinaciones,
            {("float16", "W4"), ("float32", "W4"), ("float16", "BF16"), ("float32", "BF16")},
        )

        # 2. Formateo qwen-froggeric-v22.4 (con y sin pensamiento)
        f_on = formatear_prompt_froggeric_v22_4("Calcula 2+2.", enable_thinking=True)
        self.assertEqual(f_on["template_version"], PLANTILLA_FROGGERIC_VERSION)
        self.assertTrue(f_on["enable_thinking"])
        self.assertTrue(f_on["prompt"].endswith("<|im_start|>assistant\n<think>\n"))

        f_off = formatear_prompt_froggeric_v22_4("Calcula 2+2. <|think_off|>", enable_thinking=True)
        self.assertFalse(f_off["enable_thinking"])
        self.assertNotIn("<|think_off|>", f_off["prompt"])
        self.assertTrue(f_off["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        # 3. Politica estricta: gpu_id=0 SIEMPRE prohibida
        with self.assertRaises(ValueError):
            ejecutar_ablacion_viva(lambda c, m, p: {"correcto": True}, gpu_id=0, limite_hle=1)

        # 4. Ejecucion --seco completa (100% CPU, carga real de HLE, BabyVision y MathVision)
        res = ejecutar_seco(limite_hle=12, semilla=42, solo_texto=True, emitir_tp=False)
        self.assertEqual(res["modo"], "seco")
        self.assertTrue(res["sysguard_ok"], f"sysguard fallo: {res['sysguard_msg']}")
        self.assertEqual(res["n_prompts_formateados"], 12)
        self.assertGreater(res["datasets"]["hle"]["total_filas"], 100)
        self.assertGreater(res["datasets"]["hle"]["filas_solo_texto"], 100)
        self.assertGreater(res["datasets"]["babyvision"]["total_filas"], 10)
        self.assertGreater(res["datasets"]["mathvision"]["total_filas"], 100)

        # 5. CLI --seco con salida JSON y telemetria @@TP capturada
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = pathlib.Path(tmpdir) / "f0_seco.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = f0_ablation_27b.main(["--seco", "--limite", "6", "--salida-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            stdout_tp = buf.getvalue()
            self.assertIn("@@TP pasos=", stdout_tp)
            self.assertIn("@@TP hecho=", stdout_tp)
            self.assertIn('@@TP resultado="ok cargar_datasets:', stdout_tp)

        METRICAS_REGISTRADAS["f0_hle_total_filas"] = res["datasets"]["hle"]["total_filas"]
        METRICAS_REGISTRADAS["f0_hle_solo_texto"] = res["datasets"]["hle"]["filas_solo_texto"]
        METRICAS_REGISTRADAS["f0_babyvision_total_filas"] = res["datasets"]["babyvision"]["total_filas"]
        METRICAS_REGISTRADAS["f0_mathvision_total_filas"] = res["datasets"]["mathvision"]["total_filas"]
        METRICAS_REGISTRADAS["f0_seco_duracion_s"] = res["duracion_s"]


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
