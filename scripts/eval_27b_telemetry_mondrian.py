#!/usr/bin/env python3
"""Single-pass 64-layer GDN Saturation Telemetry + Real Mondrian 3D Calibration on GPU 1.

Streams all 64 layers of ``Qwen3.8-27B`` BF16 ONCE on GPU 1 (``< 5 GiB`` VRAM) under
``sysguard.CandadoGPU(gpu_id=args.gpu, ...)`` (never touching GPU 0):

1. **Stage 1 (``preparar``)**:
   - Builds 4 dense multi-KV NIAH prompts via ``generar_niah_multi_kv`` for
     ``K in [16, 64, 128, 256]``, tokenized to ``[4, T_sat]`` (``T_sat=2048``, ``256`` in ``--dry-run``).
   - Builds stratified Mondrian 3D prompts across the 4 modalities
     (``prosa``, ``json``, ``codigo``, ``mixto``): combines all 36 orthogonal probes from
     ``BATERIA_36_SONDAS_GATE_A`` + stratified real samples from ``calib_v3_27b.jsonl``
     so each modality has ``24`` sequences (``96`` total, ``T_m=128``; ``16`` x ``32`` in ``--dry-run``).

2. **Stage 2 (``saturacion_gdn_48capas``)**:
   - Streams layers ``l = 0..63`` ONCE, advancing both the NIAH batch ``[4, T_sat]`` and the
     Mondrian batch ``[96, T_m]`` (in microbatches of 16 to keep peak VRAM ``< 4 GiB``).
   - At every ``linear_attention`` layer (48 GDN layers), captures the exact FP32 recurrent
     state ``S_T`` (``[4, H_v, d_k, d_v]``) via ``inverse_free_bbp_wy_chunk_rule`` and
     computes exact GPU spectral telemetry across all ``H_v`` heads for ``K=16,64,128,256``:
       * ``r_eff = ||S||_F^2 / sigma_1^2`` & entropic effective rank
       * ``SNR_BBP = sigma_1 / sigma_bbp`` (exact Gavish-Donoho Marchenko-Pastur edge)
       * singular spectrum landmarks ``sigma_1, sigma_8, sigma_32, sigma_64, sigma_96``
       * exact pre-update innovation ratio ``I_t = ||v_t - (alpha_t S_{t-1})^T k_t||_2 / ||v_t||_2``
       * Welch coherence of keys ``k_h`` (``coherencia_max``, ``coherencia_rms``, ``cota_welch``)

3. **Stage 3 (``calibrar_mondrian3d``)**:
   - Applies final ``norm.weight`` and ``lm_head.weight`` (chunked FP32 on GPU 1) to the 96
     Mondrian ``L63`` hidden states to compute exact 248,320-vocab ``H_exact`` at 3 temperature
     anchors ``(0.1, 0.7, 1.0)``, masked strictly per modality via ``entropia_payload_modal``.
   - Fits the real ``CalibracionMondrian3D`` profile (ABTT subspaces ``B_m^{ABTT}``, centroids
     ``mu_m``, per-modality ``q50/IQR``, Empirical-Bayes weighted conformal quantiles across
     efforts ``low/medium/high/xhigh`` and 3 temp anchors + Sidak/Gumbel trajectory scaling),
     verifies ABTT orthogonality ``< 1e-5`` and 100% finite quantiles, and exports ``.npz``
     + JSON reports.

Supports ``--dry-run`` (100% CPU, zero GPU access, synthetic 8-layer hybrid model).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from contextlib import nullcontext
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_MODEL_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_OUT_SAT = ROOT / "outputs" / "gdn_27b_saturation_report.json"
DEFAULT_OUT_NPZ = ROOT / "outputs" / "mondrian3d_27b_real.npz"
DEFAULT_OUT_MONDRIAN = ROOT / "outputs" / "mondrian3d_27b_real_report.json"

NIAH_K_LIST: tuple[int, ...] = (16, 64, 128, 256)
MONDRIAN_MODALITIES: tuple[str, ...] = ("prosa", "json", "codigo", "mixto")
EFFORT_SPECS: tuple[tuple[str, float, float], ...] = (
    # (effort_name, alpha_eb, l_eff_gumbel_sidak)
    ("low", 0.15, 1.0),
    ("medium", 0.10, 2.0),
    ("high", 0.08, 4.0),
    ("xhigh", 0.07, 8.0),
)
TEMP_ANCHORS: tuple[float, ...] = (0.1, 0.7, 1.0)

_RE_DRYRUN_TOK = re.compile(
    r"<[^>]+>|```[a-zA-Z0-9_]*|\s+|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]"
)
_RE_JSON_OBJ = re.compile(r'\{[^{}\n]{20,600}\}')
_RE_CODE_FENCE = re.compile(r"```(?:python|py|js|javascript|ts|typescript|bash|sh|rust|cpp)?\n(.*?)```", re.DOTALL)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single-pass 64-layer GDN saturation telemetry + real Mondrian 3D calibration."
    )
    p.add_argument("--gpu", type=int, default=1, help="Physical GPU index (default: 1, NEVER 0).")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 100%% on CPU with a synthetic 8-layer hybrid model (6 GDN + 2 Full-Attn).",
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_MODEL_DIR,
        help="Path to Qwen3.8-27B BF16 checkpoint directory.",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help="Path to stratified calib_v3_27b.jsonl corpus.",
    )
    p.add_argument(
        "--out-sat",
        type=pathlib.Path,
        default=DEFAULT_OUT_SAT,
        help="Output JSON path for 48-layer GDN saturation telemetry report.",
    )
    p.add_argument(
        "--out-npz",
        type=pathlib.Path,
        default=DEFAULT_OUT_NPZ,
        help="Output .npz path for calibrated Mondrian 3D profile.",
    )
    p.add_argument(
        "--out-mondrian",
        type=pathlib.Path,
        default=DEFAULT_OUT_MONDRIAN,
        help="Output JSON path for Mondrian 3D calibration report.",
    )
    p.add_argument(
        "--sat-seq-len",
        type=int,
        default=2048,
        help="NIAH sequence length T_sat on GPU (default: 2048; overridden to 256 in --dry-run).",
    )
    p.add_argument(
        "--mondrian-seq-len",
        type=int,
        default=128,
        help="Mondrian calibration sequence length T_m on GPU (default: 128; 32 in --dry-run).",
    )
    p.add_argument(
        "--microbatch",
        type=int,
        default=16,
        help="Microbatch size for Mondrian sequences during layer streaming (default: 16).",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Stratified Prompt Construction (Real 36 Gate-A Probes + calib_v3_27b.jsonl)
# ---------------------------------------------------------------------------


def _load_calib_records(jsonl_path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not jsonl_path.is_file():
        return records
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _extract_modal_snippets_from_calib(
    records: list[dict[str, Any]],
    seed: int,
) -> dict[str, list[str]]:
    """Extract clean, modality-pure snippets from ``calib_v3_27b.jsonl`` across the 4 regimes."""
    rng = random.Random(seed)
    buckets: dict[str, list[str]] = {m: [] for m in MONDRIAN_MODALITIES}

    for rec in records:
        text = str(rec.get("text", "")).strip()
        if not text:
            continue
        regime = str(rec.get("regime", ""))

        # 1. Mixed trajectories (agentic traces with <tool_call>/<think>/code/JSON)
        if ("<tool_call>" in text or "<think>" in text) and len(text) >= 120:
            # Take an informative window around <tool_call> or <think>
            anchor = text.find("<think>")
            if anchor == -1:
                anchor = text.find("<tool_call>")
            start = max(0, anchor - 60)
            seg = f"[Estado -> {regime or 'mixto'}] " + text[start : start + 900].strip()
            buckets["mixto"].append(seg)

        # 2. Pure JSON payloads embedded in tool calls or public_test_cases
        for m_json in _RE_JSON_OBJ.finditer(text[:8000]):
            cand = m_json.group(0).strip()
            if '"' in cand and ":" in cand:
                try:
                    parsed = json.loads(cand)
                    if isinstance(parsed, dict) and len(parsed) >= 2:
                        buckets["json"].append(json.dumps(parsed, ensure_ascii=False))
                except json.JSONDecodeError:
                    pass

        # 3. Pure code blocks (from code fences or function/class definitions)
        for m_code in _RE_CODE_FENCE.finditer(text[:12000]):
            code_body = m_code.group(1).strip()
            if len(code_body) >= 80 and any(k in code_body for k in ("def ", "class ", "function ", "const ", "return ")):
                buckets["codigo"].append(code_body[:900])

        # 4. Prose paragraphs (strip chat headers/tags, keep clean natural-language text)
        if regime in ("long_think", "multimodal_spatial") or "<think>" in text:
            cleaned = re.sub(r"<\|[^|]+\|>", " ", text[:4000])
            cleaned = re.sub(r"</?(?:think|tool_call|tool_response)>", " ", cleaned)
            cleaned = re.sub(r"\[[^\]]{1,40}\]", " ", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            # Filter out JSON/code heavy prefixes
            if len(cleaned) >= 180 and not cleaned.startswith(("{", "[", "def ", "class ")):
                buckets["prosa"].append(cleaned[:900])

    # Deduplicate and shuffle deterministically
    for m in MONDRIAN_MODALITIES:
        seen: set[str] = set()
        uniq: list[str] = []
        for s in buckets[m]:
            key = s[:120]
            if key not in seen:
                seen.add(key)
                uniq.append(s)
        rng.shuffle(uniq)
        buckets[m] = uniq
    return buckets


def build_stratified_mondrian_prompts(
    calib_jsonl: pathlib.Path,
    *,
    per_modality: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build ``4 * per_modality`` stratified Mondrian 3D prompts from Gate-A probes + calib_v3.

    Ensures:
      - All 36 probes from ``BATERIA_36_SONDAS_GATE_A`` (12 prosa, 12 json, 12 codigo)
        are included when ``per_modality >= 12`` (or 4 per modality in ``--dry-run``).
      - Remaining slots are filled from real ``calib_v3_27b.jsonl`` snippets (with deterministic
        structured fallbacks if a bucket has fewer raw snippets).
      - Every sequence carries rich payload tokens for exact ``entropia_payload_modal`` masking.
    """
    from soliton_transmute.eval_suite.mondrian3d_cal import (
        BATERIA_36_SONDAS_GATE_A,
        clasificar_regimen_entrada,
    )

    records = _load_calib_records(calib_jsonl)
    calib_buckets = _extract_modal_snippets_from_calib(records, seed=seed)

    # Group the 36 Gate-A probes by modality
    gate_a_by_mod: dict[str, list[Any]] = {"prosa": [], "json": [], "codigo": []}
    for sonda in BATERIA_36_SONDAS_GATE_A:
        gate_a_by_mod[sonda.modalidad].append(sonda)

    # Deterministic structured fallbacks (used only if calib_jsonl is absent or scarce)
    fallback_prosa = [
        (
            "La calibracion epistemica por modalidad separa el ruido estructural del contenido "
            "semantico real mediante proyecciones ortogonales y cuantiles conformales ponderados. "
            "Cuando el modelo razona en prosa tecnica, cada afirmacion factual introduce entropia "
            "medible sobre entidades, magnitudes y relaciones causales."
        ),
        (
            "En sistemas de memoria recurrente lineal con matriz de estado de rango efectivo finito, "
            "el equilibrio entre retencion espectral y capacidad asociativa determina la fidelidad "
            "en contextos largos sin degradar la coherencia narrativa ni la precision numerica."
        ),
    ]
    fallback_json = [
        json.dumps(
            {
                "service": "soliton-calibrator",
                "status": "active",
                "metrics": {"r_eff": 42.5, "snr_bbp": 2.31, "alpha": 0.1},
                "tags": ["mondrian3d", "abtt", "eb_conformal"],
                "verified": True,
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "tool": "inspect_spectrum",
                "arguments": {"layer_idx": 31, "head_dim": 128, "mode": "bbp_mp"},
                "result": {"spikes": 8, "bulk_edge": 0.412, "saturated": False},
            },
            ensure_ascii=False,
        ),
    ]
    fallback_codigo = [
        (
            "def calcular_rango_estable(valores_singulares, eps=1e-12):\n"
            "    if not valores_singulares:\n"
            "        return 0.0\n"
            "    sigma_max = float(valores_singulares[0])\n"
            "    if sigma_max <= eps:\n"
            "        return 0.0\n"
            "    energia_total = sum(float(s) * float(s) for s in valores_singulares)\n"
            "    return energia_total / (sigma_max * sigma_max)\n"
        ),
        (
            "class CalibradorVentana:\n"
            "    def __init__(self, alfa_base: float = 0.10, n0: float = 8.0) -> None:\n"
            "        self.alfa_base = alfa_base\n"
            "        self.n0 = n0\n"
            "        self.muestras: list[float] = []\n"
            "    def registrar(self, puntuacion: float) -> float:\n"
            "        self.muestras.append(float(puntuacion))\n"
            "        return sum(self.muestras) / float(len(self.muestras))\n"
        ),
    ]
    fallback_mixto = [
        (
            "[Estado -> analisis_tecnico] <think>Revisamos el espectro de la capa GDN y "
            "preparamos la llamada estructurada de diagnostico.</think>\n"
            '<tool_call>\n{"name": "medir_bbp", "arguments": {"capa": 18, "k_claves": 128}}\n</tool_call>\n'
            "```python\ndef resumir_snr(valores):\n    return max(valores) / (min(valores) + 1e-6)\n```\n"
            "Con esto confirmamos la separacion entre picos coherentes y ruido bulk."
        ),
    ]

    entries: list[dict[str, Any]] = []
    classifier_counts: dict[str, int] = {m: 0 for m in MONDRIAN_MODALITIES}

    for mod in MONDRIAN_MODALITIES:
        mod_items: list[dict[str, Any]] = []
        # 1. Include Gate-A orthogonal probes first (12 per canonical modality, or up to per_modality)
        if mod in gate_a_by_mod:
            probes = gate_a_by_mod[mod][:per_modality]
            for idx, s in enumerate(probes):
                if mod == "json":
                    # Pure JSON wrapper combining probe metadata + exact reference JSON payload
                    try:
                        ref_obj = json.loads(s.respuesta_referencia)
                    except json.JSONDecodeError:
                        ref_obj = {"value": s.respuesta_referencia}
                    payload = {
                        "probe_id": s.id,
                        "category": s.categoria,
                        "query": s.prompt,
                        "expected_response": ref_obj,
                        "verification": s.especificacion_verificador,
                    }
                    txt = json.dumps(payload, ensure_ascii=False)
                elif mod == "codigo":
                    txt = (
                        f"# {s.id} ({s.categoria})\n"
                        f"# Spec: {s.prompt}\n"
                        f"{s.respuesta_referencia.strip()}\n"
                        f"# Verification node check\n"
                        f"resultado_{idx} = True\n"
                    )
                else:  # prosa
                    txt = (
                        f"Pregunta de calibracion ({s.categoria}): {s.prompt}\n"
                        f"Respuesta verificada: {s.respuesta_referencia}\n"
                        f"Analisis epistemico: la respuesta cumple el criterio exacto de la sonda {s.id} "
                        "con certeza determinista y sin ambiguedad semantica."
                    )
                mod_items.append(
                    {
                        "id": f"mondrian_{mod}_gatea_{idx:02d}",
                        "modality": mod,
                        "source": f"gate_a:{s.id}",
                        "text": txt,
                    }
                )

        # 2. Fill remaining slots up to per_modality from real calib_v3_27b.jsonl snippets
        needed = per_modality - len(mod_items)
        pool = calib_buckets.get(mod, [])
        for idx in range(needed):
            if idx < len(pool):
                txt = pool[idx]
                src_tag = "calib_v3_27b"
            else:
                if mod == "prosa":
                    txt = fallback_prosa[idx % len(fallback_prosa)]
                elif mod == "json":
                    # Merge multiple real JSON snippets or fallback
                    if pool:
                        txt = json.dumps(
                            {"batch_idx": idx, "item": json.loads(pool[idx % len(pool)])},
                            ensure_ascii=False,
                        )
                    else:
                        txt = fallback_json[idx % len(fallback_json)]
                elif mod == "codigo":
                    txt = fallback_codigo[idx % len(fallback_codigo)]
                else:
                    txt = fallback_mixto[idx % len(fallback_mixto)]
                src_tag = "fallback_structured"
            mod_items.append(
                {
                    "id": f"mondrian_{mod}_calib_{idx:02d}",
                    "modality": mod,
                    "source": src_tag,
                    "text": txt,
                }
            )

        for item in mod_items:
            pred_reg = clasificar_regimen_entrada(item["text"])
            item["classified_regime"] = pred_reg
            classifier_counts[pred_reg] = classifier_counts.get(pred_reg, 0) + 1
            entries.append(item)

    return entries, classifier_counts


# ---------------------------------------------------------------------------
# Tokenization Helpers (Real Qwen3.8 Tokenizer + Faithful Dry-Run Tokenizer)
# ---------------------------------------------------------------------------


def _tokenize_fixed_dryrun(
    texts: Sequence[str],
    seq_len: int,
    vocab_size: int,
) -> tuple[list[list[int]], list[list[str]]]:
    """Deterministic lexical tokenizer for CPU ``--dry-run`` preserving JSON/code/tag tokens."""
    all_ids: list[list[int]] = []
    all_toks: list[list[str]] = []
    for text in texts:
        raw_toks = _RE_DRYRUN_TOK.findall(text)
        if not raw_toks:
            raw_toks = ["empty"]
        toks: list[str] = []
        while len(toks) < seq_len:
            toks.extend(raw_toks[: seq_len - len(toks)])
        ids = [
            int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest(), "little") % vocab_size
            for t in toks
        ]
        all_ids.append(ids)
        all_toks.append(toks)
    return all_ids, all_toks


def _tokenize_fixed_hf(
    tokenizer: Any,
    texts: Sequence[str],
    seq_len: int,
) -> tuple[list[list[int]], list[list[str]]]:
    """Tokenize each text independently to exact length ``seq_len`` and return per-token strings."""
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    all_ids: list[list[int]] = []
    all_toks: list[list[str]] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            ids = [eos_id]
        # Repeat cleanly if shorter than seq_len so every position has real modality content
        if len(ids) < seq_len:
            base = list(ids)
            while len(ids) < seq_len:
                ids.append(eos_id)
                if len(ids) < seq_len:
                    ids.extend(base[: seq_len - len(ids)])
        ids = ids[:seq_len]
        tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in ids]
        all_ids.append(ids)
        all_toks.append(tok_strs)
    return all_ids, all_toks


# ---------------------------------------------------------------------------
# Fast Layer Forward & Synthetic Dry-Run Weights
# ---------------------------------------------------------------------------


def _fast_full_attn_forward(
    layer_weights: dict[str, Any],
    hidden_states: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    partial_rotary_factor: float,
    rope_theta: float,
    mrope_section: list[int] | None,
    attn_output_gate: bool,
    rms_norm_eps: float,
) -> Any:
    """Exact Qwen3.8 Full-Attention forward using O(T) Flash/SDPA."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.operators.trans_mla import (
        apply_partial_rotary_pos_emb,
        compute_partial_mrope_cos_sin,
    )

    b, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    device = hidden_states.device
    rotary_dim = int(round(head_dim * partial_rotary_factor))

    q_out = F.linear(hidden_states, layer_weights["q_proj.weight"])
    if attn_output_gate:
        q_raw, gate = torch.chunk(q_out.view(b, seq_len, num_heads, head_dim * 2), 2, dim=-1)
        gate = gate.reshape(b, seq_len, num_heads * head_dim)
    else:
        q_raw = q_out.view(b, seq_len, num_heads, head_dim)
        gate = None

    k_raw = F.linear(hidden_states, layer_weights["k_proj.weight"]).view(b, seq_len, num_kv_heads, head_dim)
    v_raw = F.linear(hidden_states, layer_weights["v_proj.weight"]).view(b, seq_len, num_kv_heads, head_dim)

    q_norm_w = layer_weights["q_norm.weight"].float()
    k_norm_w = layer_weights["k_norm.weight"].float()

    def _zc_rms(x: Any, w: Any) -> Any:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps) * (1.0 + w)).to(dtype)

    q = _zc_rms(q_raw, q_norm_w).transpose(1, 2)
    k = _zc_rms(k_raw, k_norm_w).transpose(1, 2)
    v = v_raw.transpose(1, 2)

    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
    cos, sin = compute_partial_mrope_cos_sin(
        pos_ids,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        dtype=dtype,
    )
    q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

    n_rep = num_heads // num_kv_heads
    if n_rep > 1:
        k_rep = k[:, :, None, :, :].expand(b, num_kv_heads, n_rep, seq_len, head_dim).reshape(b, num_heads, seq_len, head_dim)
        v_rep = v[:, :, None, :, :].expand(b, num_kv_heads, n_rep, seq_len, head_dim).reshape(b, num_heads, seq_len, head_dim)
    else:
        k_rep, v_rep = k, v

    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    attn_out = attn_out.transpose(1, 2).contiguous().reshape(b, seq_len, num_heads * head_dim)
    if gate is not None:
        attn_out = attn_out * torch.sigmoid(gate)
    return F.linear(attn_out, layer_weights["o_proj.weight"])


def _gdn_forward_with_state_and_innov(
    sub: dict[str, Any],
    x_attn: Any,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    rms_norm_eps: float,
    compute_dtype: Any,
    capture_telemetry: bool = False,
) -> tuple[Any, dict[str, Any] | None]:
    """Exact Qwen3.8 GDN forward; optionally captures exact FP32 ``S_T``, ``I_t``, and keys ``k_h``."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.operators.solitonic_gdn import (
        causal_depthwise_conv1d,
        inverse_free_bbp_wy_chunk_rule,
        l2norm,
    )

    b, seq_len, _ = x_attn.shape
    key_dim = hk * dk
    value_dim = hv * dv

    w_qkv = sub["in_proj_qkv.weight"].to(compute_dtype)
    w_z = sub["in_proj_z.weight"].to(compute_dtype)
    w_b = sub["in_proj_b.weight"].to(compute_dtype)
    w_a = sub["in_proj_a.weight"].to(compute_dtype)
    w_conv = sub["conv1d.weight"].to(compute_dtype)
    a_log = sub["A_log"].float()
    dt_bias = sub["dt_bias"].float()
    norm_w = sub["norm.weight"].to(compute_dtype)
    w_out = sub["out_proj.weight"].to(compute_dtype)

    mixed_qkv = F.linear(x_attn, w_qkv).transpose(1, 2)
    mixed_qkv = causal_depthwise_conv1d(mixed_qkv, w_conv, activation="silu").transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)

    q_4d = q_raw.reshape(b, seq_len, hk, dk)
    k_4d = k_raw.reshape(b, seq_len, hk, dk)
    v_4d = v_raw.reshape(b, seq_len, hv, dv)
    if hk != hv:
        rep = hv // hk
        q_4d = q_4d.repeat_interleave(rep, dim=2)
        k_4d = k_4d.repeat_interleave(rep, dim=2)

    q_h = l2norm(q_4d.transpose(1, 2).float(), dim=-1, eps=1e-6) * (dk**-0.5)
    k_h = l2norm(k_4d.transpose(1, 2).float(), dim=-1, eps=1e-6)
    v_h = v_4d.transpose(1, 2).float()

    a_proj = F.linear(x_attn, w_a).float()
    b_proj = F.linear(x_attn, w_b).float()
    g = (-a_log.exp() * F.softplus(a_proj + dt_bias)).transpose(1, 2).contiguous()
    beta = torch.sigmoid(b_proj).transpose(1, 2).contiguous()

    telemetry: dict[str, Any] | None = None
    if capture_telemetry and seq_len >= 2:
        # Run chunkwise WY on t=0..T-2, then 1 exact delta step at t=T-1 to measure exact I_t
        out_prev, s_prev = inverse_free_bbp_wy_chunk_rule(
            q_h[:, :, :-1, :],
            k_h[:, :, :-1, :],
            v_h[:, :, :-1, :],
            g[:, :, :-1],
            beta[:, :, :-1],
            chunk_size=64,
        )
        g_last = g[:, :, -1]  # [B, H_v]
        beta_last = beta[:, :, -1].unsqueeze(-1)  # [B, H_v, 1]
        k_last = k_h[:, :, -1, :]  # [B, H_v, d_k]
        v_last = v_h[:, :, -1, :]  # [B, H_v, d_v]
        q_last = q_h[:, :, -1, :]  # [B, H_v, d_k]

        s_dec = s_prev * torch.exp(g_last)[..., None, None]
        v_pred = torch.einsum("bhkv,bhk->bhv", s_dec, k_last)
        innov_vec = v_last - v_pred
        innov_ratio = innov_vec.norm(dim=-1) / (v_last.norm(dim=-1) + 1e-12)  # [B, H_v]

        u_last = beta_last * innov_vec
        s_final = s_dec + torch.einsum("bhk,bhv->bhkv", k_last, u_last)
        out_last = torch.einsum("bhkv,bhk->bhv", s_final, q_last).unsqueeze(2)
        core_out = torch.cat([out_prev, out_last], dim=2)
        telemetry = {
            "final_state": s_final,  # [B, H_v, d_k, d_v] FP32
            "innov_ratio": innov_ratio,  # [B, H_v] FP32
            "k_h": k_h,  # [B, H_v, T, d_k] FP32 (already L2-normalized)
        }
    else:
        core_out, s_final = inverse_free_bbp_wy_chunk_rule(q_h, k_h, v_h, g, beta, chunk_size=64)
        if capture_telemetry:
            telemetry = {
                "final_state": s_final,
                "innov_ratio": torch.zeros((b, hv), dtype=torch.float32, device=x_attn.device),
                "k_h": k_h,
            }

    z = F.linear(x_attn, w_z).reshape(b, seq_len, hv, dv)
    c_bthd = core_out.transpose(1, 2).to(compute_dtype)
    xf = c_bthd.reshape(-1, dv).float()
    xn = norm_w * (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)).to(compute_dtype)
    xg = (xn * F.silu(z.reshape(-1, dv).float())).to(compute_dtype)
    y_out = F.linear(xg.reshape(b, seq_len, value_dim), w_out)
    return y_out, telemetry


def _compute_gdn_spectral_metrics_gpu(
    s_final: Any,
    innov_ratio: Any,
    k_h: Any,
    k_densities: Sequence[int],
    mp_edge_factor: float,
) -> dict[str, Any]:
    """Compute exact vectorized GPU spectral & Welch metrics for all ``K`` densities and heads.

    Args:
        s_final: ``[B, H_v, d_k, d_v]`` FP32 recurrent state.
        innov_ratio: ``[B, H_v]`` FP32 exact pre-update innovation ratio ``I_t``.
        k_h: ``[B, H_v, T, d_k]`` FP32 L2-normalized keys.
        k_densities: Sequence of length ``B`` (e.g. ``[16, 64, 128, 256]``).
        mp_edge_factor: ``(1 + sqrt(beta)) / sqrt(mu_MP(beta))`` from Gavish-Donoho BBP edge.
    """
    import torch

    from soliton_transmute.eval_suite.nc1_and_niah import cota_welch_teorica

    b, hv, dk, dv = s_final.shape
    seq_len = k_h.shape[2]
    d_min = min(dk, dv)

    # Exact batched SVD on GPU: [B * H_v, d_k, d_v] -> [B, H_v, d_min]
    sv = torch.linalg.svdvals(s_final.float().reshape(b * hv, dk, dv)).reshape(b, hv, d_min)
    sigma_1 = sv[:, :, 0]  # [B, H_v]
    frob_sq = (sv * sv).sum(dim=-1)  # [B, H_v]
    r_eff = frob_sq / torch.clamp(sigma_1 * sigma_1, min=1e-12)  # [B, H_v]

    # Entropic effective rank (Roy-Vetterli)
    p_sv = sv / torch.clamp(sv.sum(dim=-1, keepdim=True), min=1e-12)
    ent_sv = -(p_sv * torch.log(torch.clamp(p_sv, min=1e-12))).sum(dim=-1)
    r_eff_ent = torch.exp(ent_sv)

    # Exact Gavish-Donoho / Marchenko-Pastur BBP SNR = sigma_1 / sigma_bbp
    # Use torch.quantile(..., 0.5) to match np.median exact average for even d_min
    sigma_med = torch.quantile(sv, 0.5, dim=-1)  # [B, H_v]
    sigma_bbp = sigma_med * float(mp_edge_factor)
    valid_bulk = sigma_bbp > (1e-5 * torch.clamp(sigma_1, min=1e-12))
    # Cap degenerate collapsed-bulk heads (rank < d/2) cleanly at 1e4 for finite JSON reporting
    snr_bbp_vals = torch.clamp(sigma_1 / torch.clamp(sigma_bbp, min=1e-9), max=1e4)
    above_bbp = (snr_bbp_vals > 1.0).float()

    # Exact Welch coherence on evenly-spaced key sample (N_k = min(256, T))
    n_k = min(256, seq_len)
    if n_k < seq_len:
        idx_k = torch.linspace(0, seq_len - 1, steps=n_k, device=k_h.device).long()
        k_sub = k_h[:, :, idx_k, :]  # [B, H_v, N_k, d_k]
    else:
        k_sub = k_h
    gram = torch.matmul(k_sub, k_sub.transpose(-1, -2)).abs()  # [B, H_v, N_k, N_k]
    eye_mask = torch.eye(n_k, dtype=torch.bool, device=k_h.device).view(1, 1, n_k, n_k)
    gram_off = gram.masked_fill(eye_mask, 0.0)
    welch_max = gram_off.amax(dim=(-1, -2))  # [B, H_v]
    denom_off = float(max(1, n_k * (n_k - 1)))
    welch_rms = torch.sqrt((gram_off * gram_off).sum(dim=(-1, -2)) / denom_off)  # [B, H_v]
    cota_w = cota_welch_teorica(n_k, dk)

    # Move compact summary tensors to CPU once
    r_eff_cpu = r_eff.cpu()
    r_eff_ent_cpu = r_eff_ent.cpu()
    snr_cpu = snr_bbp_vals.cpu()
    valid_bulk_cpu = valid_bulk.cpu()
    above_cpu = above_bbp.cpu()
    sv_cpu = sv.cpu()
    innov_cpu = innov_ratio.float().cpu()
    wmax_cpu = welch_max.cpu()
    wrms_cpu = welch_rms.cpu()

    per_k: dict[str, dict[str, Any]] = {}
    for bi, k_val in enumerate(k_densities):
        s_idx_8 = min(7, d_min - 1)
        s_idx_32 = min(31, d_min - 1)
        s_idx_64 = min(63, d_min - 1)
        s_idx_96 = min(95, d_min - 1)
        wrms_mean = float(wrms_cpu[bi].mean().item())
        vb_mask = valid_bulk_cpu[bi]
        snr_valid_mean = (
            float(snr_cpu[bi][vb_mask].mean().item())
            if bool(vb_mask.any().item())
            else float(snr_cpu[bi].mean().item())
        )
        per_k[f"K{k_val}"] = {
            "n_kv_pairs": int(k_val),
            "r_eff_mean": round(float(r_eff_cpu[bi].mean().item()), 4),
            "r_eff_median": round(float(r_eff_cpu[bi].median().item()), 4),
            "r_eff_p10": round(float(torch.quantile(r_eff_cpu[bi], 0.10).item()), 4),
            "r_eff_p90": round(float(torch.quantile(r_eff_cpu[bi], 0.90).item()), 4),
            "r_eff_entropic_mean": round(float(r_eff_ent_cpu[bi].mean().item()), 4),
            "snr_bbp_mean": round(snr_valid_mean, 4),
            "snr_bbp_median": round(float(snr_cpu[bi].median().item()), 4),
            "snr_bbp_p90": round(float(torch.quantile(snr_cpu[bi], 0.90).item()), 4),
            "frac_heads_above_bbp": round(float(above_cpu[bi].mean().item()), 4),
            "frac_heads_collapsed_bulk": round(float((~vb_mask).float().mean().item()), 4),
            "sigma_1_mean": round(float(sv_cpu[bi, :, 0].mean().item()), 5),
            "sigma_8_mean": round(float(sv_cpu[bi, :, s_idx_8].mean().item()), 5),
            "sigma_32_mean": round(float(sv_cpu[bi, :, s_idx_32].mean().item()), 5),
            "sigma_64_mean": round(float(sv_cpu[bi, :, s_idx_64].mean().item()), 5),
            "sigma_96_mean": round(float(sv_cpu[bi, :, s_idx_96].mean().item()), 5),
            "innov_ratio_mean": round(float(innov_cpu[bi].mean().item()), 5),
            "innov_ratio_median": round(float(innov_cpu[bi].median().item()), 5),
            "welch_n_keys_sampled": int(n_k),
            "welch_coherencia_max_mean": round(float(wmax_cpu[bi].mean().item()), 5),
            "welch_coherencia_rms_mean": round(wrms_mean, 5),
            "welch_cota_teorica": round(float(cota_w), 5),
            "welch_razon_sobre_cota": round(wrms_mean / cota_w, 4) if cota_w > 1e-12 else 0.0,
        }
    return per_k


def _build_synthetic_layer_weights(
    layer_idx: int,
    layer_type: str,
    cfg: dict[str, Any],
    seed: int,
    dtype: Any,
    device: Any,
) -> dict[str, Any]:
    """Deterministic synthetic 8-layer hybrid weights for CPU ``--dry-run``."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 131)
    d = cfg["hidden_size"]
    d_ff = cfg["intermediate_size"]

    def _rn(shape: tuple[int, ...], scale: float = 0.05) -> Any:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    w: dict[str, Any] = {
        "input_layernorm.weight": torch.zeros((d,), dtype=dtype, device=device),
        "post_attention_layernorm.weight": torch.zeros((d,), dtype=dtype, device=device),
        "mlp.gate_proj.weight": _rn((d_ff, d)),
        "mlp.up_proj.weight": _rn((d_ff, d)),
        "mlp.down_proj.weight": _rn((d, d_ff)),
    }
    if layer_type == "linear_attention":
        hk = cfg["linear_num_key_heads"]
        hv = cfg["linear_num_value_heads"]
        dk = cfg["linear_key_head_dim"]
        dv = cfg["linear_value_head_dim"]
        qkv_dim = 2 * hk * dk + hv * dv
        v_dim = hv * dv
        w.update(
            {
                "linear_attn.A_log": torch.linspace(-5.5, -1.2, hv, dtype=torch.float32, device=device),
                "linear_attn.dt_bias": torch.linspace(-2.5, 0.2, hv, dtype=torch.float32, device=device),
                "linear_attn.norm.weight": torch.ones((dv,), dtype=dtype, device=device),
                "linear_attn.conv1d.weight": _rn((qkv_dim, 1, 4), scale=0.25),
                "linear_attn.in_proj_a.weight": _rn((hv, d), scale=0.06),
                "linear_attn.in_proj_b.weight": _rn((hv, d), scale=0.06),
                "linear_attn.in_proj_qkv.weight": _rn((qkv_dim, d), scale=0.05),
                "linear_attn.in_proj_z.weight": _rn((v_dim, d), scale=0.05),
                "linear_attn.out_proj.weight": _rn((d, v_dim), scale=0.05),
            }
        )
    else:
        hq = cfg["num_attention_heads"]
        hkv = cfg["num_key_value_heads"]
        hd = cfg["head_dim"]
        w.update(
            {
                "self_attn.q_norm.weight": torch.zeros((hd,), dtype=dtype, device=device),
                "self_attn.k_norm.weight": torch.zeros((hd,), dtype=dtype, device=device),
                "self_attn.q_proj.weight": _rn((hq * 2 * hd, d), scale=0.05),
                "self_attn.k_proj.weight": _rn((hkv * hd, d), scale=0.05),
                "self_attn.v_proj.weight": _rn((hkv * hd, d), scale=0.05),
                "self_attn.o_proj.weight": _rn((d, hq * hd), scale=0.05),
            }
        )
    return w


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # CRITICAL: Pin device strictly BEFORE importing torch!
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.dry_run else str(args.gpu)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402
    from soliton_transmute.eval_suite.mondrian3d_cal import (  # noqa: E402
        CalibracionMondrian3D,
        CalibradorABTTModal,
        EstadisticoIQRModal,
        cuantil_conformal_ponderado_eb,
        entropia_payload_modal,
        escalar_alpha_sidak,
        escalar_umbral_gumbel,
        generar_hadamard_ortogonal,
    )
    from soliton_transmute.eval_suite.nc1_and_niah import (  # noqa: E402
        _mediana_marchenko_pastur,
        generar_niah_multi_kv,
    )

    t0 = time.monotonic()
    _tp("pasos=preparar,saturacion_gdn_48capas,calibrar_mondrian3d")

    if not args.dry_run and not (args.model_dir / "config.json").is_file():
        _tp(f'resultado="MAL preparar: falta {args.model_dir}/config.json"')
        return 1

    lock_ctx = (
        nullcontext()
        if args.dry_run
        else sysguard.CandadoGPU(
            gpu_id=args.gpu,
            nombre="soliton_27b_telemetry_mondrian",
            min_vram_gb=14.0,
            min_ram_gb=12.0,
            min_disk_gb=50.0,
            set_cuda_env=False,
        )
    )

    with lock_ctx:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        from soliton_transmute.config import inspect_qwen_checkpoint  # noqa: PLC0415
        from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
        from soliton_transmute.transmuter import StreamingShardReader, _zero_centered_rmsnorm  # noqa: PLC0415

        device = torch.device("cpu" if args.dry_run else "cuda:0")  # cuda:0 == physical GPU args.gpu
        compute_dtype = torch.float32 if args.dry_run else torch.bfloat16

        # ------------------------------------------------------------------
        # Stage 1: preparar
        # ------------------------------------------------------------------
        _tp('fase=preparar tope=300 detalle="Construyendo prompts NIAH multi-KV y Mondrian 3D estratificados"')
        _tp('hecho=0 total=4 unidad=pasos detalle="Generando 4 prompts NIAH K=16,64,128,256"')

        t_sat = 256 if args.dry_run else int(args.sat_seq_len)
        t_m = 32 if args.dry_run else int(args.mondrian_seq_len)
        per_mod = 4 if args.dry_run else 24

        niah_instances = [
            generar_niah_multi_kv(
                n_claves=k_val,
                longitud_objetivo_tokens=max(256, t_sat),
                n_consultas=min(k_val, 8),
                estilo_relleno="mixto",
                dispersion="uniforme",
                semilla=args.seed + k_val,
            )
            for k_val in NIAH_K_LIST
        ]
        niah_texts = [inst.prompt for inst in niah_instances]
        _tp('hecho=1 total=4 unidad=pasos detalle="4 prompts NIAH generados"')

        mondrian_entries, classifier_counts = build_stratified_mondrian_prompts(
            args.calib_jsonl,
            per_modality=per_mod,
            seed=args.seed,
        )
        mondrian_texts = [e["text"] for e in mondrian_entries]
        n_m = len(mondrian_entries)
        _tp(
            f'hecho=2 total=4 unidad=pasos detalle="Mondrian estratificado: {n_m} secuencias '
            f'({per_mod}/modalidad)"'
        )

        if args.dry_run:
            cfg: dict[str, Any] = {
                "num_hidden_layers": 8,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "hidden_size": 128,
                "intermediate_size": 256,
                "vocab_size": 1024,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "mrope_section": [3, 3, 2],
                "attn_output_gate": True,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
            }
            reader = None
            ckpt = None
            niah_id_lists, _ = _tokenize_fixed_dryrun(niah_texts, t_sat, cfg["vocab_size"])
            mondrian_id_lists, mondrian_tok_strs = _tokenize_fixed_dryrun(
                mondrian_texts, t_m, cfg["vocab_size"]
            )
            niah_ids = torch.tensor(niah_id_lists, dtype=torch.long)
            mondrian_ids = torch.tensor(mondrian_id_lists, dtype=torch.long)

            gen = torch.Generator(device="cpu").manual_seed(args.seed + 777)
            embed_w = torch.randn((cfg["vocab_size"], cfg["hidden_size"]), generator=gen, dtype=torch.float32) * 0.25
            final_norm_w = torch.zeros((cfg["hidden_size"],), dtype=torch.float32)
            lm_head_w = torch.randn((cfg["vocab_size"], cfg["hidden_size"]), generator=gen, dtype=torch.float32) * 0.25
            with torch.no_grad():
                h_sat = F.embedding(niah_ids, embed_w).to(compute_dtype)
                h_mon = F.embedding(mondrian_ids, embed_w).to(compute_dtype)
            del embed_w
            _tp('hecho=3 total=4 unidad=pasos detalle="Embeddings sinteticos (8 capas, d_k=128) listos"')
        else:
            from transformers import AutoTokenizer  # noqa: PLC0415

            ckpt = inspect_qwen_checkpoint(args.model_dir)
            cfg = {
                "num_hidden_layers": ckpt.num_hidden_layers,
                "layer_types": list(ckpt.layer_types),
                "hidden_size": ckpt.hidden_size,
                "intermediate_size": ckpt.intermediate_size,
                "vocab_size": ckpt.vocab_size,
                "linear_num_key_heads": ckpt.linear_num_key_heads,
                "linear_num_value_heads": ckpt.linear_num_value_heads,
                "linear_key_head_dim": ckpt.linear_key_head_dim,
                "linear_value_head_dim": ckpt.linear_value_head_dim,
                "num_attention_heads": ckpt.num_attention_heads,
                "num_key_value_heads": ckpt.num_key_value_heads,
                "head_dim": ckpt.head_dim,
                "partial_rotary_factor": ckpt.partial_rotary_factor,
                "rope_theta": float(ckpt.rope_parameters.get("rope_theta", 10000000.0)),
                "mrope_section": ckpt.rope_parameters.get("mrope_section"),
                "attn_output_gate": ckpt.attn_output_gate,
                "rms_norm_eps": ckpt.rms_norm_eps,
                "tie_word_embeddings": ckpt.tie_word_embeddings,
            }
            tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
            niah_id_lists, _ = _tokenize_fixed_hf(tok, niah_texts, t_sat)
            mondrian_id_lists, mondrian_tok_strs = _tokenize_fixed_hf(tok, mondrian_texts, t_m)
            niah_ids = torch.tensor(niah_id_lists, dtype=torch.long)
            mondrian_ids = torch.tensor(mondrian_id_lists, dtype=torch.long)
            _tp('hecho=3 total=4 unidad=pasos detalle="Tokenizacion real 27B completada"')

            reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
            embed_w = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device="cpu")
            with torch.no_grad():
                h_sat = F.embedding(niah_ids, embed_w).to(torch.bfloat16)
                h_mon = F.embedding(mondrian_ids, embed_w).to(torch.bfloat16)
            del embed_w
            final_norm_w = None
            lm_head_w = None

        _tp('hecho=4 total=4 unidad=pasos detalle="Tensores de entrada preparados"')
        _tp(
            f'resultado="ok preparar: mode={"dry-run" if args.dry_run else "gpu1"} '
            f'L={cfg["num_hidden_layers"]} NIAH=4x{t_sat} Mondrian={n_m}x{t_m}"'
        )

        # ------------------------------------------------------------------
        # Stage 2: saturacion_gdn_48capas (single streaming pass over all L)
        # ------------------------------------------------------------------
        num_layers = cfg["num_hidden_layers"]
        hk = cfg["linear_num_key_heads"]
        hv = cfg["linear_num_value_heads"]
        dk = cfg["linear_key_head_dim"]
        dv = cfg["linear_value_head_dim"]
        beta_mp = min(dk, dv) / float(max(dk, dv))
        mu_mp = _mediana_marchenko_pastur(beta_mp)
        mp_edge_factor = (1.0 + math.sqrt(beta_mp)) / math.sqrt(max(mu_mp, 1e-12))

        _tp(
            f'fase=saturacion_gdn_48capas tope=3600 '
            f'detalle="Streaming {num_layers} capas (NIAH 4x{t_sat} + Mondrian {n_m}x{t_m})"'
        )
        _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Iniciando pase unico"')

        gdn_layer_reports: list[dict[str, Any]] = []
        mb_size = max(1, int(args.microbatch))

        for l_idx in range(num_layers):
            lt = cfg["layer_types"][l_idx]
            if args.dry_run:
                raw = _build_synthetic_layer_weights(l_idx, lt, cfg, args.seed, compute_dtype, device)
            else:
                assert reader is not None and ckpt is not None
                raw = reader.load_layer_tensors(ckpt.layers_prefix, l_idx, device=device)

            in_ln_w = raw["input_layernorm.weight"].to(device=device, dtype=compute_dtype)
            post_ln_w = raw["post_attention_layernorm.weight"].to(device=device, dtype=compute_dtype)
            mlp_w = {
                k[len("mlp.") :]: v.to(device=device, dtype=compute_dtype)
                for k, v in raw.items()
                if k.startswith("mlp.")
            }

            with torch.no_grad():
                if lt == "linear_attention":
                    sub = {
                        k[len("linear_attn.") :]: v.to(device=device)
                        for k, v in raw.items()
                        if k.startswith("linear_attn.")
                    }
                    # 1) Advance NIAH [4, T_sat] + capture exact S_T, I_t, k_h
                    h_sat_gpu = h_sat.to(device=device, dtype=compute_dtype)
                    x_sat = _zero_centered_rmsnorm(h_sat_gpu, in_ln_w, cfg["rms_norm_eps"])
                    y_sat, tel = _gdn_forward_with_state_and_innov(
                        sub,
                        x_sat,
                        hk=hk,
                        hv=hv,
                        dk=dk,
                        dv=dv,
                        rms_norm_eps=cfg["rms_norm_eps"],
                        compute_dtype=compute_dtype,
                        capture_telemetry=True,
                    )
                    assert tel is not None
                    per_k_metrics = _compute_gdn_spectral_metrics_gpu(
                        tel["final_state"],
                        tel["innov_ratio"],
                        tel["k_h"],
                        NIAH_K_LIST,
                        mp_edge_factor,
                    )
                    h_sat_mid = h_sat_gpu + y_sat
                    x_sat_mlp = _zero_centered_rmsnorm(h_sat_mid, post_ln_w, cfg["rms_norm_eps"])
                    h_sat = (h_sat_mid + swiglu_mlp_reference_forward(mlp_w, x_sat_mlp)).cpu()
                    del h_sat_gpu, x_sat, y_sat, h_sat_mid, x_sat_mlp, tel

                    # 2) Advance Mondrian [N_m, T_m] in microbatches of 16 (< 4 GiB VRAM)
                    h_mon_chunks: list[Any] = []
                    for mb_start in range(0, n_m, mb_size):
                        mb_end = min(mb_start + mb_size, n_m)
                        hm_gpu = h_mon[mb_start:mb_end].to(device=device, dtype=compute_dtype)
                        xm = _zero_centered_rmsnorm(hm_gpu, in_ln_w, cfg["rms_norm_eps"])
                        ym, _ = _gdn_forward_with_state_and_innov(
                            sub,
                            xm,
                            hk=hk,
                            hv=hv,
                            dk=dk,
                            dv=dv,
                            rms_norm_eps=cfg["rms_norm_eps"],
                            compute_dtype=compute_dtype,
                            capture_telemetry=False,
                        )
                        hm_mid = hm_gpu + ym
                        xm_mlp = _zero_centered_rmsnorm(hm_mid, post_ln_w, cfg["rms_norm_eps"])
                        h_mon_chunks.append((hm_mid + swiglu_mlp_reference_forward(mlp_w, xm_mlp)).cpu())
                        del hm_gpu, xm, ym, hm_mid, xm_mlp
                    h_mon = torch.cat(h_mon_chunks, dim=0)
                    del h_mon_chunks, sub

                    gdn_layer_reports.append(
                        {
                            "layer_idx": l_idx,
                            "num_v_heads": hv,
                            "head_k_dim": dk,
                            "head_v_dim": dv,
                            "metrics_by_K": per_k_metrics,
                        }
                    )
                    k16 = per_k_metrics["K16"]
                    k256 = per_k_metrics["K256"]
                    det = (
                        f"GDN r_eff[K16={k16['r_eff_mean']:.2f}->K256={k256['r_eff_mean']:.2f}] "
                        f"SNR_BBP[K16={k16['snr_bbp_mean']:.2f}->K256={k256['snr_bbp_mean']:.2f}] "
                        f"I_t[K256={k256['innov_ratio_mean']:.3f}]"
                    )
                else:
                    sub = {
                        k[len("self_attn.") :]: v.to(device=device, dtype=compute_dtype)
                        for k, v in raw.items()
                        if k.startswith("self_attn.")
                    }
                    # 1) Advance NIAH [4, T_sat]
                    h_sat_gpu = h_sat.to(device=device, dtype=compute_dtype)
                    x_sat = _zero_centered_rmsnorm(h_sat_gpu, in_ln_w, cfg["rms_norm_eps"])
                    y_sat = _fast_full_attn_forward(
                        sub,
                        x_sat,
                        num_heads=cfg["num_attention_heads"],
                        num_kv_heads=cfg["num_key_value_heads"],
                        head_dim=cfg["head_dim"],
                        partial_rotary_factor=cfg["partial_rotary_factor"],
                        rope_theta=cfg["rope_theta"],
                        mrope_section=cfg["mrope_section"],
                        attn_output_gate=cfg["attn_output_gate"],
                        rms_norm_eps=cfg["rms_norm_eps"],
                    )
                    h_sat_mid = h_sat_gpu + y_sat
                    x_sat_mlp = _zero_centered_rmsnorm(h_sat_mid, post_ln_w, cfg["rms_norm_eps"])
                    h_sat = (h_sat_mid + swiglu_mlp_reference_forward(mlp_w, x_sat_mlp)).cpu()
                    del h_sat_gpu, x_sat, y_sat, h_sat_mid, x_sat_mlp

                    # 2) Advance Mondrian [N_m, T_m] in microbatches
                    h_mon_chunks = []
                    for mb_start in range(0, n_m, mb_size):
                        mb_end = min(mb_start + mb_size, n_m)
                        hm_gpu = h_mon[mb_start:mb_end].to(device=device, dtype=compute_dtype)
                        xm = _zero_centered_rmsnorm(hm_gpu, in_ln_w, cfg["rms_norm_eps"])
                        ym = _fast_full_attn_forward(
                            sub,
                            xm,
                            num_heads=cfg["num_attention_heads"],
                            num_kv_heads=cfg["num_key_value_heads"],
                            head_dim=cfg["head_dim"],
                            partial_rotary_factor=cfg["partial_rotary_factor"],
                            rope_theta=cfg["rope_theta"],
                            mrope_section=cfg["mrope_section"],
                            attn_output_gate=cfg["attn_output_gate"],
                            rms_norm_eps=cfg["rms_norm_eps"],
                        )
                        hm_mid = hm_gpu + ym
                        xm_mlp = _zero_centered_rmsnorm(hm_mid, post_ln_w, cfg["rms_norm_eps"])
                        h_mon_chunks.append((hm_mid + swiglu_mlp_reference_forward(mlp_w, xm_mlp)).cpu())
                        del hm_gpu, xm, ym, hm_mid, xm_mlp
                    h_mon = torch.cat(h_mon_chunks, dim=0)
                    del h_mon_chunks, sub
                    det = "FullAttn avanzado"

            del raw, in_ln_w, post_ln_w, mlp_w
            if device.type == "cuda":
                torch.cuda.empty_cache()

            _tp(f'hecho={l_idx + 1} total={num_layers} unidad=capas detalle="L{l_idx:02d} {det}"')

        # Free NIAH hidden states right after Stage 2
        del h_sat
        gc.collect()

        # Aggregate GDN saturation telemetry across all GDN layers
        agg_sat_by_k: dict[str, dict[str, Any]] = {}
        for k_val in NIAH_K_LIST:
            k_key = f"K{k_val}"
            entries_k = [r["metrics_by_K"][k_key] for r in gdn_layer_reports]
            n_gdn = max(1, len(entries_k))
            agg_sat_by_k[k_key] = {
                "n_kv_pairs": int(k_val),
                "num_gdn_layers": len(entries_k),
                "mean_r_eff": round(sum(e["r_eff_mean"] for e in entries_k) / n_gdn, 4),
                "mean_r_eff_entropic": round(sum(e["r_eff_entropic_mean"] for e in entries_k) / n_gdn, 4),
                "mean_snr_bbp": round(sum(e["snr_bbp_mean"] for e in entries_k) / n_gdn, 4),
                "mean_frac_heads_above_bbp": round(
                    sum(e["frac_heads_above_bbp"] for e in entries_k) / n_gdn, 4
                ),
                "mean_sigma_1": round(sum(e["sigma_1_mean"] for e in entries_k) / n_gdn, 5),
                "mean_sigma_8": round(sum(e["sigma_8_mean"] for e in entries_k) / n_gdn, 5),
                "mean_sigma_32": round(sum(e["sigma_32_mean"] for e in entries_k) / n_gdn, 5),
                "mean_sigma_64": round(sum(e["sigma_64_mean"] for e in entries_k) / n_gdn, 5),
                "mean_sigma_96": round(sum(e["sigma_96_mean"] for e in entries_k) / n_gdn, 5),
                "mean_innov_ratio": round(sum(e["innov_ratio_mean"] for e in entries_k) / n_gdn, 5),
                "mean_welch_coherencia_max": round(
                    sum(e["welch_coherencia_max_mean"] for e in entries_k) / n_gdn, 5
                ),
                "mean_welch_coherencia_rms": round(
                    sum(e["welch_coherencia_rms_mean"] for e in entries_k) / n_gdn, 5
                ),
                "welch_cota_teorica": entries_k[0]["welch_cota_teorica"] if entries_k else 0.0,
            }

        sat_report = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "dry_run_cpu" if args.dry_run else "gpu1_real_27b",
            "model_dir": str(args.model_dir),
            "config": {
                "num_layers": num_layers,
                "num_gdn_layers": len(gdn_layer_reports),
                "num_v_heads": hv,
                "head_k_dim": dk,
                "head_v_dim": dv,
                "sat_seq_len": t_sat,
                "k_densities": list(NIAH_K_LIST),
                "mp_beta": round(beta_mp, 6),
                "mp_median_mu": round(mu_mp, 6),
                "mp_bbp_edge_factor": round(mp_edge_factor, 6),
            },
            "aggregate_by_K": agg_sat_by_k,
            "gdn_layers": gdn_layer_reports,
        }
        args.out_sat.parent.mkdir(parents=True, exist_ok=True)
        args.out_sat.write_text(json.dumps(sat_report, indent=2, ensure_ascii=False), encoding="utf-8")

        _tp(
            f'resultado="ok saturacion_gdn_48capas: {len(gdn_layer_reports)} capas GDN, '
            f'r_eff[K16={agg_sat_by_k["K16"]["mean_r_eff"]:.2f}->K256={agg_sat_by_k["K256"]["mean_r_eff"]:.2f}] '
            f'SNR_BBP[K16={agg_sat_by_k["K16"]["mean_snr_bbp"]:.2f}->K256={agg_sat_by_k["K256"]["mean_snr_bbp"]:.2f}]"'
        )

        # ------------------------------------------------------------------
        # Stage 3: calibrar_mondrian3d
        # ------------------------------------------------------------------
        n_cal_steps = n_m + 3  # n_m sequence entropy passes + ABTT + EB quantiles + export/verify
        _tp('fase=calibrar_mondrian3d tope=1200 detalle="Calculando H_exact 248k-vocab y ajustando Mondrian 3D"')
        _tp(f'hecho=0 total={n_cal_steps} unidad=secuencias detalle="Cargando norm.weight y lm_head.weight"')

        if not args.dry_run:
            assert reader is not None and ckpt is not None
            final_norm_w = reader.get_tensor(f"{ckpt.key_prefix}norm.weight", device=device).to(compute_dtype)
            if not ckpt.tie_word_embeddings and reader.has_key("lm_head.weight"):
                lm_head_w = reader.get_tensor("lm_head.weight", device=device).to(compute_dtype)
            elif not ckpt.tie_word_embeddings and reader.has_key(f"{ckpt.key_prefix}lm_head.weight"):
                lm_head_w = reader.get_tensor(f"{ckpt.key_prefix}lm_head.weight", device=device).to(compute_dtype)
            else:
                lm_head_w = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device=device).to(compute_dtype)
            reader.close()
        else:
            assert final_norm_w is not None and lm_head_w is not None
            final_norm_w = final_norm_w.to(device=device, dtype=compute_dtype)
            lm_head_w = lm_head_w.to(device=device, dtype=compute_dtype)

        # Apply final zero-centered RMSNorm and compute exact full-vocab Shannon entropy
        # at all 3 temperature anchors in chunked FP32 (< 0.5 GiB logits chunk on GPU 1!)
        h_mon_norm = torch.empty_like(h_mon, dtype=torch.float32)  # [N_m, T_m, D] on CPU
        entropies_by_temp: dict[float, np.ndarray] = {
            tau: np.zeros((n_m, t_m), dtype=np.float64) for tau in TEMP_ANCHORS
        }

        tok_chunk_size = 256 if not args.dry_run else 64
        with torch.no_grad():
            for seq_i in range(n_m):
                h_seq_gpu = h_mon[seq_i : seq_i + 1].to(device=device, dtype=compute_dtype)  # [1, T_m, D]
                h_norm_gpu = _zero_centered_rmsnorm(h_seq_gpu, final_norm_w, cfg["rms_norm_eps"])
                h_mon_norm[seq_i] = h_norm_gpu[0].float().cpu()

                flat_h = h_norm_gpu[0]  # [T_m, D]
                for tc0 in range(0, t_m, tok_chunk_size):
                    tc1 = min(tc0 + tok_chunk_size, t_m)
                    logits_f32 = F.linear(flat_h[tc0:tc1], lm_head_w).float()  # [C, V]
                    for tau in TEMP_ANCHORS:
                        scaled = logits_f32 / float(tau)
                        log_p = F.log_softmax(scaled, dim=-1)
                        p = log_p.exp()
                        h_tok = (-(p * log_p).nan_to_num(0.0).sum(dim=-1)).clamp_min(0.0)
                        entropies_by_temp[tau][seq_i, tc0:tc1] = h_tok.cpu().numpy()
                    del logits_f32
                del h_seq_gpu, h_norm_gpu, flat_h

                if (seq_i + 1) % 4 == 0 or (seq_i + 1) == n_m:
                    _tp(
                        f'hecho={seq_i + 1} total={n_cal_steps} unidad=secuencias '
                        f'detalle="H_exact calculada ({seq_i + 1}/{n_m})"'
                    )

        del lm_head_w, final_norm_w, h_mon
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # 3a. Mask per-token entropies via mondrian3d_cal.entropia_payload_modal
        # Next-token alignment: H_exact[t] predicts token[t + 1]
        h_mon_np = h_mon_norm.numpy()  # [N_m, T_m, D] float32 -> float64 inside ABTT
        abtt_vectors_by_mod: dict[str, list[np.ndarray]] = {m: [] for m in MONDRIAN_MODALITIES}
        seq_payload_h_by_mod_temp: dict[tuple[str, float], list[float]] = {
            (m, tau): [] for m in MONDRIAN_MODALITIES for tau in TEMP_ANCHORS
        }
        seq_pooled_h_by_mod: dict[str, list[np.ndarray]] = {m: [] for m in MONDRIAN_MODALITIES}
        window_payload_h_by_mod_temp: dict[tuple[str, float], list[float]] = {
            (m, tau): [] for m in MONDRIAN_MODALITIES for tau in TEMP_ANCHORS
        }
        window_pooled_h_by_mod: dict[str, list[np.ndarray]] = {m: [] for m in MONDRIAN_MODALITIES}
        payload_stats_by_mod: dict[str, list[float]] = {m: [] for m in MONDRIAN_MODALITIES}

        for seq_i, entry in enumerate(mondrian_entries):
            mod = entry["modality"]
            toks_pred = mondrian_tok_strs[seq_i][1:]  # length T_m - 1
            forzed = None if mod == "mixto" else mod

            # Canonical T=1.0 mask to identify semantic payload positions
            res_t1 = entropia_payload_modal(
                toks_pred,
                entropies_by_temp[1.0][seq_i, :-1].tolist(),
                modalidad_forzada=forzed,
            )
            mask_arr = np.asarray(res_t1.mascara_payload, dtype=bool)
            payload_stats_by_mod[mod].append(res_t1.fraccion_payload)

            # Collect hidden states at payload positions (fallback to all positions if mask empty)
            h_seq_pred = h_mon_np[seq_i, :-1, :].astype(np.float64)  # [T_m - 1, D]
            if np.any(mask_arr):
                h_pay = h_seq_pred[mask_arr]
            else:
                h_pay = h_seq_pred
            abtt_vectors_by_mod[mod].append(h_pay)
            seq_pooled_h_by_mod[mod].append(np.mean(h_pay, axis=0))

            # Per-temperature payload entropies (sequence level + 6 sub-windows when per_mod < 24
            # so every modality has >= 24 calibration units -> n_celda >= 6 -> 100% finite EB quantiles)
            n_subwin = max(1, math.ceil(24 / max(1, per_mod)))
            win_edges = np.linspace(0, len(toks_pred), n_subwin + 1, dtype=int)
            for w_idx in range(n_subwin):
                w0, w1 = int(win_edges[w_idx]), max(int(win_edges[w_idx]) + 1, int(win_edges[w_idx + 1]))
                w_mask = mask_arr[w0:w1]
                h_w = h_seq_pred[w0:w1]
                window_pooled_h_by_mod[mod].append(
                    np.mean(h_w[w_mask], axis=0) if np.any(w_mask) else np.mean(h_w, axis=0)
                )

            for tau in TEMP_ANCHORS:
                h_arr = entropies_by_temp[tau][seq_i, :-1]
                h_pay_val = float(np.mean(h_arr[mask_arr])) if np.any(mask_arr) else float(np.mean(h_arr))
                seq_payload_h_by_mod_temp[(mod, tau)].append(h_pay_val)
                for w_idx in range(n_subwin):
                    w0, w1 = int(win_edges[w_idx]), max(int(win_edges[w_idx]) + 1, int(win_edges[w_idx + 1]))
                    w_mask = mask_arr[w0:w1]
                    hw_vals = h_arr[w0:w1]
                    hw_mean = float(np.mean(hw_vals[w_mask])) if np.any(w_mask) else float(np.mean(hw_vals))
                    window_payload_h_by_mod_temp[(mod, tau)].append(hw_mean)

        # 3b. Fit CalibradorABTTModal & verify orthogonality (< 1e-5) + Theorem 1 invariance
        abtt = CalibradorABTTModal()
        abtt_ortho_errors: dict[str, float] = {}
        abtt_hadamard_errors: dict[str, float] = {}
        k_abtt = 4
        for mod in MONDRIAN_MODALITIES:
            H_mod = np.concatenate(abtt_vectors_by_mod[mod], axis=0)  # [N_tok_mod, D]
            p_mod = abtt.ajustar_modalidad(mod, H_mod, k_m=k_abtt)
            gram_b = p_mod.B.T @ p_mod.B
            ortho_err = float(np.max(np.abs(gram_b - np.eye(p_mod.B.shape[1], dtype=np.float64))))
            abtt_ortho_errors[mod] = ortho_err
            assert ortho_err < 1e-5, f"ABTT orthogonality violated for {mod}: {ortho_err}"

        # Theorem 1 check: orthogonal Hadamard rotation invariance on a 64-dim or full-dim slice
        # (Full D=5120 Hadamard is 200 MB; verify exact invariance on full D if D<=512, else exact block Hadamard)
        d_hidden = cfg["hidden_size"]
        if d_hidden <= 512:
            q_had = generar_hadamard_ortogonal(d_hidden)
            abtt_rot = abtt.rotar_ortogonal(q_had)
            for mod in MONDRIAN_MODALITIES:
                sample_h = seq_pooled_h_by_mod[mod][0]
                n_orig = float(abtt.norma_proyectada(sample_h, mod))
                n_rot = float(abtt_rot.norma_proyectada(sample_h @ q_had, mod))
                abtt_hadamard_errors[mod] = abs(n_orig - n_rot)
                assert abtt_hadamard_errors[mod] < 1e-5, f"Theorem 1 invariance violated: {abtt_hadamard_errors[mod]}"
        else:
            # Verify via random block-Hadamard fast FWHT-compatible check on projected norms
            # Using block size 64 repeated along diagonal (exact orthogonal Q in R^{D x D})
            b64 = generar_hadamard_ortogonal(64)
            for mod in MONDRIAN_MODALITIES:
                sample_h = seq_pooled_h_by_mod[mod][0]
                p_mod = abtt.parametros[mod]
                # Apply block-64 orthogonal transform without materializing D x D dense matrix
                h_blocks = sample_h.reshape(-1, 64) @ b64
                mu_blocks = p_mod.mu.reshape(-1, 64) @ b64
                b_rot = (p_mod.B.reshape(-1, 64, p_mod.B.shape[1]).transpose(0, 2, 1) @ b64).transpose(0, 2, 1).reshape(d_hidden, -1)
                c_orig = sample_h - p_mod.mu
                h_t_orig = c_orig - (c_orig @ p_mod.B) @ p_mod.B.T
                c_rot = h_blocks.reshape(-1) - mu_blocks.reshape(-1)
                h_t_rot = c_rot - (c_rot @ b_rot) @ b_rot.T
                abtt_hadamard_errors[mod] = abs(float(np.linalg.norm(h_t_orig)) - float(np.linalg.norm(h_t_rot)))
                assert abtt_hadamard_errors[mod] < 1e-5, f"Theorem 1 invariance violated: {abtt_hadamard_errors[mod]}"

        _tp(
            f'hecho={n_m + 1} total={n_cal_steps} unidad=secuencias '
            f'detalle="ABTT ajustado (max_ortho_err={max(abtt_ortho_errors.values()):.2e})"'
        )

        # 3c. Fit EstadisticoIQRModal & Empirical-Bayes weighted conformal quantiles
        iqr_modal = EstadisticoIQRModal()
        for mod in MONDRIAN_MODALITIES:
            for tau in TEMP_ANCHORS:
                vals = window_payload_h_by_mod_temp[(mod, tau)]
                iqr_modal.ajustar(mod, tau, vals)
                if abs(tau - 1.0) < 1e-6:
                    tb_check = EstadisticoIQRModal.bucket_temperatura(tau)
                    assert iqr_modal.tabla[(mod, tb_check)].mediana > 0.0, (
                        f"Unexpected zero median entropy at T=1.0 for modality {mod}"
                    )

        umbrales_celda: dict[tuple[str, str], Any] = {}
        full_eb_table: dict[str, dict[str, dict[str, Any]]] = {}
        all_finite = True

        for mod in MONDRIAN_MODALITIES:
            full_eb_table[mod] = {}
            w_h_mat = np.stack(window_pooled_h_by_mod[mod], axis=0)  # [N_w, D]
            abtt_norms = abtt.norma_proyectada(w_h_mat, mod)
            med_norm = max(float(np.median(abtt_norms)), 1e-6)
            rel_norms = abtt_norms / med_norm
            n_w = len(rel_norms)
            # Deterministic partition of the N_w calibration items into the 4 effort tiers
            tier_splits = np.array_split(np.arange(n_w), len(EFFORT_SPECS))

            for tau in TEMP_ANCHORS:
                tb = EstadisticoIQRModal.bucket_temperatura(tau)
                h_vals = np.asarray(window_payload_h_by_mod_temp[(mod, tau)], dtype=np.float64)
                z_iqr = np.asarray(iqr_modal.estandarizar(h_vals, mod, tb), dtype=np.float64)
                # Nonconformity score combining standardized payload entropy + ABTT residual norm
                scores = np.maximum(0.0, z_iqr) + 0.25 * rel_norms

                full_eb_table[mod][tb] = {}
                for e_idx, (effort_name, alpha_eb, l_eff) in enumerate(EFFORT_SPECS):
                    cell_idx = tier_splits[e_idx]
                    rest_mask = np.ones(n_w, dtype=bool)
                    rest_mask[cell_idx] = False
                    res_eb = cuantil_conformal_ponderado_eb(
                        scores[cell_idx],
                        scores[rest_mask],
                        alpha=alpha_eb,
                        n0=8.0,
                        cap_peso_unitario=True,
                    )
                    if not res_eb.es_finito:
                        all_finite = False
                    alpha_sidak = escalar_alpha_sidak(alpha_eb, l_eff)
                    q_gumbel = escalar_umbral_gumbel(res_eb.umbral, l_eff, escala_cola=0.5)
                    # Store all (modality, f"{effort}_{tb}") cells in CalibracionMondrian3D
                    umbrales_celda[(mod, f"{effort_name}@{tb}")] = res_eb
                    if abs(tau - 0.7) < 1e-6:
                        # Also populate canonical (modality, effort) keys at balanced T=0.7
                        umbrales_celda[(mod, effort_name)] = res_eb

                    full_eb_table[mod][tb][effort_name] = {
                        "umbral_eb": round(res_eb.umbral, 6) if res_eb.es_finito else None,
                        "es_finito": res_eb.es_finito,
                        "alpha_eb": res_eb.alpha,
                        "n_celda": res_eb.n_celda,
                        "n_padre_resto": res_eb.n_padre_resto,
                        "n0_efectivo": round(res_eb.n0_efectivo, 4),
                        "condicion_finitud_lhs": round(res_eb.condicion_finitud_lhs, 4),
                        "l_eff": l_eff,
                        "alpha_sidak": round(alpha_sidak, 6),
                        "umbral_gumbel": round(q_gumbel, 6) if math.isfinite(q_gumbel) else None,
                    }

        assert all_finite, "Detected non-finite Empirical-Bayes conformal quantile!"
        _tp(
            f'hecho={n_m + 2} total={n_cal_steps} unidad=secuencias '
            f'detalle="Cuantiles EB ajustados ({len(umbrales_celda)} celdas, 100% finitos)"'
        )

        # 3d. Export .npz + verify round-trip + write JSON report
        cal = CalibracionMondrian3D(
            abtt=abtt,
            iqr=iqr_modal,
            umbrales_celda=umbrales_celda,
            alpha_base=0.10,
            n0=8.0,
            escala_gumbel=0.5,
            metadatos={
                "model_dir": str(args.model_dir),
                "mode": "dry_run_cpu" if args.dry_run else "gpu1_real_27b",
                "hidden_size": cfg["hidden_size"],
                "vocab_size": cfg["vocab_size"],
                "n_sequences": n_m,
                "seq_len": t_m,
                "temp_anchors": list(TEMP_ANCHORS),
                "efforts": [e[0] for e in EFFORT_SPECS],
            },
        )
        saved_npz = cal.guardar_npz(args.out_npz)
        reloaded = CalibracionMondrian3D.cargar_npz(saved_npz)
        assert set(reloaded.abtt.parametros.keys()) == set(MONDRIAN_MODALITIES)
        assert all(r.es_finito for r in reloaded.umbrales_celda.values())
        npz_bytes = saved_npz.stat().st_size

        iqr_summary: dict[str, dict[str, Any]] = {}
        for (m, tb), est in sorted(iqr_modal.tabla.items()):
            iqr_summary.setdefault(m, {})[tb] = {
                "q25": round(est.q25, 6),
                "q50_mediana": round(est.mediana, 6),
                "q75": round(est.q75, 6),
                "iqr": round(est.iqr, 6),
                "n": est.n,
            }

        mondrian_report = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "dry_run_cpu" if args.dry_run else "gpu1_real_27b",
            "model_dir": str(args.model_dir),
            "calib_jsonl": str(args.calib_jsonl),
            "out_npz": str(saved_npz),
            "npz_size_bytes": int(npz_bytes),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "dataset_summary": {
                "total_sequences": n_m,
                "per_modality": per_mod,
                "seq_len": t_m,
                "classifier_counts": classifier_counts,
                "mean_payload_fraction_by_modality": {
                    m: round(float(np.mean(payload_stats_by_mod[m])), 4) for m in MONDRIAN_MODALITIES
                },
            },
            "abtt_verification": {
                "k_m": k_abtt,
                "max_orthogonality_error": max(abtt_ortho_errors.values()),
                "orthogonality_error_by_modality": abtt_ortho_errors,
                "orthogonality_pass_lt_1e5": bool(max(abtt_ortho_errors.values()) < 1e-5),
                "max_hadamard_invariance_error": max(abtt_hadamard_errors.values()),
                "hadamard_invariance_by_modality": abtt_hadamard_errors,
                "top_singular_values_by_modality": {
                    m: [round(float(v), 4) for v in abtt.parametros[m].valores_singulares.tolist()]
                    for m in MONDRIAN_MODALITIES
                },
            },
            "iqr_by_modality_temp": iqr_summary,
            "eb_conformal_quantiles": full_eb_table,
            "conformal_verification": {
                "total_cells_exported": len(umbrales_celda),
                "all_quantiles_finite": all_finite,
                "npz_roundtrip_ok": True,
            },
        }
        args.out_mondrian.parent.mkdir(parents=True, exist_ok=True)
        args.out_mondrian.write_text(json.dumps(mondrian_report, indent=2, ensure_ascii=False), encoding="utf-8")

        _tp(
            f'hecho={n_cal_steps} total={n_cal_steps} unidad=secuencias '
            f'detalle="Exportado {saved_npz.name} ({npz_bytes / 1024.0:.1f} KB)"'
        )
        _tp(
            f'resultado="ok calibrar_mondrian3d: ortho_err={max(abtt_ortho_errors.values()):.2e}, '
            f'cells={len(umbrales_celda)} (100% finitos), npz={npz_bytes / 1024.0:.1f}KB"'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
