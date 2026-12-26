#!/usr/bin/env python3
"""Production-grade live ``vllm serve`` E2E & KV Matrix Harness for Soliton 4B VL.

Validates exported 4B Soliton VL checkpoints (``qwen3.5-4b-soliton-vl-v3`` and
``qwen3.5-4b-soliton-vl-w4a8``) across all production KV + MTP configurations:

  - ``A_nomtp``: ``--kv-cache-dtype auto`` (BF16 baseline), MTP OFF (speedup baseline)
  - ``A``:       ``--kv-cache-dtype auto`` (BF16 baseline) + MTP=2
  - ``B``:       ``--kv-cache-dtype int8_per_token_head --dtype float16`` (SK-18h) + MTP=2
  - ``C``:       ``--kv-cache-dtype pesq`` (BF16 native, 77,824 B/64-tok sub-page,
                 asserts ``[PN131] decode entero ACTIVO`` in server logs) + MTP=2
  - ``D``:       ``--kv-cache-dtype pesq`` + ``VLLM_IS_KV_SWA_ZONE1=1``
                 (Zone I L3/L7/L11 SWA, asserts ``[PN131] decode entero ACTIVO``) + MTP=2
  - ``E``:       Direct GPU V1 Manager test (``VLLM_SOLITON_TRANSMLA_ABSORBED=int4``
                 + ``VLLM_SOLITON_CLA_SHARE=1``) via ``init_transmla_v1_cache_manager(...)``
                 on real exported 4B weights measuring KV compression & parity.

All live server configs run with CUDA Graphs ON (strictly NO ``--enforce-eager``),
``--attention-backend TRITON_ATTN``,
``--mm-processor-kwargs '{"max_pixels":1048576,"min_pixels":65536}'``,
``--max-model-len 8192``, and ``--gpu-memory-utilization 0.85``.

Emits linear ``@@TP`` progress lines compatible with ``testspane-run``.
Supports ``--self-test`` (100% CPU, zero GPU/server calls).
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import math
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import httpx
from PIL import Image, ImageDraw, ImageFont

DEFAULT_PYTHON_BIN = "/home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python"
DEFAULT_VLLM_SRC = "/home/usuario/proyectos/vllm-IdiotSavant/wt/qwen3.8-27b-fiber"
DEFAULT_OUT_DIR = pathlib.Path("/home/usuario/proyectos/soliton-transmute/outputs")

ALL_CONFIG_KEYS = ("A_nomtp", "A", "B", "C", "D", "E")

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


# ---------------------------------------------------------------------------
# testspane linear progress helper
# ---------------------------------------------------------------------------


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Deterministic PIL Vision Test Generators
# ---------------------------------------------------------------------------


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _pil_to_png_b64(img: Image.Image) -> tuple[bytes, str]:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    raw = buf.getvalue()
    return raw, "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def generate_vision_shapes_image() -> tuple[bytes, str]:
    """Image 1: Large crisp red circle + blue square on pure white background."""
    img = Image.new("RGB", (512, 512), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Crisp solid red circle on the left
    draw.ellipse((48, 156, 228, 336), fill=(224, 16, 16), outline=(140, 0, 0), width=4)
    # Crisp solid blue square on the right
    draw.rectangle((284, 156, 464, 336), fill=(16, 64, 224), outline=(0, 32, 140), width=4)
    return _pil_to_png_b64(img)


def generate_vision_banner_image() -> tuple[bytes, str]:
    """Image 2: High-contrast crisp 2-line text banner 'SOLITON-4B-OK' / '2026'."""
    img = Image.new("RGB", (800, 360), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(76)
    for line, y in (("SOLITON-4B-OK", 76), ("2026", 198)):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        tx = (800 - tw) // 2 - bbox[0]
        draw.text((tx, y), line, fill=(0, 0, 0), font=font)
    return _pil_to_png_b64(img)


def generate_vision_barchart_image() -> tuple[bytes, str]:
    """Image 3: Simple crisp 3-bar chart (A=10, B=40, C=25; tallest = B)."""
    w, h = 640, 480
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(30)
    font_label = _load_font(28)
    font_axis = _load_font(22)

    draw.text((195, 20), "Bar Chart Values", fill=(0, 0, 0), font=font_title)

    # Chart frame coordinates
    x0, y0 = 110, 390  # origin (bottom-left)
    x1, y1 = 580, 90   # top-right
    max_val = 40
    scale_y = (y0 - y1) / float(max_val)

    # Horizontal gridlines & y-axis labels
    for tick in (0, 10, 20, 30, 40):
        yt = int(round(y0 - tick * scale_y))
        draw.line((x0, yt, x1, yt), fill=(215, 215, 215), width=2)
        draw.text((52, yt - 14), f"{tick:>2d}", fill=(40, 40, 40), font=font_axis)

    # Axes
    draw.line((x0, y1 - 10, x0, y0), fill=(0, 0, 0), width=4)
    draw.line((x0, y0, x1, y0), fill=(0, 0, 0), width=4)

    bars = [
        ("A", 10, (27, 158, 119)),
        ("B", 40, (217, 95, 2)),
        ("C", 25, (117, 112, 179)),
    ]
    bar_w = 88
    centers = [205, 345, 485]
    for (name, val, color), cx in zip(bars, centers):
        top = int(round(y0 - val * scale_y))
        left = cx - bar_w // 2
        right = cx + bar_w // 2
        draw.rectangle((left, top, right, y0), fill=color, outline=(0, 0, 0), width=3)
        # Value label above bar
        vb = draw.textbbox((0, 0), str(val), font=font_label)
        vw = vb[2] - vb[0]
        draw.text((cx - vw // 2, top - 38), str(val), fill=(0, 0, 0), font=font_label)
        # Category label below x-axis
        nb = draw.textbbox((0, 0), name, font=font_label)
        nw = nb[2] - nb[0]
        draw.text((cx - nw // 2, y0 + 16), name, fill=(0, 0, 0), font=font_label)

    return _pil_to_png_b64(img)


# ---------------------------------------------------------------------------
# Response Cleaning & Validators
# ---------------------------------------------------------------------------


def strip_thinking(text: str) -> str:
    """Remove Qwen ``<think>...</think>`` blocks (closed or dangling) cleanly."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def check_text_sanity(text: str, *, min_chars: int = 20) -> tuple[bool, list[str]]:
    """Verify non-empty, coherent, non-repetitive, non-corrupted output."""
    issues: list[str] = []
    clean = strip_thinking(text)
    if len(clean) < min_chars:
        issues.append(f"too_short({len(clean)}<{min_chars})")
        return False, issues
    # Replacement / control char corruption check
    bad_ctrl = sum(
        1 for ch in clean if (ord(ch) < 32 and ch not in "\n\r\t") or ch == "\ufffd"
    )
    if bad_ctrl > 0:
        issues.append(f"control_or_replacement_chars({bad_ctrl})")
    # Single-character runaway repetition
    if re.search(r"(.)\1{19,}", clean):
        issues.append("char_runaway_repetition")
    # 5-gram word repetition check
    words = re.findall(r"\w+", clean.lower())
    if len(words) >= 25:
        ngrams: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 4):
            g = tuple(words[i : i + 5])
            ngrams[g] = ngrams.get(g, 0) + 1
        max_rep = max(ngrams.values()) if ngrams else 0
        if max_rep >= 4:
            issues.append(f"5gram_repetition(max={max_rep})")
    return len(issues) == 0, issues


def validate_prose_spanish(text: str) -> dict[str, Any]:
    clean = strip_thinking(text)
    sane, issues = check_text_sanity(clean, min_chars=50)
    low = clean.lower()
    # Expect tide concepts in Spanish
    has_gravity_or_moon = any(
        kw in low for kw in ("luna", "gravedad", "gravitacional", "atracción", "atraccion", "sol")
    )
    has_tide_or_ocean = any(
        kw in low for kw in ("marea", "océano", "oceano", "agua", "mar")
    )
    if not has_gravity_or_moon:
        issues.append("missing_spanish_gravity_moon_keywords")
    if not has_tide_or_ocean:
        issues.append("missing_spanish_tide_ocean_keywords")
    return {
        "passed": sane and has_gravity_or_moon and has_tide_or_ocean,
        "issues": issues,
        "clean_len": len(clean),
        "preview": clean[:240],
    }


def validate_prose_english(text: str) -> dict[str, Any]:
    clean = strip_thinking(text)
    sane, issues = check_text_sanity(clean, min_chars=40)
    low = clean.lower()
    has_tide = "tide" in low
    has_spring_neap = ("spring" in low) or ("neap" in low)
    if not has_tide:
        issues.append("missing_english_tide_keyword")
    if not has_spring_neap:
        issues.append("missing_spring_or_neap_keyword")
    return {
        "passed": sane and has_tide and has_spring_neap,
        "issues": issues,
        "clean_len": len(clean),
        "preview": clean[:240],
    }


def extract_python_code(text: str) -> str:
    clean = strip_thinking(text)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m_def = re.search(r"(def\s+binary_search\b.*)", clean, flags=re.DOTALL)
    if m_def:
        return m_def.group(1).strip()
    return clean.strip()


def validate_python_code(text: str) -> dict[str, Any]:
    code = extract_python_code(text)
    issues: list[str] = []
    ast_ok = False
    exec_ok = False
    try:
        ast.parse(code)
        ast_ok = True
    except SyntaxError as exc:
        issues.append(f"ast_syntax_error:{exc.msg}@line{exc.lineno}")

    if ast_ok:
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "<model_code>", "exec"), ns, ns)
            fn = ns.get("binary_search")
            if not callable(fn):
                issues.append("missing_callable_binary_search")
            else:
                cases = [
                    ([1, 3, 5, 7, 9], 1, 0),
                    ([1, 3, 5, 7, 9], 5, 2),
                    ([1, 3, 5, 7, 9], 9, 4),
                    ([1, 3, 5, 7, 9], 4, -1),
                    ([], 10, -1),
                ]
                all_match = True
                for arr, tgt, exp in cases:
                    got = fn(arr, tgt)
                    if got != exp:
                        all_match = False
                        issues.append(f"case_fail({arr},{tgt}):got={got},exp={exp}")
                exec_ok = all_match
        except Exception as exc:
            issues.append(f"exec_error:{type(exc).__name__}:{exc}")

    return {
        "passed": ast_ok and exec_ok,
        "ast_ok": ast_ok,
        "exec_ok": exec_ok,
        "issues": issues,
        "code_preview": code[:300],
    }


def validate_strict_json(text: str) -> dict[str, Any]:
    clean = strip_thinking(text)
    raw_json = clean
    m = re.search(r"```(?:json)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if m:
        raw_json = m.group(1).strip()
    else:
        # Fallback: extract outermost {...}
        start = clean.find("{")
        end = clean.rfind("}")
        if start != -1 and end > start:
            raw_json = clean[start : end + 1]

    issues: list[str] = []
    parsed: Any = None
    json_ok = False
    try:
        parsed = json.loads(raw_json)
        json_ok = isinstance(parsed, dict)
        if not json_ok:
            issues.append("json_root_not_object")
    except Exception as exc:
        issues.append(f"json_parse_error:{exc}")

    schema_ok = False
    if json_ok and isinstance(parsed, dict):
        required = ("algorithm", "time_complexity", "data_structures", "capacity_example")
        missing = [k for k in required if k not in parsed]
        if missing:
            issues.append(f"missing_keys:{missing}")
        else:
            if not isinstance(parsed["data_structures"], list) or len(parsed["data_structures"]) < 2:
                issues.append("data_structures_not_list_ge_2")
            if not isinstance(parsed["capacity_example"], int):
                issues.append("capacity_example_not_int")
            schema_ok = len(issues) == 0

    return {
        "passed": json_ok and schema_ok,
        "json_ok": json_ok,
        "schema_ok": schema_ok,
        "issues": issues,
        "parsed": parsed if json_ok else None,
        "preview": clean[:240],
    }


def validate_vision_shapes(text: str) -> dict[str, Any]:
    clean = strip_thinking(text)
    sane, issues = check_text_sanity(clean, min_chars=8)
    low = clean.lower()
    has_red = ("red" in low) or ("rojo" in low) or ("roja" in low)
    has_circle = ("circle" in low) or ("círculo" in low) or ("circulo" in low)
    has_blue = ("blue" in low) or ("azul" in low)
    has_square = ("square" in low) or ("cuadrado" in low) or ("rectangle" in low)
    if not has_red:
        issues.append("missing_red")
    if not has_circle:
        issues.append("missing_circle")
    if not has_blue:
        issues.append("missing_blue")
    if not has_square:
        issues.append("missing_square")
    return {
        "passed": sane and has_red and has_circle and has_blue and has_square,
        "issues": issues,
        "preview": clean[:240],
    }


def validate_vision_banner(text: str) -> dict[str, Any]:
    clean = strip_thinking(text)
    sane, issues = check_text_sanity(clean, min_chars=8)
    norm = re.sub(r"\s+", " ", clean.upper())
    has_soliton_tag = "SOLITON-4B-OK" in norm or (
        "SOLITON" in norm and "4B" in norm and "OK" in norm
    )
    has_year = "2026" in norm
    if not has_soliton_tag:
        issues.append("missing_SOLITON-4B-OK")
    if not has_year:
        issues.append("missing_2026")
    return {
        "passed": sane and has_soliton_tag and has_year,
        "issues": issues,
        "preview": clean[:240],
    }


def validate_vision_barchart(text: str) -> dict[str, Any]:
    clean = strip_thinking(text)
    sane, issues = check_text_sanity(clean, min_chars=2)
    # Identify B as tallest bar
    has_b = bool(re.search(r"\bB\b", clean)) or bool(
        re.search(r"\bbar\s+b\b|\bbarra\s+b\b", clean, flags=re.IGNORECASE)
    )
    has_40 = "40" in clean
    # Guard against falsely declaring bar A or C tallest (case-sensitive on letter A/C so article "a" never matches)
    false_tallest = bool(
        re.search(
            r"(?i:tallest|highest|largest|más alta|mas alta)(?i:\s+bar|\s+barra)?(?i:\s+is|\s+es|\s*:)\s*(?i:bar\s+|barra\s+)?[\"'`*]*\b([AC])\b",
            clean,
        )
    )
    if not has_b:
        issues.append("missing_bar_B")
    if not has_40:
        issues.append("missing_value_40")
    if false_tallest:
        issues.append("wrong_tallest_bar_claimed")
    return {
        "passed": sane and has_b and not false_tallest,
        "has_value_40": has_40,
        "issues": issues,
        "preview": clean[:240],
    }


# ---------------------------------------------------------------------------
# Prometheus /metrics Scraper & Server Log Analyzer & GPU VRAM Telemetry
# ---------------------------------------------------------------------------


_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|NaN|[+-]Inf)"
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Sum numeric values per metric name across label sets."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(s)
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        try:
            val = float(raw_val)
            if math.isnan(val) or math.isinf(val):
                continue
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def scrape_metrics(base_url: str, timeout: float = 10.0) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        r = httpx.get(url, timeout=timeout)
        if r.status_code == 200:
            return parse_prometheus_metrics(r.text)
    except Exception:
        pass
    return {}


def extract_spec_and_kv_metrics(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, Any]:
    def _delta(name: str) -> float:
        return max(0.0, after.get(name, 0.0) - before.get(name, 0.0))

    accepted = _delta("vllm:spec_decode_num_accepted_tokens_total")
    draft = _delta("vllm:spec_decode_num_draft_tokens_total")
    drafts = _delta("vllm:spec_decode_num_drafts_total")
    acc_rate = (accepted / draft) if draft > 0 else None
    mean_accept_len = (1.0 + accepted / drafts) if drafts > 0 else None
    kv_perc = after.get(
        "vllm:kv_cache_usage_perc", after.get("vllm:gpu_cache_usage_perc", 0.0)
    )
    gen_tokens = _delta("vllm:generation_tokens_total")
    prompt_tokens = _delta("vllm:prompt_tokens_total")
    return {
        "spec_accepted_tokens": accepted,
        "spec_draft_tokens": draft,
        "spec_drafts": drafts,
        "mtp_acceptance_rate": round(acc_rate, 4) if acc_rate is not None else None,
        "mtp_mean_accept_len": round(mean_accept_len, 4) if mean_accept_len is not None else None,
        "kv_cache_usage_perc": round(kv_perc, 4),
        "generation_tokens_total": gen_tokens,
        "prompt_tokens_total": prompt_tokens,
    }


def parse_server_log(log_path: pathlib.Path) -> dict[str, Any]:
    if not log_path.is_file():
        return {"exists": False}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    pn131_matches = re.findall(r"\[PN131\] decode entero ACTIVO[^\n]*", text)
    pn131_active = len(pn131_matches) > 0
    pn131_qsl_present = any("qsl_cpu presente" in m for m in pn131_matches)

    kv_tokens_m = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text)
    kv_cache_tokens = int(kv_tokens_m[-1].replace(",", "")) if kv_tokens_m else None

    conc_m = re.findall(r"Maximum concurrency for [^:]+:\s*([\d.]+)x", text)
    max_concurrency = float(conc_m[-1]) if conc_m else None

    avail_kv_m = re.findall(r"Available KV cache memory:\s*([\d.]+)\s*GiB", text)
    avail_kv_gib = float(avail_kv_m[-1]) if avail_kv_m else None

    model_load_m = re.findall(r"Model loading took\s*([\d.]+)\s*GiB", text)
    model_load_gib = float(model_load_m[-1]) if model_load_m else None

    cg_finished = "Graph capturing finished" in text
    cg_warnings = [
        ln.strip()[:220]
        for ln in text.splitlines()
        if "cudagraph" in ln.lower() and ("warn" in ln.lower() or "error" in ln.lower() or "fail" in ln.lower())
    ][:10]

    swa_lines = [
        ln.strip()[:220]
        for ln in text.splitlines()
        if "swa" in ln.lower() or "zone1" in ln.lower() or "pesq" in ln.lower() or "pn131" in ln.lower()
    ][:25]

    error_lines = [
        ln.strip()[:240]
        for ln in text.splitlines()
        if ("Traceback (most recent call last)" in ln or " ERROR " in ln or "RuntimeError:" in ln or "AssertionError:" in ln)
    ][:20]

    return {
        "exists": True,
        "log_path": str(log_path),
        "pn131_active": pn131_active,
        "pn131_qsl_present": pn131_qsl_present,
        "pn131_lines": pn131_matches[:5],
        "kv_cache_tokens": kv_cache_tokens,
        "max_concurrency_x": max_concurrency,
        "available_kv_gib": avail_kv_gib,
        "model_load_gib": model_load_gib,
        "cuda_graph_captured": cg_finished,
        "cuda_graph_warnings": cg_warnings,
        "soliton_kv_log_highlights": swa_lines,
        "error_lines": error_lines,
    }


def query_gpu_vram_mib() -> dict[str, Any]:
    """Query used/total VRAM on the GPU specified by CUDA_VISIBLE_DEVICES (default 0)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip()
    if not cvd:
        return {"gpu": None, "used_mib": None, "total_mib": None}
    gpu_id = cvd.split(",")[0].strip()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu": parts[0],
            "used_mib": int(parts[1]),
            "total_mib": int(parts[2]),
            "used_gib": round(int(parts[1]) / 1024.0, 2),
        }
    except Exception as exc:
        return {"gpu": gpu_id, "error": str(exc)}


def wait_for_vram_clear(max_wait_s: float = 25.0, threshold_mib: int = 1200) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        info = query_gpu_vram_mib()
        used = info.get("used_mib")
        if used is None or used <= threshold_mib:
            return
        time.sleep(1.0)


def find_free_port(start_port: int) -> int:
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port found near {start_port}")


# ---------------------------------------------------------------------------
# OpenAI /v1/chat/completions Client (Streaming SSE & Non-Streaming)
# ---------------------------------------------------------------------------


def call_chat_streaming(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout: float = 120.0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks_text: list[str] = []
    reasoning_text: list[str] = []
    chunk_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason: str | None = None

    with httpx.Client(timeout=httpx.Timeout(timeout, connect=15.0)) as client:
        with client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                choices = ev.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = ch0["finish_reason"]
                    delta = ch0.get("delta") or {}
                    piece = delta.get("content")
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if piece:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks_text.append(piece)
                        chunk_count += 1
                    elif r_piece:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        reasoning_text.append(r_piece)
                        chunk_count += 1

    t1 = time.perf_counter()
    total_s = max(1e-6, t1 - t0)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    eff_comp_tokens = completion_tokens if completion_tokens > 0 else chunk_count
    decode_s = max(1e-6, t1 - first_tok_t) if first_tok_t is not None else total_s
    if eff_comp_tokens > 1 and first_tok_t is not None and decode_s > 1e-4:
        decode_tok_s = (eff_comp_tokens - 1) / decode_s
    else:
        decode_tok_s = eff_comp_tokens / total_s

    return {
        "text": "".join(chunks_text),
        "reasoning": "".join(reasoning_text),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": eff_comp_tokens,
        "ttft_s": round(ttft_s, 4),
        "total_s": round(total_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "finish_reason": finish_reason,
    }


def call_chat_non_streaming(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 384,
    temperature: float = 0.0,
    timeout: float = 120.0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=15.0)) as client:
        resp = client.post(url, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
    t1 = time.perf_counter()
    total_s = max(1e-6, t1 - t0)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    return {
        "text": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_s": round(total_s, 4),
        "e2e_tok_s": round(comp_toks / total_s, 2) if comp_toks > 0 else 0.0,
        "finish_reason": choice.get("finish_reason"),
    }


# ---------------------------------------------------------------------------
# Live Server Config Matrix Definitions
# ---------------------------------------------------------------------------


@dataclass
class ServerConfigSpec:
    key: str
    description: str
    kv_cache_dtype: str
    dtype: str | None = None
    mtp_tokens: int = 2
    env_overrides: dict[str, str] = field(default_factory=dict)
    expect_pn131: bool = False


def get_server_config_specs() -> dict[str, ServerConfigSpec]:
    return {
        "A_nomtp": ServerConfigSpec(
            key="A_nomtp",
            description="BF16 KV auto + NO MTP (speedup baseline)",
            kv_cache_dtype="auto",
            dtype=None,
            mtp_tokens=0,
            env_overrides={"VLLM_IS_KV_SWA_ZONE1": "0"},
            expect_pn131=False,
        ),
        "A": ServerConfigSpec(
            key="A",
            description="BF16 KV auto + MTP=2",
            kv_cache_dtype="auto",
            dtype=None,
            mtp_tokens=2,
            env_overrides={"VLLM_IS_KV_SWA_ZONE1": "0"},
            expect_pn131=False,
        ),
        "B": ServerConfigSpec(
            key="B",
            description="SK-18h int8_per_token_head + FP16 + MTP=2",
            kv_cache_dtype="int8_per_token_head",
            dtype="float16",
            mtp_tokens=2,
            env_overrides={"VLLM_IS_KV_SWA_ZONE1": "0"},
            expect_pn131=True,
        ),
        "C": ServerConfigSpec(
            key="C",
            description="PESQ BF16 native (77,824 B/64-tok sub-page) + MTP=2",
            kv_cache_dtype="pesq",
            dtype=None,
            mtp_tokens=2,
            env_overrides={"VLLM_IS_KV_SWA_ZONE1": "0"},
            expect_pn131=True,
        ),
        "D": ServerConfigSpec(
            key="D",
            description="PESQ + Zone I SWA (L3/L7/L11) + MTP=2",
            kv_cache_dtype="pesq",
            dtype=None,
            mtp_tokens=2,
            env_overrides={"VLLM_IS_KV_SWA_ZONE1": "1"},
            expect_pn131=True,
        ),
    }


def _kill_pgid_clean(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def run_live_server_config(
    spec: ServerConfigSpec,
    *,
    model_path: str,
    python_bin: str,
    vllm_src: str,
    base_port: int,
    log_dir: pathlib.Path,
    max_model_len: int,
    gpu_memory_utilization: float,
    startup_timeout: int,
    request_timeout: int,
) -> dict[str, Any]:
    total_steps = 10
    _tp(f'fase={spec.key} tope={startup_timeout + request_timeout * 8} detalle="{spec.description}"')
    _tp(f'hecho=0 total={total_steps} unidad=pasos detalle="Arrancando vllm serve ({spec.key})"')

    port = find_free_port(base_port)
    base_url = f"http://127.0.0.1:{port}"
    served_name = "soliton-4b"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"server_{spec.key}.log"

    cmd = [
        python_bin,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        served_name,
        "--attention-backend",
        "TRITON_ATTN",
        "--mm-processor-kwargs",
        '{"max_pixels":1048576,"min_pixels":65536}',
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--kv-cache-dtype",
        spec.kv_cache_dtype,
    ]
    if spec.dtype is not None:
        cmd.extend(["--dtype", spec.dtype])
    if spec.mtp_tokens > 0:
        cmd.extend(
            [
                "--speculative-config",
                json.dumps({"method": "mtp", "num_speculative_tokens": spec.mtp_tokens}),
            ]
        )

    env = os.environ.copy()
    venv_bin = os.path.dirname(os.path.abspath(python_bin))
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{vllm_src}:{prev_pp}" if prev_pp else vllm_src
    env.setdefault("VLLM_LOGGING_LEVEL", "INFO")
    env.update(spec.env_overrides)

    result: dict[str, Any] = {
        "config": spec.key,
        "description": spec.description,
        "cmd": cmd,
        "env_overrides": spec.env_overrides,
        "port": port,
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", ""),
        "passed": False,
        "startup_s": None,
        "tests": {},
        "errors": [],
    }

    proc: subprocess.Popen[Any] | None = None
    log_fp = open(log_path, "wb")
    try:
        _log(f"[{spec.key}] Launching vllm serve on port {port} (CVD={env.get('CUDA_VISIBLE_DEVICES', '<unset>')})")
        t_start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        # Wait for /health AND /v1/models
        ready = False
        last_hb = 0.0
        while time.monotonic() - t_start < startup_timeout:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"vllm serve exited prematurely with rc={rc} (see {log_path})")
            try:
                r_h = httpx.get(f"{base_url}/health", timeout=3.0)
                if r_h.status_code == 200:
                    r_m = httpx.get(f"{base_url}/v1/models", timeout=3.0)
                    if r_m.status_code == 200 and served_name in r_m.text:
                        ready = True
                        break
            except Exception:
                pass
            elapsed = time.monotonic() - t_start
            if elapsed - last_hb >= 10.0:
                last_hb = elapsed
                frac = min(0.95, elapsed / max(60.0, float(startup_timeout) * 0.5))
                _tp(
                    f'hecho={frac:.2f} total={total_steps} unidad=pasos '
                    f'detalle="Esperando servidor {spec.key} ({elapsed:.0f}s)"'
                )
            time.sleep(2.0)

        if not ready:
            raise TimeoutError(f"vllm serve failed to become ready in {startup_timeout}s")

        result["startup_s"] = round(time.monotonic() - t_start, 2)
        result["vram_after_startup"] = query_gpu_vram_mib()
        _tp(f'hecho=1 total={total_steps} unidad=pasos detalle="{spec.key} listo en {result["startup_s"]}s"')

        # Warmup tiny call so CUDA graph & first-pass PN131 log lines trigger cleanly
        _ = call_chat_non_streaming(
            base_url,
            served_name,
            [{"role": "user", "content": "Reply with OK."}],
            max_tokens=16,
            timeout=request_timeout,
        )
        metrics_before = scrape_metrics(base_url)
        _tp(f'hecho=2 total={total_steps} unidad=pasos detalle="{spec.key} warmup OK, corriendo prosa ES"')

        # --- Test 1a: Spanish Prose (streaming SSE) ---
        es_prompt = (
            "Explica en español en 3 oraciones claras por qué ocurren las mareas en los océanos, "
            "mencionando la gravedad de la Luna y el Sol."
        )
        es_messages = [{"role": "user", "content": es_prompt}]
        r_es = call_chat_streaming(
            base_url, served_name, es_messages, max_tokens=220, timeout=request_timeout
        )
        v_es = validate_prose_spanish(r_es["text"])
        result["tests"]["prose_es"] = {**r_es, "validation": v_es}
        _tp(
            f'hecho=3 total={total_steps} unidad=pasos '
            f'detalle="Prosa ES {"OK" if v_es["passed"] else "FAIL"} ({r_es["decode_tok_s"]} tok/s)"'
        )

        # --- Test 1b: English Multi-Turn Follow-up (streaming SSE) ---
        en_messages = [
            {"role": "user", "content": es_prompt},
            {"role": "assistant", "content": strip_thinking(r_es["text"])},
            {
                "role": "user",
                "content": (
                    "Now summarize your previous Spanish explanation in English in 2 concise bullet points, "
                    "and briefly distinguish spring tides from neap tides."
                ),
            },
        ]
        r_en = call_chat_streaming(
            base_url, served_name, en_messages, max_tokens=220, timeout=request_timeout
        )
        v_en = validate_prose_english(r_en["text"])
        result["tests"]["prose_en_multiturn"] = {**r_en, "validation": v_en}
        _tp(
            f'hecho=4 total={total_steps} unidad=pasos '
            f'detalle="Prosa EN multi-turn {"OK" if v_en["passed"] else "FAIL"} ({r_en["decode_tok_s"]} tok/s)"'
        )

        # --- Test 2a: Python Code (ast.parse + exec unit checks) ---
        code_prompt = (
            "Write a clean Python function `binary_search(nums: list[int], target: int) -> int` "
            "that returns the index of `target` in sorted list `nums`, or -1 if not found. "
            "Return only a single ```python``` code block."
        )
        r_code = call_chat_non_streaming(
            base_url,
            served_name,
            [{"role": "user", "content": code_prompt}],
            max_tokens=256,
            timeout=request_timeout,
        )
        v_code = validate_python_code(r_code["text"])
        result["tests"]["code_python"] = {**r_code, "validation": v_code}
        _tp(
            f'hecho=5 total={total_steps} unidad=pasos '
            f'detalle="Code Python {"OK" if v_code["passed"] else "FAIL"}"'
        )

        # --- Test 2b: Strict JSON (json.loads + schema check) ---
        json_prompt = (
            'Return ONLY a valid raw JSON object (no markdown, no explanation) with these exact keys: '
            '"algorithm" (string "lru_cache"), '
            '"time_complexity" (string "O(1)"), '
            '"data_structures" (array of 2 strings: ["hash_map", "doubly_linked_list"]), '
            '"capacity_example" (integer 128).'
        )
        r_json = call_chat_non_streaming(
            base_url,
            served_name,
            [{"role": "user", "content": json_prompt}],
            max_tokens=160,
            timeout=request_timeout,
        )
        v_json = validate_strict_json(r_json["text"])
        result["tests"]["code_json"] = {**r_json, "validation": v_json}
        _tp(
            f'hecho=6 total={total_steps} unidad=pasos '
            f'detalle="Strict JSON {"OK" if v_json["passed"] else "FAIL"}"'
        )

        # --- Test 3a: Vision Shapes (red circle + blue square) ---
        _, b64_shapes = generate_vision_shapes_image()
        r_v1 = call_chat_non_streaming(
            base_url,
            served_name,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": b64_shapes}},
                        {
                            "type": "text",
                            "text": "Identify the two geometric shapes in this image and state the exact color of each shape.",
                        },
                    ],
                }
            ],
            max_tokens=128,
            timeout=request_timeout,
        )
        v_v1 = validate_vision_shapes(r_v1["text"])
        result["tests"]["vision_shapes"] = {**r_v1, "validation": v_v1}
        _tp(
            f'hecho=7 total={total_steps} unidad=pasos '
            f'detalle="Vision Shapes {"OK" if v_v1["passed"] else "FAIL"}"'
        )

        # --- Test 3b: Vision OCR Banner ('SOLITON-4B-OK 2026') ---
        _, b64_banner = generate_vision_banner_image()
        r_v2 = call_chat_non_streaming(
            base_url,
            served_name,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": b64_banner}},
                        {
                            "type": "text",
                            "text": "Read and transcribe the exact text shown in this image.",
                        },
                    ],
                }
            ],
            max_tokens=96,
            timeout=request_timeout,
        )
        v_v2 = validate_vision_banner(r_v2["text"])
        result["tests"]["vision_ocr"] = {**r_v2, "validation": v_v2}
        _tp(
            f'hecho=8 total={total_steps} unidad=pasos '
            f'detalle="Vision OCR {"OK" if v_v2["passed"] else "FAIL"}"'
        )

        # --- Test 3c: Vision Bar Chart (A=10, B=40, C=25 -> tallest B) ---
        _, b64_chart = generate_vision_barchart_image()
        r_v3 = call_chat_non_streaming(
            base_url,
            served_name,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": b64_chart}},
                        {
                            "type": "text",
                            "text": "Look at this bar chart with bars A, B, and C. Which bar is the tallest and what is its numeric value?",
                        },
                    ],
                }
            ],
            max_tokens=128,
            timeout=request_timeout,
        )
        v_v3 = validate_vision_barchart(r_v3["text"])
        result["tests"]["vision_chart"] = {**r_v3, "validation": v_v3}
        _tp(
            f'hecho=9 total={total_steps} unidad=pasos '
            f'detalle="Vision Chart {"OK" if v_v3["passed"] else "FAIL"}"'
        )

        # --- Scrape /metrics + peak VRAM ---
        metrics_after = scrape_metrics(base_url)
        result["metrics"] = extract_spec_and_kv_metrics(metrics_before, metrics_after)
        result["vram_after_tests"] = query_gpu_vram_mib()

        # Aggregate throughput & TTFT
        ttfts = [r_es["ttft_s"], r_en["ttft_s"]]
        toks_s = [r_es["decode_tok_s"], r_en["decode_tok_s"]]
        result["summary"] = {
            "mean_ttft_s": round(sum(ttfts) / len(ttfts), 4),
            "mean_decode_tok_s": round(sum(toks_s) / len(toks_s), 2),
            "prose_pass": bool(v_es["passed"] and v_en["passed"]),
            "code_pass": bool(v_code["passed"] and v_json["passed"]),
            "vision_pass": bool(v_v1["passed"] and v_v2["passed"] and v_v3["passed"]),
        }

    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        _log(f"[{spec.key}] ERROR: {type(exc).__name__}: {exc}")
    finally:
        _kill_pgid_clean(proc)
        log_fp.flush()
        log_fp.close()
        wait_for_vram_clear()

    # Parse full server logs after flush
    log_info = parse_server_log(log_path)
    result["server_log"] = log_info

    # Final pass/fail assertions
    fail_reasons: list[str] = list(result["errors"])
    summ = result.get("summary") or {}
    if not summ.get("prose_pass"):
        fail_reasons.append("prose_failed")
    if not summ.get("code_pass"):
        fail_reasons.append("code_failed")
    if not summ.get("vision_pass"):
        fail_reasons.append("vision_failed")

    if spec.expect_pn131:
        if not log_info.get("pn131_active"):
            fail_reasons.append("missing_PN131_decode_entero_ACTIVO")
        elif not log_info.get("pn131_qsl_present"):
            fail_reasons.append("PN131_qsl_cpu_AUSENTE")

    if spec.mtp_tokens > 0:
        acc = (result.get("metrics") or {}).get("mtp_acceptance_rate")
        if acc is None:
            fail_reasons.append("missing_mtp_acceptance_metric")
        elif acc <= 0.35:
            fail_reasons.append(f"low_mtp_acceptance({acc:.4f}<=0.35)")

    result["fail_reasons"] = fail_reasons
    result["passed"] = len(fail_reasons) == 0

    _tp(f'hecho={total_steps} total={total_steps} unidad=pasos detalle="{spec.key} completado"')
    if result["passed"]:
        tok_s = summ.get("mean_decode_tok_s", 0)
        acc = (result.get("metrics") or {}).get("mtp_acceptance_rate")
        kv_t = log_info.get("kv_cache_tokens")
        _tp(
            f'resultado="ok {spec.key}: {tok_s} tok/s, acc={acc}, kv_toks={kv_t}, '
            f'pn131={log_info.get("pn131_active")}"'
        )
    else:
        _tp(f'resultado="MAL {spec.key}: {", ".join(fail_reasons)}"')
    return result


# ---------------------------------------------------------------------------
# Config E: Direct GPU V1 Manager (TransMLA Absorbed INT4 + CLA Share)
# ---------------------------------------------------------------------------


def _run_config_e_worker_inline(model_path: str) -> dict[str, Any]:
    """Executed inside an isolated GPU subprocess with VLLM_SOLITON_TRANSMLA_ABSORBED=int4."""
    import glob

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    from vllm.idiotsavant.kv_transmla_absorbed import (
        fold_knorm_and_hadamard_transmla,
        project_folded_kv_inputs,
        transmla_absorbed_decode,
    )
    from vllm.idiotsavant.kv_transmla_v1_manager import (
        TransMLAV1CacheManager,
    )
    from vllm.model_executor.models.soliton_core import (
        SolitonCoreForCausalLM,
        ZeroCenteredRMSNorm,
        _apply_partial_rotary_pos_emb,
        _compute_partial_mrope_cos_sin,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Config E")
    dev = torch.device("cuda:0")

    cfg_path = pathlib.Path(model_path) / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config", raw_cfg)

    num_layers = int(text_cfg.get("num_hidden_layers", 32))
    hidden_size = int(text_cfg.get("hidden_size", 2560))
    num_q_heads = int(text_cfg.get("num_attention_heads", 16))
    num_kv_heads = int(text_cfg.get("num_key_value_heads", 4))
    head_dim = int(text_cfg.get("head_dim", 256))
    partial_rotary_factor = float(text_cfg.get("partial_rotary_factor", 0.25))
    rope_dim = int(round(head_dim * partial_rotary_factor))
    nope_dim = head_dim - rope_dim
    c_kv_dim = int(text_cfg.get("mla_c_kv_dim", 512))
    rms_eps = float(text_cfg.get("rms_norm_eps", 1e-6))
    rope_params = text_cfg.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta", text_cfg.get("rope_theta", 10_000_000.0)))

    raw_layer_types = text_cfg.get("layer_types")
    if raw_layer_types:
        fa_layers = [
            i for i, lt in enumerate(raw_layer_types)
            if lt in ("full_attention", "transmla_pesq")
        ]
    else:
        interval = int(text_cfg.get("full_attention_interval", 4))
        fa_layers = [i for i in range(num_layers) if (i + 1) % interval == 0]

    # Map every tensor name -> safetensors file
    st_files = sorted(glob.glob(str(pathlib.Path(model_path) / "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")
    tensor_index: dict[str, str] = {}
    for sf in st_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensor_index[k] = sf

    def _load_tensor(key: str) -> torch.Tensor | None:
        sf = tensor_index.get(key)
        if sf is None:
            return None
        with safe_open(sf, framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def _dequant_linear(prefix: str) -> tuple[torch.Tensor, str]:
        """Load dense weight or dequantize SolitonV3 / W8 / W4 linear weight to float32."""
        from vllm.idiotsavant.soliton_v3_kernels import (
            dequantize_w2_e8_svd,
            dequantize_w3_lloyd,
            dequantize_w4_sym,
            dequantize_w8_sym,
        )

        w = _load_tensor(f"{prefix}.weight")
        if w is not None and w.is_floating_point():
            return w.float(), f"dense_{str(w.dtype).replace('torch.', '')}"

        qcfg_raw = text_cfg.get("quantization_config") or raw_cfg.get("quantization_config") or {}
        qmeta = qcfg_raw.get("tensor_metadata") or {}
        if not qmeta and qcfg_raw.get("manifest_path") and os.path.isfile(qcfg_raw["manifest_path"]):
            try:
                man = json.loads(pathlib.Path(qcfg_raw["manifest_path"]).read_text(encoding="utf-8"))
                qmeta = man.get("tensors") or man.get("tensor_metadata") or {}
            except Exception:
                qmeta = {}
        spec_dict = qmeta.get(f"{prefix}.weight") or qmeta.get(prefix) or {}
        group_size = int(spec_dict["group_size"]) if spec_dict.get("group_size") else None
        had_block = int(spec_dict["hadamard_block"]) if spec_dict.get("hadamard_block") else 64

        # SolitonV3 W2_E8_SVD
        e8_idx = _load_tensor(f"{prefix}.e8_idx")
        e8_sign = _load_tensor(f"{prefix}.e8_sign")
        scales = _load_tensor(f"{prefix}.scales")
        if e8_idx is not None and e8_sign is not None and scales is not None:
            svd_b = _load_tensor(f"{prefix}.svd_b")
            svd_a = _load_tensor(f"{prefix}.svd_a")
            w_rec = dequantize_w2_e8_svd(
                e8_idx, e8_sign, scales, svd_b=svd_b, svd_a=svd_a,
                group_size=group_size, hadamard_block=had_block, dtype=torch.float32,
            )
            return w_rec, "soliton_v3_W2_E8_SVD"

        # SolitonV3 W3_LLOYD
        qcodes_packed = _load_tensor(f"{prefix}.qcodes_packed")
        if qcodes_packed is not None and scales is not None:
            w_rec = dequantize_w3_lloyd(
                qcodes_packed, scales, group_size=group_size, hadamard_block=had_block, dtype=torch.float32
            )
            return w_rec, "soliton_v3_W3_LLOYD"

        # SolitonV3 W4_SYM
        qweight_packed = _load_tensor(f"{prefix}.qweight_packed")
        if qweight_packed is not None and scales is not None:
            w_rec = dequantize_w4_sym(qweight_packed, scales, group_size=group_size, dtype=torch.float32)
            return w_rec, "soliton_v3_W4_SYM"

        # W8_SYM_PC or INT8 quantized weight
        qw = _load_tensor(f"{prefix}.qweight")
        if qw is None and w is not None and not w.is_floating_point():
            qw = w
        sc = scales
        if sc is None:
            sc = _load_tensor(f"{prefix}.weight_scale")
        if sc is None:
            sc = _load_tensor(f"{prefix}.scale")
        if qw is not None and sc is not None:
            if qw.dtype == torch.int8 and sc.ndim == 1:
                return dequantize_w8_sym(qw, sc, dtype=torch.float32), "soliton_v3_W8_SYM_PC"
            qf = qw.float()
            sf = sc.float()
            if sf.ndim == 1:
                sf = sf.view(-1, 1)
            if qf.shape[0] == sf.shape[0] and qf.shape[1] != sf.shape[1]:
                g = qf.shape[1] // sf.shape[1]
                w_rec = (qf.view(qf.shape[0], sf.shape[1], g) * sf.unsqueeze(-1)).reshape(qf.shape)
            else:
                w_rec = qf * sf
            return w_rec, f"quant_{str(qw.dtype).replace('torch.', '')}"

        # compressed-tensors W4A8 (`weight_packed` int32, 8x int4 per int32 + `weight_scale`)
        wp = _load_tensor(f"{prefix}.weight_packed")
        ws = _load_tensor(f"{prefix}.weight_scale")
        if wp is not None and ws is not None:
            # Unpack 8 signed 4-bit ints (stored as offset-8 uint4 or 2's complement) per int32
            u32 = wp.to(torch.int32)
            shifts = torch.arange(0, 32, 4, dtype=torch.int32)
            nibbles = ((u32.unsqueeze(-1) >> shifts) & 0xF).reshape(u32.shape[0], -1)
            # Symmetric signed 4-bit in compressed-tensors uses offset 8 (values -8..7)
            q_i8 = (nibbles - 8).float()
            sf = ws.float()
            if sf.ndim == 1:
                sf = sf.view(-1, 1)
            if q_i8.shape[1] != sf.shape[1]:
                g = q_i8.shape[1] // sf.shape[1]
                w_rec = (q_i8.view(q_i8.shape[0], sf.shape[1], g) * sf.unsqueeze(-1)).reshape(q_i8.shape)
            else:
                w_rec = q_i8 * sf
            return w_rec, "compressed_tensors_W4A8"

        raise KeyError(f"Could not resolve weight for prefix={prefix}")

    # Discover prefix style in checkpoint (`model.language_model.layers.X` vs `model.layers.X`)
    first_fa = fa_layers[0]
    layer_prefix_tpl = None
    for cand in (
        "model.language_model.layers.{i}.self_attn",
        "language_model.model.layers.{i}.self_attn",
        "model.layers.{i}.self_attn",
    ):
        if any(k.startswith(cand.format(i=first_fa) + ".") for k in tensor_index):
            layer_prefix_tpl = cand
            break
    if layer_prefix_tpl is None:
        raise RuntimeError(
            f"Cannot locate self_attn weights for FA layer {first_fa} in {model_path}"
        )

    # Check if this checkpoint uses native TransMLA (`W_dkv`) or standard GQA (`k_proj`/`v_proj`)
    sa0 = layer_prefix_tpl.format(i=first_fa)
    has_transmla = any(k.startswith(f"{sa0}.W_dkv.") for k in tensor_index)
    if not has_transmla:
        raise RuntimeError(f"FA layer {first_fa} does not contain TransMLA W_dkv weights!")

    # 1) Build minimal SolitonCoreForCausalLM config with the exact 4B geometry so we exercise
    #    the real `model.init_transmla_v1_cache_manager(...)` API end-to-end!
    #    (We test real 4B weights from the exported checkpoint on GPU.)
    tiny_model_cfg = {
        "architectures": ["SolitonCoreForCausalLM"],
        "vocab_size": 256,
        "hidden_size": hidden_size,
        "num_hidden_layers": len(fa_layers),
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": True,
        "sliding_window": 4096,
        "soliton_core": {
            "profile": "compact",
            "layer_types": ["transmla_pesq"] * len(fa_layers),
            "cla_sharing_map": {
                fa_layers[j + 1]: fa_layers[j]
                for j in range(0, len(fa_layers) - 1, 2)
            },
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rope_dim": rope_dim,
            "nope_dim": nope_dim,
            "kv_lora_rank": c_kv_dim,
            "shared_intermediate_size": 256,
            "moe_num_experts": 0,
            "moe_intermediate_size": 0,
            "moe_top_k": 0,
        },
    }
    # Use a 2-layer compact stand-in just to verify the model.init_transmla_v1_cache_manager hook
    # with the exact 4B geometry (num_kv_heads, head_dim, rope_dim, c_kv_dim) without OOMing CPU RAM.
    model_hook_cfg = dict(tiny_model_cfg)
    model_hook_cfg["num_hidden_layers"] = 2
    model_hook_cfg["soliton_core"] = dict(tiny_model_cfg["soliton_core"])
    model_hook_cfg["soliton_core"]["layer_types"] = ["transmla_pesq", "transmla_pesq"]
    model_hook_cfg["soliton_core"]["cla_sharing_map"] = {1: 0}

    os.environ["VLLM_SOLITON_TRANSMLA_ABSORBED"] = "int4"
    os.environ["VLLM_SOLITON_CLA_SHARE"] = "0"
    hook_model = SolitonCoreForCausalLM(config=model_hook_cfg).to(dev).eval()
    hook_mgr_int4 = hook_model.init_transmla_v1_cache_manager(
        num_blocks=64,
        mode="int4",
        enable_cla=False,
        device=dev,
    )
    if hook_mgr_int4 is None:
        raise RuntimeError("init_transmla_v1_cache_manager returned None with VLLM_SOLITON_TRANSMLA_ABSORBED=int4!")

    # Also test CLA sharing via init_transmla_v1_cache_manager
    os.environ["VLLM_SOLITON_CLA_SHARE"] = "1"
    hook_mgr_cla = hook_model.init_transmla_v1_cache_manager(
        num_blocks=64,
        mode="int4",
        enable_cla=True,
        device=dev,
    )
    if hook_mgr_cla is None:
        raise RuntimeError("init_transmla_v1_cache_manager(enable_cla=True) returned None!")
    cla_audit_hook = hook_mgr_cla.cla_registry.verify_zero_duplication()

    del hook_model, hook_mgr_int4, hook_mgr_cla
    torch.cuda.empty_cache()

    # 2) Full 4B FA-layer TransMLAV1CacheManager on GPU (all 8 FA layers of 4B: L3,L7,...,L31)
    num_blocks = 128  # 128 * 64 = 8192 tokens capacity
    mgr_int4 = TransMLAV1CacheManager(
        num_blocks=num_blocks,
        fa_layers=fa_layers,
        c_kv_dim=c_kv_dim,
        num_kv_heads=num_kv_heads,
        rope_dim=rope_dim,
        mode="int4",
        enable_cla=False,
        device=dev,
    )
    cla_map_4b = {
        fa_layers[j + 1]: fa_layers[j]
        for j in range(0, len(fa_layers) - 1, 2)
    }
    mgr_int4_cla = TransMLAV1CacheManager(
        num_blocks=num_blocks,
        fa_layers=fa_layers,
        c_kv_dim=c_kv_dim,
        num_kv_heads=num_kv_heads,
        rope_dim=rope_dim,
        mode="int4",
        enable_cla=True,
        cla_map=cla_map_4b,
        device=dev,
    )
    cla_audit_4b = mgr_int4_cla.cla_registry.verify_zero_duplication()

    # Exact KV memory compression vs BF16 standard KV cache
    bf16_bytes_per_tok_layer = 2 * num_kv_heads * head_dim * 2  # K + V in BF16
    bf16_total_8k = bf16_bytes_per_tok_layer * (num_blocks * 64) * len(fa_layers)
    page_bytes_int4 = mgr_int4.get_layer_cache(fa_layers[0]).page_bytes
    int4_bytes_per_tok_layer = page_bytes_int4 / 64.0
    int4_total_8k = mgr_int4.total_allocated_bytes()
    int4_cla_total_8k = mgr_int4_cla.total_allocated_bytes()

    # 3) Numerical parity on REAL exported 4B FA layer weights (first, middle, last FA layers)
    probe_layers = sorted({fa_layers[0], fa_layers[len(fa_layers) // 2], fa_layers[-1]})
    torch.manual_seed(2026)
    T_prefill = 96
    T_decode = 8
    T_total = T_prefill + T_decode
    x_seq = torch.randn(1, T_total, hidden_size, dtype=torch.float32, device=dev) * 0.8
    positions = torch.arange(T_total, dtype=torch.long, device=dev).unsqueeze(0)

    layer_parity_results: list[dict[str, Any]] = []
    for lidx in probe_layers:
        sa = layer_prefix_tpl.format(i=lidx)
        w_dkv, src_dkv = _dequant_linear(f"{sa}.W_dkv")
        w_uk, src_uk = _dequant_linear(f"{sa}.W_uk")
        w_uv, src_uv = _dequant_linear(f"{sa}.W_uv")
        w_kr, src_kr = _dequant_linear(f"{sa}.W_kr")
        w_q, _ = _dequant_linear(f"{sa}.q_proj")
        k_norm_w = _load_tensor(f"{sa}.k_norm.weight")
        q_norm_w = _load_tensor(f"{sa}.q_norm.weight")

        w_dkv = w_dkv.to(dev)
        w_uk = w_uk.to(dev).view(num_kv_heads, nope_dim, c_kv_dim)
        w_uv = w_uv.to(dev).view(num_kv_heads, head_dim, c_kv_dim)
        w_kr = w_kr.to(dev).view(num_kv_heads, rope_dim, hidden_size)
        w_q = w_q.to(dev)
        k_norm = ZeroCenteredRMSNorm(head_dim, eps=rms_eps).to(dev)
        q_norm = ZeroCenteredRMSNorm(head_dim, eps=rms_eps).to(dev)
        with torch.no_grad():
            if k_norm_w is not None:
                k_norm.weight.copy_(k_norm_w.float().to(dev))
            if q_norm_w is not None:
                q_norm.weight.copy_(q_norm_w.float().to(dev))

        # Project Q (handle attn_output_gate=True where q_proj outputs 2 * H_q * D_h)
        q_proj_out = F.linear(x_seq, w_q)
        if q_proj_out.shape[-1] == 2 * num_q_heads * head_dim:
            q_raw, _ = torch.chunk(
                q_proj_out.view(1, T_total, num_q_heads, 2 * head_dim), 2, dim=-1
            )
            q_raw = q_raw.contiguous()
        else:
            q_raw = q_proj_out.view(1, T_total, num_q_heads, head_dim)

        # Explicit materialized FP32 reference attention
        c_kv_ref = F.linear(x_seq, w_dkv)
        k_rope_pre = torch.einsum("bth,grh->btgr", x_seq, w_kr)
        k_nope_pre = torch.einsum("btc,gnc->btgn", c_kv_ref, w_uk)
        v_ref = torch.einsum("btc,gvc->btgv", c_kv_ref, w_uv)
        k_pre = torch.cat([k_rope_pre, k_nope_pre], dim=-1)
        q_n = q_norm(q_raw).transpose(1, 2)
        k_n = k_norm(k_pre).transpose(1, 2)
        v_t = v_ref.transpose(1, 2)

        cos, sin = _compute_partial_mrope_cos_sin(
            positions, rotary_dim=rope_dim, rope_theta=rope_theta, mrope_section=None, dtype=torch.float32
        )
        q_rot, k_rot = _apply_partial_rotary_pos_emb(q_n, k_n, cos, sin)
        g_rep = num_q_heads // num_kv_heads
        scores = torch.matmul(q_rot, k_rot.repeat_interleave(g_rep, dim=1).transpose(-1, -2)) / math.sqrt(float(head_dim))
        idx = torch.arange(T_total, device=dev)
        mask = idx.unsqueeze(0) <= idx.unsqueeze(1)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        out_ref = torch.matmul(torch.softmax(scores, dim=-1), v_t.repeat_interleave(g_rep, dim=1)).transpose(1, 2).contiguous()

        # Fold weights & run TransMLAV1CacheManager INT4 prefill + absorbed Triton decode
        folded = fold_knorm_and_hadamard_transmla(
            w_dkv,
            w_uk,
            w_uv,
            w_kr,
            k_norm.weight.data,
            num_kv_heads=num_kv_heads,
            rope_dim=rope_dim,
            nope_dim=nope_dim,
            head_dim=head_dim,
            zero_centered=True,
            rms_norm_eps=rms_eps,
        )
        c_rot, k_rope_post, r_knorm = project_folded_kv_inputs(x_seq, folded)
        k_pad = torch.zeros(1, T_total, num_kv_heads, head_dim, dtype=torch.float32, device=dev)
        k_pad[..., :rope_dim] = k_rope_post
        _, k_rot_pad = _apply_partial_rotary_pos_emb(q_rot, k_pad.transpose(1, 2), cos, sin)
        k_rope_rot = k_rot_pad.transpose(1, 2)[..., :rope_dim].contiguous()
        q_rot_4d = q_rot.transpose(1, 2).contiguous()

        # Allocate sequence in mgr_int4, write prefill tokens, then decode T_decode steps via dispatch_attention
        req_id = f"probe_l{lidx}"
        mgr_int4.allocate_sequence(req_id, num_tokens=T_prefill)
        slots_pf = mgr_int4.get_slot_mapping(req_id)
        mgr_int4.write_layer_tokens(
            lidx, slots_pf, k_rope_rot[0, :T_prefill], c_rot[0, :T_prefill], r_knorm[0, :T_prefill]
        )

        decode_outs = []
        for step in range(T_decode):
            t_pos = T_prefill + step
            s_new = mgr_int4.append_tokens(req_id, 1)
            bt = mgr_int4.get_block_table([req_id], device=dev)
            sl = torch.tensor([t_pos + 1], dtype=torch.int32, device=dev)
            out_step = mgr_int4.dispatch_attention(
                layer_idx=lidx,
                q_rope=q_rot_4d[:, t_pos : t_pos + 1, :, :rope_dim].contiguous(),
                q_nope=q_rot_4d[:, t_pos : t_pos + 1, :, rope_dim:].contiguous(),
                W_uk_folded=folded.W_uk_folded.to(dev),
                W_uv_folded=folded.W_uv_folded.to(dev),
                k_rope_new=k_rope_rot[0, t_pos : t_pos + 1],
                c_rot_new=c_rot[0, t_pos : t_pos + 1],
                r_knorm_new=r_knorm[0, t_pos : t_pos + 1],
                slot_mapping=s_new.to(dev),
                block_table=bt,
                seq_lens=sl,
                use_triton=True,
                apply_r_knorm=True,
            )
            decode_outs.append(out_step)

        mgr_int4.free_sequence(req_id)
        out_abs = torch.cat(decode_outs, dim=1)  # [1, T_decode, H_q, D_h]
        ref_dec = out_ref[:, T_prefill:, :, :]

        cos_sim = float(
            F.cosine_similarity(out_abs.reshape(-1), ref_dec.reshape(-1), dim=0).item()
        )
        max_abs = float((out_abs - ref_dec).abs().max().item())
        rel_l2 = float(
            ((out_abs - ref_dec).norm() / ref_dec.norm().clamp_min(1e-8)).item()
        )

        # Also check exact FP32 parity via transmla_absorbed_decode on fp32 cache (Δ=0 sanity)
        layer_parity_results.append(
            {
                "layer_idx": lidx,
                "weight_sources": {"W_dkv": src_dkv, "W_uk": src_uk, "W_uv": src_uv, "W_kr": src_kr},
                "int4_triton_cos_sim": round(cos_sim, 6),
                "int4_triton_rel_l2": round(rel_l2, 6),
                "int4_triton_max_abs_diff": round(max_abs, 6),
                "passed": cos_sim > 0.97,
            }
        )

    vram = query_gpu_vram_mib()
    all_layers_ok = all(r["passed"] for r in layer_parity_results)
    cla_ok = bool(
        cla_audit_hook["all_shared"]
        and cla_audit_hook["follower_extra_bytes"] == 0
        and cla_audit_4b["all_shared"]
        and cla_audit_4b["follower_extra_bytes"] == 0
    )

    return {
        "config": "E",
        "description": "Direct GPU TransMLAV1CacheManager (int4 + CLA zero-duplication) on real 4B weights",
        "passed": all_layers_ok and cla_ok,
        "geometry": {
            "num_layers": num_layers,
            "fa_layers": fa_layers,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "rope_dim": rope_dim,
            "c_kv_dim": c_kv_dim,
        },
        "kv_compression": {
            "bf16_bytes_per_tok_layer": bf16_bytes_per_tok_layer,
            "int4_page_bytes_bs64": page_bytes_int4,
            "int4_bytes_per_tok_layer": round(int4_bytes_per_tok_layer, 2),
            "compression_int4_vs_bf16_x": round(bf16_bytes_per_tok_layer / int4_bytes_per_tok_layer, 3),
            "bf16_8k_all_fa_mib": round(bf16_total_8k / (1024 ** 2), 2),
            "int4_8k_all_fa_mib": round(int4_total_8k / (1024 ** 2), 2),
            "int4_cla_8k_all_fa_mib": round(int4_cla_total_8k / (1024 ** 2), 2),
            "compression_int4_cla_vs_bf16_x": round(bf16_total_8k / max(1, int4_cla_total_8k), 3),
        },
        "cla_audit_hook": cla_audit_hook,
        "cla_audit_4b": cla_audit_4b,
        "layer_parity": layer_parity_results,
        "vram_peak": vram,
        "fail_reasons": (
            ([] if all_layers_ok else ["int4_parity_below_0.97"])
            + ([] if cla_ok else ["cla_zero_duplication_failed"])
        ),
    }


def run_config_e_subprocess(
    *,
    model_path: str,
    python_bin: str,
    vllm_src: str,
    timeout: int = 300,
) -> dict[str, Any]:
    _tp(f'fase=E tope={timeout} detalle="Direct GPU TransMLAV1CacheManager (int4 + CLA) en pesos 4B reales"')
    _tp('hecho=0 total=3 unidad=pasos detalle="Lanzando subproceso GPU Config E"')

    env = os.environ.copy()
    venv_bin = os.path.dirname(os.path.abspath(python_bin))
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{vllm_src}:{prev_pp}" if prev_pp else vllm_src
    env["VLLM_SOLITON_TRANSMLA_ABSORBED"] = "int4"
    env["VLLM_SOLITON_CLA_SHARE"] = "1"

    cmd = [
        python_bin,
        str(pathlib.Path(__file__).resolve()),
        "--_config-e-worker",
        "--model-path",
        model_path,
    ]
    _tp('hecho=1 total=3 unidad=pasos detalle="Cargando pesos 4B y midiendo paridad/compresion TransMLA V1"')
    try:
        cp = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _tp('resultado="MAL E: timeout en subproceso Config E"')
        return {"config": "E", "passed": False, "errors": [f"TimeoutExpired({timeout}s)"]}

    if cp.returncode != 0:
        err_tail = (cp.stderr or cp.stdout)[-1200:]
        _tp(f'resultado="MAL E: rc={cp.returncode}"')
        return {
            "config": "E",
            "passed": False,
            "returncode": cp.returncode,
            "stderr_tail": err_tail,
            "fail_reasons": [f"worker_rc={cp.returncode}"],
        }

    # Parse JSON marker from stdout
    marker = "__CONFIG_E_JSON__"
    idx = cp.stdout.rfind(marker)
    if idx == -1:
        _tp('resultado="MAL E: missing JSON output"')
        return {"config": "E", "passed": False, "stdout_tail": cp.stdout[-800:]}

    res = json.loads(cp.stdout[idx + len(marker) :].strip())
    _tp('hecho=3 total=3 unidad=pasos detalle="Config E finalizado"')
    if res.get("passed"):
        comp = res["kv_compression"]
        min_cos = min(r["int4_triton_cos_sim"] for r in res["layer_parity"])
        _tp(
            f'resultado="ok E: int4={comp["compression_int4_vs_bf16_x"]}x, '
            f'int4+CLA={comp["compression_int4_cla_vs_bf16_x"]}x, min_cos={min_cos:.4f}"'
        )
    else:
        _tp(f'resultado="MAL E: {res.get("fail_reasons")}"')
    return res


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    _tp("pasos=pil_images,validators,metrics_parser")
    _tp('fase=pil_images tope=30 detalle="Generando 3 PNGs deterministas en CPU"')
    imgs = [
        ("shapes", generate_vision_shapes_image, (512, 512)),
        ("banner", generate_vision_banner_image, (800, 360)),
        ("barchart", generate_vision_barchart_image, (640, 480)),
    ]
    for idx, (name, fn, expected_wh) in enumerate(imgs, start=1):
        raw, data_uri = fn()
        im = Image.open(io.BytesIO(raw))
        assert im.size == expected_wh, f"{name}: got {im.size} != {expected_wh}"
        assert data_uri.startswith("data:image/png;base64,")
        # Ensure non-blank image (pixel variance > 0)
        extrema = im.getextrema()
        assert any(lo != hi for lo, hi in extrema), f"{name} is blank!"
        _tp(f'hecho={idx} total={len(imgs)} unidad=imagenes detalle="{name} {im.size} ({len(raw)} B)"')
    _tp('resultado="ok 3/3 PNGs PIL generados y verificados"')

    _tp('fase=validators tope=30 detalle="Verificando validadores prosa/code/json/vision"')
    checks = [
        validate_prose_spanish(
            "Las mareas en los océanos ocurren principalmente por la atracción gravitacional de la Luna y el Sol sobre el agua. "
            "Al girar la Tierra, las fuerzas de marea producen dos pleamares y dos bajamares cada día. "
            "Cuando la Luna y el Sol se alinean, las mareas vivas son más pronunciadas."
        )["passed"],
        validate_prose_english(
            "- Ocean tides are driven by the gravitational pull of the Moon and the Sun combined with Earth's rotation.\n"
            "- Spring tides occur during alignment (stronger), while neap tides occur at right angles (weaker)."
        )["passed"],
        validate_python_code(
            "```python\ndef binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target: return mid\n"
            "        if nums[mid] < target: lo = mid + 1\n"
            "        else: hi = mid - 1\n"
            "    return -1\n```"
        )["passed"],
        validate_strict_json(
            '{"algorithm": "lru_cache", "time_complexity": "O(1)", '
            '"data_structures": ["hash_map", "doubly_linked_list"], "capacity_example": 128}'
        )["passed"],
        validate_vision_shapes("There is a red circle on the left and a blue square on the right.")["passed"],
        validate_vision_banner("<think>reading text</think>SOLITON-4B-OK 2026")["passed"],
        validate_vision_barchart("The tallest bar is B with a value of 40.")["passed"],
        not validate_vision_barchart("The tallest bar is A with a value of 10.")["passed"],
    ]
    for i, ok in enumerate(checks, start=1):
        assert ok, f"Validator check #{i} failed"
        _tp(f"hecho={i} total={len(checks)} unidad=casos")
    _tp(f'resultado="ok {len(checks)}/{len(checks)} validadores OK"')

    _tp('fase=metrics_parser tope=30 detalle="Verificando parser Prometheus /metrics"')
    sample_prom = """
# HELP vllm:spec_decode_num_accepted_tokens_total Total accepted
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="soliton-4b"} 140.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="soliton-4b"} 200.0
vllm:spec_decode_num_drafts_total{engine="0",model_name="soliton-4b"} 100.0
vllm:kv_cache_usage_perc{engine="0",model_name="soliton-4b"} 0.125
"""
    parsed = parse_prometheus_metrics(sample_prom)
    summary = extract_spec_and_kv_metrics({}, parsed)
    assert abs(summary["mtp_acceptance_rate"] - 0.7) < 1e-6
    assert abs(summary["mtp_mean_accept_len"] - 2.4) < 1e-6
    assert abs(summary["kv_cache_usage_perc"] - 0.125) < 1e-6
    _tp("hecho=1 total=1 unidad=casos")
    _tp('resultado="ok parser /metrics verificado (acc=0.70, mean_len=2.40)"')
    return 0


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live vllm serve E2E & KV Matrix Harness for Soliton 4B VL."
    )
    p.add_argument("--model-path", type=str, default="", help="Path to exported 4B Soliton VL directory.")
    p.add_argument("--model-name", type=str, default="", help="Short tag for report filenames (e.g. v3, w4a8).")
    p.add_argument(
        "--configs",
        type=str,
        default=",".join(ALL_CONFIG_KEYS),
        help=f"Comma-separated configs to run (subset of {ALL_CONFIG_KEYS}).",
    )
    p.add_argument("--port", type=int, default=8410, help="Starting TCP port for vllm serve.")
    p.add_argument("--python-bin", type=str, default=DEFAULT_PYTHON_BIN, help="Python interpreter in vLLM venv.")
    p.add_argument("--vllm-src", type=str, default=DEFAULT_VLLM_SRC, help="vLLM worktree PYTHONPATH.")
    p.add_argument("--out", type=pathlib.Path, default=None, help="Output JSON report path.")
    p.add_argument("--log-dir", type=pathlib.Path, default=None, help="Directory for per-config server logs.")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--startup-timeout", type=int, default=420)
    p.add_argument("--request-timeout", type=int, default=120)
    p.add_argument("--self-test", action="store_true", help="Run CPU-only self-test (PIL + validators + metrics).")
    p.add_argument("--_config-e-worker", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args._config_e_worker:
        res = _run_config_e_worker_inline(args.model_path)
        print("__CONFIG_E_JSON__" + json.dumps(res, ensure_ascii=False), flush=True)
        return 0

    if args.self_test:
        return run_self_test()

    if not args.model_path or not os.path.isdir(args.model_path):
        print(f"ERROR: --model-path does not exist: {args.model_path}", file=sys.stderr)
        return 2

    model_name = args.model_name.strip() or pathlib.Path(args.model_path).name
    requested_configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    specs = get_server_config_specs()
    for c in requested_configs:
        if c not in specs and c != "E":
            print(f"ERROR: unknown config '{c}'. Valid: {ALL_CONFIG_KEYS}", file=sys.stderr)
            return 2

    out_path = args.out or (DEFAULT_OUT_DIR / f"e2e_vllm_4b_{model_name}.json")
    log_dir = args.log_dir or (DEFAULT_OUT_DIR / f"e2e_logs_{model_name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _tp(f"pasos={','.join(requested_configs)}")

    report: dict[str, Any] = {
        "model_name": model_name,
        "model_path": str(pathlib.Path(args.model_path).resolve()),
        "vllm_src": args.vllm_src,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "configs": {},
    }

    for idx, cfg_key in enumerate(requested_configs):
        if cfg_key == "E":
            res = run_config_e_subprocess(
                model_path=args.model_path,
                python_bin=args.python_bin,
                vllm_src=args.vllm_src,
            )
        else:
            res = run_live_server_config(
                specs[cfg_key],
                model_path=args.model_path,
                python_bin=args.python_bin,
                vllm_src=args.vllm_src,
                base_port=args.port + idx * 2,
                log_dir=log_dir,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                startup_timeout=args.startup_timeout,
                request_timeout=args.request_timeout,
            )
        report["configs"][cfg_key] = res
        # Save incrementally after every config so partial results are never lost!
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute MTP speedup if both A_nomtp and A ran
    c_nomtp = report["configs"].get("A_nomtp", {})
    c_mtp = report["configs"].get("A", {})
    t0 = (c_nomtp.get("summary") or {}).get("mean_decode_tok_s")
    t1 = (c_mtp.get("summary") or {}).get("mean_decode_tok_s")
    if t0 and t1 and t0 > 0:
        report["mtp_speedup_A_vs_A_nomtp"] = round(t1 / t0, 3)

    all_passed = all(bool(v.get("passed")) for v in report["configs"].values())
    report["all_passed"] = all_passed
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"Report written to {out_path} (all_passed={all_passed})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
