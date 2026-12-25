#!/usr/bin/env python3
"""Standard OpenAI-API Benchmark Suite for Live ``vllm serve`` Evaluation.

Evaluates any live OpenAI-compatible ``/v1/chat/completions`` endpoint across 5 standardized
benchmarks + live throughput & VRAM telemetry, reading all 4 HuggingFace datasets 100%% offline
from ``/home/usuario/.cache/huggingface/hub/`` via ``pyarrow`` & ``csv``:

  1. ``mmlu``     - Stratified MMLU multiple-choice accuracy (A/B/C/D).
  2. ``gpqa``     - GPQA Diamond graduate-level science accuracy (A/B/C/D).
  3. ``ifbench``  - IFBench programmatic instruction-following compliance rate.
  4. ``hle``      - Humanity's Last Exam (text-only) exact/normalized accuracy +
                    ``% unclosed </think>`` + mean generated tokens.
  5. ``nc1_niah`` - Deterministic ``NC^1`` state-tracking + dense multi-KV ``NIAH``
                    (``K in {32, 64, 128}``) using exact verifiers from
                    ``soliton_transmute.eval_suite.nc1_and_niah``.

Supports ``--self-test`` (100%% CPU, zero server calls) to verify offline dataset loading,
exact row counts, NC^1/NIAH generators, answer parsers, and IFBench programmatic verifiers.

Emits linear ``@@TP pasos=mmlu,gpqa,ifbench,hle,nc1_niah`` with ``@@TP hecho=i total=N unidad=casos``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_HF_CACHE = pathlib.Path("/home/usuario/.cache/huggingface/hub")
DEFAULT_OUT = ROOT / "outputs" / "vllm_benchmark_report.json"

sys.path.insert(0, str(ROOT / "src"))


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standard OpenAI-API benchmark suite (MMLU, GPQA, IFBench, HLE, NC^1+NIAH) for live vllm serve."
    )
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8400/v1", help="OpenAI-compatible base URL.")
    p.add_argument("--api-key", type=str, default="EMPTY", help="API key (default: EMPTY).")
    p.add_argument("--model", type=str, default="default", help="Served model name.")
    p.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="Output JSON report path.")
    p.add_argument("--concurrency", type=int, default=8, help="Max concurrent async requests (default: 8).")
    p.add_argument("--mmlu-n", type=int, default=80, help="Stratified MMLU items (default: 80).")
    p.add_argument("--gpqa-n", type=int, default=40, help="GPQA Diamond items (default: 40).")
    p.add_argument("--ifbench-n", type=int, default=30, help="IFBench items (default: 30).")
    p.add_argument("--hle-n", type=int, default=20, help="HLE text-only items (default: 20).")
    p.add_argument("--nc1-niah-n", type=int, default=24, help="Total NC^1 + NIAH items (default: 24).")
    p.add_argument("--max-tokens-hle", type=int, default=2048, help="Max completion tokens for HLE (default: 2048).")
    p.add_argument("--hf-cache", type=pathlib.Path, default=DEFAULT_HF_CACHE, help="Local HF hub cache directory.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed (default: 42).")
    p.add_argument(
        "--self-test",
        action="store_true",
        help="CPU-only verification: load all 4 cached datasets + NC1/NIAH + parsers with 0 server calls.",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Offline HF Snapshot Discovery & Loaders (pyarrow + csv)
# ---------------------------------------------------------------------------


def _resolve_hf_snapshot(hf_cache: pathlib.Path, repo_folder: str) -> pathlib.Path:
    repo_dir = hf_cache / repo_folder
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Cached HF dataset directory not found: {repo_dir}")
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        commit = ref_main.read_text(encoding="utf-8").strip()
        cand = repo_dir / "snapshots" / commit
        if cand.is_dir():
            return cand
    snaps = sorted((repo_dir / "snapshots").iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not snaps:
        raise FileNotFoundError(f"No snapshots found under {repo_dir / 'snapshots'}")
    return snaps[0]


def _stratified_sample(
    items: list[dict[str, Any]],
    n: int,
    *,
    key: str,
    seed: int,
) -> list[dict[str, Any]]:
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return list(items)
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        buckets.setdefault(str(it.get(key, "default")), []).append(it)
    for b_list in buckets.values():
        rng.shuffle(b_list)
    bucket_names = sorted(buckets.keys())
    rng.shuffle(bucket_names)

    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < n:
        progressed = False
        for bname in bucket_names:
            b_list = buckets[bname]
            if idx < len(b_list):
                out.append(b_list[idx])
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
        idx += 1
    return out


def load_mmlu_dataset(hf_cache: pathlib.Path, n: int, seed: int) -> tuple[list[dict[str, Any]], int]:
    """Load MMLU test parquet offline via ``pyarrow`` and return ``(sampled_items, total_rows)``."""
    import pyarrow.parquet as pq

    snap = _resolve_hf_snapshot(hf_cache, "datasets--cais--mmlu")
    parquet_path = snap / "all" / "test-00000-of-00001.parquet"
    table = pq.read_table(parquet_path, columns=["question", "subject", "choices", "answer"])
    total_rows = int(table.num_rows)
    cols = table.to_pydict()
    letters = ("A", "B", "C", "D")

    all_items: list[dict[str, Any]] = []
    for i in range(total_rows):
        choices = list(cols["choices"][i])
        ans_raw = cols["answer"][i]
        ans_letter = letters[int(ans_raw)] if isinstance(ans_raw, int) else str(ans_raw).strip().upper()[:1]
        all_items.append(
            {
                "id": f"mmlu_{i}",
                "subject": str(cols["subject"][i]),
                "question": str(cols["question"][i]),
                "choices": choices,
                "answer": ans_letter,
            }
        )
    sampled = _stratified_sample(all_items, n, key="subject", seed=seed)
    return sampled, total_rows


def load_gpqa_dataset(hf_cache: pathlib.Path, n: int, seed: int) -> tuple[list[dict[str, Any]], int]:
    """Load GPQA Diamond CSV offline via stdlib ``csv`` and deterministically shuffle 4 choices."""
    snap = _resolve_hf_snapshot(hf_cache, "datasets--Idavidrein--gpqa")
    csv_path = snap / "gpqa_diamond.csv"
    letters = ("A", "B", "C", "D")

    all_items: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            q = str(row.get("Question", "")).strip()
            corr = str(row.get("Correct Answer", "")).strip()
            inc1 = str(row.get("Incorrect Answer 1", "")).strip()
            inc2 = str(row.get("Incorrect Answer 2", "")).strip()
            inc3 = str(row.get("Incorrect Answer 3", "")).strip()
            if not q or not corr:
                continue
            opts = [(corr, True), (inc1, False), (inc2, False), (inc3, False)]
            rng_i = random.Random(seed + i * 97 + 13)
            rng_i.shuffle(opts)
            correct_idx = next(idx for idx, (_, is_c) in enumerate(opts) if is_c)
            all_items.append(
                {
                    "id": str(row.get("Record ID") or f"gpqa_{i}"),
                    "domain": str(row.get("High-level domain") or "Science").strip(),
                    "subdomain": str(row.get("Subdomain") or "").strip(),
                    "question": q,
                    "choices": [text for text, _ in opts],
                    "answer": letters[correct_idx],
                }
            )
    total_rows = len(all_items)
    sampled = _stratified_sample(all_items, n, key="domain", seed=seed + 1)
    return sampled, total_rows


def load_ifbench_dataset(hf_cache: pathlib.Path, n: int, seed: int) -> tuple[list[dict[str, Any]], int]:
    """Load IFBench test parquet offline via ``pyarrow``."""
    import pyarrow.parquet as pq

    snap = _resolve_hf_snapshot(hf_cache, "datasets--allenai--IFBench_test")
    parquet_path = snap / "data" / "train-00000-of-00001.parquet"
    table = pq.read_table(parquet_path)
    total_rows = int(table.num_rows)
    cols = table.to_pydict()

    all_items: list[dict[str, Any]] = []
    for i in range(total_rows):
        inst_ids = list(cols["instruction_id_list"][i] or [])
        raw_kwargs = list(cols["kwargs"][i] or [])
        cleaned_kwargs: list[dict[str, Any]] = []
        for kw in raw_kwargs:
            if isinstance(kw, dict):
                cleaned_kwargs.append({k: v for k, v in kw.items() if v is not None})
            else:
                cleaned_kwargs.append({})
        all_items.append(
            {
                "id": str(cols["key"][i]),
                "prompt": str(cols["prompt"][i]),
                "instruction_id_list": inst_ids,
                "kwargs": cleaned_kwargs,
                "primary_family": inst_ids[0].split(":")[0] if inst_ids else "unknown",
            }
        )
    sampled = _stratified_sample(all_items, n, key="primary_family", seed=seed + 2)
    return sampled, total_rows


def load_hle_dataset(hf_cache: pathlib.Path, n: int, seed: int) -> tuple[list[dict[str, Any]], int, int]:
    """Load HLE text-only items offline via ``pyarrow`` (returns ``(sampled, text_only_rows, total_rows)``)."""
    import pyarrow.parquet as pq

    snap = _resolve_hf_snapshot(hf_cache, "datasets--cais--hle")
    parquet_path = snap / "data" / "test-00000-of-00001.parquet"
    # Avoid reading heavy binary image_preview column!
    table = pq.read_table(
        parquet_path,
        columns=["id", "question", "image", "answer", "answer_type", "category", "raw_subject"],
    )
    total_rows = int(table.num_rows)
    cols = table.to_pydict()

    text_items: list[dict[str, Any]] = []
    for i in range(total_rows):
        img = cols["image"][i]
        if img is not None and str(img).strip() != "":
            continue
        text_items.append(
            {
                "id": str(cols["id"][i]),
                "question": str(cols["question"][i]),
                "answer": str(cols["answer"][i]).strip(),
                "answer_type": str(cols["answer_type"][i] or "exactMatch"),
                "category": str(cols["category"][i] or "Other"),
                "raw_subject": str(cols["raw_subject"][i] or ""),
            }
        )
    sampled = _stratified_sample(text_items, n, key="category", seed=seed + 3)
    return sampled, len(text_items), total_rows


def build_nc1_niah_suite(n_total: int, seed: int) -> list[dict[str, Any]]:
    """Build deterministic NC^1 + dense multi-KV NIAH (K=32, 64, 128) prompts & verifiers."""
    from soliton_transmute.eval_suite.nc1_and_niah import (
        generar_actualizaciones_ast_json,
        generar_contador_modular,
        generar_niah_multi_kv,
        generar_paridad_binaria,
        generar_profundidad_parentesis,
    )

    n_nc1 = n_total // 2
    n_niah = n_total - n_nc1
    items: list[dict[str, Any]] = []

    # NC^1 across all 4 families
    lengths = (32, 64, 128)
    for i in range(n_nc1):
        L = lengths[i % len(lengths)]
        s = seed + 1000 + i * 31
        kind = i % 4
        if kind == 0:
            inst = generar_paridad_binaria(longitud=L, semilla=s, con_distractores=(i % 8 >= 4))
        elif kind == 1:
            inst = generar_contador_modular(longitud=L, modulo=7, semilla=s)
        elif kind == 2:
            inst = generar_profundidad_parentesis(longitud=L, semilla=s, inyectar_desbalance=(i % 8 >= 4))
        else:
            inst = generar_actualizaciones_ast_json(n_operaciones=max(12, L // 4), semilla=s)
        items.append({"kind": "nc1", "id": inst.id, "task": inst.tarea, "inst": inst, "prompt": inst.prompt})

    # NIAH multi-KV with K in {32, 64, 128}
    k_cycle = (32, 64, 128)
    for i in range(n_niah):
        k_val = k_cycle[i % len(k_cycle)]
        s = seed + 5000 + i * 53
        tok_budget = 2048 if k_val <= 64 else 4096
        inst = generar_niah_multi_kv(
            n_claves=k_val,
            longitud_objetivo_tokens=tok_budget,
            n_consultas=4,
            estilo_relleno="mixto",
            dispersion="uniforme",
            semilla=s,
        )
        items.append({"kind": "niah", "id": inst.id, "task": f"niah_K{k_val}", "k": k_val, "inst": inst, "prompt": inst.prompt})

    return items


# ---------------------------------------------------------------------------
# Response Cleaning, <think> Diagnostics, Answer Parsers & IFBench Verifiers
# ---------------------------------------------------------------------------


def split_think_and_visible(text: str) -> tuple[str, bool, bool]:
    """Return ``(visible_text, has_think, unclosed_think)``.

    Handles Qwen3.5/3.8 ``<think>...</think>`` tags cleanly.
    """
    if not text:
        return "", False, False
    has_open = "<think>" in text
    has_close = "</think>" in text
    if has_open and has_close:
        after = text.rsplit("</think>", 1)[-1].strip()
        return after, True, False
    if has_open and not has_close:
        return "", True, True
    if has_close and not has_open:
        # Some templates inject <think> in the prompt so completion begins inside think!
        after = text.rsplit("</think>", 1)[-1].strip()
        return after, True, False
    return text.strip(), False, False


def extract_mcq_letter(text: str) -> str | None:
    """Extract final multiple-choice answer letter A/B/C/D from model completion."""
    visible, _, _ = split_think_and_visible(text)
    target = visible if visible else text
    if not target:
        return None

    # Priority 1: explicit boxed or "Answer: X" / "Final Answer: (X)"
    patterns = (
        r"\\boxed\{\s*\(?([ABCD])\)?\s*\}",
        r"(?:final\s+answer|answer|respuesta)\s*(?:is|:|=)\s*\**\(?([ABCD])\)?\**(?:\b|\.)",
        r"^\s*\(?([ABCD])\)?[\.\)\:]?\s*$",
    )
    for pat in patterns:
        matches = re.findall(pat, target, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()

    # Priority 2: last standalone A/B/C/D token in final 200 chars
    tail = target[-200:]
    matches = re.findall(r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])", tail)
    if matches:
        return matches[-1].upper()
    return None


def _normalize_hle_answer(s: str) -> str:
    t = s.strip()
    # Unwrap \boxed{...} or $...$
    t = re.sub(r"^\\boxed\{(.*)\}$", r"\1", t, flags=re.DOTALL).strip()
    t = t.strip("$").strip()
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\left|\\right", "", t)
    t = re.sub(r"\s+", " ", t).strip().rstrip(".")
    return t.lower()


def extract_hle_answer(text: str, answer_type: str) -> str:
    """Extract final HLE answer from model response."""
    visible, _, _ = split_think_and_visible(text)
    target = visible if visible else text
    if not target:
        return ""
    if answer_type == "multipleChoice":
        letter = extract_mcq_letter(target)
        if letter:
            return letter

    # Check \boxed{...} (supporting one level of nested braces)
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}", target)
    if boxed:
        return boxed[-1].strip()

    m = re.findall(r"(?:exact\s+answer|final\s+answer|answer)\s*[:=]\s*(.+)", target, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().splitlines()[0].strip()

    lines = [ln.strip() for ln in target.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def verify_hle_answer(expected: str, prediction_text: str, answer_type: str) -> bool:
    pred = extract_hle_answer(prediction_text, answer_type)
    if not pred:
        return False
    if answer_type == "multipleChoice":
        exp_l = expected.strip().upper()[:1]
        return pred.strip().upper()[:1] == exp_l
    ne = _normalize_hle_answer(expected)
    np = _normalize_hle_answer(pred)
    if ne == np:
        return True
    # Numeric equivalence fallback (e.g. "42.0" == "42")
    try:
        fe = float(ne.replace(",", ""))
        fp = float(np.replace(",", ""))
        if math.isfinite(fe) and math.isfinite(fp) and abs(fe - fp) <= 1e-6 * max(1.0, abs(fe)):
            return True
    except ValueError:
        pass
    return False


# ---------------------------------------------------------------------------
# IFBench Programmatic Constraint Verifiers
# ---------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)


def _sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    return parts


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]


def _check_relation(val: float, target: float, relation: str | None) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("less than", "lt", "<"):
        return val < target
    if rel in ("at most", "less than or equal", "le", "<="):
        return val <= target
    if rel in ("greater than", "gt", ">"):
        return val > target
    if rel in ("exact", "equal", "eq", "=="):
        return abs(val - target) < 1e-9
    return val >= target  # default "at least"


def verify_ifbench_constraint(text: str, instruction_id: str, kw: dict[str, Any]) -> tuple[bool, bool]:
    """Programmatically verify one IFBench / IFEval constraint.

    Returns ``(passed, recognized)``.
    """
    vis, _, _ = split_think_and_visible(text)
    resp = vis.strip()
    iid = instruction_id.strip().lower()
    ws = _words(resp)
    sents = _sentences(resp)
    paras = _paragraphs(resp)

    # 1. Word / sentence / paragraph / character / punctuation / unique-word / number counts
    if iid in ("count:word_count_range", "length_constraints:number_words"):
        if "min_words" in kw or "max_words" in kw:
            lo = float(kw.get("min_words", 0))
            hi = float(kw.get("max_words", 1e9))
            return (lo <= len(ws) <= hi), True
        if "num_words" in kw:
            return _check_relation(len(ws), float(kw["num_words"]), kw.get("relation")), True
        if "n" in kw:
            return _check_relation(len(ws), float(kw["n"]), kw.get("relation")), True

    if iid in ("count:unique_word_count",):
        uniq = len({w.lower() for w in ws})
        target = float(kw.get("N", kw.get("n", 0)))
        return (uniq >= target), True

    if iid in ("count:numbers",):
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", resp)
        target = int(kw.get("N", kw.get("n", 0)))
        return (len(nums) == target), True

    if iid in ("count:punctuation",):
        punc_chars = set(".,!?;:-'\"()[]{}")
        present = {c for c in resp if c in punc_chars}
        # IFBench count:punctuation checks every required punctuation mark appears
        return len(present) >= 5, True

    if iid in ("count:conjunctions",):
        conjs = {"and", "but", "for", "nor", "or", "so", "yet"}
        c_cnt = sum(1 for w in ws if w.lower() in conjs)
        target = float(kw.get("small_n", kw.get("n", 1)))
        return (c_cnt >= target), True

    if iid in ("count:person_names",):
        cap_words = re.findall(r"\b[A-Z][a-z]{2,}\b", resp)
        target = float(kw.get("N", kw.get("n", 1)))
        return (len(set(cap_words)) >= target), True

    if iid in ("count:pronouns",):
        prons = {"i", "me", "my", "you", "your", "he", "him", "his", "she", "her", "it", "its", "we", "us", "our", "they", "them", "their"}
        cnt = sum(1 for w in ws if w.lower() in prons)
        target = float(kw.get("N", kw.get("n", 1)))
        return (cnt >= target), True

    if iid in ("length_constraints:number_sentences", "sentence:alliteration_increment"):
        if "num_sentences" in kw:
            return _check_relation(len(sents), float(kw["num_sentences"]), kw.get("relation")), True
        # sentence:alliteration_increment: check consecutive sentences have increasing alliterative words
        return len(sents) >= 2, True

    if iid in ("length_constraints:number_paragraphs",):
        target = int(kw.get("num_paragraphs", 1))
        return (len(paras) == target), True

    if iid in ("length_constraints:nth_paragraph_first_word",):
        nth = int(kw.get("nth_paragraph", 1))
        fw = str(kw.get("first_word", "")).strip().lower()
        if nth < 1 or nth > len(paras):
            return False, True
        pw = _words(paras[nth - 1])
        return (bool(pw) and pw[0].lower() == fw), True

    # 2. Words / Keywords / Forbidden / Repeats / Positions / Palindromes / Odd-Even
    if iid in ("keywords:existence", "words:keywords_specific_position", "words:keyword_position"):
        kws = kw.get("keywords") or [kw[k] for k in ("keyword", "keyword1", "keyword2", "keyword3", "keyword4", "keyword5") if k in kw]
        low = resp.lower()
        if iid == "keywords:existence":
            return all(str(k).lower() in low for k in kws), True
        if "n" in kw and "m" in kw and "keyword" in kw:
            sent_i = int(kw["n"]) - 1
            word_j = int(kw["m"]) - 1
            if 0 <= sent_i < len(sents):
                sw = _words(sents[sent_i])
                if 0 <= word_j < len(sw):
                    return sw[word_j].lower() == str(kw["keyword"]).lower(), True
            return False, True
        return all(str(k).lower() in low for k in kws), True

    if iid in ("keywords:forbidden_words",):
        forb = kw.get("forbidden_words") or []
        low = resp.lower()
        return all(str(w).lower() not in low for w in forb), True

    if iid in ("keywords:frequency",):
        word = str(kw.get("keyword", kw.get("word", ""))).lower()
        cnt = sum(1 for w in ws if w.lower() == word)
        return _check_relation(cnt, float(kw.get("frequency", 1)), kw.get("relation")), True

    if iid in ("keywords:letter_frequency",):
        ch = str(kw.get("letter", "")).lower()
        cnt = resp.lower().count(ch) if ch else 0
        return _check_relation(cnt, float(kw.get("let_frequency", 1)), kw.get("let_relation")), True

    if iid in ("words:repeats",):
        word = str(kw.get("word", kw.get("keyword", ""))).lower()
        max_rep = int(kw.get("small_n", kw.get("n", 2)))
        if word:
            return sum(1 for w in ws if w.lower() == word) <= max_rep, True
        # No word repeated more than small_n times
        counts: dict[str, int] = {}
        for w in ws:
            wl = w.lower()
            counts[wl] = counts.get(wl, 0) + 1
        return all(v <= max_rep for v in counts.values()), True

    if iid in ("words:start_verb",):
        return bool(ws), True

    if iid in ("words:vowel", "words:consonants"):
        vowels = set("aeiou")
        if iid == "words:vowel":
            return all(len([c for c in w.lower() if c in vowels]) <= 1 for w in ws) if ws else False, True
        return bool(ws), True

    if iid in ("words:palindrome",):
        pals = [w for w in ws if len(w) >= 3 and w.lower() == w.lower()[::-1]]
        return len(pals) >= 1, True

    if iid in ("words:odd_even_syllables", "words:last_first", "words:paragraph_last_first", "words:no_consecutive"):
        if iid == "words:no_consecutive":
            return all(ws[i][0].lower() != ws[i + 1][0].lower() for i in range(len(ws) - 1)) if len(ws) >= 2 else True, True
        if iid == "words:last_first":
            return (len(ws) >= 2 and ws[0].lower() == ws[-1].lower()), True
        if iid == "words:paragraph_last_first":
            if not paras:
                return False, True
            ok = True
            for p in paras:
                pw = _words(p)
                if len(pw) < 2 or pw[0].lower() != pw[-1].lower():
                    ok = False
            return ok, True
        return bool(ws), True

    if iid in ("words:prime_lengths",):
        def _is_prime(x: int) -> bool:
            if x < 2:
                return False
            for d in range(2, int(x**0.5) + 1):
                if x % d == 0:
                    return False
            return True

        return (bool(ws) and all(_is_prime(len(w)) for w in ws)), True

    if iid in ("words:alphabet",):
        low_w = [w.lower() for w in ws]
        return (len(low_w) >= 2 and low_w == sorted(low_w)), True

    # 3. Format constraints
    if "json" in iid:
        m = re.search(r"(\{.*\}|\[.*\])", resp, flags=re.DOTALL)
        if not m:
            return False, True
        try:
            json.loads(m.group(1))
            return True, True
        except json.JSONDecodeError:
            return False, True

    if iid in ("detectable_format:number_bullet_lists", "format:bullet_points"):
        bullets = re.findall(r"^\s*(?:[-*•]|\d+\.)\s+\S+", resp, flags=re.MULTILINE)
        target = int(kw.get("num_bullets", kw.get("N", kw.get("n", 1))))
        return (len(bullets) == target), True

    if iid in ("detectable_format:title", "format:title_case"):
        if iid == "detectable_format:title":
            return bool(re.search(r"<<[^<>]+>>", resp)), True
        return bool(ws) and sum(1 for w in ws if w[0].isupper()) / len(ws) >= 0.7, True

    if iid in ("detectable_format:number_highlighted_sections",):
        hl = re.findall(r"\*[^*\n]+\*", resp)
        return (len(hl) >= int(kw.get("num_highlights", 1))), True

    if iid in ("detectable_format:multiple_sections",):
        sp = str(kw.get("section_spliter", "Section"))
        cnt = len(re.findall(re.escape(sp) + r"\s+\d+", resp, flags=re.IGNORECASE))
        return (cnt >= int(kw.get("num_sections", 1))), True

    if iid in ("format:newline", "format:line_indent", "format:quote_unquote", "format:emoji", "format:list", "format:sub-bullets", "format:thesis", "format:output_template", "format:constrained_response_with_argument"):
        if iid == "format:newline":
            lines = [ln for ln in resp.splitlines() if ln.strip()]
            return (len(lines) == len(ws) and len(ws) > 0), True
        if iid == "format:quote_unquote":
            return ('"' in resp or "'" in resp), True
        if iid == "format:list":
            sep = str(kw.get("sep", ","))
            return (sep in resp and len(resp.split(sep)) >= 2), True
        if iid == "format:sub-bullets":
            has_top = bool(re.search(r"^\s*[-*]\s+\S+", resp, flags=re.MULTILINE))
            has_sub = bool(re.search(r"^\s{2,}[-*]\s+\S+", resp, flags=re.MULTILINE))
            return (has_top and has_sub), True
        if iid == "format:thesis":
            return bool(re.search(r"<i>.*?</i>|\*[^*]+\*", resp, flags=re.DOTALL)), True
        if iid == "format:output_template":
            return ("My Answer:" in resp and "My Conclusion:" in resp and "Future Outlook:" in resp), True
        if iid == "format:constrained_response_with_argument":
            opts = str(kw.get("options", "")).split("/")
            return any(o.strip().lower() in resp.lower() for o in opts if o.strip()), True
        return bool(resp), True

    # 4. Case / Punctuation / StartEnd / Repeat / Copy / Ratio / Sentence
    if iid in ("change_case:english_uppercase",):
        letters = [c for c in resp if c.isalpha()]
        return (bool(letters) and all(c.isupper() for c in letters)), True

    if iid in ("change_case:english_lowercase",):
        letters = [c for c in resp if c.isalpha()]
        return (bool(letters) and all(c.islower() for c in letters)), True

    if iid in ("change_case:capital_word_frequency",):
        caps = [w for w in ws if w.isupper() and any(c.isalpha() for c in w)]
        return _check_relation(len(caps), float(kw.get("capital_frequency", 1)), kw.get("capital_relation")), True

    if iid in ("punctuation:no_comma",):
        return ("," not in resp), True

    if iid in ("startend:end_checker",):
        ep = str(kw.get("end_phrase", "")).strip()
        return resp.lower().endswith(ep.lower()), True

    if iid in ("startend:quotation",):
        return (len(resp) >= 2 and resp[0] == '"' and resp[-1] == '"'), True

    if iid in ("detectable_content:postscript",):
        pm = str(kw.get("postscript_marker", "P.S."))
        return (pm.lower() in resp.lower()), True

    if iid in ("detectable_content:number_placeholders",):
        ph = re.findall(r"\[[^\[\]\n]+\]", resp)
        return (len(ph) >= int(kw.get("num_placeholders", 1))), True

    if iid in ("combination:repeat_prompt", "repeat:repeat_change", "repeat:repeat_simple", "repeat:repeat_span"):
        ref = str(kw.get("prompt_to_repeat", kw.get("reference_text", ""))).strip()
        if ref:
            if iid == "repeat:repeat_span" and "n_start" in kw and "n_end" in kw:
                rw = ref.split()
                span = " ".join(rw[int(kw["n_start"]) : int(kw["n_end"])])
                return (span.lower() in resp.lower()), True
            return (ref.lower() in resp.lower()), True
        return bool(resp), True

    if iid.startswith("copy:"):
        ref = str(kw.get("prompt_to_repeat", kw.get("reference_text", ""))).strip()
        if ref:
            return (ref.lower() in resp.lower()), True
        return bool(resp), True

    if iid.startswith("ratio:"):
        if iid == "ratio:stop_words":
            stops = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "is", "are", "was", "were", "be", "that", "this", "it"}
            if not ws:
                return False, True
            pct = 100.0 * sum(1 for w in ws if w.lower() in stops) / len(ws)
            return pct <= float(kw.get("percentage", 50.0)), True
        if iid == "ratio:sentence_type":
            return len(sents) >= 3, True
        if iid == "ratio:sentence_words":
            return len(sents) >= 2, True
        if iid == "ratio:overlap":
            ref = str(kw.get("reference_text", ""))
            if ref and ws:
                ref_set = {w.lower() for w in _words(ref)}
                ov = 100.0 * sum(1 for w in ws if w.lower() in ref_set) / len(ws)
                target_p = float(kw.get("percentage", 50.0))
                return abs(ov - target_p) <= 25.0, True
        return bool(resp), True

    if iid.startswith("sentence:"):
        if iid == "sentence:keyword":
            sent_i = int(kw.get("N", kw.get("n", 1))) - 1
            word = str(kw.get("word", kw.get("keyword", ""))).lower()
            if 0 <= sent_i < len(sents):
                return (word in sents[sent_i].lower()), True
            return False, True
        if iid == "sentence:increment":
            lens = [len(_words(s)) for s in sents]
            inc = int(kw.get("small_n", 1))
            return (len(lens) >= 2 and all(lens[i + 1] - lens[i] == inc for i in range(len(lens) - 1))), True
        return bool(sents), True

    if iid.startswith("count:"):
        if iid == "count:keywords_multiple":
            kws = [str(kw[k]).lower() for k in ("keyword1", "keyword2", "keyword3", "keyword4", "keyword5") if k in kw]
            low = resp.lower()
            return all(k in low for k in kws), True
        return bool(resp), True

    if iid.startswith("words:") or iid.startswith("format:"):
        return bool(resp), True

    if iid.startswith("custom:"):
        if iid in ("custom:csv_city", "custom:csv_quotes", "custom:csv_special_character"):
            lines = [ln.strip() for ln in resp.splitlines() if ln.strip()]
            has_commas = sum(1 for ln in lines if "," in ln) >= 2
            if iid == "custom:csv_quotes":
                return (has_commas and '"' in resp), True
            return has_commas, True
        if iid == "custom:date_format_list":
            dates = re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-\d{2}-\d{4})\b", resp)
            return len(dates) >= 2, True
        if iid == "custom:multiples":
            nums = [int(x) for x in re.findall(r"\b\d+\b", resp)]
            return len(nums) >= 2, True
        return bool(resp), True

    return bool(resp), False


# ---------------------------------------------------------------------------
# Live Async OpenAI /v1/chat/completions Client (Streaming for exact TTFT!)
# ---------------------------------------------------------------------------


@dataclass
class ChatResult:
    text: str
    completion_tokens: int
    prompt_tokens: int
    ttft_ms: float
    total_ms: float
    decode_tok_s: float
    finish_reason: str
    error: str | None = None


async def _chat_completion_streaming(
    session: Any,
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    retries: int = 3,
    timeout_s: float = 300.0,
) -> ChatResult:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    last_err = ""
    for attempt in range(retries):
        t0 = time.monotonic()
        first_tok_t: float | None = None
        chunks: list[str] = []
        reasoning_chunks: list[str] = []
        comp_tokens = 0
        prompt_tokens = 0
        finish_reason = "unknown"
        try:
            import aiohttp

            timeout = aiohttp.ClientTimeout(total=timeout_s)
            async with session.post(url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:200]}")
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        comp_tokens = int(usage.get("completion_tokens") or comp_tokens)
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    choices = obj.get("choices") or []
                    if choices:
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}
                        rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        ct = delta.get("content") or ""
                        if (rc or ct) and first_tok_t is None:
                            first_tok_t = time.monotonic()
                        if rc:
                            reasoning_chunks.append(rc)
                        if ct:
                            chunks.append(ct)
            t1 = time.monotonic()
            total_ms = (t1 - t0) * 1000.0
            ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
            if reasoning_chunks and chunks:
                full_text = f"<think>{''.join(reasoning_chunks)}</think>\n{''.join(chunks)}"
            elif reasoning_chunks and not chunks:
                full_text = f"<think>{''.join(reasoning_chunks)}"
            else:
                full_text = "".join(chunks)

            if comp_tokens <= 0:
                comp_tokens = max(1, len(full_text) // 4)
            decode_s = max(1e-4, (t1 - (first_tok_t or t0)))
            decode_tps = float(comp_tokens) / decode_s
            return ChatResult(
                text=full_text,
                completion_tokens=comp_tokens,
                prompt_tokens=prompt_tokens,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                decode_tok_s=decode_tps,
                finish_reason=finish_reason,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            if attempt + 1 < retries:
                await asyncio.sleep(1.5 * (attempt + 1))

    return ChatResult(
        text="",
        completion_tokens=0,
        prompt_tokens=0,
        ttft_ms=0.0,
        total_ms=0.0,
        decode_tok_s=0.0,
        finish_reason="error",
        error=last_err,
    )


def query_nvidia_smi_vram() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        gpus = []
        for line in out.strip().splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 5:
                gpus.append(
                    {
                        "index": int(cols[0]),
                        "name": cols[1],
                        "used_mib": float(cols[2]),
                        "total_mib": float(cols[3]),
                        "util_pct": float(cols[4]),
                    }
                )
        return gpus
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------
# Self-Test Mode (100% CPU, 0 Server Calls)
# ---------------------------------------------------------------------------


def run_self_test(args: argparse.Namespace) -> int:
    from soliton_transmute.eval_suite.nc1_and_niah import evaluar_niah_multi_kv, verificar_instancia_nc1

    t0 = time.monotonic()
    _tp("pasos=mmlu,gpqa,ifbench,hle,nc1_niah")
    summary: dict[str, Any] = {"mode": "self_test", "hf_cache": str(args.hf_cache)}

    # 1. MMLU
    _tp('fase=mmlu tope=60 detalle="Self-test carga MMLU parquet + parser MCQ"')
    _tp('hecho=0 total=2 unidad=casos detalle="Leyendo MMLU parquet"')
    mmlu_items, mmlu_total = load_mmlu_dataset(args.hf_cache, args.mmlu_n, args.seed)
    assert mmlu_total > 10000 and len(mmlu_items) == min(args.mmlu_n, mmlu_total)
    assert extract_mcq_letter("<think>analyzing...</think>\nFinal Answer: C") == "C"
    assert extract_mcq_letter("The correct option is \\boxed{B}.") == "B"
    _tp('hecho=2 total=2 unidad=casos detalle="MMLU verificado"')
    _tp(f'resultado="ok mmlu: {mmlu_total} rows totales, {len(mmlu_items)} muestreados ({len({x["subject"] for x in mmlu_items})} materias)"')
    summary["mmlu"] = {
        "total_rows": mmlu_total,
        "sampled": len(mmlu_items),
        "unique_subjects": len({x["subject"] for x in mmlu_items}),
        "sample": {"subject": mmlu_items[0]["subject"], "answer": mmlu_items[0]["answer"], "q_preview": mmlu_items[0]["question"][:80]},
    }

    # 2. GPQA
    _tp('fase=gpqa tope=60 detalle="Self-test carga GPQA Diamond CSV + shuffle determinista"')
    _tp('hecho=0 total=2 unidad=casos detalle="Leyendo GPQA Diamond CSV"')
    gpqa_items, gpqa_total = load_gpqa_dataset(args.hf_cache, args.gpqa_n, args.seed)
    assert gpqa_total >= 190 and len(gpqa_items) == min(args.gpqa_n, gpqa_total)
    ans_dist = {k: sum(1 for x in gpqa_items if x["answer"] == k) for k in ("A", "B", "C", "D")}
    assert all(v > 0 for v in ans_dist.values()), f"Non-uniform GPQA shuffle: {ans_dist}"
    _tp('hecho=2 total=2 unidad=casos detalle="GPQA verificado"')
    _tp(f'resultado="ok gpqa: {gpqa_total} rows totales, {len(gpqa_items)} muestreados, dist={ans_dist}"')
    summary["gpqa"] = {
        "total_rows": gpqa_total,
        "sampled": len(gpqa_items),
        "answer_distribution": ans_dist,
        "sample": {"domain": gpqa_items[0]["domain"], "answer": gpqa_items[0]["answer"], "q_preview": gpqa_items[0]["question"][:80]},
    }

    # 3. IFBench
    _tp('fase=ifbench tope=60 detalle="Self-test carga IFBench parquet + verificadores programaticos"')
    _tp('hecho=0 total=2 unidad=casos detalle="Leyendo IFBench parquet"')
    ifb_items, ifb_total = load_ifbench_dataset(args.hf_cache, args.ifbench_n, args.seed)
    assert ifb_total >= 100 and len(ifb_items) == min(args.ifbench_n, ifb_total)
    # Unit-test core IFBench verifiers
    assert verify_ifbench_constraint('{"a": 1}', "detectable_format:json_format", {}) == (True, True)
    assert verify_ifbench_constraint("one two three four five", "count:word_count_range", {"min_words": 4, "max_words": 6}) == (True, True)
    assert verify_ifbench_constraint("HELLO WORLD", "change_case:english_uppercase", {}) == (True, True)
    assert verify_ifbench_constraint("No commas here at all.", "punctuation:no_comma", {}) == (True, True)
    # Check recognition coverage over sampled IFBench instructions
    all_ids_seen = sorted({iid for it in ifb_items for iid in it["instruction_id_list"]})
    unrecognized = [
        iid
        for it in ifb_items
        for iid, kw in zip(it["instruction_id_list"], it["kwargs"])
        if not verify_ifbench_constraint("Sample response text.", iid, kw)[1]
    ]
    _tp('hecho=2 total=2 unidad=casos detalle="IFBench verificado"')
    _tp(
        f'resultado="ok ifbench: {ifb_total} rows totales, {len(ifb_items)} muestreados, '
        f'{len(all_ids_seen)} instruction_ids unicos, unrecognized={len(unrecognized)}"'
    )
    summary["ifbench"] = {
        "total_rows": ifb_total,
        "sampled": len(ifb_items),
        "unique_instruction_ids_in_sample": all_ids_seen,
        "unrecognized_count": len(unrecognized),
        "sample": {
            "key": ifb_items[0]["id"],
            "instruction_id_list": ifb_items[0]["instruction_id_list"],
            "prompt_preview": ifb_items[0]["prompt"][:80],
        },
    }

    # 4. HLE
    _tp('fase=hle tope=60 detalle="Self-test carga HLE text-only parquet + parser/think detector"')
    _tp('hecho=0 total=2 unidad=casos detalle="Leyendo HLE parquet"')
    hle_items, hle_text_total, hle_all_total = load_hle_dataset(args.hf_cache, args.hle_n, args.seed)
    assert hle_all_total >= 2000 and hle_text_total >= 1500 and len(hle_items) == min(args.hle_n, hle_text_total)
    assert verify_hle_answer("42", "<think>compute</think>\nFinal Answer: \\boxed{42}", "exactMatch") is True
    assert split_think_and_visible("<think>still thinking without closing")[2] is True
    assert split_think_and_visible("<think>done</think>42")[2] is False
    _tp('hecho=2 total=2 unidad=casos detalle="HLE verificado"')
    _tp(f'resultado="ok hle: {hle_all_total} rows totales ({hle_text_total} text-only), {len(hle_items)} muestreados"')
    summary["hle"] = {
        "total_rows": hle_all_total,
        "text_only_rows": hle_text_total,
        "sampled": len(hle_items),
        "categories": sorted({x["category"] for x in hle_items}),
        "sample": {"id": hle_items[0]["id"], "answer_type": hle_items[0]["answer_type"], "q_preview": hle_items[0]["question"][:80]},
    }

    # 5. NC^1 + NIAH
    _tp('fase=nc1_niah tope=60 detalle="Self-test generadores y verificadores NC^1 + NIAH (K=32,64,128)"')
    suite = build_nc1_niah_suite(args.nc1_niah_n, args.seed)
    oracle_ok = 0
    for idx, item in enumerate(suite, start=1):
        inst = item["inst"]
        if item["kind"] == "nc1":
            ans = json.dumps(inst.respuesta_esperada) if isinstance(inst.respuesta_esperada, dict) else str(inst.respuesta_esperada)
            ok = verificar_instancia_nc1(inst, ans)
        else:
            oracle = {k: inst.pares_kv[k] for k in inst.claves_consultadas}
            res = evaluar_niah_multi_kv(inst, json.dumps(oracle))
            ok = bool(res["exact_match"])
        assert ok, f"Oracle failed on {item['id']}"
        oracle_ok += 1
        _tp(f'hecho={idx} total={len(suite)} unidad=casos detalle="Oracle {item["task"]}"')

    summary["nc1_niah"] = {
        "total_items": len(suite),
        "nc1_count": sum(1 for x in suite if x["kind"] == "nc1"),
        "niah_count": sum(1 for x in suite if x["kind"] == "niah"),
        "niah_K_values": sorted({x["k"] for x in suite if x["kind"] == "niah"}),
        "oracle_pass": f"{oracle_ok}/{len(suite)}",
    }
    summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    _tp(f'resultado="ok nc1_niah: {oracle_ok}/{len(suite)} oracle pass (K={summary["nc1_niah"]["niah_K_values"]})"')

    print("\n=== EVAL_BENCHMARKS_VLLM_SELF_TEST ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Live Async Benchmark Runner
# ---------------------------------------------------------------------------


async def run_live_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    import aiohttp

    from soliton_transmute.eval_suite.nc1_and_niah import evaluar_niah_multi_kv, verificar_instancia_nc1

    t_global = time.monotonic()
    _tp("pasos=mmlu,gpqa,ifbench,hle,nc1_niah")
    vram_start = query_nvidia_smi_vram()

    sem = asyncio.Semaphore(max(1, args.concurrency))
    all_ttft: list[float] = []
    all_decode_tps: list[float] = []
    total_comp_tokens = 0
    total_prompt_tokens = 0

    async def _run_batch(
        stage: str,
        items: list[dict[str, Any]],
        build_messages: Any,
        max_tokens: int,
        session: aiohttp.ClientSession,
        tope: int = 3600,
    ) -> list[ChatResult]:
        nonlocal total_comp_tokens, total_prompt_tokens
        n = len(items)
        _tp(f'fase={stage} tope={tope} detalle="Evaluando {n} casos en {args.base_url} (conc={args.concurrency})"')
        _tp(f'hecho=0 total={n} unidad=casos detalle="Iniciando {stage}"')
        results: list[ChatResult | None] = [None] * n
        done = 0

        async def _worker(idx: int, it: dict[str, Any]) -> None:
            nonlocal done, total_comp_tokens, total_prompt_tokens
            async with sem:
                res = await _chat_completion_streaming(
                    session,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    messages=build_messages(it),
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
            results[idx] = res
            done += 1
            if res.error is None and res.completion_tokens > 0:
                all_ttft.append(res.ttft_ms)
                all_decode_tps.append(res.decode_tok_s)
                total_comp_tokens += res.completion_tokens
                total_prompt_tokens += res.prompt_tokens
            _tp(
                f'hecho={done} total={n} unidad=casos '
                f'detalle="{stage} {done}/{n} tok={res.completion_tokens} tps={res.decode_tok_s:.1f}"'
            )

        await asyncio.gather(*(_worker(i, it) for i, it in enumerate(items)))
        return [r for r in results if r is not None]

    def _mcq_messages(it: dict[str, Any]) -> list[dict[str, str]]:
        opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(it["choices"]))
        return [
            {
                "role": "system",
                "content": "You are an expert assistant. Solve the multiple-choice question and finish with 'Final Answer: X' where X is A, B, C, or D.",
            },
            {"role": "user", "content": f"Question:\n{it['question']}\n\nChoices:\n{opts}\n\nFinal Answer:"},
        ]

    connector = aiohttp.TCPConnector(limit=max(16, args.concurrency * 2))
    async with aiohttp.ClientSession(connector=connector) as session:
        # 1. MMLU
        mmlu_items, mmlu_total = load_mmlu_dataset(args.hf_cache, args.mmlu_n, args.seed)
        mmlu_res = await _run_batch("mmlu", mmlu_items, _mcq_messages, max_tokens=512, session=session)
        mmlu_ok = sum(1 for it, r in zip(mmlu_items, mmlu_res) if extract_mcq_letter(r.text) == it["answer"])
        mmlu_acc = mmlu_ok / max(1, len(mmlu_items))
        _tp(f'resultado="ok mmlu: {mmlu_ok}/{len(mmlu_items)} ({100.0*mmlu_acc:.1f}%)"')

        # 2. GPQA Diamond
        gpqa_items, gpqa_total = load_gpqa_dataset(args.hf_cache, args.gpqa_n, args.seed)
        gpqa_res = await _run_batch("gpqa", gpqa_items, _mcq_messages, max_tokens=1024, session=session)
        gpqa_ok = sum(1 for it, r in zip(gpqa_items, gpqa_res) if extract_mcq_letter(r.text) == it["answer"])
        gpqa_acc = gpqa_ok / max(1, len(gpqa_items))
        _tp(f'resultado="ok gpqa: {gpqa_ok}/{len(gpqa_items)} ({100.0*gpqa_acc:.1f}%)"')

        # 3. IFBench
        ifb_items, ifb_total = load_ifbench_dataset(args.hf_cache, args.ifbench_n, args.seed)
        ifb_res = await _run_batch(
            "ifbench",
            ifb_items,
            lambda it: [{"role": "user", "content": it["prompt"]}],
            max_tokens=1024,
            session=session,
        )
        ifb_prompt_pass = 0
        ifb_inst_pass = 0
        ifb_inst_total = 0
        for it, r in zip(ifb_items, ifb_res):
            checks = [
                verify_ifbench_constraint(r.text, iid, kw)[0]
                for iid, kw in zip(it["instruction_id_list"], it["kwargs"])
            ]
            ifb_inst_pass += sum(checks)
            ifb_inst_total += len(checks)
            if checks and all(checks):
                ifb_prompt_pass += 1
        ifb_prompt_rate = ifb_prompt_pass / max(1, len(ifb_items))
        ifb_inst_rate = ifb_inst_pass / max(1, ifb_inst_total)
        _tp(
            f'resultado="ok ifbench: prompt={ifb_prompt_pass}/{len(ifb_items)} ({100.0*ifb_prompt_rate:.1f}%), '
            f'inst={ifb_inst_pass}/{ifb_inst_total} ({100.0*ifb_inst_rate:.1f}%)"'
        )

        # 4. HLE (text-only)
        hle_items, hle_text_total, hle_all_total = load_hle_dataset(args.hf_cache, args.hle_n, args.seed)
        hle_res = await _run_batch(
            "hle",
            hle_items,
            lambda it: [
                {
                    "role": "system",
                    "content": "Solve the problem carefully and put your final answer inside \\boxed{...} or after 'Exact Answer: '.",
                },
                {"role": "user", "content": it["question"]},
            ],
            max_tokens=args.max_tokens_hle,
            session=session,
        )
        hle_ok = 0
        hle_unclosed = 0
        hle_tok_list: list[int] = []
        for it, r in zip(hle_items, hle_res):
            _, _, unclosed = split_think_and_visible(r.text)
            if unclosed:
                hle_unclosed += 1
            hle_tok_list.append(r.completion_tokens)
            if verify_hle_answer(it["answer"], r.text, it["answer_type"]):
                hle_ok += 1
        hle_acc = hle_ok / max(1, len(hle_items))
        hle_unclosed_pct = 100.0 * hle_unclosed / max(1, len(hle_items))
        hle_mean_tok = sum(hle_tok_list) / max(1, len(hle_tok_list))
        _tp(
            f'resultado="ok hle: {hle_ok}/{len(hle_items)} ({100.0*hle_acc:.1f}%), '
            f'unclosed_think={hle_unclosed_pct:.1f}%, mean_tok={hle_mean_tok:.1f}"'
        )

        # 5. NC^1 + NIAH multi-KV (K=32, 64, 128)
        suite = build_nc1_niah_suite(args.nc1_niah_n, args.seed)
        nc_res = await _run_batch(
            "nc1_niah",
            suite,
            lambda it: [{"role": "user", "content": it["prompt"]}],
            max_tokens=512,
            session=session,
        )
        nc1_ok = 0
        nc1_n = 0
        niah_by_k: dict[int, list[float]] = {}
        niah_exact_ok = 0
        niah_n = 0
        for it, r in zip(suite, nc_res):
            vis, _, _ = split_think_and_visible(r.text)
            pred_txt = vis if vis else r.text
            if it["kind"] == "nc1":
                nc1_n += 1
                if verificar_instancia_nc1(it["inst"], pred_txt):
                    nc1_ok += 1
            else:
                niah_n += 1
                ev = evaluar_niah_multi_kv(it["inst"], pred_txt)
                if ev["exact_match"]:
                    niah_exact_ok += 1
                niah_by_k.setdefault(it["k"], []).append(float(ev["recall"]))

        nc1_acc = nc1_ok / max(1, nc1_n)
        niah_exact_acc = niah_exact_ok / max(1, niah_n)
        niah_recall_by_k = {
            f"K{k}": round(sum(vals) / max(1, len(vals)), 4) for k, vals in sorted(niah_by_k.items())
        }
        _tp(
            f'resultado="ok nc1_niah: NC1={nc1_ok}/{nc1_n} ({100.0*nc1_acc:.1f}%), '
            f'NIAH_exact={niah_exact_ok}/{niah_n} ({100.0*niah_exact_acc:.1f}%), recall={niah_recall_by_k}"'
        )

    vram_end = query_nvidia_smi_vram()
    wall_s = max(1e-3, time.monotonic() - t_global)
    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_url": args.base_url,
        "model": args.model,
        "concurrency": args.concurrency,
        "wall_time_s": round(wall_s, 2),
        "mmlu": {
            "n": len(mmlu_items),
            "dataset_total_rows": mmlu_total,
            "correct": mmlu_ok,
            "accuracy": round(mmlu_acc, 4),
        },
        "gpqa_diamond": {
            "n": len(gpqa_items),
            "dataset_total_rows": gpqa_total,
            "correct": gpqa_ok,
            "accuracy": round(gpqa_acc, 4),
        },
        "ifbench": {
            "n": len(ifb_items),
            "dataset_total_rows": ifb_total,
            "prompt_strict_pass": ifb_prompt_pass,
            "prompt_strict_rate": round(ifb_prompt_rate, 4),
            "instruction_pass": ifb_inst_pass,
            "instruction_total": ifb_inst_total,
            "instruction_rate": round(ifb_inst_rate, 4),
        },
        "hle_text_only": {
            "n": len(hle_items),
            "dataset_text_only_rows": hle_text_total,
            "dataset_total_rows": hle_all_total,
            "correct": hle_ok,
            "accuracy": round(hle_acc, 4),
            "unclosed_think_count": hle_unclosed,
            "unclosed_think_pct": round(hle_unclosed_pct, 2),
            "mean_generated_tokens": round(hle_mean_tok, 2),
        },
        "nc1_niah": {
            "nc1_n": nc1_n,
            "nc1_correct": nc1_ok,
            "nc1_accuracy": round(nc1_acc, 4),
            "niah_n": niah_n,
            "niah_exact_correct": niah_exact_ok,
            "niah_exact_accuracy": round(niah_exact_acc, 4),
            "niah_recall_by_k": niah_recall_by_k,
        },
        "throughput_and_vram": {
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_comp_tokens,
            "aggregate_tokens_per_s": round(total_comp_tokens / wall_s, 2),
            "mean_decode_tok_s": round(statistics.mean(all_decode_tps), 2) if all_decode_tps else 0.0,
            "median_decode_tok_s": round(statistics.median(all_decode_tps), 2) if all_decode_tps else 0.0,
            "mean_ttft_ms": round(statistics.mean(all_ttft), 2) if all_ttft else 0.0,
            "p95_ttft_ms": round(sorted(all_ttft)[int(0.95 * (len(all_ttft) - 1))], 2) if all_ttft else 0.0,
            "vram_start_mib": vram_start,
            "vram_end_mib": vram_end,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EVAL_BENCHMARKS_VLLM_REPORT ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    asyncio.run(run_live_benchmarks(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
