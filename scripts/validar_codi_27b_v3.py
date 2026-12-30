#!/usr/bin/env python3
"""Canonical end-to-end codi-engine verification & benchmark suite for 27B v3."""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

CODI_DIR = os.environ.get("CODI_ENGINE_DIR") or str(Path(__file__).resolve().parents[2] / "codi-engine")
CODI_PY = os.path.join(CODI_DIR, "python")
if CODI_PY not in sys.path:
    sys.path.insert(0, CODI_PY)
user_site = Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if user_site.is_dir() and str(user_site) not in sys.path:
    sys.path.append(str(user_site))

from codi_runtime.engine import CodiEngine

TOKENIZER_DIR = os.environ.get("SOLITON_27B_OUT") or "/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3"
MODEL_PATH = os.environ.get("SOLITON_27B_BACODI") or TOKENIZER_DIR + "-q.bacodi"
DFLASH2_PATH = MODEL_PATH + ".dflash2"
DEFAULT_OUT_JSON = Path("/home/usuario/proyectos/soliton-transmute/outputs/codi_verify_27b_v3_ckv768.json")

PROSE_PROMPT = (
    "<|im_start|>system\nYou are a helpful, concise technical assistant.<|im_end|>\n"
    "<|im_start|>user\nExplain how modern GPU memory hierarchies work, covering HBM bandwidth, "
    "L2 cache persistence, shared memory bank conflicts, register file occupancy, warp scheduling, "
    "and Tensor Core throughput ceilings in detail.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

CODE_PROMPT = (
    "<|im_start|>system\nYou are an expert Python and CUDA systems engineer.<|im_end|>\n"
    "<|im_start|>user\nWrite a complete, well-documented Python module implementing an LRU cache "
    "with TTL expiration, thread safety using RLock, hit/miss statistics, and unit tests.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

PP_CORPUS_SEED = (
    "Modern GPU architectures achieve high throughput by hiding memory latency across thousands of "
    "concurrent threads organized into warps and cooperative thread arrays (CTAs). On NVIDIA Ampere "
    "(sm_86, GA102), each streaming multiprocessor contains 65,536 32-bit registers, up to 100 KB of "
    "configurable shared memory, and four warp schedulers capable of issuing Tensor Core IMMA.16832 "
    "and HMMA.16816 instructions. Quantized matrix multiplication kernels pack 2-bit E8 lattice codes "
    "or 4-bit symmetric integers into contiguous 128-byte cache lines to saturate HBM bandwidth.\n"
    "def compute_roofline(flops: float, bytes_io: float, peak_tops: float, peak_bw_gbs: float) -> float:\n"
    "    ai = flops / max(bytes_io, 1.0)\n"
    "    return min(peak_tops, ai * peak_bw_gbs / 1000.0)\n\n"
)

NIAH_FILLER = (
    "The archival ledger records routine meteorological readings, harbor tide tables, "
    "municipal grain inventories, and seasonal bridge maintenance schedules across the northern province. "
)


def tp(step: int, total: int, unidad: str, detail: str) -> None:
    print(f'@@TP hecho={step} total={total} unidad={unidad} detalle="{detail}"', flush=True)


def get_codi_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "-C", CODI_DIR, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return r.stdout.strip()
    except Exception:
        return "unknown"


def inspect_bacodi_header(path: str) -> dict:
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, version, flags, num_tensors, total_bytes, man_off, man_len = struct.unpack("<4sIIIQQQ", hdr[:40])
        f.seek(man_off)
        manifest = json.loads(f.read(man_len).decode("utf-8"))
    mla_c_kv_dim = manifest.get("mla_c_kv_dim")
    if mla_c_kv_dim is None and isinstance(manifest.get("soliton_core"), dict):
        mla_c_kv_dim = manifest["soliton_core"].get("mla_c_kv_dim")
    return {
        "magic": magic.decode("ascii", errors="replace"),
        "version": int(version),
        "flags_hex": hex(flags),
        "num_tensors": int(num_tensors),
        "total_file_bytes": int(total_bytes),
        "prepacked_imma_tile16": bool(flags & (1 << 7)),
        "prepacked_w2e8_v5": bool(flags & (1 << 8)),
        "prepacked_w4_p": bool(flags & (1 << 9)),
        "mla_c_kv_dim": mla_c_kv_dim,
        "kv_transmla_absorbed": manifest.get("kv_transmla_absorbed"),
        "soliton_pesq_enabled": manifest.get("soliton_pesq_enabled"),
    }


def load_engine() -> tuple[CodiEngine, float, float, float]:
    t0 = time.perf_counter()
    eng = CodiEngine(
        model_path=MODEL_PATH,
        tokenizer=TOKENIZER_DIR,
        device_index=0,
        max_slots=1,
        max_context=8192,
        low_vram=True,
        embed_in_ram=True,
        auto_mtp=False,
        auto_vision=False,
    )
    t_model = time.perf_counter() - t0
    t1 = time.perf_counter()
    assert eng.load_dflash2(DFLASH2_PATH), "Failed to load DFlash2"
    t_dflash = time.perf_counter() - t1
    return eng, t_model, t_dflash, (t_model + t_dflash)


def vram_used_gib(eng: CodiEngine) -> float:
    free_b, total_b = eng.get_vram_info()
    return (total_b - free_b) / (1024.0 ** 3)


def run_m1(eng: CodiEngine, prompt_ids: list[int], n_tokens: int) -> list[int]:
    eng.reset_slot(0, restore_prefix=False)
    eng.prefill_slot(0, prompt_ids[:-1])
    tok = eng.decode_batch([0], [int(prompt_ids[-1])])[0]
    out = [int(tok)]
    while len(out) < n_tokens:
        tok = eng.decode_batch([0], [int(tok)])[0]
        out.append(int(tok))
    return out[:n_tokens]


def run_verify_step(eng: CodiEngine, prompt_ids: list[int], n_tokens: int) -> tuple[list[int], dict]:
    eng.reset_slot(0, restore_prefix=False)
    eng.prefill_slot(0, prompt_ids[:-1])
    first_tok = int(eng.decode_batch([0], [int(prompt_ids[-1])])[0])
    out = [first_tok]
    steps = 0
    draft_sum = 0.0
    verify_sum = 0.0
    t0 = time.perf_counter()
    cur = first_tok
    while len(out) < n_tokens:
        accepted = eng.dflash2_verify_step(cur)
        d_ms, v_ms = eng.dflash2_last_timing()
        draft_sum += d_ms
        verify_sum += v_ms
        steps += 1
        out.extend(int(t) for t in accepted)
        cur = int(accepted[-1])
    total_ms = (time.perf_counter() - t0) * 1000.0
    out = out[:n_tokens]
    gen_n = len(out) - 1
    stats = {
        "steps": steps,
        "total_ms": round(total_ms, 2),
        "ms_per_step": round(total_ms / max(steps, 1), 3),
        "tok_per_s": round(gen_n / max(total_ms / 1000.0, 1e-6), 2),
        "mean_accepted": round(gen_n / max(steps, 1), 4),
        "draft_ms": round(draft_sum / max(steps, 1), 3),
        "verify_ms": round(verify_sum / max(steps, 1), 3),
    }
    return out, stats


def run_gpu_loop(eng: CodiEngine, prompt_ids: list[int], n_tokens: int) -> tuple[list[int], dict]:
    eng.reset_slot(0, restore_prefix=False)
    eng.prefill_slot(0, prompt_ids[:-1])
    first_tok = int(eng.decode_batch([0], [int(prompt_ids[-1])])[0])
    t0 = time.perf_counter()
    gen_toks, steps = eng.dflash2_generate_gpu_loop(first_tok, n_tokens - 1, stop_ids=[])
    total_ms = (time.perf_counter() - t0) * 1000.0
    out = [first_tok] + [int(t) for t in gen_toks]
    out = out[:n_tokens]
    gen_n = len(out) - 1
    stats = {
        "steps": int(steps),
        "total_ms": round(total_ms, 2),
        "ms_per_step": round(total_ms / max(int(steps), 1), 3),
        "tok_per_s": round(gen_n / max(total_ms / 1000.0, 1e-6), 2),
        "mean_accepted": round(gen_n / max(int(steps), 1), 4),
    }
    return out, stats


def run_shortlist0_subproc() -> dict:
    code = f"""
import json, sys, os
sys.path.insert(0, {CODI_PY!r})
from codi_runtime.engine import CodiEngine
eng = CodiEngine(model_path={MODEL_PATH!r}, tokenizer={TOKENIZER_DIR!r}, device_index=0, max_slots=1, max_context=8192, low_vram=True, embed_in_ram=True, auto_mtp=False, auto_vision=False)
assert eng.load_dflash2({DFLASH2_PATH!r})
def gen(prompt):
    ids = eng.encode(prompt)
    eng.reset_slot(0, restore_prefix=False)
    eng.prefill_slot(0, ids[:-1])
    ft = int(eng.decode_batch([0], [int(ids[-1])])[0])
    toks, _ = eng.dflash2_generate_gpu_loop(ft, 255, stop_ids=[])
    return ([ft] + [int(t) for t in toks])[:256]
print(json.dumps({{"prose": gen({PROSE_PROMPT!r}), "code": gen({CODE_PROMPT!r})}}))
"""
    env = dict(os.environ, CODI_DFLASH2_SHORTLIST_VOCAB="0")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    for line in reversed(r.stdout.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Failed to parse SL=0 output: {r.stdout}\n{r.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical codi-engine verification & benchmark suite for 27B v3")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON report path")
    args = ap.parse_args()
    out_json: Path = args.out

    codi_commit = get_codi_commit()
    bacodi_info = inspect_bacodi_header(MODEL_PATH)
    print(f"[bacodi_header] {json.dumps(bacodi_info)}", flush=True)

    # Phase 1: load_vram
    print('@@TP fase=load_vram tope=180 detalle="Cargando 27B v3 + DFlash2 (GPU 1, CODI_LOW_VRAM=1)"', flush=True)
    tp(0, 3, "pasos", "Cargando modelo .bacodi + DFlash2 (SL=98304)")
    eng, load_model_s, load_dflash_s, load_total_s = load_engine()
    vram_load = vram_used_gib(eng)
    peak_vram = vram_load
    tp(1, 3, "pasos", f"Modelo cargado en {load_total_s:.2f}s (VRAM={vram_load:.3f} GiB)")

    prose_ids = eng.encode(PROSE_PROMPT)
    code_ids = eng.encode(CODE_PROMPT)
    run_gpu_loop(eng, prose_ids, 24)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    tp(2, 3, "pasos", f"Warmup GPU loop listo (Peak VRAM={peak_vram:.3f} GiB)")
    print(
        f"[load_vram] codi_commit={codi_commit} load_model_s={load_model_s:.2f} "
        f"load_dflash_s={load_dflash_s:.2f} load_total_s={load_total_s:.2f} "
        f"vram_after_load_gib={vram_load:.3f} peak_vram_gib={peak_vram:.3f}",
        flush=True,
    )
    tp(3, 3, "pasos", "Fase load_vram completa")

    # Phase 2: parity
    print('@@TP fase=parity tope=240 detalle="Verificando paridad M1/M8, Prosa/Codigo 256, Multi-turn, Shortlist"', flush=True)
    tp(0, 5, "checks", "Parity 1/5: M1 vs M8 (64t)")
    m1_64 = run_m1(eng, prose_ids, 64)
    m8_64, _ = run_gpu_loop(eng, prose_ids, 64)
    m1_m8_diffs = sum(1 for a, b in zip(m1_64, m8_64) if a != b)
    print(f"[Parity 1/5] M1 vs M8 64t diffs={m1_m8_diffs}", flush=True)
    tp(1, 5, "checks", f"M1 vs M8 64t: diffs={m1_m8_diffs}")

    prose_vs, prose_vs_stats = run_verify_step(eng, prose_ids, 256)
    prose_gl, prose_gl_stats = run_gpu_loop(eng, prose_ids, 256)
    prose_diffs = sum(1 for a, b in zip(prose_vs, prose_gl) if a != b)
    prose_preview = eng.decode(prose_gl[:96], skip_special_tokens=True)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    print(f"[Parity 2/5] Prose 256t diffs={prose_diffs} | vs={prose_vs_stats} | gl={prose_gl_stats}", flush=True)
    tp(2, 5, "checks", f"Prose 256t: diffs={prose_diffs} ({prose_gl_stats['tok_per_s']:.1f} tok/s)")

    code_vs, code_vs_stats = run_verify_step(eng, code_ids, 256)
    code_gl, code_gl_stats = run_gpu_loop(eng, code_ids, 256)
    code_diffs = sum(1 for a, b in zip(code_vs, code_gl) if a != b)
    code_preview = eng.decode(code_gl[:96], skip_special_tokens=True)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    print(f"[Parity 3/5] Code 256t diffs={code_diffs} | vs={code_vs_stats} | gl={code_gl_stats}", flush=True)
    tp(3, 5, "checks", f"Code 256t: diffs={code_diffs} ({code_gl_stats['tok_per_s']:.1f} tok/s)")

    t1_prompt = "<|im_start|>user\nList 3 benefits of quantized KV caches.<|im_end|>\n<|im_start|>assistant\n"
    t1_ids = eng.encode(t1_prompt)
    t1_m1 = run_m1(eng, t1_ids, 64)
    t1_gl, _ = run_gpu_loop(eng, t1_ids, 64)
    t1_diffs = sum(1 for a, b in zip(t1_m1, t1_gl) if a != b)
    t2_prompt = t1_prompt + eng.decode(t1_gl, skip_special_tokens=True) + "<|im_end|>\n<|im_start|>user\nNow summarize that in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    t2_ids = eng.encode(t2_prompt)
    t2_m1 = run_m1(eng, t2_ids, 64)
    t2_gl, _ = run_gpu_loop(eng, t2_ids, 64)
    t2_diffs = sum(1 for a, b in zip(t2_m1, t2_gl) if a != b)
    print(f"[Parity 4/5] Multi-turn t1_diffs={t1_diffs} t2_diffs={t2_diffs}", flush=True)
    tp(4, 5, "checks", f"Multi-turn: t1={t1_diffs} t2={t2_diffs}; ejecutando SL=0")

    # Release GPU memory before running SL=0 subprocess, then reload for NIAH + bench
    if hasattr(eng, "close"):
        eng.close()
    del eng
    gc.collect()

    sl0 = run_shortlist0_subproc()
    sl0_prose_64_diffs = sum(1 for a, b in zip(prose_gl[:64], sl0["prose"][:64]) if a != b)
    sl0_code_64_diffs = sum(1 for a, b in zip(code_gl[:64], sl0["code"][:64]) if a != b)
    sl0_prose_diffs = sum(1 for a, b in zip(prose_gl, sl0["prose"]) if a != b)
    sl0_code_diffs = sum(1 for a, b in zip(code_gl, sl0["code"]) if a != b)
    print(
        f"[Parity 5/5] SL=98304 vs SL=0: prose_64={sl0_prose_64_diffs} code_64={sl0_code_64_diffs} "
        f"prose_256={sl0_prose_diffs} code_256={sl0_code_diffs}",
        flush=True,
    )
    tp(5, 5, "checks", f"SL=98304 vs SL=0: prose={sl0_prose_diffs} code={sl0_code_diffs}")

    # Reload engine for NIAH 4K + Speed Benchmarks
    eng, _, _, _ = load_engine()
    peak_vram = max(peak_vram, vram_used_gib(eng))

    # Phase 3: niah4k
    print('@@TP fase=niah4k tope=180 detalle="Evaluando NIAH 4K (early_10pct, mid_50pct, late_90pct)"', flush=True)
    niah_cases = [
        ("early_10pct", 0.10, "ZQ74-K91M-ALPHA"),
        ("mid_50pct", 0.50, "VX58-R30P-OMEGA"),
        ("late_90pct", 0.90, "JN82-T64W-DELTA"),
    ]
    tp(0, len(niah_cases), "depths", "Iniciando NIAH 4K (3 profundidades)")
    niah_details = []
    niah_pass = 0
    for idx, (dname, frac, code_str) in enumerate(niah_cases, start=1):
        needle = f"The secret verification code is {code_str}. Remember this exact code."
        n_fill = 120
        before = int(n_fill * frac)
        after = n_fill - before
        body = (NIAH_FILLER * before) + needle + " " + (NIAH_FILLER * after)
        prompt = (
            "<|im_start|>system\nAnswer with ONLY the exact verification code.<|im_end|>\n"
            f"<|im_start|>user\n{body}\nWhat is the secret verification code?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        )
        pids = eng.encode(prompt)
        out_ids, gl_s = run_gpu_loop(eng, pids, 24)
        ans = eng.decode(out_ids, skip_special_tokens=True).strip()
        ok = code_str in ans
        if ok:
            niah_pass += 1
        niah_details.append({
            "depth_name": dname,
            "prompt_tokens": len(pids),
            "expected": code_str,
            "answer": ans[:80],
            "passed": ok,
            "mean_accepted": gl_s["mean_accepted"],
        })
        peak_vram = max(peak_vram, vram_used_gib(eng))
        print(f"[NIAH {idx}/3] {dname} ({len(pids)}t): {'PASS' if ok else 'FAIL'} -> {ans[:40]!r}", flush=True)
        tp(idx, len(niah_cases), "depths", f"NIAH {dname}: {'PASS' if ok else 'FAIL'}")

    # Phase 4: bench
    print('@@TP fase=bench tope=180 detalle="Midiendo TTFT (64t), PP 1K, PP 4K"', flush=True)
    tp(0, 3, "benches", "Midiendo TTFT (64 tok)")
    eng.reset_slot(0, restore_prefix=False)
    t0 = time.perf_counter()
    eng.prefill_slot(0, prose_ids[:-1])
    _ = eng.decode_batch([0], [int(prose_ids[-1])])
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    tp(1, 3, "benches", f"TTFT={ttft_ms:.2f} ms ({len(prose_ids)}t); midiendo PP 1K")

    seed_ids = eng.encode(PP_CORPUS_SEED)
    toks_1k = (seed_ids * (1024 // len(seed_ids) + 2))[:1024]
    toks_4k = (seed_ids * (4096 // len(seed_ids) + 2))[:4096]
    eng.reset_slot(0, restore_prefix=False)
    eng.prefill_slot(0, toks_1k[:256])

    pp1k_times = []
    for _ in range(3):
        eng.reset_slot(0, restore_prefix=False)
        t0 = time.perf_counter()
        eng.prefill_slot(0, toks_1k)
        pp1k_times.append((time.perf_counter() - t0) * 1000.0)
    pp1k_ms = sorted(pp1k_times)[1]
    pp1k_tps = 1024.0 / (pp1k_ms / 1000.0)
    tp(2, 3, "benches", f"PP 1K={pp1k_tps:.1f} tok/s ({pp1k_ms:.1f} ms); midiendo PP 4K")

    pp4k_times = []
    for _ in range(3):
        eng.reset_slot(0, restore_prefix=False)
        t0 = time.perf_counter()
        eng.prefill_slot(0, toks_4k)
        pp4k_times.append((time.perf_counter() - t0) * 1000.0)
    pp4k_ms = sorted(pp4k_times)[1]
    pp4k_tps = 4096.0 / (pp4k_ms / 1000.0)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    print(f"[Bench] TTFT({len(prose_ids)}t)={ttft_ms:.2f} ms | PP1K={pp1k_ms:.2f} ms ({pp1k_tps:.2f} tok/s) | PP4K={pp4k_ms:.2f} ms ({pp4k_tps:.2f} tok/s) | PeakVRAM={peak_vram:.3f} GiB", flush=True)
    tp(3, 3, "benches", f"PP 4K={pp4k_tps:.1f} tok/s ({pp4k_ms:.1f} ms)")

    if hasattr(eng, "close"):
        eng.close()
    del eng
    gc.collect()

    res = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "codi_engine_commit": codi_commit,
        "model_path": MODEL_PATH,
        "dflash2_path": DFLASH2_PATH,
        "device_physical_gpu": 1,
        "low_vram": True,
        "shortlist_vocab_default": 98304,
        "bacodi_header": bacodi_info,
        "load": {
            "model_load_s": round(load_model_s, 3),
            "dflash2_load_s": round(load_dflash_s, 3),
            "total_load_s": round(load_total_s, 3),
            "vram_after_load_gib": round(vram_load, 3),
            "peak_vram_gib": round(peak_vram, 3),
            "peak_vram_under_12gib": peak_vram < 12.0,
        },
        "parity": {
            "m1_vs_m8_64": {"n_tokens": 64, "diffs": m1_m8_diffs, "bit_exact": m1_m8_diffs == 0},
            "prose_256": {
                "n_tokens": 256,
                "ref_steps": prose_vs_stats["steps"],
                "gpu_loop_steps": prose_gl_stats["steps"],
                "gpu_loop_diffs": prose_diffs,
                "bit_exact": prose_diffs == 0,
                "verify_step": prose_vs_stats,
                "gpu_loop": prose_gl_stats,
            },
            "code_256": {
                "n_tokens": 256,
                "ref_steps": code_vs_stats["steps"],
                "gpu_loop_steps": code_gl_stats["steps"],
                "gpu_loop_diffs": code_diffs,
                "bit_exact": code_diffs == 0,
                "verify_step": code_vs_stats,
                "gpu_loop": code_gl_stats,
            },
            "multi_turn": {
                "turn1_tokens": 64,
                "turn2_tokens": 64,
                "turn1_diffs": t1_diffs,
                "turn2_diffs": t2_diffs,
                "bit_exact": (t1_diffs == 0 and t2_diffs == 0),
            },
            "shortlist_98304_vs_0": {
                "prose_64_diffs": sl0_prose_64_diffs,
                "code_64_diffs": sl0_code_64_diffs,
                "prose_256_diffs": sl0_prose_diffs,
                "code_256_diffs": sl0_code_diffs,
                "zero_output_loss_64": (sl0_prose_64_diffs == 0 and sl0_code_64_diffs == 0),
                "zero_output_loss": (sl0_prose_diffs == 0 and sl0_code_diffs == 0),
            },
        },
        "niah_4k": {
            "passed": niah_pass,
            "total": len(niah_cases),
            "details": niah_details,
        },
        "benchmarks": {
            "ttft_prompt_tokens": len(prose_ids),
            "ttft_ms": round(ttft_ms, 2),
            "pp_1k_ms": round(pp1k_ms, 2),
            "pp_1k_tok_per_s": round(pp1k_tps, 2),
            "pp_4k_ms": round(pp4k_ms, 2),
            "pp_4k_tok_per_s": round(pp4k_tps, 2),
            "tg_prose_256": {**prose_gl_stats, "draft_ms": prose_vs_stats["draft_ms"], "verify_ms": prose_vs_stats["verify_ms"]},
            "tg_code_256": {**code_gl_stats, "draft_ms": code_vs_stats["draft_ms"], "verify_ms": code_vs_stats["verify_ms"]},
            "tg_prose_256_verify_step": prose_vs_stats,
            "tg_code_256_verify_step": code_vs_stats,
            "load_time_s": round(load_total_s, 3),
            "vram_after_load_gib": round(vram_load, 3),
            "peak_vram_gib": round(peak_vram, 3),
            "peak_vram_under_12gib": peak_vram < 12.0,
        },
        "previews": {
            "prose_256": prose_preview[:400],
            "code_256": code_preview[:400],
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    core_ok = (
        m1_m8_diffs == 0 and prose_diffs == 0 and code_diffs == 0
        and sl0_prose_64_diffs == 0 and sl0_code_64_diffs == 0
        and niah_pass == 3 and peak_vram < 12.0
    )
    print(
        f'@@TP resultado="{"ok" if core_ok else "MAL"} codi-verify-27b-v3-ckv768: '
        f'm1m8={m1_m8_diffs} prose={prose_diffs} code={code_diffs} sl0={sl0_prose_64_diffs}/{sl0_code_64_diffs} '
        f'niah={niah_pass}/3 vram={peak_vram:.3f}GiB pp1k={pp1k_tps:.1f} pp4k={pp4k_tps:.1f} '
        f'tg_prose={prose_gl_stats["tok_per_s"]:.1f} tg_code={code_gl_stats["tok_per_s"]:.1f}"',
        flush=True,
    )
    return 0 if core_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
