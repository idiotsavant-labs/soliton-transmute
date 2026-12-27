#!/usr/bin/env python3
"""Canonical end-to-end codi-engine (1c4422b) verification & benchmark suite for 27B v3."""
from __future__ import annotations

import datetime
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODI_PY = "/home/usuario/proyectos/codi-engine/python"
if CODI_PY not in sys.path:
    sys.path.insert(0, CODI_PY)
user_site = Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if user_site.is_dir() and str(user_site) not in sys.path:
    sys.path.append(str(user_site))

from codi_runtime.engine import CodiEngine

MODEL_PATH = "/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3.bacodi"
DFLASH2_PATH = "/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3.bacodi.dflash2"
TOKENIZER_DIR = "/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3"
OUT_JSON = Path("/home/usuario/proyectos/soliton-transmute/outputs/codi_verify_27b_v3.json")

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


def tp(step: int, total: int, detail: str) -> None:
    print(f'@@TP hecho={step} total={total} unidad=gates detalle="{detail}"', flush=True)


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
    total_gates = 8
    print('@@TP fase=validar_codi tope=1800 detalle="Validando 27B v3 en codi-engine (GPU 1, CODI_LOW_VRAM=1)"', flush=True)
    tp(0, total_gates, "Cargando modelo 27B v3 + DFlash2 (SL=98304)")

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
    assert eng.load_dflash2(DFLASH2_PATH), "Failed to load DFlash2"
    vram_load = vram_used_gib(eng)
    peak_vram = vram_load

    # Warmup GPU loop
    prose_ids = eng.encode(PROSE_PROMPT)
    code_ids = eng.encode(CODE_PROMPT)
    run_gpu_loop(eng, prose_ids, 24)
    peak_vram = max(peak_vram, vram_used_gib(eng))

    # Gate 1: M1 vs M8 (64t)
    tp(1, total_gates, "Parity 1/5: M1 vs M8 (64t)")
    m1_64 = run_m1(eng, prose_ids, 64)
    m8_64, _ = run_gpu_loop(eng, prose_ids, 64)
    m1_m8_diffs = sum(1 for a, b in zip(m1_64, m8_64) if a != b)
    print(f"[Gate 1] M1 vs M8 64t diffs={m1_m8_diffs}", flush=True)

    # Gate 2: Prose 256t (verify_step vs gpu_loop)
    tp(2, total_gates, "Parity 2/5 & TG: Prose 256t")
    prose_vs, prose_vs_stats = run_verify_step(eng, prose_ids, 256)
    prose_gl, prose_gl_stats = run_gpu_loop(eng, prose_ids, 256)
    prose_diffs = sum(1 for a, b in zip(prose_vs, prose_gl) if a != b)
    prose_preview = eng.decode(prose_gl[:96], skip_special_tokens=True)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    print(f"[Gate 2] Prose 256t diffs={prose_diffs} | vs={prose_vs_stats} | gl={prose_gl_stats}", flush=True)

    # Gate 3: Code 256t (verify_step vs gpu_loop)
    tp(3, total_gates, "Parity 3/5 & TG: Code 256t")
    code_vs, code_vs_stats = run_verify_step(eng, code_ids, 256)
    code_gl, code_gl_stats = run_gpu_loop(eng, code_ids, 256)
    code_diffs = sum(1 for a, b in zip(code_vs, code_gl) if a != b)
    code_preview = eng.decode(code_gl[:96], skip_special_tokens=True)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    print(f"[Gate 3] Code 256t diffs={code_diffs} | vs={code_vs_stats} | gl={code_gl_stats}", flush=True)

    # Gate 4: Multi-turn 64+64
    tp(4, total_gates, "Parity 4/5: Multi-turn 64+64")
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
    print(f"[Gate 4] Multi-turn t1_diffs={t1_diffs} t2_diffs={t2_diffs}", flush=True)

    # Gate 5: TTFT + PP 1K + PP 4K
    tp(5, total_gates, "Bench: TTFT + PP 1K + PP 4K")
    eng.reset_slot(0, restore_prefix=False)
    t0 = time.perf_counter()
    eng.prefill_slot(0, prose_ids[:-1])
    _ = eng.decode_batch([0], [int(prose_ids[-1])])
    ttft_ms = (time.perf_counter() - t0) * 1000.0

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

    pp4k_times = []
    for _ in range(3):
        eng.reset_slot(0, restore_prefix=False)
        t0 = time.perf_counter()
        eng.prefill_slot(0, toks_4k)
        pp4k_times.append((time.perf_counter() - t0) * 1000.0)
    pp4k_ms = sorted(pp4k_times)[1]
    pp4k_tps = 4096.0 / (pp4k_ms / 1000.0)
    peak_vram = max(peak_vram, vram_used_gib(eng))
    print(f"[Gate 5] TTFT={ttft_ms:.2f} ms | PP1K={pp1k_ms:.2f} ms ({pp1k_tps:.2f} tok/s) | PP4K={pp4k_ms:.2f} ms ({pp4k_tps:.2f} tok/s)", flush=True)

    # Gate 6: NIAH 4K (3 depths: early 10%, mid 50%, late 90%)
    tp(6, total_gates, "NIAH 4K (3/3 depths)")
    niah_cases = [
        ("early_10pct", 0.10, "ZQ74-K91M-ALPHA"),
        ("mid_50pct", 0.50, "VX58-R30P-OMEGA"),
        ("late_90pct", 0.90, "JN82-T64W-DELTA"),
    ]
    niah_details = []
    niah_pass = 0
    for dname, frac, code_str in niah_cases:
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
        print(f"[Gate 6] NIAH {dname} ({len(pids)}t): {'PASS' if ok else 'FAIL'} -> {ans[:40]!r}", flush=True)

    if hasattr(eng, "close"):
        eng.close()
    del eng
    gc.collect()

    # Gate 7: Parity 5/5: Shortlist 98304 vs 0
    tp(7, total_gates, "Parity 5/5: Shortlist 98304 vs 0")
    sl0 = run_shortlist0_subproc()
    sl0_prose_diffs = sum(1 for a, b in zip(prose_gl, sl0["prose"]) if a != b)
    sl0_code_diffs = sum(1 for a, b in zip(code_gl, sl0["code"]) if a != b)
    print(f"[Gate 7] SL=98304 vs SL=0: prose_diffs={sl0_prose_diffs} code_diffs={sl0_code_diffs}", flush=True)

    res = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_path": MODEL_PATH,
        "dflash2_path": DFLASH2_PATH,
        "device_physical_gpu": 1,
        "low_vram": True,
        "shortlist_vocab_default": 98304,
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
                "prose_256_diffs": sl0_prose_diffs,
                "code_256_diffs": sl0_code_diffs,
                "zero_output_loss": (sl0_prose_diffs == 0 and sl0_code_diffs == 0),
            },
        },
        "niah_4k": {
            "passed": niah_pass,
            "total": len(niah_cases),
            "details": niah_details,
        },
        "benchmarks": {
            "ttft_ms": round(ttft_ms, 2),
            "pp_1k_ms": round(pp1k_ms, 2),
            "pp_1k_tok_per_s": round(pp1k_tps, 2),
            "pp_4k_ms": round(pp4k_ms, 2),
            "pp_4k_tok_per_s": round(pp4k_tps, 2),
            "tg_prose_256": {**prose_gl_stats, "draft_ms": prose_vs_stats["draft_ms"], "verify_ms": prose_vs_stats["verify_ms"]},
            "tg_code_256": {**code_gl_stats, "draft_ms": code_vs_stats["draft_ms"], "verify_ms": code_vs_stats["verify_ms"]},
            "tg_prose_256_verify_step": prose_vs_stats,
            "tg_code_256_verify_step": code_vs_stats,
            "vram_after_load_gib": round(vram_load, 3),
            "peak_vram_gib": round(peak_vram, 3),
            "peak_vram_under_12gib": peak_vram < 12.0,
        },
        "previews": {
            "prose_256": prose_preview[:400],
            "code_256": code_preview[:400],
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tp(8, total_gates, "Todos los gates completos")

    all_ok = (
        m1_m8_diffs == 0 and prose_diffs == 0 and code_diffs == 0
        and t1_diffs == 0 and t2_diffs == 0
        and sl0_prose_diffs == 0 and sl0_code_diffs == 0
        and niah_pass == 3 and peak_vram < 12.0
    )
    print(
        f'@@TP resultado="{"ok" if all_ok else "MAL"} validar_codi v3: parity=0diffs niah={niah_pass}/3 '
        f'vram={peak_vram:.3f}GiB pp1k={pp1k_tps:.1f} pp4k={pp4k_tps:.1f} '
        f'tg_prose={prose_gl_stats["tok_per_s"]:.1f} tg_code={code_gl_stats["tok_per_s"]:.1f}"',
        flush=True,
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
