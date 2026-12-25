#!/usr/bin/env python3
"""100% CPU validation suite for ``run_f0_streaming_gpu1.py``, ``cuantizar_27b_soliton_1gpu.py``,
and ``run_quant_v3_tests.py`` (9/9 zero regression).

Executes all 3 stages under ``CUDA_VISIBLE_DEVICES=""`` (NEVER touches GPU 0 or GPU 1)
and emits clean linear ``@@TP hecho=<val> total=<max> unidad=<unit>`` telemetry in every stage.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
PYTHON = sys.executable

_RE_HECHO = re.compile(r"^@@TP\s+hecho=([0-9.]+)\s+total=([0-9.]+)\s+unidad=(\S+)(?:\s+detalle=(.*))?$")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _run_sub_stage(
    stage_name: str,
    cmd: list[str],
    *,
    fallback_unit: str,
    tope: int = 240,
) -> tuple[int, list[str]]:
    """Run a child script with ``CUDA_VISIBLE_DEVICES=""`` and relay linear ``@@TP hecho`` progress."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    _tp(f'fase={stage_name} tope={tope} detalle="Ejecutando {pathlib.Path(cmd[1]).name}"')
    _tp(f'hecho=0 total=1 unidad={fallback_unit} detalle="Iniciando"')

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    captured: list[str] = []
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        captured.append(line)
        m = _RE_HECHO.match(line)
        if m:
            h_val, t_val, unit, det = m.group(1), m.group(2), m.group(3), m.group(4) or '""'
            _tp(f"hecho={h_val} total={t_val} unidad={unit} detalle={det}")
        elif line.startswith("@@TP "):
            # Prevent child pasos/fase/resultado lines from clobbering parent testspane phases
            print(f"[{stage_name}] {line[5:]}", flush=True)
        else:
            print(f"[{stage_name}] {line}", flush=True)
    rc = proc.wait()
    return rc, captured


def main() -> int:
    t0 = time.monotonic()
    _tp("pasos=f0_dry_run,quant_dry_run,regresion_quant_v3")
    summary: dict[str, object] = {}

    with tempfile.TemporaryDirectory(prefix="soliton_cpu_val_") as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # ------------------------------------------------------------------
        # Stage 1: f0_dry_run
        # ------------------------------------------------------------------
        f0_report_path = tmp / "f0_dryrun_report.json"
        rc1, _ = _run_sub_stage(
            "f0_dry_run",
            [
                PYTHON,
                str(ROOT / "scripts" / "run_f0_streaming_gpu1.py"),
                "--dry-run",
                "--output",
                str(f0_report_path),
            ],
            fallback_unit="capas",
            tope=180,
        )
        if rc1 != 0 or not f0_report_path.is_file():
            _tp(f'resultado="MAL f0_dry_run: rc={rc1}"')
            return 1

        f0_data = json.loads(f0_report_path.read_text(encoding="utf-8"))
        agg_gdn = f0_data["aggregate_gdn_f0"]
        agg_fa_mm = f0_data["aggregate_full_attn_mrope"]["babyvision_mathvision"]
        assert agg_gdn["num_gdn_layers"] == 3, f"Expected 3 GDN layers, got {agg_gdn['num_gdn_layers']}"
        assert agg_fa_mm["num_full_attn_layers"] == 1
        assert agg_fa_mm["max_dot_invariance_abs_err"] < 1e-4, (
            f"Dot product invariance violated: {agg_fa_mm['max_dot_invariance_abs_err']}"
        )
        assert agg_gdn["F0_FP16_BF16"]["mean_fp16_stagnation_rate_slow_heads"] > 0.0, (
            "Expected non-zero FP16 stagnation rate on slow heads"
        )
        assert agg_gdn["F0_FP16_BF16"]["mean_fp16_swamping_rate"] > 0.0, (
            "Expected non-zero FP16 swamping rate"
        )
        assert agg_gdn["w4_decay_drift"]["max_abs_cum_delta_g"] > 0.0, (
            "Expected non-zero W4 cumulative decay drift"
        )
        summary["f0_dry_run"] = {
            "elapsed_s": f0_data["elapsed_s"],
            "datasets": f0_data["datasets"],
            "gdn_dS_fp16_bf16": agg_gdn["F0_FP16_BF16"]["mean_state_rel_frob_drift"],
            "gdn_dS_fp32_w4": agg_gdn["F0_FP32_W4"]["mean_state_rel_frob_drift"],
            "gdn_dS_fp16_w4": agg_gdn["F0_FP16_W4"]["mean_state_rel_frob_drift"],
            "fp16_stagnation_slow": agg_gdn["F0_FP16_BF16"]["mean_fp16_stagnation_rate_slow_heads"],
            "fp16_swamping": agg_gdn["F0_FP16_BF16"]["mean_fp16_swamping_rate"],
            "w4_max_abs_cum_delta_g": agg_gdn["w4_decay_drift"]["max_abs_cum_delta_g"],
            "fa_mrope_ratio": agg_fa_mm["mean_norm_ratio_mrope_over_nope"],
            "fa_dot_inv_err": agg_fa_mm["max_dot_invariance_abs_err"],
            "fa_mrope_snr_gain_db": agg_fa_mm["mean_k_mrope_snr_gain_db"],
        }
        _tp(
            f'resultado="ok f0_dry_run: stag={agg_gdn["F0_FP16_BF16"]["mean_fp16_stagnation_rate_slow_heads"]:.3f} '
            f'swamp={agg_gdn["F0_FP16_BF16"]["mean_fp16_swamping_rate"]:.3f} '
            f'FA_SNR_gain={agg_fa_mm["mean_k_mrope_snr_gain_db"]:+.2f}dB '
            f'dot_err={agg_fa_mm["max_dot_invariance_abs_err"]:.2e}"'
        )

        # ------------------------------------------------------------------
        # Stage 2: quant_dry_run
        # ------------------------------------------------------------------
        quant_out_dir = tmp / "quant_v3_dryrun"
        rc2, _ = _run_sub_stage(
            "quant_dry_run",
            [
                PYTHON,
                str(ROOT / "scripts" / "cuantizar_27b_soliton_1gpu.py"),
                "--dry-run",
                "--profile",
                "single_gpu_equilibrado",
                "--output-dir",
                str(quant_out_dir),
                "--max-shard-gb",
                "0.0005",  # Force multi-shard streaming in dry-run
            ],
            fallback_unit="capas",
            tope=240,
        )
        if rc2 != 0:
            _tp(f'resultado="MAL quant_dry_run: rc={rc2}"')
            return 1

        idx_file = quant_out_dir / "model.safetensors.index.json"
        man_file = quant_out_dir / "quant_v3_manifest.json"
        cfg_file = quant_out_dir / "config.json"
        assert idx_file.is_file() and man_file.is_file() and cfg_file.is_file()
        man = json.loads(man_file.read_text(encoding="utf-8"))
        assert len(man["shards"]) >= 2, f"Expected multi-shard export, got {man['shards']}"
        assert man["dt_bias_newton_summary"]["max_final_drift"] < 1e-6, (
            f"Newton dt_bias drift too high: {man['dt_bias_newton_summary']}"
        )
        l7_notches = [n for n in man["notch_layers_protected"] if n["layer_idx"] == 7]
        assert l7_notches and 37 in l7_notches[0]["notch_channels"], (
            f"Layer 7 notch protection missing: {man['notch_layers_protected']}"
        )
        assert man["quality_summary"]["mean_lloyd_3bit_snr_db"] is not None
        assert man["quality_summary"]["mean_e8_svd_snr_db"] is not None
        summary["quant_dry_run"] = {
            "elapsed_s": man["elapsed_s"],
            "shards": len(man["shards"]),
            "total_exported_bytes": man["total_exported_bytes"],
            "total_exported_tensors": man["total_exported_tensors"],
            "notch_layers_protected": man["notch_layers_protected"],
            "dt_bias_newton_summary": man["dt_bias_newton_summary"],
            "quality_summary": man["quality_summary"],
        }
        _tp(
            f'resultado="ok quant_dry_run: {len(man["shards"])} shards, '
            f'L7_notch={l7_notches[0]["notch_channels"]}, '
            f'dt_drift={man["dt_bias_newton_summary"]["max_final_drift"]:.2e}, '
            f'Lloyd={man["quality_summary"]["mean_lloyd_3bit_snr_db"]:.2f}dB, '
            f'E8SVD={man["quality_summary"]["mean_e8_svd_snr_db"]:.2f}dB"'
        )

        # ------------------------------------------------------------------
        # Stage 3: regresion_quant_v3 (9/9 unit tests zero regression)
        # ------------------------------------------------------------------
        rc3, lines3 = _run_sub_stage(
            "regresion_quant_v3",
            [PYTHON, str(ROOT / "scripts" / "run_quant_v3_tests.py")],
            fallback_unit="casos",
            tope=240,
        )
        if rc3 != 0:
            _tp(f'resultado="MAL regresion_quant_v3: rc={rc3}"')
            return 1
        passed_line = next((l for l in reversed(lines3) if "casos quant_v3 pasaron" in l), "")
        summary["regresion_quant_v3"] = {"rc": rc3, "summary": passed_line}
        _tp('resultado="ok regresion_quant_v3: 9/9 casos quant_v3 pasaron (cero regresion)"')

    summary["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    print("\n=== VALIDATION_CPU_SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
