#!/usr/bin/env python3
"""100% CPU validation driver for ``eval_27b_telemetry_mondrian.py`` and ``run_08b_h1h2_ab.py``.

Runs strictly under ``CUDA_VISIBLE_DEVICES=""`` (never touches GPU 0 or GPU 1) and emits
linear ``@@TP hecho=<val> total=<max> unidad=<unit>`` progress in both stages:
  1. ``telemetry_dry_run``
  2. ``h1h2_dry_run``
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
PYTHON = sys.executable

_RE_HECHO = re.compile(r"^@@TP\s+hecho=([0-9.]+)\s+total=([0-9.]+)\s+unidad=(\S+)(?:\s+detalle=(.*))?$")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _run_sub_stage(
    stage_name: str,
    cmd: list[str],
    *,
    fallback_unit: str,
    tope: int = 240,
) -> tuple[int, list[str]]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    _tp(f'fase={stage_name} tope={tope} detalle="Ejecutando {pathlib.Path(cmd[1]).name} --dry-run"')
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
            print(f"[{stage_name}] {line[5:]}", flush=True)
        else:
            print(f"[{stage_name}] {line}", flush=True)
    rc = proc.wait()
    return rc, captured


def main() -> int:
    t0 = time.monotonic()
    _tp("pasos=telemetry_dry_run,h1h2_dry_run")
    summary: dict[str, Any] = {}

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute.eval_suite.mondrian3d_cal import CalibracionMondrian3D  # noqa: E402
    from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="soliton_tel_h1h2_val_") as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # ------------------------------------------------------------------
        # Stage 1: telemetry_dry_run
        # ------------------------------------------------------------------
        out_sat = tmp / "gdn_sat_dryrun.json"
        out_npz = tmp / "mondrian3d_dryrun.npz"
        out_mon = tmp / "mondrian3d_dryrun_report.json"

        rc1, _ = _run_sub_stage(
            "telemetry_dry_run",
            [
                PYTHON,
                str(ROOT / "scripts" / "eval_27b_telemetry_mondrian.py"),
                "--dry-run",
                "--out-sat",
                str(out_sat),
                "--out-npz",
                str(out_npz),
                "--out-mondrian",
                str(out_mon),
            ],
            fallback_unit="capas",
            tope=240,
        )
        if rc1 != 0 or not (out_sat.is_file() and out_npz.is_file() and out_mon.is_file()):
            _tp(f'resultado="MAL telemetry_dry_run: rc={rc1}"')
            return 1

        sat_data = json.loads(out_sat.read_text(encoding="utf-8"))
        mon_data = json.loads(out_mon.read_text(encoding="utf-8"))
        _assert_all_finite(sat_data, "sat_report")
        _assert_all_finite(mon_data, "mondrian_report")

        assert sat_data["config"]["num_gdn_layers"] == 6
        assert set(sat_data["aggregate_by_K"].keys()) == {"K16", "K64", "K128", "K256"}
        assert mon_data["abtt_verification"]["orthogonality_pass_lt_1e5"] is True
        assert mon_data["abtt_verification"]["max_orthogonality_error"] < 1e-5
        assert mon_data["abtt_verification"]["max_hadamard_invariance_error"] < 1e-5
        assert mon_data["conformal_verification"]["all_quantiles_finite"] is True

        reloaded_cal = CalibracionMondrian3D.cargar_npz(out_npz)
        assert len(reloaded_cal.abtt.parametros) == 4
        assert all(r.es_finito for r in reloaded_cal.umbrales_celda.values())

        summary["telemetry_dry_run"] = {
            "rc": rc1,
            "num_gdn_layers": sat_data["config"]["num_gdn_layers"],
            "sat_K16": sat_data["aggregate_by_K"]["K16"],
            "sat_K256": sat_data["aggregate_by_K"]["K256"],
            "abtt_max_ortho_err": mon_data["abtt_verification"]["max_orthogonality_error"],
            "abtt_max_hadamard_err": mon_data["abtt_verification"]["max_hadamard_invariance_error"],
            "mondrian_cells": mon_data["conformal_verification"]["total_cells_exported"],
            "all_quantiles_finite": mon_data["conformal_verification"]["all_quantiles_finite"],
            "npz_bytes": mon_data["npz_size_bytes"],
            "mean_payload_frac": mon_data["dataset_summary"]["mean_payload_fraction_by_modality"],
        }
        _tp(
            f'resultado="ok telemetry_dry_run: 6 GDN, '
            f'r_eff[K16={sat_data["aggregate_by_K"]["K16"]["mean_r_eff"]:.2f}, '
            f'K256={sat_data["aggregate_by_K"]["K256"]["mean_r_eff"]:.2f}], '
            f'ortho={mon_data["abtt_verification"]["max_orthogonality_error"]:.2e}, '
            f'{mon_data["conformal_verification"]["total_cells_exported"]} cells finitos"'
        )

        # ------------------------------------------------------------------
        # Stage 2: h1h2_dry_run
        # ------------------------------------------------------------------
        out_ckpt_dir = tmp / "evolved_dryrun_ckpt"
        out_ab_report = tmp / "h1h2_dryrun_report.json"

        rc2, _ = _run_sub_stage(
            "h1h2_dry_run",
            [
                PYTHON,
                str(ROOT / "scripts" / "run_08b_h1h2_ab.py"),
                "--dry-run",
                "--out-dir",
                str(out_ckpt_dir),
                "--out-report",
                str(out_ab_report),
            ],
            fallback_unit="pasos",
            tope=240,
        )
        if rc2 != 0 or not (out_ab_report.is_file() and (out_ckpt_dir / "model.safetensors").is_file()):
            _tp(f'resultado="MAL h1h2_dry_run: rc={rc2}"')
            return 1

        ab_data = json.loads(out_ab_report.read_text(encoding="utf-8"))
        _assert_all_finite(ab_data, "h1h2_ab_report")

        # Verify evolved checkpoint reloads cleanly via SolitonCoreForCausalLM
        reloaded_model = SolitonCoreForCausalLM.from_pretrained(out_ckpt_dir, device="cpu")
        assert len(reloaded_model.model.layers) == 2

        ctrl_phys = ab_data["control_vanilla_gdn"]["heldout"]["learned_physics"]
        treat_phys = ab_data["treatment_solitonic_h1h2"]["heldout"]["learned_physics"]
        assert ctrl_phys["max_abs_so2_B_weight"] == 0.0
        assert ctrl_phys["gl_strength_max"] == 0.0
        assert ctrl_phys["max_abs_lambda_sol"] == 0.0
        assert treat_phys["max_abs_so2_B_weight"] > 0.0, f"Treatment so2_B did not update: {treat_phys}"
        assert treat_phys["max_abs_in_proj_b_delta"] > 0.0, f"Treatment b_delta did not update: {treat_phys}"
        assert treat_phys["max_abs_bbp_delta_g"] > 0.0, f"Treatment bbp_delta_g did not update: {treat_phys}"
        assert treat_phys["gl_strength_mean"] > 0.0, f"Treatment GL not live: {treat_phys}"
        assert treat_phys["max_abs_lambda_sol"] > 0.0, f"Treatment Darboux lambda_sol did not update: {treat_phys}"

        summary["h1h2_dry_run"] = {
            "rc": rc2,
            "steps_per_arm": ab_data["config"]["steps_per_arm"],
            "curriculum_counts": ab_data["curriculum_counts"],
            "control_param_stats": ab_data["control_vanilla_gdn"]["param_stats"],
            "treatment_param_stats": ab_data["treatment_solitonic_h1h2"]["param_stats"],
            "control_heldout": ab_data["control_vanilla_gdn"]["heldout"],
            "treatment_heldout": ab_data["treatment_solitonic_h1h2"]["heldout"],
            "ab_deltas": ab_data["ab_deltas_treatment_minus_control"],
            "evolved_checkpoint": ab_data["treatment_solitonic_h1h2"]["evolved_checkpoint"],
            "checkpoint_reload_ok": True,
        }
        _tp(
            f'resultado="ok h1h2_dry_run: 8 pasos/brazo, '
            f'SO2={treat_phys["max_abs_theta_so2_rad"]:.4f}rad, '
            f'GL={treat_phys["gl_strength_mean"]:.3f}, '
            f'lam_sol={treat_phys["max_abs_lambda_sol"]:.4f}, '
            f'dNC1_nll={ab_data["ab_deltas_treatment_minus_control"]["nc1_nll_delta"]:+.4f}"'
        )

    summary["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    print("\n=== TELEMETRY_H1H2_CPU_VALIDATION_SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
