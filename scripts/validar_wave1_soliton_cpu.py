#!/usr/bin/env python3
"""100%% CPU Validation Driver for Wave 1 Soliton-Transmute Deliverables.

Runs strictly under ``CUDA_VISIBLE_DEVICES=""`` (never touches GPU 0 or GPU 1) and
validates all 4 deliverables end-to-end with linear ``@@TP`` progress:
  1. ``export_bf16``   - ``exportar_idiotsavant_soliton.py --dry-run --quant none`` (cos > 0.999, KL < 0.05, reloadable)
  2. ``export_w4a8``   - ``exportar_idiotsavant_soliton.py --dry-run --quant w4a8_ct`` (exact int32 roundtrip + CT schema + L7 notch)
  3. ``h2_profile_b``  - ``run_08b_h2_staged_and_profile_b.py --dry-run`` (staged H2-Only isolation + Profile B compact)
  4. ``bench_selftest`` - ``eval_benchmarks_vllm.py --self-test`` (all 4 real cached HF datasets + NC^1/NIAH)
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


def _run_stage(stage: str, cmd: list[str], *, unit: str, tope: int = 300) -> tuple[int, list[str]]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    _tp(f'fase={stage} tope={tope} detalle="Ejecutando {pathlib.Path(cmd[1]).name}"')
    _tp(f'hecho=0 total=1 unidad={unit} detalle="Iniciando"')
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        lines.append(line)
        m = _RE_HECHO.match(line)
        if m:
            _tp(f"hecho={m.group(1)} total={m.group(2)} unidad={m.group(3)} detalle={m.group(4) or '\"\"'}")
        elif line.startswith("@@TP "):
            print(f"[{stage}] {line[5:]}", flush=True)
        else:
            print(f"[{stage}] {line}", flush=True)
    return proc.wait(), lines


def main() -> int:
    t0 = time.monotonic()
    _tp("pasos=export_bf16,export_w4a8,h2_profile_b,bench_selftest")

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute.config import CheckpointInfo, TransmuteRecipe  # noqa: E402
    from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM  # noqa: E402

    # Quick unit check on TransmuteRecipe.profile_idiotsavant_soliton for 27B & 0.8B dimensions
    ckpt_27b_mock = CheckpointInfo(
        model_dir="mock27b", architecture="Qwen3_5ForConditionalGeneration", model_type="qwen3_5",
        text_model_type="qwen3_5_text", key_prefix="model.language_model.", layers_prefix="model.language_model.layers.",
        has_vision=True, has_mtp=True, has_lm_head=True, num_hidden_layers=64, hidden_size=5120,
        intermediate_size=17408, vocab_size=248320, tie_word_embeddings=False, rms_norm_eps=1e-6,
        max_position_embeddings=262144, hidden_act="silu", layer_types=["linear_attention"] * 64,
        num_attention_heads=24, num_key_value_heads=4, head_dim=256, attn_output_gate=True,
        partial_rotary_factor=0.25, rope_parameters={}, linear_num_key_heads=16, linear_num_value_heads=48,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4, dtype="bfloat16",
        bos_token_id=248044, eos_token_id=248044,
    )
    r27 = TransmuteRecipe.profile_idiotsavant_soliton(ckpt_27b_mock)
    assert r27.profile == "idiotsavant-soliton" and r27.mla_c_kv_dim == 512
    assert r27.gdn_decouple_key_heads is False and r27.moe_enabled is False

    ckpt_08b_mock = CheckpointInfo(
        model_dir="mock08b", architecture="Qwen3_5ForConditionalGeneration", model_type="qwen3_5",
        text_model_type="qwen3_5_text", key_prefix="model.language_model.", layers_prefix="model.language_model.layers.",
        has_vision=True, has_mtp=False, has_lm_head=False, num_hidden_layers=24, hidden_size=1024,
        intermediate_size=3584, vocab_size=248320, tie_word_embeddings=True, rms_norm_eps=1e-6,
        max_position_embeddings=262144, hidden_act="silu", layer_types=["linear_attention"] * 24,
        num_attention_heads=8, num_key_value_heads=2, head_dim=256, attn_output_gate=True,
        partial_rotary_factor=0.25, rope_parameters={}, linear_num_key_heads=16, linear_num_value_heads=16,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4, dtype="bfloat16",
        bos_token_id=248044, eos_token_id=248044,
    )
    r08 = TransmuteRecipe.profile_idiotsavant_soliton(ckpt_08b_mock)
    assert r08.profile == "idiotsavant-soliton" and r08.mla_c_kv_dim == 384
    assert r08.gdn_decouple_key_heads is False and r08.moe_enabled is False

    summary: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="soliton_wave1_val_") as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # ------------------------------------------------------------------
        # Stage 1: exportar_idiotsavant_soliton.py --dry-run --quant none
        # ------------------------------------------------------------------
        out_bf16 = tmp / "export_bf16"
        rc1, _ = _run_stage(
            "export_bf16",
            [
                PYTHON,
                str(ROOT / "scripts" / "exportar_idiotsavant_soliton.py"),
                "--dry-run",
                "--quant",
                "none",
                "--out-dir",
                str(out_bf16),
            ],
            unit="capas",
        )
        if rc1 != 0 or not (out_bf16 / "export_report.json").is_file():
            _tp(f'resultado="MAL export_bf16: rc={rc1}"')
            return 1

        rep1 = json.loads((out_bf16 / "export_report.json").read_text(encoding="utf-8"))
        _assert_all_finite(rep1, "export_bf16")
        assert rep1["layer_aggregate"]["mean_gdn_cos"] > 0.999, rep1["layer_aggregate"]
        assert rep1["layer_aggregate"]["mean_mla_cos"] > 0.999, rep1["layer_aggregate"]
        assert rep1["heldout_eval"]["kl_nats"] < 0.05, rep1["heldout_eval"]
        # Reload BF16 checkpoint via SolitonCoreForCausalLM
        reloaded_bf16 = SolitonCoreForCausalLM.from_pretrained(out_bf16, device="cpu")
        assert len(reloaded_bf16.model.layers) == 8
        del reloaded_bf16

        summary["export_bf16"] = {
            "layer_aggregate": rep1["layer_aggregate"],
            "heldout_eval": rep1["heldout_eval"],
            "reload_ok": True,
        }
        _tp(
            f'resultado="ok export_bf16: GDN_cos={rep1["layer_aggregate"]["mean_gdn_cos"]:.5f} '
            f'MLA_cos={rep1["layer_aggregate"]["mean_mla_cos"]:.5f} '
            f'KL={rep1["heldout_eval"]["kl_nats"]:.6f} (<0.05)"'
        )

        # ------------------------------------------------------------------
        # Stage 2: exportar_idiotsavant_soliton.py --dry-run --quant w4a8_ct
        # ------------------------------------------------------------------
        out_w4 = tmp / "export_w4a8_ct"
        rc2, _ = _run_stage(
            "export_w4a8",
            [
                PYTHON,
                str(ROOT / "scripts" / "exportar_idiotsavant_soliton.py"),
                "--dry-run",
                "--quant",
                "w4a8_ct",
                "--out-dir",
                str(out_w4),
            ],
            unit="capas",
        )
        if rc2 != 0 or not (out_w4 / "export_report.json").is_file():
            _tp(f'resultado="MAL export_w4a8: rc={rc2}"')
            return 1

        rep2 = json.loads((out_w4 / "export_report.json").read_text(encoding="utf-8"))
        _assert_all_finite(rep2, "export_w4a8")
        ct_v = rep2["ct_verification"]
        assert ct_v["max_unpack_diff"] == 0, ct_v
        assert ct_v["max_repack_diff"] == 0, ct_v
        assert ct_v["config_schema_valid"] is True, ct_v
        assert rep2["layers"][7]["notch_channels"] == [199], rep2["layers"][7]
        assert rep2["layers"][7]["h_mlp_mode"] == "pre_weight_H_n", rep2["layers"][7]
        assert rep2["layer_aggregate"]["max_dt_bias_drift"] < 1e-6, rep2["layer_aggregate"]

        summary["export_w4a8_ct"] = {
            "layer_aggregate": rep2["layer_aggregate"],
            "heldout_eval": rep2["heldout_eval"],
            "ct_verification": ct_v,
            "layer7_notch": rep2["layers"][7]["notch_channels"],
            "layer7_h_mlp_mode": rep2["layers"][7]["h_mlp_mode"],
        }
        _tp(
            f'resultado="ok export_w4a8: packed={ct_v["total_packed_tensors"]} '
            f'roundtrip_diff=0 ct_lib={ct_v["verified_against_compressed_tensors_lib"]} '
            f'KL={rep2["heldout_eval"]["kl_nats"]:.5f} L7_notch=ok"'
        )

        # ------------------------------------------------------------------
        # Stage 3: run_08b_h2_staged_and_profile_b.py --dry-run
        # ------------------------------------------------------------------
        out_h2_rep = tmp / "h2_staged_dry.json"
        out_prof_b_dir = tmp / "compact_profile_b_dry"
        out_prof_b_rep = tmp / "profile_b_dry.json"
        rc3, _ = _run_stage(
            "h2_profile_b",
            [
                PYTHON,
                str(ROOT / "scripts" / "run_08b_h2_staged_and_profile_b.py"),
                "--dry-run",
                "--out-h2-report",
                str(out_h2_rep),
                "--out-compact-dir",
                str(out_prof_b_dir),
                "--out-compact-report",
                str(out_prof_b_rep),
            ],
            unit="pasos",
        )
        if rc3 != 0 or not (out_h2_rep.is_file() and out_prof_b_rep.is_file()):
            _tp(f'resultado="MAL h2_profile_b: rc={rc3}"')
            return 1

        h2_data = json.loads(out_h2_rep.read_text(encoding="utf-8"))
        pb_data = json.loads(out_prof_b_rep.read_text(encoding="utf-8"))
        _assert_all_finite(h2_data, "h2_staged")
        _assert_all_finite(pb_data, "profile_b")

        hp = h2_data["treatment_h2_only"]["heldout"]["learned_physics"]
        assert hp["gl_strength_max"] == 0.0
        assert hp["max_abs_bbp_delta_g"] == 0.0
        assert hp["max_abs_darboux_lambda_sol"] == 0.0
        assert hp["max_abs_so2_B_weight"] > 0.0
        assert hp["max_abs_in_proj_b_delta"] > 0.0
        assert pb_data["size_metrics"]["size_reduction_pct"] > 0.0

        reloaded_pb = SolitonCoreForCausalLM.from_pretrained(out_prof_b_dir, device="cpu")
        assert reloaded_pb.config.hidden_size == 96 and reloaded_pb.config.num_hidden_layers == 6
        del reloaded_pb

        summary["h2_staged_and_profile_b"] = {
            "h2_deltas": h2_data["deltas_h2_minus_control"],
            "h2_physics": hp,
            "profile_b_dimensions": pb_data["dimensions"],
            "profile_b_size_reduction_pct": pb_data["size_metrics"]["size_reduction_pct"],
            "profile_b_zeroshot": pb_data["zeroshot"],
            "profile_b_post_healing": pb_data["post_healing"],
            "profile_b_kl_reduction_pct": pb_data["kl_reduction_pct"],
            "profile_b_reload_ok": True,
        }
        _tp(
            f'resultado="ok h2_profile_b: H2 SO2={hp["max_abs_theta_so2_rad"]:.4f}rad GL=BBP=Darboux=0, '
            f'ProfileB size=-{pb_data["size_metrics"]["size_reduction_pct"]:.1f}% '
            f'KL {pb_data["zeroshot"]["kl_nats"]:.4f}->{pb_data["post_healing"]["kl_nats"]:.4f}"'
        )

        # ------------------------------------------------------------------
        # Stage 4: eval_benchmarks_vllm.py --self-test
        # ------------------------------------------------------------------
        rc4, lines4 = _run_stage(
            "bench_selftest",
            [
                PYTHON,
                str(ROOT / "scripts" / "eval_benchmarks_vllm.py"),
                "--self-test",
            ],
            unit="casos",
        )
        if rc4 != 0:
            _tp(f'resultado="MAL bench_selftest: rc={rc4}"')
            return 1

        # Parse JSON block printed by --self-test
        joined = "\n".join(lines4)
        marker = "=== EVAL_BENCHMARKS_VLLM_SELF_TEST ==="
        assert marker in joined, "Missing self-test JSON summary"
        bench_summary = json.loads(joined.split(marker, 1)[1].strip())
        summary["eval_benchmarks_selftest"] = bench_summary
        _tp(
            f'resultado="ok bench_selftest: MMLU={bench_summary["mmlu"]["total_rows"]}, '
            f'GPQA={bench_summary["gpqa"]["total_rows"]}, '
            f'IFBench={bench_summary["ifbench"]["total_rows"]} (unrec={bench_summary["ifbench"]["unrecognized_count"]}), '
            f'HLE={bench_summary["hle"]["text_only_rows"]}/{bench_summary["hle"]["total_rows"]}, '
            f'NC1+NIAH={bench_summary["nc1_niah"]["oracle_pass"]}"'
        )

    summary["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    print("\n=== WAVE1_SOLITON_CPU_VALIDATION_SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
