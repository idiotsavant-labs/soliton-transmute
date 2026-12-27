#!/usr/bin/env python3
"""Real Qwen3.8-27B BF16 MLP Benchmark for quarot_gptq_v2.py upgrades on GPU 0.

Compares apples-to-apples on the EXACT same real 27B weights (W), real Layer-0
calibration activations (X_mlp, X_down), and exact Hessian (H):
  1. rtn_e8svd            : Current exporter baseline (e8_svd.py, had_block=256, NO GPTQ)
  2. old_gptq_v2          : Original quarot_gptq_v2.py (had_block=0, act_order=True, no refit/CD)
  3. upgraded_gptq_actF   : Upgraded quarot_gptq_v2.py (had_block=256, live scales, act_order=False)
  4. upgraded_gptq_actT   : Upgraded quarot_gptq_v2.py (had_block=256, act_order=True)
  5. upgraded_gptq_polish : Upgraded quarot_gptq_v2.py (had_block=256, act_order=True,
                            svd_refit_iters=1 [E8], cd_iters=2)

Tested across 6 real 27B MLP matrices:
  - Layer 0  (W3_LLOYD_G64)    : gate_up [34816 x 5120], down_proj [5120 x 17408]
  - Layer 4  (W2_E8_SVD32_G64) : gate_up [34816 x 5120], down_proj [5120 x 17408]
  - Layer 33 (W2_E8_SVD32_G64) : gate_up [34816 x 5120], down_proj [5120 x 17408]

Plus ablation on Layer 4 testing svd_refit_iters=1 vs svd_refit_iters=2 and cd_iters=0 vs 2.
"""

from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute.quant_v3.e8_svd import (  # noqa: E402
    dequantize_bound_state_e8_svd,
    dequantize_lloyd_max_3bit,
    quantize_bound_state_e8_svd,
    quantize_lloyd_max_3bit,
)
from soliton_transmute.quant_v3.quarot_gptq_v2 import (  # noqa: E402
    compute_gptq_hessian,
    gptq_hessian_quantize,
)

MODEL_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
CALIB_NPY = ROOT / "outputs/calib_27b_mix_agent_perfectblend.npy"
OUT_JSON = ROOT / "outputs/bench_quarot_gptq_v2_27b.json"
OUT_MD = ROOT / "docs/BENCH_QUAROT_GPTQ_V2.md"


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def load_tensor(weight_map: dict[str, str], key: str) -> torch.Tensor:
    shard = MODEL_DIR / weight_map[key]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def rmsnorm_qwen35(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    # Qwen3.5 uses (1 + weight) RMSNorm offset; auto-detect if mean(weight) < 0.5
    is_plus_one = float(weight.float().mean().item()) < 0.5
    eff_g = (1.0 + weight.float()) if is_plus_one else weight.float()
    return (normed * eff_g).to(x.dtype)


@torch.no_grad()
def evaluate_output_metrics(
    w_ref: torch.Tensor,
    w_deq: torch.Tensor,
    x_eval: torch.Tensor,
    h_mat: torch.Tensor,
    chunk_tokens: int = 1024,
) -> dict[str, float]:
    """Compute exact Output MSE, Output Cosine Sim, Output SNR (dB), Weight SNR (dB), Hessian loss."""
    device = x_eval.device
    w32 = w_ref.to(device=device, dtype=torch.float32)
    q32 = w_deq.to(device=device, dtype=torch.float32)
    diff = w32 - q32

    # Exact weight SNR
    w_mse = float(diff.pow(2).mean().item())
    w_sig = float(w32.pow(2).mean().item())
    weight_snr_db = 10.0 * math.log10(max(w_sig, 1e-12) / max(w_mse, 1e-12))

    # Exact output metrics chunked over tokens
    n_tok = x_eval.shape[0]
    out_f = w32.shape[0]
    sum_err_sq = 0.0
    sum_ref_sq = 0.0
    cos_sum = 0.0

    for t0 in range(0, n_tok, chunk_tokens):
        t1 = min(t0 + chunk_tokens, n_tok)
        xc = x_eval[t0:t1].to(dtype=torch.float32)
        y_ref = xc @ w32.T
        y_q = xc @ q32.T
        err = y_ref - y_q
        sum_err_sq += float(err.pow(2).sum(dtype=torch.float64).item())
        sum_ref_sq += float(y_ref.pow(2).sum(dtype=torch.float64).item())
        cos_sum += float(F.cosine_similarity(y_ref, y_q, dim=-1).sum(dtype=torch.float64).item())
        del xc, y_ref, y_q, err

    output_mse = sum_err_sq / float(n_tok * out_f)
    output_snr_db = 10.0 * math.log10(max(sum_ref_sq, 1e-12) / max(sum_err_sq, 1e-12))
    output_cos = cos_sum / float(n_tok)

    # Exact Hessian loss Tr((W-Q) H (W-Q)^T) = (2/N) * ||(W-Q) X^T||_F^2
    hessian_loss = (2.0 / float(n_tok)) * sum_err_sq

    del w32, q32, diff
    return {
        "hessian_loss": hessian_loss,
        "output_mse": output_mse,
        "output_cos": output_cos,
        "output_snr_db": output_snr_db,
        "weight_snr_db": weight_snr_db,
    }


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU 0 required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[bench] Device: {device} ({gpu_name})", flush=True)

    weight_map = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]

    # ------------------------------------------------------------------
    # Build real Layer 0 activations: 16 x 512 = 8,192 tokens
    # ------------------------------------------------------------------
    tp('hecho=0 total=36 unidad=runs detalle="Generando activaciones reales Layer 0 (8192 tokens)"')
    t_act0 = time.perf_counter()
    calib = np.load(str(CALIB_NPY))  # (64, 2048)
    toks = torch.from_numpy(calib[:16, :512].astype(np.int64)).reshape(-1)  # [8192]

    emb_w = load_tensor(weight_map, "model.language_model.embed_tokens.weight")  # [V, 5120] bf16
    h0 = emb_w[toks].to(device=device, dtype=torch.bfloat16)  # [8192, 5120]
    del emb_w

    l0_post_norm = load_tensor(weight_map, "model.language_model.layers.0.post_attention_layernorm.weight").to(device)
    x_mlp = rmsnorm_qwen35(h0, l0_post_norm)  # [8192, 5120] bf16
    del h0, l0_post_norm

    l0_gate = load_tensor(weight_map, "model.language_model.layers.0.mlp.gate_proj.weight").to(device)
    l0_up = load_tensor(weight_map, "model.language_model.layers.0.mlp.up_proj.weight").to(device)
    with torch.no_grad():
        x_down = (F.silu(x_mlp.float() @ l0_gate.float().T) * (x_mlp.float() @ l0_up.float().T)).to(torch.bfloat16)
    del l0_gate, l0_up
    clear_gpu()

    # Exact Hessians on GPU 0
    h_mlp = compute_gptq_hessian(x_mlp, device=device)  # [5120, 5120] fp64
    h_down = compute_gptq_hessian(x_down, device=device)  # [17408, 17408] fp32
    t_act = time.perf_counter() - t_act0
    print(
        f"[bench] Real Layer-0 activations ready in {t_act:.2f}s: "
        f"X_mlp={tuple(x_mlp.shape)} H_mlp={tuple(h_mlp.shape)} ({h_mlp.dtype}), "
        f"X_down={tuple(x_down.shape)} H_down={tuple(h_down.shape)} ({h_down.dtype})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Define 6 real 27B matrices to benchmark
    # ------------------------------------------------------------------
    targets = [
        {"layer": 0, "proj": "gate_up", "scheme": "W3_LLOYD_G64"},
        {"layer": 0, "proj": "down_proj", "scheme": "W3_LLOYD_G64"},
        {"layer": 4, "proj": "gate_up", "scheme": "W2_E8_SVD32_G64"},
        {"layer": 4, "proj": "down_proj", "scheme": "W2_E8_SVD32_G64"},
        {"layer": 33, "proj": "gate_up", "scheme": "W2_E8_SVD32_G64"},
        {"layer": 33, "proj": "down_proj", "scheme": "W2_E8_SVD32_G64"},
    ]

    all_results: list[dict[str, Any]] = []
    # 6 targets * 5 methods + 6 extra ablations on Layer 4 = 36 runs
    total_runs = 36
    done_runs = 0

    for tgt in targets:
        layer = tgt["layer"]
        proj = tgt["proj"]
        scheme = tgt["scheme"]
        is_e8 = scheme.startswith("W2_E8")

        if proj == "gate_up":
            wg = load_tensor(weight_map, f"model.language_model.layers.{layer}.mlp.gate_proj.weight")
            wu = load_tensor(weight_map, f"model.language_model.layers.{layer}.mlp.up_proj.weight")
            w_cpu = torch.cat([wg, wu], dim=0).contiguous()  # [34816, 5120] bf16
            del wg, wu
            x_eval = x_mlp
            h_mat = h_mlp
        else:
            w_cpu = load_tensor(weight_map, f"model.language_model.layers.{layer}.mlp.down_proj.weight").contiguous()
            x_eval = x_down
            h_mat = h_down

        shape_str = f"{w_cpu.shape[0]}x{w_cpu.shape[1]}"
        print(f"\n=== Layer {layer} {proj} [{shape_str}] ({scheme}) ===", flush=True)

        methods: list[tuple[str, dict[str, Any]]] = [
            ("rtn_e8svd_had256", {"kind": "rtn"}),
            ("old_gptq_v2_nohad", {"kind": "gptq", "had_block": 0, "act_order": True, "svd_refit_iters": 0, "cd_iters": 0}),
            ("upg_gptq_had256_actF", {"kind": "gptq", "had_block": 256, "act_order": False, "svd_refit_iters": 0, "cd_iters": 0}),
            ("upg_gptq_had256_actT", {"kind": "gptq", "had_block": 256, "act_order": True, "svd_refit_iters": 0, "cd_iters": 0}),
            (
                "upg_gptq_had256_polish",
                {
                    "kind": "gptq",
                    "had_block": 256,
                    "act_order": True,
                    "svd_refit_iters": 1 if is_e8 else 0,
                    "cd_iters": 2,
                },
            ),
        ]

        # Add granular ablations on Layer 4 (SVD refit=1 only, CD=2 only, SVD refit=2 + CD=2)
        if layer == 4 and is_e8:
            methods.extend([
                ("ablation_refit1_only", {"kind": "gptq", "had_block": 256, "act_order": True, "svd_refit_iters": 1, "cd_iters": 0}),
                ("ablation_cd2_only", {"kind": "gptq", "had_block": 256, "act_order": True, "svd_refit_iters": 0, "cd_iters": 2}),
                ("ablation_refit2_cd2", {"kind": "gptq", "had_block": 256, "act_order": True, "svd_refit_iters": 2, "cd_iters": 2}),
            ])

        for mname, cfg in methods:
            clear_gpu()
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            if cfg["kind"] == "rtn":
                if is_e8:
                    r = quantize_bound_state_e8_svd(
                        w_cpu,
                        cov_x=h_mat,
                        rank=32,
                        group_size=64,
                        use_hadamard=True,
                        hadamard_block=256,
                        device=device,
                    )
                    w_deq = dequantize_bound_state_e8_svd(r, dtype=torch.bfloat16)
                    bpw = r.bpw
                    del r
                else:
                    r = quantize_lloyd_max_3bit(
                        w_cpu,
                        group_size=64,
                        use_hadamard=True,
                        hadamard_block=256,
                        device=device,
                    )
                    w_deq = dequantize_lloyd_max_3bit(r, dtype=torch.bfloat16)
                    bpw = r.bpw
                    del r
            else:
                qres = gptq_hessian_quantize(
                    w_cpu,
                    hessian=h_mat,
                    scheme=scheme,
                    group_size=64,
                    block_size=128,
                    damp=0.01,
                    act_order=cfg["act_order"],
                    had_block=cfg["had_block"],
                    svd_refit_iters=cfg["svd_refit_iters"],
                    cd_iters=cfg["cd_iters"],
                    device=device,
                )
                w_deq = qres.weight_deq
                bpw = qres.bpw
                del qres

            torch.cuda.synchronize()
            runtime_s = time.perf_counter() - t0
            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

            metrics = evaluate_output_metrics(w_cpu, w_deq, x_eval, h_mat)
            del w_deq
            clear_gpu()

            rec = {
                "layer": layer,
                "proj": proj,
                "shape": shape_str,
                "scheme": scheme,
                "method": mname,
                "bpw": round(bpw, 4),
                "runtime_s": round(runtime_s, 3),
                "peak_vram_gb": round(peak_vram_gb, 2),
                **metrics,
            }
            all_results.append(rec)
            done_runs += 1
            tp(
                f'hecho={done_runs} total={total_runs} unidad=runs '
                f'detalle="L{layer} {proj} {mname}: SNR={metrics["output_snr_db"]:.2f}dB ({runtime_s:.2f}s)"'
            )
            print(
                f"  {mname:24s} | H_loss={metrics['hessian_loss']:11.4e} | "
                f"OutMSE={metrics['output_mse']:10.4e} | Cos={metrics['output_cos']:.6f} | "
                f"OutSNR={metrics['output_snr_db']:6.2f}dB | W_SNR={metrics['weight_snr_db']:5.2f}dB | "
                f"t={runtime_s:5.2f}s | VRAM={peak_vram_gb:4.2f}GB",
                flush=True,
            )

        del w_cpu
        clear_gpu()

    # ------------------------------------------------------------------
    # Project 64-layer 27B total MLP transmutation time
    # (4 W3_LLOYD layers [L0, L1, L62, L63] + 60 W2_E8_SVD32 layers)
    # ------------------------------------------------------------------
    def _avg_time(scheme_name: str, proj_name: str, method_name: str) -> float:
        vals = [
            r["runtime_s"]
            for r in all_results
            if r["scheme"] == scheme_name and r["proj"] == proj_name and r["method"] == method_name
        ]
        return sum(vals) / max(len(vals), 1)

    projected_64l = {}
    for mname in ("rtn_e8svd_had256", "old_gptq_v2_nohad", "upg_gptq_had256_actF", "upg_gptq_had256_actT", "upg_gptq_had256_polish"):
        t_l_w3 = _avg_time("W3_LLOYD_G64", "gate_up", mname) + _avg_time("W3_LLOYD_G64", "down_proj", mname)
        t_l_w2 = _avg_time("W2_E8_SVD32_G64", "gate_up", mname) + _avg_time("W2_E8_SVD32_G64", "down_proj", mname)
        total_s = 4.0 * t_l_w3 + 60.0 * t_l_w2
        projected_64l[mname] = {
            "w3_layer_s": round(t_l_w3, 2),
            "w2_layer_s": round(t_l_w2, 2),
            "total_64l_s": round(total_s, 1),
            "total_64l_min": round(total_s / 60.0, 2),
        }

    payload = {
        "gpu": gpu_name,
        "calib_tokens": 8192,
        "activation_build_s": round(t_act, 2),
        "projected_64l_mlp": projected_64l,
        "results": all_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Generate concise Markdown report
    lines = [
        "# Benchmark: `quarot_gptq_v2.py` Upgrades on Real Qwen3.8-27B BF16 MLP Layers",
        "",
        f"- **GPU:** `{gpu_name}` (GPU 0 isolated)",
        "- **Calibration:** Real Layer-0 activations from `calib_27b_mix_agent_perfectblend.npy` (`16 x 512 = 8,192` tokens)",
        "- **Matrices:** Layer 0 (`W3_LLOYD_G64`), Layer 4 (`W2_E8_SVD32_G64`), Layer 33 (`W2_E8_SVD32_G64`), both `gate_up [34816x5120]` and `down_proj [5120x17408]`.",
        "",
        "## Per-Matrix Comparison (Exact Same W, H, X)",
        "",
        "| Layer | Proj | Scheme | Method | Hessian Loss | vs RTN | Out Cos | Out SNR (dB) | W SNR (dB) | Time (s) | VRAM (GB) |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rtn_by_key = {
        (r["layer"], r["proj"]): r["hessian_loss"]
        for r in all_results
        if r["method"] == "rtn_e8svd_had256"
    }
    for r in all_results:
        base_h = rtn_by_key[(r["layer"], r["proj"])]
        delta_pct = (r["hessian_loss"] / base_h - 1.0) * 100.0
        lines.append(
            f"| L{r['layer']} | `{r['proj']}` | `{r['scheme']}` | `{r['method']}` | "
            f"{r['hessian_loss']:.4e} | {delta_pct:+.1f}% | {r['output_cos']:.6f} | "
            f"{r['output_snr_db']:.2f} | {r['weight_snr_db']:.2f} | {r['runtime_s']:.2f} | {r['peak_vram_gb']:.2f} |"
        )

    lines.extend([
        "",
        "## Projected 64-Layer 27B MLP Transmutation Time (4x W3_LLOYD + 60x W2_E8_SVD32)",
        "",
        "| Method | W3 Layer (s) | W2 Layer (s) | Projected 64L Total (s) | Projected 64L (min) |",
        "|---|---:|---:|---:|---:|",
    ])
    for mname, p in projected_64l.items():
        lines.append(
            f"| `{mname}` | {p['w3_layer_s']:.2f} | {p['w2_layer_s']:.2f} | "
            f"{p['total_64l_s']:.1f} | {p['total_64l_min']:.2f} |"
        )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\n[bench] Saved JSON -> {OUT_JSON} and MD -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
