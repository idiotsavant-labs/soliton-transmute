#!/usr/bin/env python3
"""Streaming 64-layer diagnostic spectral profiler for Qwen3.8-27B BF16 on GPU 1.

Measures one layer at a time under ``sysguard.CandadoGPU(gpu_id=1)`` with linear
``@@TP hecho=l total=64 unidad=capas`` progress:
  - TransMLA joint [W_{k,nope}; W_v] activation-aware SVD retained energy at
    c_kv in {256, 384, 512, 768} on every full_attention layer.
  - W_z (in_proj_z) activation-aware singular spectrum (retained energy at
    r in {512, 1024, 1536, 2048, 3072}) on every linear_attention layer.
  - SwiGLU per-neuron output energy E_j cumulative curve (top 25%, 35%, 50%, 65%
    neurons) on every layer.
  - Block Influence BI_l = 1 - E[cos(h_l, h_{l+1})] on every layer.
"""

from __future__ import annotations

import gc
import json
import os
import pathlib
import sys
import time
from typing import Any

# Pin GPU 1 BEFORE importing torch so GPU 0 is never touched or initialized
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute import sysguard  # noqa: E402

SRC_27B = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
OUT_JSON = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_PROFILE_OUT",
        "/home/usuario/proyectos/soliton-transmute/outputs/perfil_27b_espectral.json",
    )
)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _spectrum_retained_at(singular_values: Any, ranks: tuple[int, ...]) -> dict[str, float]:
    s2 = singular_values.to(dtype=singular_values.dtype) ** 2
    total = float(s2.sum().clamp_min(1e-30).item())
    out: dict[str, float] = {}
    for r in ranks:
        r_eff = min(r, s2.numel())
        out[str(r)] = round(float(s2[:r_eff].sum().item() / total), 6)
    return out


def main() -> int:
    _tp("pasos=inspeccionar,perfilar,resumen")

    if not (SRC_27B / "config.json").is_file():
        _tp(f'resultado="MAL inspeccionar: falta {SRC_27B}/config.json (descarga pendiente)"')
        return 1

    with sysguard.CandadoGPU(
        gpu_id=1,
        nombre="soliton_perfilar_27b",
        min_vram_gb=10.0,
        min_ram_gb=10.0,
        min_disk_gb=25.0,
    ):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        from soliton_transmute.config import inspect_qwen_checkpoint  # noqa: PLC0415
        from soliton_transmute.operators.moefication import (  # noqa: PLC0415
            compute_swiglu_neuron_stats,
            swiglu_mlp_reference_forward,
        )
        from soliton_transmute.operators.solitonic_gdn import (  # noqa: PLC0415
            damped_cholesky_fp64,
            qwen_gdn_reference_forward,
        )
        from soliton_transmute.operators.trans_mla import (  # noqa: PLC0415
            qwen_full_attn_reference_forward,
        )
        from soliton_transmute.operators.vocab_and_slice import (  # noqa: PLC0415
            compute_block_influence,
        )
        from soliton_transmute.transmuter import (  # noqa: PLC0415
            DEFAULT_CALIB_TEXTS,
            StreamingShardReader,
            _zero_centered_rmsnorm,
            tokenize_calibration_texts,
        )

        t0 = time.monotonic()
        device = torch.device("cuda:0")  # Physical GPU 1

        # Stage 1: inspeccionar
        _tp('fase=inspeccionar tope=180 detalle="Inspeccionando checkpoint 27B BF16"')
        _tp('hecho=0 total=2 unidad=pasos detalle="Leyendo config e indice"')
        ckpt = inspect_qwen_checkpoint(SRC_27B)
        _tp('hecho=1 total=2 unidad=pasos detalle="Tokenizando corpus de calibracion"')
        calib_ids = tokenize_calibration_texts(
            SRC_27B,
            DEFAULT_CALIB_TEXTS,
            seq_len=128,
            max_seqs=6,
            vocab_size=ckpt.vocab_size,
        )
        _tp('hecho=2 total=2 unidad=pasos detalle="Inspeccion lista"')
        _tp(
            f'resultado="ok inspeccionar: L={ckpt.num_hidden_layers} D={ckpt.hidden_size} '
            f'd_ff={ckpt.intermediate_size} H_k={ckpt.linear_num_key_heads} H_v={ckpt.linear_num_value_heads}"'
        )

        # Stage 2: perfilar (1 layer at a time)
        num_layers = ckpt.num_hidden_layers
        _tp(f'fase=perfilar tope=6600 detalle="Perfilando {num_layers} capas en streaming (GPU 1)"')
        reader = StreamingShardReader(SRC_27B, ckpt.weight_map)

        embed_w = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device="cpu")
        with torch.no_grad():
            h_cur = F.embedding(calib_ids, embed_w).to(torch.bfloat16)
        del embed_w

        rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
        mrope_sec = ckpt.rope_parameters.get("mrope_section")
        rotary_dim = ckpt.rotary_dim
        nope_dim = ckpt.kv_nope_dim

        layer_profiles: list[dict[str, Any]] = []

        for l_idx in range(num_layers):
            lt = ckpt.layer_types[l_idx]
            raw = reader.load_layer_tensors(ckpt.layers_prefix, l_idx, device=device)
            h_gpu = h_cur.to(device=device, dtype=torch.bfloat16)

            in_ln_w = raw["input_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
            post_ln_w = raw["post_attention_layernorm.weight"].to(device=device, dtype=torch.bfloat16)

            with torch.no_grad():
                x_attn = _zero_centered_rmsnorm(h_gpu, in_ln_w, ckpt.rms_norm_eps)
                x_flat = x_attn.reshape(-1, ckpt.hidden_size).to(torch.float64)
                cov_x = (x_flat.T @ x_flat) / float(max(1, x_flat.shape[0]))
                lx = damped_cholesky_fp64(cov_x, ridge_scale=1e-4)

                entry: dict[str, Any] = {"layer_idx": l_idx, "layer_type": lt}

                if lt == "linear_attention":
                    sub = {
                        k[len("linear_attn.") :]: v.to(device=device, dtype=torch.bfloat16)
                        for k, v in raw.items()
                        if k.startswith("linear_attn.")
                    }
                    y_mix = qwen_gdn_reference_forward(
                        sub,
                        x_attn,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=64,
                    )
                    # W_z activation-weighted singular spectrum
                    w_z = sub["in_proj_z.weight"].to(torch.float64)
                    sv_z = torch.linalg.svdvals(w_z @ lx)
                    entry["w_z_retained_energy"] = _spectrum_retained_at(sv_z, (512, 1024, 1536, 2048, 3072))
                    entry["w_z_top8_sv"] = [round(float(v), 4) for v in sv_z[:8].tolist()]
                    det_mix = f"Wz@2048={entry['w_z_retained_energy']['2048']:.4f}"
                else:
                    sub = {
                        k[len("self_attn.") :]: v.to(device=device, dtype=torch.bfloat16)
                        for k, v in raw.items()
                        if k.startswith("self_attn.")
                    }
                    y_mix = qwen_full_attn_reference_forward(
                        sub,
                        x_attn,
                        num_heads=ckpt.num_attention_heads,
                        num_kv_heads=ckpt.num_key_value_heads,
                        head_dim=ckpt.head_dim,
                        partial_rotary_factor=ckpt.partial_rotary_factor,
                        rope_theta=rope_theta,
                        mrope_section=mrope_sec,
                        attn_output_gate=ckpt.attn_output_gate,
                        rms_norm_eps=ckpt.rms_norm_eps,
                    )
                    # TransMLA Joint [W_{k,nope}; W_v] activation-weighted SVD spectrum
                    w_k_3d = sub["k_proj.weight"].view(ckpt.num_key_value_heads, ckpt.head_dim, ckpt.hidden_size)
                    w_k_nope = w_k_3d[:, rotary_dim:, :].reshape(ckpt.num_key_value_heads * nope_dim, ckpt.hidden_size)
                    w_joint = torch.cat([w_k_nope, sub["v_proj.weight"]], dim=0).to(torch.float64)
                    sv_mla = torch.linalg.svdvals(w_joint @ lx)
                    entry["trans_mla_retained_energy"] = _spectrum_retained_at(sv_mla, (256, 384, 512, 768))
                    entry["trans_mla_top8_sv"] = [round(float(v), 4) for v in sv_mla[:8].tolist()]
                    det_mix = f"MLA@512={entry['trans_mla_retained_energy']['512']:.4f}"

                # MLP SwiGLU neuron energy curve E_j
                h_mid = h_gpu + y_mix
                x_mlp = _zero_centered_rmsnorm(h_mid, post_ln_w, ckpt.rms_norm_eps)
                mlp_w = {
                    k[len("mlp.") :]: v.to(device=device, dtype=torch.bfloat16)
                    for k, v in raw.items()
                    if k.startswith("mlp.")
                }
                energy_j, _ = compute_swiglu_neuron_stats(mlp_w, x_mlp)
                e_sorted, _ = torch.sort(energy_j, descending=True)
                e_tot = float(e_sorted.sum().clamp_min(1e-12).item())
                d_ff = e_sorted.numel()
                e_curve = {
                    f"top_{int(frac * 100)}pct": round(
                        float(e_sorted[: max(1, int(round(d_ff * frac)))].sum().item() / e_tot), 6
                    )
                    for frac in (0.25, 0.35, 0.50, 0.65)
                }
                entry["swiglu_energy_curve"] = e_curve

                y_mlp = swiglu_mlp_reference_forward(mlp_w, x_mlp)
                h_next = h_mid + y_mlp
                bi_l = compute_block_influence(h_gpu, h_next)
                entry["block_influence"] = round(bi_l, 6)
                h_cur = h_next.cpu()

            layer_profiles.append(entry)

            del raw, h_gpu, x_attn, x_flat, cov_x, lx, sub, y_mix, h_mid, x_mlp, mlp_w, y_mlp, h_next
            torch.cuda.empty_cache()

            _tp(
                f'hecho={l_idx + 1} total={num_layers} unidad=capas '
                f'detalle="L{l_idx:02d} {det_mix} E50={e_curve["top_50pct"]:.3f} BI={bi_l:.4f}"'
            )

        reader.close()
        gc.collect()

        # Stage 3: resumen
        _tp('fase=resumen tope=120 detalle="Agregando perfil espectral 27B"')
        _tp('hecho=0 total=2 unidad=archivos detalle="Calculando promedios globales"')

        mla_512 = [p["trans_mla_retained_energy"]["512"] for p in layer_profiles if "trans_mla_retained_energy" in p]
        wz_2048 = [p["w_z_retained_energy"]["2048"] for p in layer_profiles if "w_z_retained_energy" in p]
        e50 = [p["swiglu_energy_curve"]["top_50pct"] for p in layer_profiles]
        bis = [p["block_influence"] for p in layer_profiles]

        out_data = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "src_dir": str(SRC_27B),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "checkpoint_summary": ckpt.summary_dict(),
            "aggregate": {
                "mean_trans_mla_retE_512": round(sum(mla_512) / max(1, len(mla_512)), 6),
                "min_trans_mla_retE_512": round(min(mla_512), 6) if mla_512 else 0.0,
                "mean_wz_retE_2048": round(sum(wz_2048) / max(1, len(wz_2048)), 6),
                "mean_swiglu_top50pct_energy": round(sum(e50) / max(1, len(e50)), 6),
                "mean_bi": round(sum(bis) / max(1, len(bis)), 6),
                "lowest_bi_layers": sorted(range(len(bis)), key=lambda i: bis[i])[:10],
            },
            "layers": layer_profiles,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        _tp('hecho=1 total=2 unidad=archivos detalle="Escribiendo perfil_27b_espectral.json"')
        OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        _tp('hecho=2 total=2 unidad=archivos detalle="Resumen escrito"')
        _tp(
            f'resultado="ok perfilar_27b: MLA@512={out_data["aggregate"]["mean_trans_mla_retE_512"]:.4f} '
            f'Wz@2048={out_data["aggregate"]["mean_wz_retE_2048"]:.4f} '
            f'SwiGLU_E50={out_data["aggregate"]["mean_swiglu_top50pct_energy"]:.4f}"'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
