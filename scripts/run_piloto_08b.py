#!/usr/bin/env python3
"""Pilot 0.8B End-to-End Validation on GPU 1 under CandadoGPU(1) and testspane-run.

Stages (matching --pasos):
  1. inspeccionar   - Auto-inspect /home/usuario/Proyectos/models-cache/qwen3.5_0.8b_bf16
  2. convertir      - Streaming layer-by-layer Profile A (bridge) conversion on GPU 1
  3. medir_zeroshot - Measure zero-shot KL(BF16 || Soliton), hidden cosine & top-1 agreement
  4. healing_kl     - Short Logit-KL + hidden-state surgical healing (200 steps on GPU 1)
  5. verificar_vllm - Register SolitonCoreForCausalLM in vLLM & verify forward pass
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

# Pin GPU 1 BEFORE importing torch so GPU 0 is never touched or initialized
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute import sysguard  # noqa: E402

SRC_DIR = pathlib.Path(
    os.environ.get("SOLITON_PILOT_DIR", "/home/usuario/Proyectos/models-cache/qwen3.5_0.8b_bf16")
)
DST_DIR = pathlib.Path(
    os.environ.get(
        "SOLITON_PILOT_OUT",
        "/home/usuario/proyectos/soliton-transmute/outputs/qwen35_08b_soliton_bridge",
    )
)
HEAL_STEPS = int(os.environ.get("SOLITON_PILOT_HEAL_STEPS", "200"))


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def main() -> int:
    _tp("pasos=inspeccionar,convertir,medir_zeroshot,healing_kl,verificar_vllm")

    # Acquire exclusive GPU 1 lock + resource health verification
    with sysguard.CandadoGPU(
        gpu_id=1,
        nombre="soliton_piloto_08b",
        min_vram_gb=8.0,
        min_ram_gb=8.0,
        min_disk_gb=20.0,
    ):
        import torch  # noqa: PLC0415

        from soliton_transmute.config import (  # noqa: PLC0415
            TransmuteRecipe,
            inspect_qwen_checkpoint,
        )
        from soliton_transmute.healing import (  # noqa: PLC0415
            Qwen35ReferenceTextLM,
            compute_exact_kl_and_hidden_metrics,
            heal_soliton_checkpoint,
        )
        from soliton_transmute.transmuter import (  # noqa: PLC0415
            DEFAULT_CALIB_TEXTS,
            convert_checkpoint,
            tokenize_calibration_texts,
        )
        from soliton_transmute.vllm_bridge import (  # noqa: PLC0415
            SolitonCoreForCausalLM,
            verify_vllm_forward,
        )

        device = torch.device("cuda:0")  # Physical GPU 1 via CUDA_VISIBLE_DEVICES=1

        # ------------------------------------------------------------------
        # Stage 1: inspeccionar
        # ------------------------------------------------------------------
        _tp('fase=inspeccionar tope=120 detalle="Inspeccionando Qwen3.5-0.8B"')
        _tp('hecho=0 total=2 unidad=pasos detalle="Leyendo config.json e indice safetensors"')
        ckpt = inspect_qwen_checkpoint(SRC_DIR)
        _tp('hecho=1 total=2 unidad=pasos detalle="Construyendo receta Profile A (bridge)"')
        recipe = TransmuteRecipe.profile_bridge(ckpt)
        _tp('hecho=2 total=2 unidad=pasos detalle="Inspeccion completa"')
        _tp(
            f'resultado="ok inspeccionar: {ckpt.architecture} L={ckpt.num_hidden_layers} '
            f'D={ckpt.hidden_size} prefix={ckpt.layers_prefix} c_kv={recipe.mla_c_kv_dim}"'
        )
        print(json.dumps({"checkpoint": ckpt.summary_dict(), "recipe": recipe.to_dict()}, indent=2), flush=True)

        # ------------------------------------------------------------------
        # Stage 2: convertir
        # ------------------------------------------------------------------
        _tp(f'fase=convertir tope=900 detalle="Transmutando {ckpt.num_hidden_layers} capas (Profile A bridge)"')
        conv_report = convert_checkpoint(
            SRC_DIR,
            DST_DIR,
            recipe=recipe,
            calib_texts=DEFAULT_CALIB_TEXTS,
            device="cuda:0",
            gpu_id=1,
            manage_gpu_lock=False,  # Already held by CandadoGPU above
            emit_tp=True,
            calib_num_seqs=6,
        )
        agg = conv_report["aggregate"]
        _tp(
            f'resultado="ok convertir: GDN_cos={agg["mean_gdn_cos"]:.5f} '
            f'MLA_cos={agg["mean_mla_cos"]:.5f} (retE={agg["mean_mla_retained_energy"]:.4f}) '
            f'MLP_cos={agg["mean_mlp_cos"]:.5f} ({agg["total_checkpoint_gb"]:.2f} GB)"'
        )

        # ------------------------------------------------------------------
        # Stage 3: medir_zeroshot
        # ------------------------------------------------------------------
        _tp('fase=medir_zeroshot tope=300 detalle="Midiendo KL(BF16 || Soliton) zero-shot"')
        eval_batches = tokenize_calibration_texts(
            SRC_DIR,
            DEFAULT_CALIB_TEXTS,
            seq_len=128,
            max_seqs=8,
            vocab_size=ckpt.vocab_size,
        )
        n_batches = eval_batches.shape[0]
        teacher = Qwen35ReferenceTextLM.from_pretrained(SRC_DIR, device=device, dtype=torch.bfloat16)
        student = SolitonCoreForCausalLM.from_pretrained(DST_DIR, device=device, dtype=torch.bfloat16).eval()

        zs_kls: list[float] = []
        zs_hcos: list[float] = []
        zs_top1: list[float] = []
        with torch.no_grad():
            for i in range(n_batches):
                ids = eval_batches[i : i + 1].to(device)
                tl, th = teacher(ids, return_hidden=True)
                sl, sh = student(ids, return_hidden=True)
                _, kl_v, hc_v, t1_v = compute_exact_kl_and_hidden_metrics(tl, sl, th, sh)
                zs_kls.append(kl_v)
                zs_hcos.append(hc_v)
                zs_top1.append(t1_v)
                _tp(
                    f'hecho={i + 1} total={n_batches} unidad=batches '
                    f'detalle="batch {i + 1}: kl={kl_v:.4f} h_cos={hc_v:.4f}"'
                )

        zs_kl_mean = sum(zs_kls) / len(zs_kls)
        zs_hcos_mean = sum(zs_hcos) / len(zs_hcos)
        zs_top1_mean = sum(zs_top1) / len(zs_top1)
        _tp(
            f'resultado="ok medir_zeroshot: KL={zs_kl_mean:.5f} nats, '
            f'h_cos={zs_hcos_mean:.5f}, top1_agree={zs_top1_mean:.4f}"'
        )
        del teacher, student
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Stage 4: healing_kl
        # ------------------------------------------------------------------
        _tp(f'fase=healing_kl tope=1800 detalle="Logit-KL healing ({HEAL_STEPS} pasos en GPU 1)"')
        heal_report = heal_soliton_checkpoint(
            SRC_DIR,
            DST_DIR,
            out_dir=DST_DIR,
            calib_texts=DEFAULT_CALIB_TEXTS,
            steps=HEAL_STEPS,
            lr=3e-4,
            hidden_mse_weight=0.25,
            temperature=1.5,
            seq_len=128,
            num_seqs=8,
            device="cuda:0",
            gpu_id=1,
            manage_gpu_lock=False,
            emit_tp=True,
        )
        post = heal_report["post_healing"]
        _tp(
            f'resultado="ok healing_kl: KL {heal_report["zeroshot"]["kl_nats"]:.5f} -> '
            f'{post["kl_nats"]:.5f} (-{heal_report["kl_reduction_pct"]:.1f}%), '
            f'h_cos={post["hidden_cos"]:.5f}, top1={post["top1_agreement"]:.4f}"'
        )

        # ------------------------------------------------------------------
        # Stage 5: verificar_vllm
        # ------------------------------------------------------------------
        _tp('fase=verificar_vllm tope=300 detalle="Verificando plugin vLLM y forward"')
        _tp('hecho=0 total=3 unidad=chequeos detalle="Registrando SolitonCoreForCausalLM en vLLM"')
        sample_ids = eval_batches[0:1, :64]
        _tp('hecho=1 total=3 unidad=chequeos detalle="Ejecutando forward via VllmSolitonCoreForCausalLM"')
        vllm_res = verify_vllm_forward(DST_DIR, sample_ids, device=device, dtype=torch.bfloat16)
        _tp('hecho=2 total=3 unidad=chequeos detalle="Validando finitud y metricas"')
        if not (vllm_res["vllm_registry_ok"] and vllm_res["logits_finite"]):
            _tp(f'resultado="MAL verificar_vllm: {vllm_res}"')
            return 1
        _tp('hecho=3 total=3 unidad=chequeos detalle="Verificacion vLLM completa"')
        _tp(
            f'resultado="ok verificar_vllm: reg=ok tensors={vllm_res["loaded_tensors"]} '
            f'logits={vllm_res["logits_shape"]} nll={vllm_res["prompt_nll"]:.4f}"'
        )

        # Save consolidated pilot summary JSON
        summary = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "src_dir": str(SRC_DIR),
            "dst_dir": str(DST_DIR),
            "conversion_aggregate": agg,
            "zeroshot_eval": {
                "kl_nats": round(zs_kl_mean, 6),
                "hidden_cos": round(zs_hcos_mean, 6),
                "top1_agreement": round(zs_top1_mean, 6),
            },
            "healing_summary": {
                "steps": HEAL_STEPS,
                "param_stats": heal_report["param_stats"],
                "zeroshot": heal_report["zeroshot"],
                "post_healing": post,
                "kl_reduction_pct": heal_report["kl_reduction_pct"],
            },
            "vllm_verification": vllm_res,
        }
        summary_path = DST_DIR / "pilot_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== PILOT 0.8B SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
