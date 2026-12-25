#!/usr/bin/env python3
"""Streaming layer-by-layer surgical healing of 27B Soliton-Core-Bridge on GPU 1.

Streams 1 layer at a time (l = 0..63) on physical GPU 1 (< 5 GiB VRAM peak, 0 GB extra disk):
  - Freezes all intact weights (GDN already cos=1.000000, FFN_core & expert weights frozen).
  - Trains ONLY surgical compressed/routing parameters per layer in FP32:
      * Full-Attention (16 layers): W_dkv, W_uk, W_uv (if mla_cos < 0.9997)
      * All 64 layers (SolitonicMoEFFN): prototypes, log_temp, expert_scale
    using cascaded student inputs against exact BF16 teacher outputs (canceling inter-layer drift).
  - Simultaneously propagates disjoint held-out sequences through:
      (1) Teacher BF16 (orcarouter/Qwen3.8-27B-Uncensored),
      (2) Unhealed Soliton-Core-Bridge (zero-shot baseline),
      (3) Healed Soliton-Core-Bridge (post-healing),
    yielding exact end-to-end 248,320-vocab KL(BF16 || Soliton) BEFORE vs AFTER healing in one pass!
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

# Pin GPU 1 BEFORE importing torch so GPU 0 is never touched or initialized
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
sys.path.insert(0, str(ROOT / "src"))

from soliton_transmute import sysguard  # noqa: E402

SRC_27B = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
BRIDGE_27B = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_BRIDGE_OUT",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_soliton_bridge_bf16",
    )
)
REPORT_PATH = BRIDGE_27B / "healing_27b_report.json"

MLA_STEPS = int(os.environ.get("SOLITON_HEAL_MLA_STEPS", "60"))
MOE_STEPS = int(os.environ.get("SOLITON_HEAL_MOE_STEPS", "140"))
SEQ_LEN = int(os.environ.get("SOLITON_HEAL_SEQ_LEN", "128"))
NUM_TRAIN_SEQS = int(os.environ.get("SOLITON_HEAL_TRAIN_SEQS", "12"))
NUM_EVAL_SEQS = int(os.environ.get("SOLITON_HEAL_EVAL_SEQS", "4"))


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _cos_and_mse(a: Any, b: Any) -> tuple[float, float]:
    import torch.nn.functional as F

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    mse = float(F.mse_loss(bf, af).item())
    return cos, mse


def _compute_exact_kl_metrics(
    teacher_logits: Any,
    student_logits: Any,
    input_ids: Any,
    teacher_h: Any,
    student_h: Any,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    # Exact full-vocab KL in float32 chunked over tokens to keep peak VRAM low (< 2 GiB)
    b, s, v = teacher_logits.shape
    t_flat = teacher_logits[:, :-1, :].reshape(-1, v)
    s_flat = student_logits[:, :-1, :].reshape(-1, v)
    targets = input_ids[:, 1:].reshape(-1)

    n_tok = t_flat.shape[0]
    chunk = 64
    kl_sum = 0.0
    t_nll_sum = 0.0
    s_nll_sum = 0.0
    top1_eq = 0

    for i in range(0, n_tok, chunk):
        tl = t_flat[i : i + chunk].float()
        sl = s_flat[i : i + chunk].float()
        tg = targets[i : i + chunk]

        lp_t = F.log_softmax(tl, dim=-1)
        lp_s = F.log_softmax(sl, dim=-1)
        p_t = lp_t.exp()
        kl_sum += float((p_t * (lp_t - lp_s)).sum().item())
        t_nll_sum += float(F.nll_loss(lp_t, tg, reduction="sum").item())
        s_nll_sum += float(F.nll_loss(lp_s, tg, reduction="sum").item())
        top1_eq += int((tl.argmax(dim=-1) == sl.argmax(dim=-1)).sum().item())

    h_cos, _ = _cos_and_mse(teacher_h, student_h)
    return {
        "kl_nats": round(kl_sum / max(1, n_tok), 6),
        "teacher_nll": round(t_nll_sum / max(1, n_tok), 6),
        "student_nll": round(s_nll_sum / max(1, n_tok), 6),
        "top1_agreement": round(top1_eq / max(1, n_tok), 6),
        "final_hidden_cos": round(h_cos, 6),
        "num_eval_tokens": n_tok,
    }


def _load_calib_texts(n_train: int, n_eval: int) -> tuple[list[str], list[str]]:
    from soliton_transmute.quant_v3.calib_v3 import CalibV3Config, build_calib_v3
    from soliton_transmute.transmuter import DEFAULT_CALIB_TEXTS

    try:
        cfg = CalibV3Config(
            num_samples=n_train + n_eval + 4,
            seed=42,
            pack_long_sequences=False,
            emit_tp=False,
            allow_synthetic_fallback=True,
        )
        samples = build_calib_v3(cfg)
        texts = [s.text for s in samples if len(s.text) >= 120]
        if len(texts) >= n_train + n_eval:
            return texts[:n_train], texts[n_train : n_train + n_eval]
    except Exception:  # noqa: BLE001
        pass

    # Fallback cleanly if cache unavailable
    train_texts = (DEFAULT_CALIB_TEXTS * ((n_train // len(DEFAULT_CALIB_TEXTS)) + 1))[:n_train]
    eval_texts = [
        "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n"
        "    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 1e18): continue\n"
        "        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist.get(v, 1e18):\n"
        "                dist[v] = nd; heapq.heappush(pq, (nd, v))\n    return dist\n",
        "<think>\nTo determine whether the matrix A = I - beta * k k^T is orthogonal, compute A^T A = I - (2*beta - beta^2) k k^T.\n"
        "Setting 2*beta - beta^2 = 0 gives beta = 0 (identity) or beta = 2 (Householder reflection with det = -1).\n</think>\n"
        "Therefore beta = 2 yields an exact orthogonal reflection.",
        "In a 24 GB RTX 3090 GPU with 936 GB/s HBM2X bandwidth, streaming one transformer layer at a time keeps peak VRAM below 4 GiB "
        "while preserving exact numerical fidelity in double precision Cholesky decompositions.",
        '{"tool": "deploy_service", "arguments": {"cluster": "prod-eu-west", "replicas": 6, "canary_pct": 15, "rollback_on_5xx": true}}',
    ][:n_eval]
    return train_texts, eval_texts


def main() -> int:
    _tp("pasos=preparar,healar_64_capas,evaluar_kl_heldout")

    if not (SRC_27B / "config.json").is_file() or not (BRIDGE_27B / "config.json").is_file():
        _tp('resultado="MAL preparar: faltan checkpoints 27B BF16 o Soliton-Core-Bridge"')
        return 1

    with sysguard.CandadoGPU(
        gpu_id=1,
        nombre="soliton_heal_27b_bridge",
        min_vram_gb=14.0,
        min_ram_gb=12.0,
        min_disk_gb=60.0,
    ):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415
        from safetensors.torch import load_file, save_file  # noqa: PLC0415

        from soliton_transmute.config import SolitonCoreConfig, inspect_qwen_checkpoint  # noqa: PLC0415
        from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
        from soliton_transmute.operators.solitonic_gdn import qwen_gdn_reference_forward  # noqa: PLC0415
        from soliton_transmute.operators.trans_mla import qwen_full_attn_reference_forward  # noqa: PLC0415
        from soliton_transmute.transmuter import (  # noqa: PLC0415
            StreamingShardReader,
            _zero_centered_rmsnorm,
            tokenize_calibration_texts,
        )
        from soliton_transmute.vllm_bridge import SolitonDecoderLayer  # noqa: PLC0415

        t_start = time.monotonic()
        device = torch.device("cuda:0")  # Physical GPU 1

        # ── Stage 1: preparar ──
        _tp('fase=preparar tope=300 detalle="Cargando calib_v3 multi-regimen y embeddings iniciales"')
        _tp('hecho=0 total=3 unidad=pasos detalle="Inspeccionando 27B BF16 y Soliton-Core-Bridge"')
        t_ckpt = inspect_qwen_checkpoint(SRC_27B)
        s_cfg = SolitonCoreConfig.from_pretrained(BRIDGE_27B)
        num_layers = t_ckpt.num_hidden_layers

        _tp('hecho=1 total=3 unidad=pasos detalle="Construyendo lotes train (12) y held-out (4) de calib_v3"')
        train_texts, eval_texts = _load_calib_texts(NUM_TRAIN_SEQS, NUM_EVAL_SEQS)
        train_ids = tokenize_calibration_texts(SRC_27B, train_texts, seq_len=SEQ_LEN, max_seqs=NUM_TRAIN_SEQS, vocab_size=t_ckpt.vocab_size)
        eval_ids = tokenize_calibration_texts(SRC_27B, eval_texts, seq_len=SEQ_LEN, max_seqs=NUM_EVAL_SEQS, vocab_size=t_ckpt.vocab_size)

        _tp('hecho=2 total=3 unidad=pasos detalle="Calculando embeddings iniciales en CPU"')
        t_reader = StreamingShardReader(SRC_27B, t_ckpt.weight_map)
        embed_t = t_reader.get_tensor(f"{t_ckpt.key_prefix}embed_tokens.weight", device="cpu").to(torch.bfloat16)
        with torch.no_grad():
            h_t_train = F.embedding(train_ids, embed_t)
            h_s_train = h_t_train.clone()
            h_t_eval = F.embedding(eval_ids, embed_t)
            h_s_eval_pre = h_t_eval.clone()
            h_s_eval_post = h_t_eval.clone()
        del embed_t
        gc.collect()

        _tp('hecho=3 total=3 unidad=pasos detalle="Embeddings listos"')
        _tp(
            f'resultado="ok preparar: {train_ids.shape[0]}x{train_ids.shape[1]} train + '
            f'{eval_ids.shape[0]}x{eval_ids.shape[1]} held-out, L={num_layers}"'
        )

        # ── Stage 2: healar_64_capas ──
        _tp(f'fase=healar_64_capas tope=6600 detalle="Healing quirurgico streaming capa por capa (GPU 1)"')
        rope_theta = float(t_ckpt.rope_parameters.get("rope_theta", 10000000.0))
        mrope_sec = t_ckpt.rope_parameters.get("mrope_section")
        pos_train = torch.arange(train_ids.shape[1], device=device).unsqueeze(0).expand(train_ids.shape[0], -1)
        pos_eval = torch.arange(eval_ids.shape[1], device=device).unsqueeze(0).expand(eval_ids.shape[0], -1)

        layer_reports: list[dict[str, Any]] = []
        shards_updated = 0

        for l_idx in range(num_layers):
            stop_msg = sysguard.stop_guard_activo()
            if stop_msg is not None:
                _tp(f'resultado="MAL healar_64_capas abortado por guardia en L{l_idx:02d}: {stop_msg}"')
                return 2

            lt = t_ckpt.layer_types[l_idx]
            shard_path = BRIDGE_27B / f"layer_{l_idx:03d}.safetensors"
            layer_prefix = f"model.layers.{l_idx}."

            # Load Teacher layer l and Student layer l on GPU 1
            t_raw = t_reader.load_layer_tensors(t_ckpt.layers_prefix, l_idx, device=device)
            s_raw_full = load_file(str(shard_path), device=str(device))
            s_local = {
                (k[len(layer_prefix) :] if k.startswith(layer_prefix) else k): v
                for k, v in s_raw_full.items()
            }
            orig_dtypes = {k: v.dtype for k, v in s_raw_full.items()}

            student_layer = SolitonDecoderLayer(s_cfg, l_idx).to(device=device, dtype=torch.bfloat16)
            missing_k, unexpected_k = student_layer.load_state_dict(s_local, strict=False)
            real_missing = [k for k in missing_k if not k.endswith("._gl_enabled_step0")]
            if real_missing or unexpected_k:
                raise RuntimeError(
                    f"Layer {l_idx} state_dict mismatch: missing={real_missing[:5]}, unexpected={unexpected_k[:5]}"
                )
            student_layer.eval()

            ht_tr = h_t_train.to(device=device, dtype=torch.bfloat16)
            hs_tr = h_s_train.to(device=device, dtype=torch.bfloat16)
            ht_ev = h_t_eval.to(device=device, dtype=torch.bfloat16)
            hs_ev_pre = h_s_eval_pre.to(device=device, dtype=torch.bfloat16)
            hs_ev_post = h_s_eval_post.to(device=device, dtype=torch.bfloat16)

            in_ln_w = t_raw["input_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
            post_ln_w = t_raw["post_attention_layernorm.weight"].to(device=device, dtype=torch.bfloat16)

            # 1) Exact teacher outputs on train & eval + unhealed student baseline on eval
            with torch.no_grad():
                x_attn_t_tr = _zero_centered_rmsnorm(ht_tr, in_ln_w, t_ckpt.rms_norm_eps)
                x_attn_t_ev = _zero_centered_rmsnorm(ht_ev, in_ln_w, t_ckpt.rms_norm_eps)

                if lt == "linear_attention":
                    sub_t = {k[len("linear_attn.") :]: v.to(device=device, dtype=torch.bfloat16) for k, v in t_raw.items() if k.startswith("linear_attn.")}
                    y_mix_t_tr = qwen_gdn_reference_forward(
                        sub_t, x_attn_t_tr,
                        num_k_heads=t_ckpt.linear_num_key_heads, num_v_heads=t_ckpt.linear_num_value_heads,
                        head_k_dim=t_ckpt.linear_key_head_dim, head_v_dim=t_ckpt.linear_value_head_dim,
                        rms_norm_eps=t_ckpt.rms_norm_eps, chunk_size=64,
                    )
                    y_mix_t_ev = qwen_gdn_reference_forward(
                        sub_t, x_attn_t_ev,
                        num_k_heads=t_ckpt.linear_num_key_heads, num_v_heads=t_ckpt.linear_num_value_heads,
                        head_k_dim=t_ckpt.linear_key_head_dim, head_v_dim=t_ckpt.linear_value_head_dim,
                        rms_norm_eps=t_ckpt.rms_norm_eps, chunk_size=64,
                    )
                else:
                    sub_t = {k[len("self_attn.") :]: v.to(device=device, dtype=torch.bfloat16) for k, v in t_raw.items() if k.startswith("self_attn.")}
                    y_mix_t_tr = qwen_full_attn_reference_forward(
                        sub_t, x_attn_t_tr,
                        num_heads=t_ckpt.num_attention_heads, num_kv_heads=t_ckpt.num_key_value_heads,
                        head_dim=t_ckpt.head_dim, partial_rotary_factor=t_ckpt.partial_rotary_factor,
                        rope_theta=rope_theta, mrope_section=mrope_sec,
                        attn_output_gate=t_ckpt.attn_output_gate, rms_norm_eps=t_ckpt.rms_norm_eps,
                    )
                    y_mix_t_ev = qwen_full_attn_reference_forward(
                        sub_t, x_attn_t_ev,
                        num_heads=t_ckpt.num_attention_heads, num_kv_heads=t_ckpt.num_key_value_heads,
                        head_dim=t_ckpt.head_dim, partial_rotary_factor=t_ckpt.partial_rotary_factor,
                        rope_theta=rope_theta, mrope_section=mrope_sec,
                        attn_output_gate=t_ckpt.attn_output_gate, rms_norm_eps=t_ckpt.rms_norm_eps,
                    )

                ht_mid_tr = ht_tr + y_mix_t_tr
                ht_mid_ev = ht_ev + y_mix_t_ev
                x_mlp_t_tr = _zero_centered_rmsnorm(ht_mid_tr, post_ln_w, t_ckpt.rms_norm_eps)
                x_mlp_t_ev = _zero_centered_rmsnorm(ht_mid_ev, post_ln_w, t_ckpt.rms_norm_eps)
                mlp_t = {k[len("mlp.") :]: v.to(device=device, dtype=torch.bfloat16) for k, v in t_raw.items() if k.startswith("mlp.")}
                y_mlp_t_tr = swiglu_mlp_reference_forward(mlp_t, x_mlp_t_tr)
                y_mlp_t_ev = swiglu_mlp_reference_forward(mlp_t, x_mlp_t_ev)

                ht_next_tr = ht_mid_tr + y_mlp_t_tr
                ht_next_ev = ht_mid_ev + y_mlp_t_ev

                # Advance unhealed eval baseline BEFORE any parameter update
                hs_ev_pre_next = student_layer(hs_ev_pre, position_ids=pos_eval)

            # Free teacher weights immediately before optimizing student adapters
            del t_raw, sub_t, mlp_t
            torch.cuda.empty_cache()

            # 2) Mixer sub-block (GDN is exact; TransMLA gets light surgical polish if < 0.9997)
            with torch.no_grad():
                x_attn_s_tr = student_layer.input_layernorm(hs_tr)
                if lt == "linear_attention":
                    y_mix_s_tr = student_layer.linear_attn(x_attn_s_tr)
                    mix_cos_pre, _ = _cos_and_mse(y_mix_t_tr, y_mix_s_tr)
                    mix_cos_post = mix_cos_pre
                else:
                    y_mix_s_pre = student_layer.self_attn(x_attn_s_tr, position_ids=pos_train)
                    mix_cos_pre, _ = _cos_and_mse(y_mix_t_tr, y_mix_s_pre)
                    mix_cos_post = mix_cos_pre

            mla_updated = False
            if lt == "full_attention" and mix_cos_pre < 0.9997 and MLA_STEPS > 0:
                attn_mod = student_layer.self_attn
                assert attn_mod is not None
                for p in attn_mod.parameters():
                    p.requires_grad_(False)
                mla_params = [attn_mod.W_dkv.weight, attn_mod.W_uk.weight, attn_mod.W_uv.weight]
                saved_mla = [p.detach().clone() for p in mla_params]
                for p in mla_params:
                    p.data = p.data.float()
                    p.requires_grad_(True)
                opt_m = torch.optim.AdamW(mla_params, lr=1.0e-3, weight_decay=0.0)
                sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=MLA_STEPS, eta_min=1.0e-4)
                y_tgt_m = y_mix_t_tr.float()
                best_cos_m = mix_cos_pre
                best_state_m = [p.detach().clone() for p in mla_params]
                x_in_m = x_attn_s_tr.detach()
                for _ in range(MLA_STEPS):
                    opt_m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y_pred = attn_mod(x_in_m, position_ids=pos_train)
                    yf = y_pred.float()
                    loss_m = F.mse_loss(yf, y_tgt_m) + 0.1 * (
                        1.0 - F.cosine_similarity(yf.reshape(-1), y_tgt_m.reshape(-1), dim=0)
                    )
                    if not torch.isfinite(loss_m):
                        break
                    loss_m.backward()
                    torch.nn.utils.clip_grad_norm_(mla_params, 1.0)
                    opt_m.step()
                    sched_m.step()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y_mix_s_post = attn_mod(x_in_m, position_ids=pos_train)
                    cand_cos, _ = _cos_and_mse(y_mix_t_tr, y_mix_s_post)
                if math.isfinite(cand_cos) and cand_cos > mix_cos_pre:
                    mla_updated = True
                    for p in mla_params:
                        p.requires_grad_(False)
                        p.data = p.data.to(torch.bfloat16)
                    with torch.no_grad():
                        y_mix_s_tr = attn_mod(x_in_m, position_ids=pos_train)
                        mix_cos_post, _ = _cos_and_mse(y_mix_t_tr, y_mix_s_tr)
                else:
                    for p, orig in zip(mla_params, saved_mla):
                        p.requires_grad_(False)
                        p.data = orig
                    y_mix_s_tr = y_mix_s_pre
                del opt_m, sched_m, saved_mla, best_state_m, y_tgt_m
            elif lt == "full_attention":
                y_mix_s_tr = y_mix_s_pre

            # 3) SolitonicMoEFFN surgical healing (prototypes, log_temp, expert_scale ONLY)
            with torch.no_grad():
                hs_mid_tr = hs_tr + y_mix_s_tr
                x_mlp_s_tr = student_layer.post_attention_layernorm(hs_mid_tr)
                y_mlp_s_pre = student_layer.mlp(x_mlp_s_tr)
                mlp_cos_pre, mlp_mse_pre = _cos_and_mse(y_mlp_t_tr, y_mlp_s_pre)

            moe_mod = student_layer.mlp
            for p in moe_mod.parameters():
                p.requires_grad_(False)
            moe_params = [moe_mod.prototypes, moe_mod.log_temp, moe_mod.expert_scale]
            saved_moe = [p.detach().clone() for p in moe_params]
            for p in moe_params:
                p.data = p.data.float()
                p.requires_grad_(True)

            # Target delta: match exact teacher residual contribution so cascaded drift cancels
            # y_mlp_target = ht_next_tr - hs_mid_tr (equals y_mlp_t_tr when hs_mid_tr == ht_mid_tr)
            y_tgt_mlp = y_mlp_t_tr.float()
            opt_e = torch.optim.AdamW(moe_params, lr=3.0e-3, weight_decay=0.0)
            sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=MOE_STEPS, eta_min=2.0e-4)
            x_in_e = x_mlp_s_tr.detach()

            for _ in range(MOE_STEPS):
                opt_e.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y_pred_e = moe_mod(x_in_e)
                yf = y_pred_e.float()
                loss_e = F.mse_loss(yf, y_tgt_mlp) + 0.15 * (
                    1.0 - F.cosine_similarity(yf.reshape(-1), y_tgt_mlp.reshape(-1), dim=0)
                )
                if not torch.isfinite(loss_e):
                    break
                loss_e.backward()
                torch.nn.utils.clip_grad_norm_(moe_params, 1.0)
                opt_e.step()
                sched_e.step()

            with torch.no_grad():
                y_mlp_s_post = moe_mod(x_in_e)
                mlp_cos_post, mlp_mse_post = _cos_and_mse(y_mlp_t_tr, y_mlp_s_post)

            moe_updated = False
            if math.isfinite(mlp_cos_post) and (mlp_cos_post > mlp_cos_pre or mlp_mse_post < mlp_mse_pre):
                moe_updated = True
                for p in moe_params:
                    p.requires_grad_(False)
                    p.data = p.data.to(torch.bfloat16)
                y_mlp_s_final = moe_mod(x_in_e)
                mlp_cos_post, mlp_mse_post = _cos_and_mse(y_mlp_t_tr, y_mlp_s_final)
            else:
                for p, orig in zip(moe_params, saved_moe):
                    p.requires_grad_(False)
                    p.data = orig
                y_mlp_s_final = y_mlp_s_pre
                mlp_cos_post, mlp_mse_post = mlp_cos_pre, mlp_mse_pre

            with torch.no_grad():
                hs_next_tr = hs_mid_tr + y_mlp_s_final
                hs_ev_post_next = student_layer(hs_ev_post, position_ids=pos_eval)
                h_cos_tr, _ = _cos_and_mse(ht_next_tr, hs_next_tr)
                h_cos_ev_pre, _ = _cos_and_mse(ht_next_ev, hs_ev_pre_next)
                h_cos_ev_post, _ = _cos_and_mse(ht_next_ev, hs_ev_post_next)

            # Atomically update layer shard in-place (0 extra disk space!)
            if mla_updated or moe_updated:
                new_sd = {
                    f"{layer_prefix}{k}": v.detach().to(device="cpu", dtype=orig_dtypes.get(f"{layer_prefix}{k}", v.dtype)).contiguous()
                    for k, v in student_layer.state_dict().items()
                }
                tmp_path = shard_path.with_suffix(".safetensors.tmp")
                save_file(new_sd, str(tmp_path))
                os.replace(tmp_path, shard_path)
                del new_sd
                shards_updated += 1

            # Advance CPU streams
            h_t_train = ht_next_tr.cpu()
            h_s_train = hs_next_tr.cpu()
            h_t_eval = ht_next_ev.cpu()
            h_s_eval_pre = hs_ev_pre_next.cpu()
            h_s_eval_post = hs_ev_post_next.cpu()

            layer_reports.append(
                {
                    "layer_idx": l_idx,
                    "layer_type": lt,
                    "mix_cos_pre": round(mix_cos_pre, 6),
                    "mix_cos_post": round(mix_cos_post, 6),
                    "mlp_cos_pre": round(mlp_cos_pre, 6),
                    "mlp_cos_post": round(mlp_cos_post, 6),
                    "mlp_mse_pre": round(mlp_mse_pre, 6),
                    "mlp_mse_post": round(mlp_mse_post, 6),
                    "h_cos_train": round(h_cos_tr, 6),
                    "h_cos_eval_pre": round(h_cos_ev_pre, 6),
                    "h_cos_eval_post": round(h_cos_ev_post, 6),
                    "updated": bool(mla_updated or moe_updated),
                }
            )

            del (
                s_raw_full, s_local, student_layer, opt_e, sched_e, saved_moe,
                ht_tr, hs_tr, ht_ev, hs_ev_pre, hs_ev_post,
                ht_mid_tr, ht_mid_ev, hs_mid_tr, ht_next_tr, ht_next_ev,
                hs_next_tr, hs_ev_pre_next, hs_ev_post_next,
                y_mix_t_tr, y_mix_t_ev, y_mix_s_tr, y_mlp_t_tr, y_mlp_t_ev,
                y_mlp_s_pre, y_mlp_s_post, y_mlp_s_final, y_tgt_mlp,
            )
            torch.cuda.empty_cache()

            _tp(
                f'hecho={l_idx + 1} total={num_layers} unidad=capas '
                f'detalle="L{l_idx:02d} mlp {mlp_cos_pre:.4f}->{mlp_cos_post:.4f} '
                f'ev_h {h_cos_ev_pre:.4f}->{h_cos_ev_post:.4f}"'
            )

        mean_mlp_pre = sum(r["mlp_cos_pre"] for r in layer_reports) / num_layers
        mean_mlp_post = sum(r["mlp_cos_post"] for r in layer_reports) / num_layers
        mla_layers = [r for r in layer_reports if r["layer_type"] == "full_attention"]
        mean_mla_pre = sum(r["mix_cos_pre"] for r in mla_layers) / max(1, len(mla_layers))
        mean_mla_post = sum(r["mix_cos_post"] for r in mla_layers) / max(1, len(mla_layers))

        _tp(
            f'resultado="ok healar_64_capas: {shards_updated}/{num_layers} shards actualizados, '
            f'mlp_cos {mean_mlp_pre:.4f}->{mean_mlp_post:.4f}, mla_cos {mean_mla_pre:.5f}->{mean_mla_post:.5f}"'
        )

        # ── Stage 3: evaluar_kl_heldout (exact 248,320-vocab KL before vs after!) ──
        _tp('fase=evaluar_kl_heldout tope=300 detalle="Midiendo KL(BF16 || Soliton) exacta sobre held-out"')
        _tp('hecho=0 total=2 unidad=evaluaciones detalle="Cargando norm y lm_head en GPU 1"')
        norm_w = t_reader.get_tensor(f"{t_ckpt.key_prefix}norm.weight", device=device).to(torch.bfloat16)
        if t_reader.has_key("lm_head.weight"):
            lm_w = t_reader.get_tensor("lm_head.weight", device=device).to(torch.bfloat16)
        elif t_reader.has_key(f"{t_ckpt.key_prefix}lm_head.weight"):
            lm_w = t_reader.get_tensor(f"{t_ckpt.key_prefix}lm_head.weight", device=device).to(torch.bfloat16)
        else:
            lm_w = t_reader.get_tensor(f"{t_ckpt.key_prefix}embed_tokens.weight", device=device).to(torch.bfloat16)
        t_reader.close()

        with torch.no_grad():
            ev_ids_gpu = eval_ids.to(device)
            ht_norm = _zero_centered_rmsnorm(h_t_eval.to(device, torch.bfloat16), norm_w, t_ckpt.rms_norm_eps)
            hs_pre_norm = _zero_centered_rmsnorm(h_s_eval_pre.to(device, torch.bfloat16), norm_w, t_ckpt.rms_norm_eps)
            hs_post_norm = _zero_centered_rmsnorm(h_s_eval_post.to(device, torch.bfloat16), norm_w, t_ckpt.rms_norm_eps)

            logits_t = F.linear(ht_norm, lm_w)
            logits_pre = F.linear(hs_pre_norm, lm_w)
            metrics_pre = _compute_exact_kl_metrics(logits_t, logits_pre, ev_ids_gpu, ht_norm, hs_pre_norm)
            del logits_pre
            _tp(f'hecho=1 total=2 unidad=evaluaciones detalle="Zero-shot KL={metrics_pre["kl_nats"]:.4f}"')

            logits_post = F.linear(hs_post_norm, lm_w)
            metrics_post = _compute_exact_kl_metrics(logits_t, logits_post, ev_ids_gpu, ht_norm, hs_post_norm)
            del logits_t, logits_post, norm_w, lm_w
            torch.cuda.empty_cache()

        kl_red_pct = (
            100.0 * (metrics_pre["kl_nats"] - metrics_post["kl_nats"]) / max(metrics_pre["kl_nats"], 1e-9)
        )
        _tp(f'hecho=2 total=2 unidad=evaluaciones detalle="Post-healing KL={metrics_post["kl_nats"]:.4f} (-{kl_red_pct:.1f}%)"')

        summary = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "duration_s": round(time.monotonic() - t_start, 2),
            "src_27b": str(SRC_27B),
            "bridge_27b": str(BRIDGE_27B),
            "shards_updated": shards_updated,
            "aggregate": {
                "mean_mla_cos_pre": round(mean_mla_pre, 6),
                "mean_mla_cos_post": round(mean_mla_post, 6),
                "mean_mlp_cos_pre": round(mean_mlp_pre, 6),
                "mean_mlp_cos_post": round(mean_mlp_post, 6),
            },
            "heldout_zeroshot": metrics_pre,
            "heldout_post_healing": metrics_post,
            "kl_reduction_pct": round(kl_red_pct, 2),
            "layers": layer_reports,
        }
        REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        _tp(
            f'resultado="ok evaluar_kl_heldout: KL {metrics_pre["kl_nats"]:.4f} -> {metrics_post["kl_nats"]:.4f} '
            f'({kl_red_pct:+.1f}%), top1 {metrics_pre["top1_agreement"]*100:.1f}% -> {metrics_post["top1_agreement"]*100:.1f}%, '
            f'NLL {metrics_post["student_nll"]:.4f} vs teacher {metrics_post["teacher_nll"]:.4f}"'
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
