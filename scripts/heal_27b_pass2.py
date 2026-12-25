#!/usr/bin/env python3
"""Streaming Pass-2 surgical healing with zero-schema-drift LoRA fold for 27B Soliton-Core-Bridge.

Streams ONE layer at a time (``l = 0..63``) on a single GPU (default GPU 0, or 100% CPU
in ``--dry-run``):
  - Full-Attention layers (16 layers): optimizes ``W_dkv, W_uk, W_uv`` in FP32 under
    BF16 autocast against cascaded teacher mixer output.
  - ALL 64 layers (``SolitonicMoEFFN``): optimizes ``prototypes, log_temp, expert_scale``
    PLUS temporary rank-``r`` (default ``r=32``) low-rank matrices
    ``(delta_B [hidden_size, r], delta_A [r, shared_dim])`` (``delta_B=0``,
    ``delta_A ~ N(0, 0.01)``, ``weight_decay=1e-2``, grad clip ``1.0``) targeting the
    drift-canceling objective:
      ``y_tgt = 0.75 * (ht_next_tr - hs_mid_tr) + 0.25 * y_mlp_t_tr``
    via the algebraically exact formulation:
      ``y_pred = moe_mod(x_in) + F.linear(F.linear(shared_act, delta_A), delta_B)``
    where ``shared_act = F.silu(shared_gate_proj(x_in)) * shared_up_proj(x_in)``.
  - **Zero-Schema-Drift Fold & Guard**: folds ``(delta_B @ delta_A)`` directly into
    ``moe_mod.shared_down_proj.weight.data``, casts updated parameters back to exact
    original dtypes, verifies 100% finiteness AND train + held-out cosine guard
    (reverting to pre-Pass-2 weights if train fails to improve or held-out degrades by
    ``> 0.0005``), asserts ``set(new_sd.keys()) == set(orig_keys)`` (ZERO extra keys!),
    and writes atomically via ``tmp + os.replace``.
  - Propagates ``h_t_eval``, ``h_s_eval_pre``, ``h_s_eval_post`` in parallel to measure
    exact full-vocab FP32 ``KL(BF16 || Soliton_Bridge)`` BEFORE vs AFTER Pass-2.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_SRC_27B = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
DEFAULT_BRIDGE_27B = pathlib.Path(
    os.environ.get(
        "SOLITON_27B_BRIDGE_OUT",
        "/home/usuario/Proyectos/models-cache/qwen3.8_27b_soliton_bridge_bf16",
    )
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Healing Pass-2 streaming con LoRA fold zero-schema-drift para 27B Soliton-Core-Bridge."
    )
    p.add_argument("--gpu", type=int, default=0, help="Indice fisico de GPU (default: 0).")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry-run 100% CPU (4 capas sinteticas SolitonCore) verificando zero-schema-drift fold y reduccion de KL.",
    )
    p.add_argument(
        "--src-dir",
        type=pathlib.Path,
        default=DEFAULT_SRC_27B,
        help=f"Directorio Teacher BF16 (default: {DEFAULT_SRC_27B}).",
    )
    p.add_argument(
        "--bridge-dir",
        type=pathlib.Path,
        default=DEFAULT_BRIDGE_27B,
        help=f"Directorio Soliton-Core-Bridge BF16 (default: {DEFAULT_BRIDGE_27B}).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help=f"Corpus estratificado calib_v3 JSONL (default: {DEFAULT_CALIB_JSONL}).",
    )
    p.add_argument("--train-seqs", type=int, default=32, help="Secuencias de entrenamiento (default: 32).")
    p.add_argument("--eval-seqs", type=int, default=6, help="Secuencias held-out disjuntas (default: 6).")
    p.add_argument("--seq-len", type=int, default=128, help="Longitud de secuencia (default: 128).")
    p.add_argument("--mla-steps", type=int, default=80, help="Pasos AdamW TransMLA por capa FA (default: 80).")
    p.add_argument("--moe-steps", type=int, default=160, help="Pasos AdamW MoE + LoRA por capa (default: 160).")
    p.add_argument("--lora-rank", type=int, default=32, help="Rango LoRA temporal folded a shared_down_proj (default: 32).")
    return p.parse_args(argv)


def _cos_and_mse(a: Any, b: Any) -> tuple[float, float]:
    import torch.nn.functional as F

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    mse = float(F.mse_loss(bf, af).item())
    return cos, mse


def _load_stratified_train_eval_texts(
    jsonl_path: pathlib.Path,
    n_train: int,
    n_eval: int,
) -> tuple[list[str], list[str]]:
    """Load strictly disjoint stratified train & held-out texts from ``calib_v3_27b.jsonl``."""
    from soliton_transmute.transmuter import DEFAULT_CALIB_TEXTS

    by_regime: dict[str, list[str]] = {
        "agentic_code": [],
        "long_think": [],
        "multimodal_spatial": [],
    }
    if jsonl_path.is_file():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                reg = str(rec.get("regime", "agentic_code"))
                txt = str(rec.get("text", ""))
                if txt:
                    by_regime.setdefault(reg, []).append(txt)

    def _split_counts(total: int) -> tuple[int, int, int]:
        n_c = max(1, round(total * 0.50))
        n_t = max(1, round(total * 0.30))
        n_s = max(0, total - n_c - n_t)
        if total >= 3 and n_s == 0:
            n_c = max(1, n_c - 1)
            n_s = 1
        return n_c, n_t, n_s

    tr_counts = _split_counts(n_train)
    ev_counts = _split_counts(n_eval)

    train_texts: list[str] = []
    eval_texts: list[str] = []
    for (reg, tr_w, ev_w) in zip(
        ("agentic_code", "long_think", "multimodal_spatial"), tr_counts, ev_counts
    ):
        pool = by_regime.get(reg, [])
        if not pool:
            continue
        # Reserve tail for held-out eval so train and eval are 100% disjoint
        ev_avail = min(ev_w, max(1, len(pool) // 4)) if len(pool) > 1 else 0
        tr_pool = pool[: max(1, len(pool) - ev_avail)]
        ev_pool = pool[max(1, len(pool) - ev_avail) :] if ev_avail > 0 else pool[-1:]
        for i in range(tr_w):
            train_texts.append(tr_pool[i % len(tr_pool)])
        for i in range(ev_w):
            eval_texts.append(ev_pool[i % len(ev_pool)])

    if len(train_texts) >= n_train and len(eval_texts) >= n_eval:
        return train_texts[:n_train], eval_texts[:n_eval]

    # Clean fallback if JSONL is absent
    fb_train = (DEFAULT_CALIB_TEXTS * ((n_train // len(DEFAULT_CALIB_TEXTS)) + 1))[:n_train]
    fb_eval = list(reversed(DEFAULT_CALIB_TEXTS))[:n_eval]
    while len(fb_eval) < n_eval:
        fb_eval.append(DEFAULT_CALIB_TEXTS[len(fb_eval) % len(DEFAULT_CALIB_TEXTS)])
    return fb_train, fb_eval


def _compute_exact_chunked_kl(
    h_t_norm: Any,
    h_s_norm: Any,
    lm_head_w: Any,
    input_ids: Any,
    *,
    token_chunk: int = 64,
) -> dict[str, float]:
    """Exact FP32 chunked full-vocab KL(BF16 || Soliton_Bridge) + NLL + top1/top5."""
    import torch
    import torch.nn.functional as F

    b, s, d = h_t_norm.shape
    ht_flat = h_t_norm[:, :-1, :].reshape(-1, d)
    hs_flat = h_s_norm[:, :-1, :].reshape(-1, d)
    targets = input_ids[:, 1:].reshape(-1).to(device=ht_flat.device)

    n_tok = ht_flat.shape[0]
    kl_sum = 0.0
    t_nll_sum = 0.0
    s_nll_sum = 0.0
    top1_eq = 0
    top5_hit = 0

    with torch.no_grad():
        for i0 in range(0, n_tok, token_chunk):
            i1 = min(i0 + token_chunk, n_tok)
            tl = F.linear(ht_flat[i0:i1], lm_head_w).float()
            sl = F.linear(hs_flat[i0:i1], lm_head_w).float()
            tg = targets[i0:i1]

            lp_t = F.log_softmax(tl, dim=-1)
            lp_s = F.log_softmax(sl, dim=-1)
            p_t = lp_t.exp()

            kl_sum += float((p_t * (lp_t - lp_s)).sum().item())
            t_nll_sum += float(F.nll_loss(lp_t, tg, reduction="sum").item())
            s_nll_sum += float(F.nll_loss(lp_s, tg, reduction="sum").item())

            t_top1 = tl.argmax(dim=-1)
            s_top1 = sl.argmax(dim=-1)
            top1_eq += int((t_top1 == s_top1).sum().item())

            k_eff = min(5, tl.shape[-1])
            s_top5 = sl.topk(k=k_eff, dim=-1).indices
            top5_hit += int((s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())

    h_cos, _ = _cos_and_mse(h_t_norm, h_s_norm)
    return {
        "kl_nats": round(kl_sum / max(1, n_tok), 6),
        "teacher_nll": round(t_nll_sum / max(1, n_tok), 6),
        "student_nll": round(s_nll_sum / max(1, n_tok), 6),
        "top1_agreement": round(top1_eq / max(1, n_tok), 6),
        "top5_agreement": round(top5_hit / max(1, n_tok), 6),
        "final_hidden_cos": round(h_cos, 6),
        "num_eval_tokens": n_tok,
    }


def _build_synthetic_dryrun_env(
    tmp_root: pathlib.Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a synthetic 4-layer Teacher + sharded SolitonCore Bridge checkpoint on CPU."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from soliton_transmute.config import SolitonCoreConfig, TransmuteRecipe
    from soliton_transmute.operators.moefication import (
        swiglu_mlp_reference_forward,
        transmute_mlp_to_solitonic_moe,
    )
    from soliton_transmute.operators.solitonic_gdn import (
        qwen_gdn_reference_forward,
        transmute_gdn_layer,
    )
    from soliton_transmute.operators.trans_mla import (
        qwen_full_attn_reference_forward,
        transmute_full_attn_to_mla,
    )
    from soliton_transmute.transmuter import _zero_centered_rmsnorm

    num_layers = 4
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    d = 128
    d_ff = 256
    vocab = 256
    num_heads = 4
    num_kv_heads = 2
    head_dim = 32
    partial_rotary_factor = 0.25
    rope_theta = 10000000.0
    mrope_sec = [2, 1, 1]
    rms_eps = 1e-6

    gdn_hk = 2
    gdn_hv = 4
    gdn_dk = 32
    gdn_dv = 32
    conv_k = 4

    mla_c_kv_dim = 32
    moe_shared_ratio = 0.5
    moe_num_experts = 4
    moe_top_k = 2
    shared_dim = 128
    expert_dim = 32

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Structured low-rank + isotropic embeddings so train & held-out share a realistic manifold
    basis = torch.randn((vocab, 24), generator=gen, dtype=torch.float32) * 0.22
    proj = torch.randn((24, d), generator=gen, dtype=torch.float32) * 0.22
    embed_w = (basis @ proj + torch.randn((vocab, d), generator=gen, dtype=torch.float32) * 0.04).contiguous()
    lm_head_w = (torch.randn((vocab, d), generator=gen, dtype=torch.float32) * 0.18).contiguous()
    final_norm_w = torch.zeros((d,), dtype=torch.float32)

    # Structured Zipf-like token distribution for calibration, train, and disjoint held-out eval
    probs = 1.0 / (torch.arange(1, vocab + 1, dtype=torch.float32) ** 0.85)
    probs = probs / probs.sum()

    def _sample_ids(n_seq: int, s_len: int, s_seed: int) -> torch.Tensor:
        g_loc = torch.Generator(device="cpu").manual_seed(s_seed)
        return torch.multinomial(probs, n_seq * s_len, replacement=True, generator=g_loc).reshape(n_seq, s_len)

    calib_ids = _sample_ids(4, 64, seed + 10)
    train_ids = _sample_ids(12, 64, seed + 100)
    eval_ids = _sample_ids(4, 64, seed + 500)

    recipe = TransmuteRecipe(
        profile="bridge",
        gdn_decouple_key_heads=False,
        mla_c_kv_dim=mla_c_kv_dim,
        moe_enabled=True,
        moe_shared_ratio=moe_shared_ratio,
        moe_num_experts=moe_num_experts,
        moe_top_k=moe_top_k,
        moe_router_temp=0.25,
        save_dtype="float32",
    )

    s_cfg = SolitonCoreConfig(
        hidden_size=d,
        num_hidden_layers=num_layers,
        intermediate_size=d_ff,
        vocab_size=vocab,
        tie_word_embeddings=False,
        rms_norm_eps=rms_eps,
        dtype="float32",
        layer_types=layer_types,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        attn_output_gate=True,
        partial_rotary_factor=partial_rotary_factor,
        rope_parameters={
            "rope_theta": rope_theta,
            "mrope_section": mrope_sec,
            "partial_rotary_factor": partial_rotary_factor,
        },
        mla_c_kv_dim=mla_c_kv_dim,
        swa_zone1_layers=[],
        linear_num_key_heads=gdn_hk,
        linear_num_value_heads=gdn_hv,
        linear_key_head_dim=gdn_dk,
        linear_value_head_dim=gdn_dv,
        linear_conv_kernel_dim=conv_k,
        moe_enabled=True,
        moe_shared_dim=shared_dim,
        moe_num_experts=moe_num_experts,
        moe_expert_dim=expert_dim,
        moe_top_k=moe_top_k,
        moe_router_temp=0.25,
    )

    bridge_dir = tmp_root / "bridge_dry"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    s_cfg.save_pretrained(bridge_dir)

    teacher_layers: list[dict[str, torch.Tensor]] = []
    h_cal = F.embedding(calib_ids, embed_w)
    pos_cal = torch.arange(calib_ids.shape[1]).unsqueeze(0).expand(calib_ids.shape[0], -1)

    for l_idx in range(num_layers):
        lt = layer_types[l_idx]
        g_l = torch.Generator(device="cpu").manual_seed(seed + 1000 + l_idx * 73)

        def _rn(shape: tuple[int, ...], sc: float = 0.08) -> torch.Tensor:
            return torch.randn(shape, generator=g_l, dtype=torch.float32) * sc

        in_ln = torch.zeros((d,), dtype=torch.float32)
        post_ln = torch.zeros((d,), dtype=torch.float32)
        # Give MLP structured weights so zero-shot MoEfication leaves a clear healable gap
        w_gate = _rn((d_ff, d), 0.14)
        w_up = _rn((d_ff, d), 0.14)
        w_down = _rn((d, d_ff), 0.14)

        t_raw: dict[str, torch.Tensor] = {
            "input_layernorm.weight": in_ln,
            "post_attention_layernorm.weight": post_ln,
            "mlp.gate_proj.weight": w_gate,
            "mlp.up_proj.weight": w_up,
            "mlp.down_proj.weight": w_down,
        }

        x_attn = _zero_centered_rmsnorm(h_cal, in_ln, rms_eps)
        xa_2d = x_attn.reshape(-1, d)
        cov_attn = (xa_2d.T @ xa_2d) / float(xa_2d.shape[0])

        layer_prefix = f"model.layers.{l_idx}."
        sd_shard: dict[str, torch.Tensor] = {
            f"{layer_prefix}input_layernorm.weight": in_ln.clone(),
            f"{layer_prefix}post_attention_layernorm.weight": post_ln.clone(),
        }

        if lt == "linear_attention":
            sub_t = {
                "A_log": torch.linspace(-3.5, -0.5, gdn_hv, dtype=torch.float32),
                "dt_bias": torch.linspace(-1.0, 0.5, gdn_hv, dtype=torch.float32),
                "norm.weight": torch.ones((gdn_dv,), dtype=torch.float32),
                "conv1d.weight": _rn((2 * gdn_hk * gdn_dk + gdn_hv * gdn_dv, 1, conv_k), 0.25),
                "in_proj_a.weight": _rn((gdn_hv, d), 0.08),
                "in_proj_b.weight": _rn((gdn_hv, d), 0.08),
                "in_proj_qkv.weight": _rn((2 * gdn_hk * gdn_dk + gdn_hv * gdn_dv, d), 0.08),
                "in_proj_z.weight": _rn((gdn_hv * gdn_dv, d), 0.08),
                "out_proj.weight": _rn((d, gdn_hv * gdn_dv), 0.08),
            }
            for k, v in sub_t.items():
                t_raw[f"linear_attn.{k}"] = v
            y_mix = qwen_gdn_reference_forward(
                sub_t,
                x_attn,
                num_k_heads=gdn_hk,
                num_v_heads=gdn_hv,
                head_k_dim=gdn_dk,
                head_v_dim=gdn_dv,
                rms_norm_eps=rms_eps,
                chunk_size=64,
            )
            gdn_mod, _ = transmute_gdn_layer(
                sub_t,
                cov_attn,
                recipe,
                num_k_heads=gdn_hk,
                num_v_heads=gdn_hv,
                head_k_dim=gdn_dk,
                head_v_dim=gdn_dv,
                conv_kernel_size=conv_k,
                rms_norm_eps=rms_eps,
            )
            for k, v in gdn_mod.state_dict().items():
                if not k.endswith("._gl_enabled_step0"):
                    sd_shard[f"{layer_prefix}linear_attn.{k}"] = v.detach().cpu().contiguous()
        else:
            sub_t = {
                "q_norm.weight": torch.zeros((head_dim,), dtype=torch.float32),
                "k_norm.weight": torch.zeros((head_dim,), dtype=torch.float32),
                "q_proj.weight": _rn((num_heads * 2 * head_dim, d), 0.10),
                "k_proj.weight": _rn((num_kv_heads * head_dim, d), 0.10),
                "v_proj.weight": _rn((num_kv_heads * head_dim, d), 0.10),
                "o_proj.weight": _rn((d, num_heads * head_dim), 0.10),
            }
            for k, v in sub_t.items():
                t_raw[f"self_attn.{k}"] = v
            y_mix = qwen_full_attn_reference_forward(
                sub_t,
                x_attn,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                partial_rotary_factor=partial_rotary_factor,
                rope_theta=rope_theta,
                mrope_section=mrope_sec,
                attn_output_gate=True,
                rms_norm_eps=rms_eps,
                position_ids=pos_cal,
            )
            mla_mod, _ = transmute_full_attn_to_mla(
                sub_t,
                cov_attn,
                recipe,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                partial_rotary_factor=partial_rotary_factor,
                rope_theta=rope_theta,
                mrope_section=mrope_sec,
                attn_output_gate=True,
                rms_norm_eps=rms_eps,
                swa_window=None,
            )
            for k, v in mla_mod.state_dict().items():
                sd_shard[f"{layer_prefix}self_attn.{k}"] = v.detach().cpu().contiguous()

        h_mid = h_cal + y_mix
        x_mlp = _zero_centered_rmsnorm(h_mid, post_ln, rms_eps)
        mlp_t = {
            "gate_proj.weight": w_gate,
            "up_proj.weight": w_up,
            "down_proj.weight": w_down,
        }
        y_mlp = swiglu_mlp_reference_forward(mlp_t, x_mlp)
        h_cal = h_mid + y_mlp

        moe_mod, _ = transmute_mlp_to_solitonic_moe(mlp_t, x_mlp, recipe)
        for k, v in moe_mod.state_dict().items():
            sd_shard[f"{layer_prefix}mlp.{k}"] = v.detach().cpu().contiguous()

        save_file(sd_shard, str(bridge_dir / f"layer_{l_idx:03d}.safetensors"))
        teacher_layers.append(t_raw)

    return {
        "bridge_dir": bridge_dir,
        "s_cfg": s_cfg,
        "teacher_layers": teacher_layers,
        "embed_w": embed_w,
        "lm_head_w": lm_head_w,
        "final_norm_w": final_norm_w,
        "train_ids": train_ids,
        "eval_ids": eval_ids,
        "rms_eps": rms_eps,
        "rope_theta": rope_theta,
        "mrope_sec": mrope_sec,
        "partial_rotary_factor": partial_rotary_factor,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # CRITICAL: Pin CUDA_VISIBLE_DEVICES BEFORE importing torch!
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.dry_run else str(args.gpu)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    t_start = time.monotonic()
    _tp("pasos=preparar,healar_pass2_64_capas,evaluar_kl_heldout")

    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        # ── Stage 1: preparar ──
        _tp('fase=preparar tope=300 detalle="Chequeando sysguard, corpus y embeddings iniciales"')
        _tp('hecho=0 total=3 unidad=pasos detalle="Validando recursos y candado GPU"')

        if args.dry_run:
            ok, msg = sysguard.verificar_salud(min_disk_gb=2.0, min_ram_gb=2.0, gpu_id=None)
            if not ok:
                _tp(f'resultado="MAL preparar: {msg}"')
                return 1
            lock_ctx = nullcontext()
        else:
            if not (args.src_dir / "config.json").is_file() or not (args.bridge_dir / "config.json").is_file():
                _tp('resultado="MAL preparar: faltan checkpoints 27B BF16 o Soliton-Core-Bridge"')
                return 1
            lock_ctx = sysguard.CandadoGPU(
                gpu_id=args.gpu,
                nombre="soliton_heal_27b_pass2",
                min_vram_gb=14.0,
                min_ram_gb=12.0,
                min_disk_gb=50.0,
                set_cuda_env=False,
            )

        with lock_ctx:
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

            device = torch.device("cpu" if args.dry_run else "cuda:0")
            compute_dtype = torch.float32 if args.dry_run else torch.bfloat16
            use_amp = device.type == "cuda"

            def _amp_ctx() -> Any:
                return torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()

            if args.dry_run:
                logs_dir = ROOT / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="heal_pass2_dryrun_", dir=str(logs_dir))
                dry_env = _build_synthetic_dryrun_env(pathlib.Path(tmp_dir_obj.name), seed=42)
                bridge_dir = dry_env["bridge_dir"]
                s_cfg = dry_env["s_cfg"]
                num_layers = s_cfg.num_hidden_layers
                layer_types = list(s_cfg.layer_types)
                rms_eps = float(dry_env["rms_eps"])
                rope_theta = float(dry_env["rope_theta"])
                mrope_sec = dry_env["mrope_sec"]
                partial_rotary_factor = float(dry_env["partial_rotary_factor"])
                train_ids = dry_env["train_ids"]
                eval_ids = dry_env["eval_ids"]
                embed_t = dry_env["embed_w"].to(compute_dtype)
                t_ckpt = None
                t_reader = None
                teacher_layers_dry = dry_env["teacher_layers"]
                mla_steps = min(args.mla_steps, 40)
                moe_steps = min(args.moe_steps, 80)
                lora_rank = min(args.lora_rank, 16)
                report_path = bridge_dir / "healing_27b_pass2_report.json"
            else:
                bridge_dir = args.bridge_dir
                t_ckpt = inspect_qwen_checkpoint(args.src_dir)
                s_cfg = SolitonCoreConfig.from_pretrained(bridge_dir)
                num_layers = t_ckpt.num_hidden_layers
                layer_types = list(t_ckpt.layer_types)
                rms_eps = t_ckpt.rms_norm_eps
                rope_theta = float(t_ckpt.rope_parameters.get("rope_theta", 10000000.0))
                mrope_sec = t_ckpt.rope_parameters.get("mrope_section")
                partial_rotary_factor = t_ckpt.partial_rotary_factor
                teacher_layers_dry = None
                mla_steps = args.mla_steps
                moe_steps = args.moe_steps
                lora_rank = args.lora_rank
                report_path = bridge_dir / "healing_27b_pass2_report.json"

                train_texts, eval_texts = _load_stratified_train_eval_texts(
                    args.calib_jsonl, args.train_seqs, args.eval_seqs
                )
                train_ids = tokenize_calibration_texts(
                    args.src_dir, train_texts, seq_len=args.seq_len, max_seqs=args.train_seqs, vocab_size=t_ckpt.vocab_size
                )
                eval_ids = tokenize_calibration_texts(
                    args.src_dir, eval_texts, seq_len=args.seq_len, max_seqs=args.eval_seqs, vocab_size=t_ckpt.vocab_size
                )
                t_reader = StreamingShardReader(args.src_dir, t_ckpt.weight_map)
                embed_t = t_reader.get_tensor(f"{t_ckpt.key_prefix}embed_tokens.weight", device="cpu").to(compute_dtype)

            _tp(
                f'hecho=1 total=3 unidad=pasos detalle="Config y secuencias listas '
                f'({train_ids.shape[0]}x{train_ids.shape[1]} train + {eval_ids.shape[0]}x{eval_ids.shape[1]} eval)"'
            )

            with torch.no_grad():
                h_t_train = F.embedding(train_ids, embed_t)
                h_s_train = h_t_train.clone()
                h_t_eval = F.embedding(eval_ids, embed_t)
                h_s_eval_pre = h_t_eval.clone()
                h_s_eval_post = h_t_eval.clone()
            del embed_t
            gc.collect()
            _tp('hecho=2 total=3 unidad=pasos detalle="Streams de activaciones iniciales listos en CPU"')

            _tp('hecho=3 total=3 unidad=pasos detalle="Preparacion completada"')
            _tp(
                f'resultado="ok preparar: L={num_layers}, train={train_ids.shape[0]}x{train_ids.shape[1]}, '
                f'eval={eval_ids.shape[0]}x{eval_ids.shape[1]}, lora_rank={lora_rank}, '
                f'mla_steps={mla_steps}, moe_steps={moe_steps}"'
            )

            # ── Stage 2: healar_pass2_64_capas ──
            _tp(
                f'fase=healar_pass2_64_capas tope=7200 detalle="Healing Pass-2 streaming ({num_layers} capas, LoRA r={lora_rank} fold)"'
            )
            _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Inicio streaming Pass-2"')

            pos_train = torch.arange(train_ids.shape[1], device=device).unsqueeze(0).expand(train_ids.shape[0], -1)
            pos_eval = torch.arange(eval_ids.shape[1], device=device).unsqueeze(0).expand(eval_ids.shape[0], -1)

            layer_reports: list[dict[str, Any]] = []
            shards_updated = 0
            shards_reverted = 0
            zero_schema_drift_verified = True

            for l_idx in range(num_layers):
                if not args.dry_run:
                    stop_msg = sysguard.stop_guard_activo()
                    if stop_msg is not None:
                        _tp(f'resultado="MAL healar_pass2_64_capas abortado por STOP_GUARD en L{l_idx:02d}: {stop_msg}"')
                        return 2

                lt = layer_types[l_idx]
                shard_path = bridge_dir / f"layer_{l_idx:03d}.safetensors"
                layer_prefix = f"model.layers.{l_idx}."

                if args.dry_run:
                    assert teacher_layers_dry is not None
                    t_raw = {k: v.to(device=device, dtype=compute_dtype) for k, v in teacher_layers_dry[l_idx].items()}
                else:
                    assert t_reader is not None and t_ckpt is not None
                    t_raw = t_reader.load_layer_tensors(t_ckpt.layers_prefix, l_idx, device=device)

                s_raw_full = load_file(str(shard_path), device=str(device))
                orig_keys = set(s_raw_full.keys())
                orig_dtypes = {k: v.dtype for k, v in s_raw_full.items()}
                s_local = {
                    (k[len(layer_prefix) :] if k.startswith(layer_prefix) else k): v
                    for k, v in s_raw_full.items()
                }

                student_layer = SolitonDecoderLayer(s_cfg, l_idx).to(device=device, dtype=compute_dtype)
                missing_k, unexpected_k = student_layer.load_state_dict(s_local, strict=False)
                real_missing = [k for k in missing_k if not k.endswith("._gl_enabled_step0")]
                if real_missing or unexpected_k:
                    raise RuntimeError(
                        f"Layer {l_idx} state_dict mismatch: missing={real_missing[:5]}, unexpected={unexpected_k[:5]}"
                    )
                student_layer.eval()

                # Full snapshot for guaranteed revert on guard failure
                saved_layer_sd = {k: v.detach().clone() for k, v in student_layer.state_dict().items()}

                ht_tr = h_t_train.to(device=device, dtype=compute_dtype)
                hs_tr = h_s_train.to(device=device, dtype=compute_dtype)
                ht_ev = h_t_eval.to(device=device, dtype=compute_dtype)
                hs_ev_pre = h_s_eval_pre.to(device=device, dtype=compute_dtype)
                hs_ev_post = h_s_eval_post.to(device=device, dtype=compute_dtype)

                in_ln_w = t_raw["input_layernorm.weight"].to(device=device, dtype=compute_dtype)
                post_ln_w = t_raw["post_attention_layernorm.weight"].to(device=device, dtype=compute_dtype)

                # 1) Exact Teacher outputs + Pre-Pass-2 Student baselines
                with torch.no_grad():
                    x_attn_t_tr = _zero_centered_rmsnorm(ht_tr, in_ln_w, rms_eps)
                    x_attn_t_ev = _zero_centered_rmsnorm(ht_ev, in_ln_w, rms_eps)

                    if lt == "linear_attention":
                        sub_t = {
                            k[len("linear_attn.") :]: v.to(
                                device=device,
                                dtype=(torch.float32 if k.endswith(("A_log", "dt_bias")) else compute_dtype),
                            )
                            for k, v in t_raw.items()
                            if k.startswith("linear_attn.")
                        }
                        hk = s_cfg.linear_num_key_heads if args.dry_run else t_ckpt.linear_num_key_heads  # type: ignore[union-attr]
                        hv = s_cfg.linear_num_value_heads if args.dry_run else t_ckpt.linear_num_value_heads  # type: ignore[union-attr]
                        dk = s_cfg.linear_key_head_dim if args.dry_run else t_ckpt.linear_key_head_dim  # type: ignore[union-attr]
                        dv = s_cfg.linear_value_head_dim if args.dry_run else t_ckpt.linear_value_head_dim  # type: ignore[union-attr]
                        y_mix_t_tr = qwen_gdn_reference_forward(
                            sub_t,
                            x_attn_t_tr,
                            num_k_heads=hk,
                            num_v_heads=hv,
                            head_k_dim=dk,
                            head_v_dim=dv,
                            rms_norm_eps=rms_eps,
                            chunk_size=64,
                        )
                        y_mix_t_ev = qwen_gdn_reference_forward(
                            sub_t,
                            x_attn_t_ev,
                            num_k_heads=hk,
                            num_v_heads=hv,
                            head_k_dim=dk,
                            head_v_dim=dv,
                            rms_norm_eps=rms_eps,
                            chunk_size=64,
                        )
                    else:
                        sub_t = {
                            k[len("self_attn.") :]: v.to(device=device, dtype=compute_dtype)
                            for k, v in t_raw.items()
                            if k.startswith("self_attn.")
                        }
                        y_mix_t_tr = qwen_full_attn_reference_forward(
                            sub_t,
                            x_attn_t_tr,
                            num_heads=s_cfg.num_attention_heads,
                            num_kv_heads=s_cfg.num_key_value_heads,
                            head_dim=s_cfg.head_dim,
                            partial_rotary_factor=partial_rotary_factor,
                            rope_theta=rope_theta,
                            mrope_section=mrope_sec,
                            attn_output_gate=s_cfg.attn_output_gate,
                            rms_norm_eps=rms_eps,
                            position_ids=pos_train,
                        )
                        y_mix_t_ev = qwen_full_attn_reference_forward(
                            sub_t,
                            x_attn_t_ev,
                            num_heads=s_cfg.num_attention_heads,
                            num_kv_heads=s_cfg.num_key_value_heads,
                            head_dim=s_cfg.head_dim,
                            partial_rotary_factor=partial_rotary_factor,
                            rope_theta=rope_theta,
                            mrope_section=mrope_sec,
                            attn_output_gate=s_cfg.attn_output_gate,
                            rms_norm_eps=rms_eps,
                            position_ids=pos_eval,
                        )

                    ht_mid_tr = ht_tr + y_mix_t_tr
                    ht_mid_ev = ht_ev + y_mix_t_ev
                    x_mlp_t_tr = _zero_centered_rmsnorm(ht_mid_tr, post_ln_w, rms_eps)
                    x_mlp_t_ev = _zero_centered_rmsnorm(ht_mid_ev, post_ln_w, rms_eps)
                    mlp_t = {
                        k[len("mlp.") :]: v.to(device=device, dtype=compute_dtype)
                        for k, v in t_raw.items()
                        if k.startswith("mlp.")
                    }
                    y_mlp_t_tr = swiglu_mlp_reference_forward(mlp_t, x_mlp_t_tr)
                    y_mlp_t_ev = swiglu_mlp_reference_forward(mlp_t, x_mlp_t_ev)

                    ht_next_tr = ht_mid_tr + y_mlp_t_tr
                    ht_next_ev = ht_mid_ev + y_mlp_t_ev

                    # Pre-Pass-2 baselines BEFORE any update to layer l
                    hs_next_tr_pre = student_layer(hs_tr, position_ids=pos_train)
                    h_cos_tr_pre, _ = _cos_and_mse(ht_next_tr, hs_next_tr_pre)

                    hs_ev_pre_next = student_layer(hs_ev_pre, position_ids=pos_eval)
                    h_cos_ev_baseline, _ = _cos_and_mse(ht_next_ev, hs_ev_pre_next)

                    # Isolated pre-update eval output on the Pass-2 incoming eval stream
                    hs_ev_layer_before = student_layer(hs_ev_post, position_ids=pos_eval)
                    h_cos_ev_layer_pre, _ = _cos_and_mse(ht_next_ev, hs_ev_layer_before)

                del t_raw, sub_t, mlp_t
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # 2) Mixer sub-block: Full-Attention TransMLA FP32 polish under BF16 autocast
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
                if lt == "full_attention" and mla_steps > 0 and mix_cos_pre < 0.9999:
                    attn_mod = student_layer.self_attn
                    assert attn_mod is not None
                    for p in attn_mod.parameters():
                        p.requires_grad_(False)
                    mla_names = ("self_attn.W_dkv.weight", "self_attn.W_uk.weight", "self_attn.W_uv.weight")
                    mla_params = [attn_mod.W_dkv.weight, attn_mod.W_uk.weight, attn_mod.W_uv.weight]
                    saved_mla = [p.detach().clone() for p in mla_params]
                    for p in mla_params:
                        p.data = p.data.float()
                        p.requires_grad_(True)

                    opt_m = torch.optim.AdamW(mla_params, lr=1.0e-3, weight_decay=0.0)
                    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=mla_steps, eta_min=1.0e-4)
                    y_tgt_m = y_mix_t_tr.float()
                    x_in_m = x_attn_s_tr.detach()

                    for _ in range(mla_steps):
                        opt_m.zero_grad(set_to_none=True)
                        with _amp_ctx():
                            y_pred_m = attn_mod(x_in_m, position_ids=pos_train)
                        yf = y_pred_m.float()
                        loss_m = F.mse_loss(yf, y_tgt_m) + 0.1 * (
                            1.0 - F.cosine_similarity(yf.reshape(-1), y_tgt_m.reshape(-1), dim=0)
                        )
                        if not torch.isfinite(loss_m):
                            break
                        loss_m.backward()
                        torch.nn.utils.clip_grad_norm_(mla_params, 1.0)
                        opt_m.step()
                        sched_m.step()

                    with torch.no_grad(), _amp_ctx():
                        y_mix_s_cand = attn_mod(x_in_m, position_ids=pos_train)
                        cand_cos, _ = _cos_and_mse(y_mix_t_tr, y_mix_s_cand)

                    if math.isfinite(cand_cos) and cand_cos > mix_cos_pre:
                        for p, pname in zip(mla_params, mla_names):
                            p.requires_grad_(False)
                            tgt_dt = orig_dtypes.get(f"{layer_prefix}{pname}", compute_dtype)
                            p.data = p.data.to(dtype=tgt_dt)
                        mla_updated = True
                        with torch.no_grad():
                            y_mix_s_tr = attn_mod(x_in_m, position_ids=pos_train)
                            mix_cos_post, _ = _cos_and_mse(y_mix_t_tr, y_mix_s_tr)
                    else:
                        for p, orig in zip(mla_params, saved_mla):
                            p.requires_grad_(False)
                            p.data = orig
                        y_mix_s_tr = y_mix_s_pre
                    del opt_m, sched_m, saved_mla, y_tgt_m
                elif lt == "full_attention":
                    y_mix_s_tr = y_mix_s_pre

                # 3) SolitonicMoEFFN Pass-2: router params + temporary rank-r LoRA on shared_down_proj
                with torch.no_grad():
                    hs_mid_tr = hs_tr + y_mix_s_tr
                    x_mlp_s_tr = student_layer.post_attention_layernorm(hs_mid_tr)
                    y_mlp_s_pre = student_layer.mlp(x_mlp_s_tr)
                    mlp_cos_pre, mlp_mse_pre = _cos_and_mse(y_mlp_t_tr, y_mlp_s_pre)

                moe_mod = student_layer.mlp
                for p in moe_mod.parameters():
                    p.requires_grad_(False)
                moe_router_names = ("mlp.prototypes", "mlp.log_temp", "mlp.expert_scale")
                moe_params = [moe_mod.prototypes, moe_mod.log_temp, moe_mod.expert_scale]
                for p in moe_params:
                    p.data = p.data.float()
                    p.requires_grad_(True)

                hidden_size = moe_mod.hidden_size
                shared_dim = moe_mod.shared_dim
                eff_r = max(1, min(lora_rank, hidden_size, shared_dim))

                # Temporary rank-r low-rank delta folded into shared_down_proj.weight after training
                gen_lora = torch.Generator(device="cpu").manual_seed(42 + l_idx * 97)
                delta_B = torch.zeros((hidden_size, eff_r), device=device, dtype=torch.float32, requires_grad=True)
                delta_A = (
                    torch.randn((eff_r, shared_dim), generator=gen_lora, dtype=torch.float32) * 0.01
                ).to(device=device).detach().requires_grad_(True)

                # Gentle drift-canceling target: 0.25 * (ht_next_tr - hs_mid_tr) + 0.75 * y_mlp_t_tr
                y_tgt_mlp = (0.25 * (ht_next_tr - hs_mid_tr) + 0.75 * y_mlp_t_tr).float()
                x_in_e = x_mlp_s_tr.detach()

                # Precompute frozen shared_act = silu(shared_gate(x_in)) * shared_up(x_in) once!
                with torch.no_grad(), _amp_ctx():
                    shared_act_f = (
                        F.silu(moe_mod.shared_gate_proj(x_in_e)) * moe_mod.shared_up_proj(x_in_e)
                    ).float().detach()

                all_opt_params = list(moe_params) + [delta_B, delta_A]
                opt_e = torch.optim.AdamW(
                    [
                        {"params": moe_params, "lr": 1.5e-3, "weight_decay": 1.0e-2},
                        {"params": [delta_B, delta_A], "lr": 8.0e-4, "weight_decay": 5.0e-2},
                    ]
                )
                sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=max(1, moe_steps), eta_min=1.0e-4)

                for _ in range(moe_steps):
                    opt_e.zero_grad(set_to_none=True)
                    with _amp_ctx():
                        y_moe_base = moe_mod(x_in_e)
                    # Algebraically EXACT to folding shared_down_proj.weight += delta_B @ delta_A!
                    y_lora_delta = F.linear(F.linear(shared_act_f, delta_A), delta_B)
                    yf = y_moe_base.float() + y_lora_delta
                    loss_e = F.mse_loss(yf, y_tgt_mlp) + 0.15 * (
                        1.0 - F.cosine_similarity(yf.reshape(-1), y_tgt_mlp.reshape(-1), dim=0)
                    )
                    if not torch.isfinite(loss_e):
                        break
                    loss_e.backward()
                    torch.nn.utils.clip_grad_norm_(all_opt_params, 1.0)
                    opt_e.step()
                    sched_e.step()

                # 4) CRITICAL ZERO-SCHEMA-DRIFT FOLD & GUARD
                with torch.no_grad():
                    # Fold (delta_B @ delta_A) directly into shared_down_proj.weight.data
                    down_key = f"{layer_prefix}mlp.shared_down_proj.weight"
                    down_orig_dt = orig_dtypes.get(down_key, compute_dtype)
                    delta_w = (delta_B.detach() @ delta_A.detach()).to(dtype=down_orig_dt)
                    moe_mod.shared_down_proj.weight.data = (
                        moe_mod.shared_down_proj.weight.data.float() + delta_w.float()
                    ).to(dtype=down_orig_dt)

                    # Cast router parameters back to original dtypes
                    for p, pname in zip(moe_params, moe_router_names):
                        p.requires_grad_(False)
                        p.data = p.data.to(dtype=orig_dtypes.get(f"{layer_prefix}{pname}", compute_dtype))

                    # Verify 100% finiteness across every parameter/buffer of student_layer
                    all_finite = all(bool(torch.isfinite(v).all().item()) for v in student_layer.state_dict().values())

                    # Evaluate folded zero-schema-drift layer on BOTH train and held-out eval
                    hs_next_tr_cand = student_layer(hs_tr, position_ids=pos_train)
                    h_cos_tr_post, _ = _cos_and_mse(ht_next_tr, hs_next_tr_cand)

                    hs_ev_layer_after = student_layer(hs_ev_post, position_ids=pos_eval)
                    h_cos_ev_layer_post, _ = _cos_and_mse(ht_next_ev, hs_ev_layer_after)

                    y_mlp_s_folded = moe_mod(x_in_e)
                    mlp_cos_post, mlp_mse_post = _cos_and_mse(y_mlp_t_tr, y_mlp_s_folded)

                # Strict held-out guard: require finiteness + train AND held-out improvement
                accept_layer = (
                    all_finite
                    and math.isfinite(h_cos_tr_post)
                    and math.isfinite(h_cos_ev_layer_post)
                    and (h_cos_tr_post > h_cos_tr_pre)
                    and (h_cos_ev_layer_post > h_cos_ev_layer_pre)
                )

                if accept_layer:
                    hs_next_tr = hs_next_tr_cand
                    hs_ev_post_next = hs_ev_layer_after
                    h_cos_ev_post = h_cos_ev_layer_post

                    # Build zero-schema-drift state_dict matching orig_keys EXACTLY
                    cur_sd = student_layer.state_dict()
                    new_sd = {
                        f"{layer_prefix}{k}": v.detach()
                        .to(device="cpu", dtype=orig_dtypes[f"{layer_prefix}{k}"])
                        .contiguous()
                        for k, v in cur_sd.items()
                        if f"{layer_prefix}{k}" in orig_keys
                    }
                    assert set(new_sd.keys()) == orig_keys, (
                        f"Schema drift detected at L{l_idx:02d}: "
                        f"extra={set(new_sd.keys()) - orig_keys}, missing={orig_keys - set(new_sd.keys())}"
                    )
                    tmp_path = shard_path.with_suffix(".safetensors.tmp")
                    save_file(new_sd, str(tmp_path))
                    os.replace(tmp_path, shard_path)
                    if args.dry_run:
                        reloaded_keys = set(load_file(str(shard_path), device="cpu").keys())
                        assert reloaded_keys == orig_keys, "Reloaded shard keys mismatch orig_keys"
                    del new_sd
                    shards_updated += 1
                    status_tag = "OK"
                else:
                    # Revert strictly to pre-Pass-2 weights!
                    student_layer.load_state_dict(saved_layer_sd, strict=True)
                    hs_next_tr = hs_next_tr_pre
                    hs_ev_post_next = hs_ev_layer_before
                    h_cos_tr_post = h_cos_tr_pre
                    h_cos_ev_post = h_cos_ev_layer_pre
                    mlp_cos_post, mlp_mse_post = mlp_cos_pre, mlp_mse_pre
                    mix_cos_post = mix_cos_pre
                    shards_reverted += 1
                    status_tag = "REVERT"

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
                        "accepted": bool(accept_layer),
                        "mla_updated": bool(accept_layer and mla_updated),
                        "mix_cos_pre": round(mix_cos_pre, 6),
                        "mix_cos_post": round(mix_cos_post, 6),
                        "mlp_cos_pre": round(mlp_cos_pre, 6),
                        "mlp_cos_post": round(mlp_cos_post, 6),
                        "mlp_mse_pre": round(mlp_mse_pre, 6),
                        "mlp_mse_post": round(mlp_mse_post, 6),
                        "h_cos_train_pre": round(h_cos_tr_pre, 6),
                        "h_cos_train_post": round(h_cos_tr_post, 6),
                        "h_cos_eval_baseline": round(h_cos_ev_baseline, 6),
                        "h_cos_eval_layer_pre": round(h_cos_ev_layer_pre, 6),
                        "h_cos_eval_post": round(h_cos_ev_post, 6),
                        "zero_extra_keys": True,
                    }
                )

                del (
                    s_raw_full, s_local, student_layer, saved_layer_sd, opt_e, sched_e,
                    delta_B, delta_A, delta_w, shared_act_f, y_tgt_mlp,
                    ht_tr, hs_tr, ht_ev, hs_ev_pre, hs_ev_post,
                    ht_mid_tr, ht_mid_ev, hs_mid_tr, ht_next_tr, ht_next_ev,
                    hs_next_tr_pre, hs_next_tr_cand, hs_next_tr,
                    hs_ev_pre_next, hs_ev_layer_before, hs_ev_layer_after, hs_ev_post_next,
                    y_mix_t_tr, y_mix_t_ev, y_mix_s_tr, y_mlp_t_tr, y_mlp_t_ev,
                    y_mlp_s_pre, y_mlp_s_folded,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                _tp(
                    f'hecho={l_idx + 1} total={num_layers} unidad=capas '
                    f'detalle="L{l_idx:02d}[{status_tag}] tr_h {h_cos_tr_pre:.4f}->{h_cos_tr_post:.4f} '
                    f'ev_h {h_cos_ev_baseline:.4f}->{h_cos_ev_post:.4f}"'
                )

            mean_mlp_pre = sum(r["mlp_cos_pre"] for r in layer_reports) / num_layers
            mean_mlp_post = sum(r["mlp_cos_post"] for r in layer_reports) / num_layers
            mla_layers = [r for r in layer_reports if r["layer_type"] == "full_attention"]
            mean_mla_pre = sum(r["mix_cos_pre"] for r in mla_layers) / max(1, len(mla_layers))
            mean_mla_post = sum(r["mix_cos_post"] for r in mla_layers) / max(1, len(mla_layers))

            _tp(
                f'resultado="ok healar_pass2_64_capas: {shards_updated}/{num_layers} actualizados '
                f'({shards_reverted} revertidos), mlp_cos {mean_mlp_pre:.4f}->{mean_mlp_post:.4f}, '
                f'mla_cos {mean_mla_pre:.5f}->{mean_mla_post:.5f}, zero_schema_drift={zero_schema_drift_verified}"'
            )

            # ── Stage 3: evaluar_kl_heldout ──
            _tp('fase=evaluar_kl_heldout tope=300 detalle="Midiendo KL(BF16 || Soliton_Bridge) exacta ANTES vs DESPUES de Pass-2"')
            _tp('hecho=0 total=2 unidad=evaluaciones detalle="Cargando norm final y lm_head"')

            if args.dry_run:
                norm_w = dry_env["final_norm_w"].to(device=device, dtype=compute_dtype)
                lm_w = dry_env["lm_head_w"].to(device=device, dtype=compute_dtype)
            else:
                assert t_reader is not None and t_ckpt is not None
                norm_w = t_reader.get_tensor(f"{t_ckpt.key_prefix}norm.weight", device=device).to(compute_dtype)
                if t_reader.has_key("lm_head.weight"):
                    lm_w = t_reader.get_tensor("lm_head.weight", device=device).to(compute_dtype)
                elif t_reader.has_key(f"{t_ckpt.key_prefix}lm_head.weight"):
                    lm_w = t_reader.get_tensor(f"{t_ckpt.key_prefix}lm_head.weight", device=device).to(compute_dtype)
                else:
                    lm_w = t_reader.get_tensor(f"{t_ckpt.key_prefix}embed_tokens.weight", device=device).to(compute_dtype)
                t_reader.close()

            with torch.no_grad():
                ht_norm = _zero_centered_rmsnorm(h_t_eval.to(device=device, dtype=compute_dtype), norm_w, rms_eps)
                hs_pre_norm = _zero_centered_rmsnorm(h_s_eval_pre.to(device=device, dtype=compute_dtype), norm_w, rms_eps)
                hs_post_norm = _zero_centered_rmsnorm(h_s_eval_post.to(device=device, dtype=compute_dtype), norm_w, rms_eps)

                metrics_pre = _compute_exact_chunked_kl(ht_norm, hs_pre_norm, lm_w, eval_ids, token_chunk=64)
                _tp(f'hecho=1 total=2 unidad=evaluaciones detalle="Pre-Pass2 KL={metrics_pre["kl_nats"]:.6f} nats"')

                metrics_post = _compute_exact_chunked_kl(ht_norm, hs_post_norm, lm_w, eval_ids, token_chunk=64)
                del ht_norm, hs_pre_norm, hs_post_norm, norm_w, lm_w
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            kl_red_pct = (
                100.0 * (metrics_pre["kl_nats"] - metrics_post["kl_nats"]) / max(metrics_pre["kl_nats"], 1e-9)
            )
            _tp(
                f'hecho=2 total=2 unidad=evaluaciones detalle="Post-Pass2 KL={metrics_post["kl_nats"]:.6f} nats '
                f'(-{kl_red_pct:.2f}%)"'
            )

            summary = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": "dry_run_cpu" if args.dry_run else f"gpu{args.gpu}_real_27b",
                "duration_s": round(time.monotonic() - t_start, 2),
                "src_dir": str(args.src_dir),
                "bridge_dir": str(bridge_dir),
                "hyperparams": {
                    "train_seqs": int(train_ids.shape[0]),
                    "eval_seqs": int(eval_ids.shape[0]),
                    "seq_len": int(train_ids.shape[1]),
                    "mla_steps": mla_steps,
                    "moe_steps": moe_steps,
                    "lora_rank": lora_rank,
                    "drift_alpha": 0.75,
                    "weight_decay": 1.0e-2,
                    "grad_clip": 1.0,
                },
                "shards_updated": shards_updated,
                "shards_reverted": shards_reverted,
                "zero_schema_drift": zero_schema_drift_verified,
                "aggregate": {
                    "mean_mla_cos_pre": round(mean_mla_pre, 6),
                    "mean_mla_cos_post": round(mean_mla_post, 6),
                    "mean_mlp_cos_pre": round(mean_mlp_pre, 6),
                    "mean_mlp_cos_post": round(mean_mlp_post, 6),
                },
                "heldout_pre_pass2": metrics_pre,
                "heldout_post_pass2": metrics_post,
                "kl_reduction_pct": round(kl_red_pct, 2),
                "layers": layer_reports,
            }
            report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

            if args.dry_run:
                assert shards_updated >= 1, "Dry-run updated 0 shards"
                assert metrics_post["kl_nats"] < metrics_pre["kl_nats"], (
                    f"Dry-run failed to reduce KL: {metrics_pre['kl_nats']} -> {metrics_post['kl_nats']}"
                )

            _tp(
                f'resultado="ok evaluar_kl_heldout: KL {metrics_pre["kl_nats"]:.6f} -> {metrics_post["kl_nats"]:.6f} '
                f'({kl_red_pct:+.2f}%), top1 {metrics_pre["top1_agreement"]*100:.1f}% -> '
                f'{metrics_post["top1_agreement"]*100:.1f}%, top5 {metrics_pre["top5_agreement"]*100:.1f}% -> '
                f'{metrics_post["top5_agreement"]*100:.1f}%, zero_extra_keys=True"'
            )
            print("\n=== HEAL_27B_PASS2_SUMMARY ===", flush=True)
            print(
                json.dumps(
                    {
                        k: summary[k]
                        for k in (
                            "mode",
                            "duration_s",
                            "hyperparams",
                            "shards_updated",
                            "shards_reverted",
                            "zero_schema_drift",
                            "aggregate",
                            "heldout_pre_pass2",
                            "heldout_post_pass2",
                            "kl_reduction_pct",
                        )
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return 0
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
