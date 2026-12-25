#!/usr/bin/env python3
"""Staged H2-Only Controlled A/B + End-to-End Profile B (`compact`) Pipeline on Qwen3.5-0.8B.

Runs strictly on physical GPU ``--gpu`` (default 1, NEVER GPU 0) under ``sysguard.CandadoGPU``
(or 100%% on CPU with ``--dry-run`` on synthetic models).

Stages (matching ``@@TP pasos=preparar,h2_staged_ab,profile_b_compact``):
  1. ``preparar``: Build strictly disjoint NC^1, multi-KV NIAH, and language-anchor curricula.
  2. ``h2_staged_ab``: Controlled equal-budget A/B on ``outputs/qwen35_08b_soliton_bridge``
     (``steps=200``, gentle ``lr=5e-5`` with 20-step warmup + cosine decay, ``grad_clip=0.5``,
     strong language anchor ``lambda_kl=2.0``):
       - Control: Vanilla GDN (``so2_*``, ``in_proj_b_delta`` frozen at 0; ``GL=0``, ``Darboux=0``, ``bbp=0``).
       - Treatment (``H2-Only``): unlocks ONLY ``so2_A/B`` (``SO(2)^64``) + ``in_proj_b_delta``
         (``beta in (0,2)``), keeping ``GL=0``, ``Darboux=0``, ``bbp_delta_g=0``.
     Saves ``outputs/h2_staged_08b_report.json``.
  3. ``profile_b_compact``: End-to-end ``TransmuteRecipe.profile_compact`` on ``qwen3.5_0.8b_bf16``
     (SliceGPT width ``1024 -> 896``, Block Influence depth ``24 -> 20``, ``TransMLA@384``,
     ``MoEfication``, ``150`` steps Logit-KL healing).
     Exports ``outputs/qwen35_08b_compact_profile_b`` and writes ``outputs/profile_b_08b_report.json``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import re
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_BRIDGE_DIR = ROOT / "outputs" / "qwen35_08b_soliton_bridge"
DEFAULT_TEACHER_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.5_0.8b_bf16")
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_H2_REPORT = ROOT / "outputs" / "h2_staged_08b_report.json"
DEFAULT_COMPACT_DIR = ROOT / "outputs" / "qwen35_08b_compact_profile_b"
DEFAULT_COMPACT_REPORT = ROOT / "outputs" / "profile_b_08b_report.json"

BASE_TRAINABLE_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.A_log",
    ".linear_attn.dt_bias",
    ".mlp.prototypes",
    ".mlp.log_temp",
    ".mlp.expert_scale",
    ".self_attn.W_dkv.weight",
    ".self_attn.W_uk.weight",
    ".self_attn.W_uv.weight",
)

# H2-Only: ONLY SO(2)^64 gauge rotation + Householder-Cayley beta in (0, 2)
# Strictly leaves GL=0, Darboux=0, bbp_delta_g=0!
H2_ONLY_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.so2_A.weight",
    ".linear_attn.so2_B.weight",
    ".linear_attn.in_proj_b_delta.weight",
    ".linear_attn.in_proj_b_delta.bias",
)

_RE_DRY_TOK = re.compile(r"\s+|[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Staged H2-Only A/B + Profile B (compact) pipeline on Qwen3.5-0.8B."
    )
    p.add_argument("--gpu", type=int, default=1, help="Physical GPU index (default: 1, NEVER 0).")
    p.add_argument("--dry-run", action="store_true", help="100%% CPU self-test on synthetic models.")
    p.add_argument("--steps-h2", type=int, default=200, help="Steps per arm for Stage 1 H2-Only A/B (default: 200).")
    p.add_argument("--steps-compact", type=int, default=150, help="Logit-KL healing steps for Stage 2 Profile B (default: 150).")
    p.add_argument("--bridge-dir", type=pathlib.Path, default=DEFAULT_BRIDGE_DIR)
    p.add_argument("--teacher-dir", type=pathlib.Path, default=DEFAULT_TEACHER_DIR)
    p.add_argument("--calib-jsonl", type=pathlib.Path, default=DEFAULT_CALIB_JSONL)
    p.add_argument("--out-h2-report", type=pathlib.Path, default=None)
    p.add_argument("--out-compact-dir", type=pathlib.Path, default=None)
    p.add_argument("--out-compact-report", type=pathlib.Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Tokenized Curriculum Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskedSample:
    sample_id: str
    family: str
    task: str
    input_ids: list[int]
    answer_start: int
    answer_text: str


class _SimpleTokenizerAdapter:
    def __init__(self, hf_tokenizer: Any | None, vocab_size: int) -> None:
        self.hf_tokenizer = hf_tokenizer
        self.vocab_size = vocab_size
        self.eos_id = (
            int(hf_tokenizer.eos_token_id)
            if (hf_tokenizer is not None and hf_tokenizer.eos_token_id is not None)
            else 0
        )

    def encode(self, text: str) -> list[int]:
        if self.hf_tokenizer is not None:
            return list(self.hf_tokenizer.encode(text, add_special_tokens=False))
        toks = _RE_DRY_TOK.findall(text)
        if not toks:
            return [1]
        return [
            1 + (int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest(), "little") % (self.vocab_size - 1))
            for t in toks
        ]


def _make_masked_sample(
    tok: _SimpleTokenizerAdapter,
    *,
    sample_id: str,
    family: str,
    task: str,
    prompt: str,
    answer_text: str,
    max_seq_len: int,
) -> MaskedSample:
    p_ids = tok.encode(prompt)
    a_ids = tok.encode(" " + answer_text)
    if not a_ids:
        a_ids = [1]
    max_prompt = max(4, max_seq_len - len(a_ids))
    if len(p_ids) > max_prompt:
        p_ids = p_ids[-max_prompt:]
    return MaskedSample(
        sample_id=sample_id,
        family=family,
        task=task,
        input_ids=p_ids + a_ids,
        answer_start=len(p_ids),
        answer_text=answer_text,
    )


def _format_compact_niah(inst: Any, tok: _SimpleTokenizerAdapter, *, max_seq_len: int) -> tuple[str, str]:
    q_key = inst.claves_consultadas[0]
    items = list(inst.pares_kv.items())
    q_idx = next(i for i, (k, _) in enumerate(items) if k == q_key)
    for val_len in (10, 6, 4, 3):
        pairs_str = " ".join(f"k{i}={v[:val_len]}" for i, (_, v) in enumerate(items))
        q_val = items[q_idx][1][:val_len]
        prompt = f"KV({inst.n_claves}): {pairs_str}\nRecall k{q_idx} =>"
        if len(tok.encode(prompt)) + len(tok.encode(" " + q_val)) <= max_seq_len:
            return prompt, q_val
    pairs_str = " ".join(f"{i}:{v[:2]}" for i, (_, v) in enumerate(items))
    q_val = items[q_idx][1][:2]
    return f"KV {pairs_str} ?{q_idx}=", q_val


def _build_curriculum(
    tok: _SimpleTokenizerAdapter,
    calib_jsonl: pathlib.Path,
    *,
    dry_run: bool,
    seed: int,
) -> dict[str, Any]:
    from soliton_transmute.eval_suite.nc1_and_niah import (
        generar_contador_modular,
        generar_niah_multi_kv,
        generar_paridad_binaria,
        generar_profundidad_parentesis,
    )
    from soliton_transmute.transmuter import DEFAULT_CALIB_TEXTS

    max_len_nc1 = 96 if dry_run else 320
    max_len_niah = 96 if dry_run else 512
    t_lang = 64 if dry_run else 160

    nc1_train: list[MaskedSample] = []
    nc1_test: list[MaskedSample] = []
    n_train_per = 3 if dry_run else 12
    n_test_per = 2 if dry_run else 8

    for split_name, dst, n_per, base_s in (
        ("train", nc1_train, n_train_per, seed + 1000),
        ("test", nc1_test, n_test_per, seed + 50000),
    ):
        for i in range(n_per):
            s = base_s + i * 17
            L = (16 + (i % 2) * 8) if dry_run else (24 + (i % 3) * 16)
            p_inst = generar_paridad_binaria(longitud=L, semilla=s, con_distractores=(i % 2 == 1))
            dst.append(
                _make_masked_sample(
                    tok,
                    sample_id=f"{split_name}_{p_inst.id}",
                    family="nc1",
                    task="paridad_binaria",
                    prompt=p_inst.prompt,
                    answer_text=str(p_inst.respuesta_esperada),
                    max_seq_len=max_len_nc1,
                )
            )
            m_inst = generar_contador_modular(longitud=L, modulo=7, semilla=s + 1)
            dst.append(
                _make_masked_sample(
                    tok,
                    sample_id=f"{split_name}_{m_inst.id}",
                    family="nc1",
                    task="contador_modular",
                    prompt=m_inst.prompt,
                    answer_text=str(m_inst.respuesta_esperada),
                    max_seq_len=max_len_nc1,
                )
            )
            d_inst = generar_profundidad_parentesis(longitud=L, semilla=s + 2)
            ans_d = str(d_inst.respuesta_esperada["profundidad_maxima"])
            dst.append(
                _make_masked_sample(
                    tok,
                    sample_id=f"{split_name}_{d_inst.id}",
                    family="nc1",
                    task="profundidad_parentesis",
                    prompt=d_inst.prompt + "\nProfundidad maxima:",
                    answer_text=ans_d,
                    max_seq_len=max_len_nc1,
                )
            )

    niah_train: list[MaskedSample] = []
    niah_test: list[MaskedSample] = []
    k_vals = (8, 16) if dry_run else (16, 32, 64)
    n_niah_tr = 2 if dry_run else 8
    n_niah_te = 2 if dry_run else 6
    for split_name, dst, n_per, base_s in (
        ("train", niah_train, n_niah_tr, seed + 2000),
        ("test", niah_test, n_niah_te, seed + 60000),
    ):
        for k_v in k_vals:
            for i in range(n_per):
                inst = generar_niah_multi_kv(
                    n_claves=k_v,
                    longitud_objetivo_tokens=512,
                    n_consultas=1,
                    semilla=base_s + k_v * 31 + i,
                )
                prompt, q_val = _format_compact_niah(inst, tok, max_seq_len=max_len_niah)
                dst.append(
                    _make_masked_sample(
                        tok,
                        sample_id=f"{split_name}_niah_K{k_v}_{i}",
                        family="niah",
                        task=f"niah_K{k_v}",
                        prompt=prompt,
                        answer_text=q_val,
                        max_seq_len=max_len_niah,
                    )
                )

    lang_pool: list[str] = []
    if calib_jsonl.is_file():
        with open(calib_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    txt = str(rec.get("text", ""))
                    if txt:
                        lang_pool.append(txt)
                except json.JSONDecodeError:
                    continue
                if len(lang_pool) >= 48:
                    break
    if len(lang_pool) < 16:
        lang_pool.extend(DEFAULT_CALIB_TEXTS * 3)

    n_lang_tr = 4 if dry_run else 12
    n_lang_te = 3 if dry_run else 8

    def _encode_fixed(texts: Sequence[str], seq_len: int) -> list[list[int]]:
        out: list[list[int]] = []
        for t in texts:
            ids = tok.encode(t)
            if not ids:
                ids = [tok.eos_id]
            while len(ids) < seq_len:
                ids.extend(ids[: seq_len - len(ids)])
            out.append(ids[:seq_len])
        return out

    lang_train_ids = _encode_fixed(lang_pool[:n_lang_tr], t_lang)
    lang_test_ids = _encode_fixed(lang_pool[n_lang_tr : n_lang_tr + n_lang_te], t_lang)

    return {
        "nc1_train": nc1_train,
        "nc1_test": nc1_test,
        "niah_train": niah_train,
        "niah_test": niah_test,
        "lang_train_ids": lang_train_ids,
        "lang_test_ids": lang_test_ids,
        "counts": {
            "nc1_train": len(nc1_train),
            "nc1_test": len(nc1_test),
            "niah_train": len(niah_train),
            "niah_test": len(niah_test),
            "lang_train": len(lang_train_ids),
            "lang_test": len(lang_test_ids),
            "t_lang": t_lang,
        },
    }


# ---------------------------------------------------------------------------
# Stage 1: Staged H2-Only Controlled A/B Helpers
# ---------------------------------------------------------------------------


def _reset_all_solitonic_to_step0(model: Any) -> None:
    import torch

    with torch.no_grad():
        for layer in model.model.layers:
            gdn = getattr(layer, "linear_attn", None)
            if gdn is None:
                continue
            gdn.so2_B.weight.zero_()
            gdn.in_proj_b_delta.weight.zero_()
            gdn.in_proj_b_delta.bias.zero_()
            gdn.bbp_delta_g.zero_()
            gdn.gl_strength_logit.fill_(-10.0)
            gdn._gl_enabled_step0.fill_(False)
            gdn.darboux.lambda_sol.zero_()


def _configure_h2_staged_arm(model: Any, *, arm: str, promote_fp32: bool) -> tuple[list[Any], dict[str, Any]]:
    """Configure Control (vanilla GDN) vs Treatment (H2-Only: SO(2)^64 + beta in (0,2), GL=Darboux=BBP=0)."""
    if arm not in ("control", "h2_only"):
        raise ValueError(f"Unknown arm: {arm}")

    _reset_all_solitonic_to_step0(model)
    allowed = BASE_TRAINABLE_SUFFIXES + H2_ONLY_SUFFIXES if arm == "h2_only" else BASE_TRAINABLE_SUFFIXES

    trainable: list[Any] = []
    trainable_elems = 0
    total_elems = 0
    for name, param in model.named_parameters():
        total_elems += param.numel()
        if any(name.endswith(sfx) for sfx in allowed):
            if promote_fp32:
                param.data = param.data.float()
            param.requires_grad_(True)
            trainable.append(param)
            trainable_elems += param.numel()
        else:
            param.requires_grad_(False)

    return trainable, {
        "arm": arm,
        "trainable_tensors": len(trainable),
        "trainable_params": trainable_elems,
        "total_params": total_elems,
        "trainable_pct": round(100.0 * trainable_elems / max(1, total_elems), 4),
    }


def _answer_masked_ce(logits: Any, input_ids: Any, answer_start: int) -> tuple[Any, int, int, bool]:
    import torch
    import torch.nn.functional as F

    t_len = input_ids.shape[1]
    p0 = max(0, answer_start - 1)
    p1 = t_len - 1
    pred_logits = logits[:, p0:p1, :].float()
    targets = input_ids[:, p0 + 1 : p1 + 1]
    loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), targets.reshape(-1))
    with torch.no_grad():
        preds = pred_logits.argmax(dim=-1)
        m = preds == targets
        return loss, int(m.sum().item()), int(targets.numel()), bool(m.all().item())


def _inspect_h2_physics(model: Any, probe_samples: Sequence[MaskedSample], *, device: Any) -> dict[str, Any]:
    import torch

    from soliton_transmute.operators.solitonic_gdn import accumulate_so2_phase_fp64, householder_cayley_beta

    model.eval()
    max_so2_b = 0.0
    max_b_delta = 0.0
    max_bbp = 0.0
    max_lam_sol = 0.0
    max_gl = 0.0
    max_theta_rad = 0.0
    max_beta = 0.0
    beta_gt1 = 0
    beta_tot = 0

    for layer in model.model.layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        max_so2_b = max(max_so2_b, float(gdn.so2_B.weight.detach().float().abs().max().item()))
        max_b_delta = max(
            max_b_delta,
            float(gdn.in_proj_b_delta.weight.detach().float().abs().max().item()),
            float(gdn.in_proj_b_delta.bias.detach().float().abs().max().item()),
        )
        max_bbp = max(max_bbp, float(gdn.bbp_delta_g.detach().float().abs().max().item()))
        max_lam_sol = max(max_lam_sol, float(gdn.darboux.lambda_sol.detach().float().abs().max().item()))
        if bool(gdn._gl_enabled_step0.item()):
            max_gl = max(max_gl, float(torch.sigmoid(gdn.gl_strength_logit.detach().float()).item()))

    hooks = []

    def _make_hook(gdn_mod: Any):
        def _hook(_mod: Any, inp: tuple[Any, ...]) -> None:
            nonlocal max_theta_rad, max_beta, beta_gt1, beta_tot
            h = inp[0].detach()
            b_sz, t_sz, _ = h.shape
            d_th = gdn_mod.so2_B(gdn_mod.so2_A(h)).reshape(b_sz, t_sz, gdn_mod.num_v_heads, gdn_mod.n_so2_planes).transpose(1, 2)
            th_fp64, _ = accumulate_so2_phase_fp64(d_th, chunk_size=gdn_mod.chunk_size)
            max_theta_rad = max(max_theta_rad, float(th_fp64.abs().max().item()))
            b_orig = gdn_mod.in_proj_b(h).transpose(1, 2)
            b_del = gdn_mod.in_proj_b_delta(h).transpose(1, 2)
            bt = householder_cayley_beta(b_orig, b_del)
            max_beta = max(max_beta, float(bt.max().item()))
            beta_gt1 += int((bt > 1.0).sum().item())
            beta_tot += int(bt.numel())

        return _hook

    for layer in model.model.layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is not None:
            hooks.append(gdn.register_forward_pre_hook(_make_hook(gdn)))

    use_amp = device.type == "cuda"
    with torch.no_grad():
        for s in probe_samples:
            ids = torch.tensor([s.input_ids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _ = model(ids)
    for hk in hooks:
        hk.remove()

    return {
        "max_abs_so2_B_weight": round(max_so2_b, 6),
        "max_abs_in_proj_b_delta": round(max_b_delta, 6),
        "max_abs_theta_so2_rad": round(max_theta_rad, 6),
        "max_beta": round(max_beta, 6),
        "frac_beta_gt_1": round(beta_gt1 / max(1, beta_tot), 6),
        "gl_strength_max": round(max_gl, 6),
        "max_abs_bbp_delta_g": round(max_bbp, 6),
        "max_abs_darboux_lambda_sol": round(max_lam_sol, 6),
    }


def _evaluate_h2_arm(
    model: Any,
    curriculum: dict[str, Any],
    teacher_lang_test: list[tuple[Any, Any]],
    *,
    device: Any,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics

    model.eval()
    use_amp = device.type == "cuda"

    def _eval_group(samples: Sequence[MaskedSample]) -> dict[str, Any]:
        tot_corr = 0
        tot_tok = 0
        tot_ex = 0
        nlls: list[float] = []
        by_task: dict[str, dict[str, float]] = {}
        with torch.no_grad():
            for s in samples:
                ids = torch.tensor([s.input_ids], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(ids)
                loss, nc, nt, ex = _answer_masked_ce(logits, ids, s.answer_start)
                lv = float(loss.item())
                nlls.append(lv)
                tot_corr += nc
                tot_tok += nt
                tot_ex += int(ex)
                st = by_task.setdefault(s.task, {"n": 0.0, "c": 0.0, "t": 0.0, "ex": 0.0, "nll": 0.0})
                st["n"] += 1.0
                st["c"] += float(nc)
                st["t"] += float(nt)
                st["ex"] += float(int(ex))
                st["nll"] += lv
        return {
            "n_instances": len(samples),
            "token_acc": round(tot_corr / max(1, tot_tok), 6),
            "exact_match_acc": round(tot_ex / max(1, len(samples)), 6),
            "answer_nll": round(sum(nlls) / max(1, len(nlls)), 6),
            "by_task": {
                k: {
                    "n": int(v["n"]),
                    "token_acc": round(v["c"] / max(1.0, v["t"]), 6),
                    "exact_match_acc": round(v["ex"] / max(1.0, v["n"]), 6),
                    "answer_nll": round(v["nll"] / max(1.0, v["n"]), 6),
                }
                for k, v in sorted(by_task.items())
            },
        }

    nc1 = _eval_group(curriculum["nc1_test"])
    niah = _eval_group(curriculum["niah_test"])

    kls, hcos, t1s, nll_s, nll_t = [], [], [], [], []
    with torch.no_grad():
        for i, seq_ids in enumerate(curriculum["lang_test_ids"]):
            ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
            tl = teacher_lang_test[i][0].to(device)
            th = teacher_lang_test[i][1].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                sl, sh = model(ids, return_hidden=True)
            _, kv, hv, tv = compute_exact_kl_and_hidden_metrics(tl, sl, th, sh)
            kls.append(kv)
            hcos.append(hv)
            t1s.append(tv)
            tgt = ids[:, 1:].reshape(-1)
            nll_t.append(float(F.cross_entropy(tl[:, :-1, :].float().reshape(-1, tl.shape[-1]), tgt).item()))
            nll_s.append(float(F.cross_entropy(sl[:, :-1, :].float().reshape(-1, sl.shape[-1]), tgt).item()))

    phys = _inspect_h2_physics(model, list(curriculum["nc1_test"][:4]) + list(curriculum["niah_test"][:2]), device=device)
    return {
        "nc1_heldout": nc1,
        "niah_heldout": niah,
        "language_anchor_heldout": {
            "n_sequences": len(kls),
            "kl_nats": round(sum(kls) / max(1, len(kls)), 6),
            "hidden_cos": round(sum(hcos) / max(1, len(hcos)), 6),
            "top1_agreement": round(sum(t1s) / max(1, len(t1s)), 6),
            "teacher_nll": round(sum(nll_t) / max(1, len(nll_t)), 6),
            "student_nll": round(sum(nll_s) / max(1, len(nll_s)), 6),
        },
        "learned_physics": phys,
    }


def _train_h2_arm(
    model: Any,
    trainable_params: list[Any],
    curriculum: dict[str, Any],
    teacher_lang_train: list[tuple[Any, Any]],
    step_schedule: list[tuple[int, int, int]],
    *,
    arm_name: str,
    lr: float,
    warmup_steps: int,
    grad_clip: float,
    lambda_kl: float,
    device: Any,
    progress_offset: int,
    progress_total: int,
) -> list[dict[str, float]]:
    import torch

    from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics

    steps = len(step_schedule)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

    def _lr_lambda(step_idx: int) -> float:
        w = max(1, min(warmup_steps, steps))
        if step_idx < w:
            return float(step_idx + 1) / float(w)
        prog = float(step_idx - w) / float(max(1, steps - w))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    model.train()
    use_amp = device.type == "cuda"
    nc1_tr: list[MaskedSample] = curriculum["nc1_train"]
    niah_tr: list[MaskedSample] = curriculum["niah_train"]
    lang_tr: list[list[int]] = curriculum["lang_train_ids"]
    history: list[dict[str, float]] = []

    for step_idx, (i_nc1, i_niah, i_lang) in enumerate(step_schedule, start=1):
        optimizer.zero_grad(set_to_none=True)

        s_nc1 = nc1_tr[i_nc1]
        ids_nc1 = torch.tensor([s_nc1.input_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits_nc1 = model(ids_nc1)
        loss_nc1, _, _, _ = _answer_masked_ce(logits_nc1, ids_nc1, s_nc1.answer_start)
        loss_nc1.backward()
        l_nc1_v = float(loss_nc1.item())
        del logits_nc1, loss_nc1, ids_nc1

        s_niah = niah_tr[i_niah]
        ids_niah = torch.tensor([s_niah.input_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits_niah = model(ids_niah)
        loss_niah, _, _, _ = _answer_masked_ce(logits_niah, ids_niah, s_niah.answer_start)
        loss_niah.backward()
        l_niah_v = float(loss_niah.item())
        del logits_niah, loss_niah, ids_niah

        ids_lang = torch.tensor([lang_tr[i_lang]], dtype=torch.long, device=device)
        tl = teacher_lang_train[i_lang][0].to(device)
        th = teacher_lang_train[i_lang][1].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            sl, sh = model(ids_lang, return_hidden=True)
        kl_loss, kl_t1, _, _ = compute_exact_kl_and_hidden_metrics(tl, sl, th, sh, temperature=1.0)
        (lambda_kl * kl_loss).backward()
        del sl, sh, tl, th, kl_loss, ids_lang

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip).item())
        assert math.isfinite(gnorm), f"Non-finite grad_norm in {arm_name} step {step_idx}"
        optimizer.step()
        scheduler.step()

        if step_idx == 1 or step_idx % max(1, steps // 10) == 0 or step_idx == steps:
            history.append(
                {
                    "step": float(step_idx),
                    "nc1_loss": round(l_nc1_v, 5),
                    "niah_loss": round(l_niah_v, 5),
                    "kl_nats": round(kl_t1, 5),
                    "grad_norm": round(gnorm, 4),
                    "lr": float(f"{scheduler.get_last_lr()[0]:.3e}"),
                }
            )
        if step_idx == 1 or step_idx % 5 == 0 or step_idx == steps:
            _tp(
                f'hecho={progress_offset + step_idx} total={progress_total} unidad=pasos '
                f'detalle="{arm_name} {step_idx}/{steps} nc1={l_nc1_v:.3f} niah={l_niah_v:.3f} kl={kl_t1:.4f}"'
            )

    del optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return history


def _build_synthetic_h2_models(seed: int, device: Any) -> tuple[Any, Any]:
    import torch

    from soliton_transmute.config import SolitonCoreConfig
    from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM

    torch.manual_seed(seed)
    cfg = SolitonCoreConfig(
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        vocab_size=512,
        tie_word_embeddings=True,
        dtype="float32",
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        mla_c_kv_dim=32,
        swa_window=128,
        swa_zone1_layers=[],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        gdn_so2_rank=8,
        gdn_chunk_size=16,
        gdn_bbp_rank=4,
        gdn_darboux_slots=24,
        moe_enabled=True,
        moe_shared_dim=64,
        moe_num_experts=4,
        moe_expert_dim=16,
        moe_top_k=2,
    )
    student = SolitonCoreForCausalLM(cfg).to(device=device, dtype=torch.float32)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, student


# ---------------------------------------------------------------------------
# Stage 2: End-to-End Profile B (`compact`) Conversion + Logit-KL Healing
# ---------------------------------------------------------------------------


def _build_synthetic_qwen_for_profile_b(src_dir: pathlib.Path, seed: int) -> None:
    """Write a tiny valid 8-layer Qwen3.5 checkpoint on disk for ``--dry-run`` Profile B testing."""
    import torch
    from safetensors.torch import save_file

    src_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    hidden = 128
    inter = 256
    vocab = 512
    num_layers = 8
    layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    num_heads = 4
    num_kv_heads = 2
    head_dim = 32
    lin_k_heads = 2
    lin_v_heads = 2
    lin_head_dim = 32

    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "vocab_size": vocab,
            "tie_word_embeddings": True,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "hidden_act": "silu",
            "dtype": "bfloat16",
            "layer_types": layer_types,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "attn_output_gate": True,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_key_head_dim": lin_head_dim,
            "linear_value_head_dim": lin_head_dim,
            "linear_conv_kernel_dim": 4,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _r(shape: tuple[int, ...], std: float = 0.03) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": _r((vocab, hidden), std=0.05),
        "model.language_model.norm.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
    }
    conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim
    val_dim = lin_v_heads * lin_head_dim
    q_out = num_heads * head_dim * 2
    kv_out = num_kv_heads * head_dim

    for l in range(num_layers):
        p = f"model.language_model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = torch.zeros((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.zeros((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate_proj.weight"] = _r((inter, hidden))
        tensors[f"{p}.mlp.up_proj.weight"] = _r((inter, hidden))
        tensors[f"{p}.mlp.down_proj.weight"] = _r((hidden, inter))
        if layer_types[l] == "linear_attention":
            tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = _r((conv_dim, hidden))
            tensors[f"{p}.linear_attn.in_proj_z.weight"] = _r((val_dim, hidden))
            tensors[f"{p}.linear_attn.in_proj_b.weight"] = _r((lin_v_heads, hidden))
            tensors[f"{p}.linear_attn.in_proj_a.weight"] = _r((lin_v_heads, hidden))
            tensors[f"{p}.linear_attn.conv1d.weight"] = _r((conv_dim, 1, 4), std=0.1)
            tensors[f"{p}.linear_attn.A_log"] = torch.full((lin_v_heads,), -1.5, dtype=torch.float32)
            tensors[f"{p}.linear_attn.dt_bias"] = torch.full((lin_v_heads,), -0.5, dtype=torch.float32)
            tensors[f"{p}.linear_attn.norm.weight"] = torch.ones((lin_head_dim,), dtype=torch.float32)
            tensors[f"{p}.linear_attn.out_proj.weight"] = _r((hidden, val_dim))
        else:
            tensors[f"{p}.self_attn.q_proj.weight"] = _r((q_out, hidden))
            tensors[f"{p}.self_attn.k_proj.weight"] = _r((kv_out, hidden))
            tensors[f"{p}.self_attn.v_proj.weight"] = _r((kv_out, hidden))
            tensors[f"{p}.self_attn.q_norm.weight"] = torch.zeros((head_dim,), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.k_norm.weight"] = torch.zeros((head_dim,), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.o_proj.weight"] = _r((hidden, num_heads * head_dim))

    save_file(tensors, str(src_dir / "model.safetensors"))


def _zero_centered_rmsnorm(x: Any, w: Any, eps: float) -> Any:
    import torch

    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def _run_profile_b_compact(
    src_dir: pathlib.Path,
    out_dir: pathlib.Path,
    out_report: pathlib.Path,
    *,
    calib_jsonl: pathlib.Path,
    steps_compact: int,
    dry_run: bool,
    device: Any,
    seed: int,
) -> dict[str, Any]:
    """Run end-to-end Profile B (`compact`): SliceGPT width + BI depth + TransMLA + MoE + Logit-KL healing."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from soliton_transmute.config import SolitonCoreConfig, TransmuteRecipe, inspect_qwen_checkpoint
    from soliton_transmute.healing import HEALABLE_SUFFIXES, Qwen35ReferenceTextLM
    from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward, transmute_mlp_to_solitonic_moe
    from soliton_transmute.operators.solitonic_gdn import qwen_gdn_reference_forward, transmute_gdn_layer
    from soliton_transmute.operators.trans_mla import qwen_full_attn_reference_forward, transmute_full_attn_to_mla
    from soliton_transmute.operators.vocab_and_slice import (
        SliceGPTProjection,
        compute_block_influence,
        compute_slicegpt_basis,
        select_layers_to_keep,
    )
    from soliton_transmute.transmuter import (
        DEFAULT_CALIB_TEXTS,
        StreamingShardReader,
        _copy_tokenizer_and_aux_files,
        tokenize_calibration_texts,
    )
    from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM

    t0 = time.monotonic()
    ckpt = inspect_qwen_checkpoint(src_dir)
    if dry_run:
        target_d = 96
        target_l = 6
        c_kv = 64
        z_rank = 32
        moe_shared = 0.35
        moe_experts = 4
        seq_len = 64
        n_seqs = 6
    else:
        target_d = 896  # 1024 -> 896 SliceGPT width
        target_l = 20  # 24 -> 20 BI depth
        c_kv = 384  # TransMLA@384
        z_rank = None  # Keep clean step-0 parity on in_proj_z or ASVD; let profile_compact choose
        moe_shared = 0.35
        moe_experts = 12
        seq_len = 128
        n_seqs = 10

    recipe = TransmuteRecipe.profile_compact(
        ckpt,
        target_hidden_size=target_d,
        target_num_layers=target_l,
        mla_c_kv_dim=c_kv,
        gdn_z_svd_rank=z_rank,
        moe_shared_ratio=moe_shared,
        moe_num_experts=moe_experts,
        moe_top_k=2,
    )

    # Load calibration texts
    texts: list[str] = []
    if calib_jsonl.is_file():
        with open(calib_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    t = str(json.loads(line).get("text", ""))
                    if t:
                        texts.append(t)
                except json.JSONDecodeError:
                    continue
                if len(texts) >= n_seqs + 4:
                    break
    if len(texts) < n_seqs:
        texts.extend(DEFAULT_CALIB_TEXTS * 2)

    all_ids = tokenize_calibration_texts(
        src_dir,
        texts[:n_seqs],
        seq_len=seq_len,
        max_seqs=n_seqs,
        vocab_size=ckpt.vocab_size,
    )
    n_eval = max(2, n_seqs // 3)
    train_ids = all_ids[:-n_eval]
    eval_ids = all_ids[-n_eval:]

    compute_dtype = torch.float32 if dry_run else torch.bfloat16
    save_dtype = torch.bfloat16
    rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
    mrope_sec = ckpt.rope_parameters.get("mrope_section")

    total_work = ckpt.num_hidden_layers + target_l + steps_compact
    done_work = 0
    _tp(
        f'fase=profile_b_compact tope=3600 detalle="Profile B compact: D {ckpt.hidden_size}->{target_d}, '
        f'L {ckpt.num_hidden_layers}->{target_l}, TransMLA@{c_kv}, MoE, {steps_compact} pasos KL"'
    )
    _tp(f'hecho=0 total={total_work} unidad=pasos detalle="Paso 1: midiendo BI y covarianza SliceGPT"')

    # ------------------------------------------------------------------
    # Pass 1: Measure Block Influence (BI_l) & Global Residual Covariance
    # ------------------------------------------------------------------
    reader = StreamingShardReader(src_dir, ckpt.weight_map)
    embed_w_cpu = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device="cpu")
    norm_w_cpu = reader.get_tensor(f"{ckpt.key_prefix}norm.weight", device="cpu")
    lm_head_w_cpu = None
    if not ckpt.tie_word_embeddings:
        if reader.has_key("lm_head.weight"):
            lm_head_w_cpu = reader.get_tensor("lm_head.weight", device="cpu")
        elif reader.has_key(f"{ckpt.key_prefix}lm_head.weight"):
            lm_head_w_cpu = reader.get_tensor(f"{ckpt.key_prefix}lm_head.weight", device="cpu")

    # Compute source language-backbone byte size (for exact size reduction %)
    src_backbone_bytes = 0
    for k, sh in ckpt.weight_map.items():
        if k.startswith("model.visual.") or k.startswith("visual.") or k.startswith("mtp."):
            continue
        t_tmp = reader.get_tensor(k, device="cpu")
        src_backbone_bytes += t_tmp.numel() * 2  # BF16 reference bytes
        del t_tmp

    with torch.no_grad():
        h_cal = F.embedding(train_ids, embed_w_cpu).to(device=device, dtype=compute_dtype)
    cov_h = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), dtype=torch.float64, device=device)
    cov_count = 0
    bi_scores: list[float] = []

    for l in range(ckpt.num_hidden_layers):
        lt = ckpt.layer_types[l]
        lw = reader.load_layer_tensors(ckpt.layers_prefix, l, device=device)
        lw_c = {k: v.to(dtype=compute_dtype) for k, v in lw.items()}
        with torch.no_grad():
            h2d = h_cal.reshape(-1, ckpt.hidden_size).to(torch.float64)
            cov_h += h2d.transpose(0, 1) @ h2d
            cov_count += int(h2d.shape[0])

            x_in = _zero_centered_rmsnorm(h_cal, lw_c["input_layernorm.weight"], ckpt.rms_norm_eps)
            if lt == "linear_attention":
                sub = {k[len("linear_attn.") :]: v for k, v in lw_c.items() if k.startswith("linear_attn.")}
                y_mix = qwen_gdn_reference_forward(
                    sub,
                    x_in,
                    num_k_heads=ckpt.linear_num_key_heads,
                    num_v_heads=ckpt.linear_num_value_heads,
                    head_k_dim=ckpt.linear_key_head_dim,
                    head_v_dim=ckpt.linear_value_head_dim,
                    rms_norm_eps=ckpt.rms_norm_eps,
                    chunk_size=recipe.gdn_chunk_size,
                )
            else:
                sub = {k[len("self_attn.") :]: v for k, v in lw_c.items() if k.startswith("self_attn.")}
                y_mix = qwen_full_attn_reference_forward(
                    sub,
                    x_in,
                    num_heads=ckpt.num_attention_heads,
                    num_kv_heads=ckpt.num_key_value_heads,
                    head_dim=ckpt.head_dim,
                    partial_rotary_factor=ckpt.partial_rotary_factor,
                    rope_theta=rope_theta,
                    mrope_section=mrope_sec,
                    attn_output_gate=ckpt.attn_output_gate,
                    rms_norm_eps=ckpt.rms_norm_eps,
                )
            h_mid = h_cal + y_mix
            x_mlp = _zero_centered_rmsnorm(h_mid, lw_c["post_attention_layernorm.weight"], ckpt.rms_norm_eps)
            mlp_sub = {k[len("mlp.") :]: v for k, v in lw_c.items() if k.startswith("mlp.")}
            h_next = h_mid + swiglu_mlp_reference_forward(mlp_sub, x_mlp)
            bi_l = compute_block_influence(h_cal, h_next)
            bi_scores.append(bi_l)
            h_cal = h_next
        del lw, lw_c, x_in, y_mix, h_mid, x_mlp, h_next
        done_work += 1
        _tp(f'hecho={done_work} total={total_work} unidad=pasos detalle="BI L{l:02d}={bi_l:.4f}"')

    cov_h /= float(max(1, cov_count))
    q_basis, retained_var = compute_slicegpt_basis(cov_h, target_d)
    q_basis = q_basis.to(device=device, dtype=torch.float32)
    slicer = SliceGPTProjection(q_basis)

    kept_indices = select_layers_to_keep(
        bi_scores,
        ckpt.layer_types,
        target_l,
        protect_first=recipe.bi_protect_first,
        protect_last=recipe.bi_protect_last,
        protect_full_attention=True,
    )
    pruned_indices = [i for i in range(ckpt.num_hidden_layers) if i not in set(kept_indices)]
    soliton_cfg = SolitonCoreConfig.from_checkpoint_and_recipe(ckpt, recipe, kept_layer_indices=kept_indices)
    swa_zone1_set = set(soliton_cfg.swa_zone1_layers)

    # ------------------------------------------------------------------
    # Pass 2: SliceGPT Projection + TransMLA + Solitonic-GDN + MoEfication
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    # RMSNorm scale factor under orthogonal projection D -> D':
    # rms(h @ Q) ~= sqrt(D / D') * rms(h), so absorb sqrt(D / D') into downstream input weights!
    rms_corr = math.sqrt(float(ckpt.hidden_size) / float(target_d))

    with torch.no_grad():
        embed_proj = slicer.project_embeddings(embed_w_cpu.to(device)).to(compute_dtype)
        h_proj = F.embedding(train_ids.to(device), embed_proj).to(dtype=compute_dtype)

    weight_map_out: dict[str, str] = {}

    for new_l, orig_l in enumerate(kept_indices):
        lt = ckpt.layer_types[orig_l]
        lw = reader.load_layer_tensors(ckpt.layers_prefix, orig_l, device=device)
        in_ln_w = lw["input_layernorm.weight"].to(device=device, dtype=torch.float32)
        post_ln_w = lw["post_attention_layernorm.weight"].to(device=device, dtype=torch.float32)

        scale_in = (1.0 + in_ln_w) * rms_corr
        scale_post = (1.0 + post_ln_w) * rms_corr

        def _proj_in_with_ln(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            return slicer.project_in((w.float() * scale.unsqueeze(0))).to(compute_dtype)

        def _proj_out(w: torch.Tensor) -> torch.Tensor:
            return slicer.project_out(w.float()).to(compute_dtype)

        zeros_ln = torch.zeros((target_d,), dtype=compute_dtype, device=device)
        with torch.no_grad():
            x_attn = _zero_centered_rmsnorm(h_proj, zeros_ln, ckpt.rms_norm_eps)
            x2d = x_attn.reshape(-1, target_d).to(torch.float64)
            cov_x_attn = (x2d.transpose(0, 1) @ x2d) / float(max(1, x2d.shape[0]))

        layer_out: dict[str, torch.Tensor] = {
            f"model.layers.{new_l}.input_layernorm.weight": torch.zeros((target_d,), dtype=save_dtype),
            f"model.layers.{new_l}.post_attention_layernorm.weight": torch.zeros((target_d,), dtype=save_dtype),
        }

        if lt == "linear_attention":
            sub_proj = {
                "in_proj_qkv.weight": _proj_in_with_ln(lw["linear_attn.in_proj_qkv.weight"], scale_in),
                "in_proj_z.weight": _proj_in_with_ln(lw["linear_attn.in_proj_z.weight"], scale_in),
                "in_proj_b.weight": _proj_in_with_ln(lw["linear_attn.in_proj_b.weight"], scale_in),
                "in_proj_a.weight": _proj_in_with_ln(lw["linear_attn.in_proj_a.weight"], scale_in),
                "out_proj.weight": _proj_out(lw["linear_attn.out_proj.weight"]),
                "conv1d.weight": lw["linear_attn.conv1d.weight"].to(device=device, dtype=compute_dtype),
                "A_log": lw["linear_attn.A_log"].to(device=device, dtype=compute_dtype),
                "dt_bias": lw["linear_attn.dt_bias"].to(device=device, dtype=compute_dtype),
                "norm.weight": lw["linear_attn.norm.weight"].to(device=device, dtype=compute_dtype),
            }
            gdn_mod, _ = transmute_gdn_layer(
                sub_proj,
                cov_x_attn,
                recipe,
                num_k_heads=ckpt.linear_num_key_heads,
                num_v_heads=ckpt.linear_num_value_heads,
                head_k_dim=ckpt.linear_key_head_dim,
                head_v_dim=ckpt.linear_value_head_dim,
                conv_kernel_size=ckpt.linear_conv_kernel_dim,
                rms_norm_eps=ckpt.rms_norm_eps,
            )
            gdn_mod.eval()
            with torch.no_grad():
                y_mix = gdn_mod(x_attn)
            for pk, pv in gdn_mod.state_dict().items():
                t_c = pv.detach().cpu()
                if t_c.is_floating_point():
                    t_c = t_c.to(save_dtype)
                layer_out[f"model.layers.{new_l}.linear_attn.{pk}"] = t_c
            del gdn_mod, sub_proj
        else:
            sub_proj = {
                "q_proj.weight": _proj_in_with_ln(lw["self_attn.q_proj.weight"], scale_in),
                "k_proj.weight": _proj_in_with_ln(lw["self_attn.k_proj.weight"], scale_in),
                "v_proj.weight": _proj_in_with_ln(lw["self_attn.v_proj.weight"], scale_in),
                "o_proj.weight": _proj_out(lw["self_attn.o_proj.weight"]),
                "q_norm.weight": lw["self_attn.q_norm.weight"].to(device=device, dtype=compute_dtype),
                "k_norm.weight": lw["self_attn.k_norm.weight"].to(device=device, dtype=compute_dtype),
            }
            swa_win = recipe.swa_window if new_l in swa_zone1_set else None
            mla_mod, _ = transmute_full_attn_to_mla(
                sub_proj,
                cov_x_attn,
                recipe,
                num_heads=ckpt.num_attention_heads,
                num_kv_heads=ckpt.num_key_value_heads,
                head_dim=ckpt.head_dim,
                partial_rotary_factor=ckpt.partial_rotary_factor,
                rope_theta=rope_theta,
                mrope_section=mrope_sec,
                attn_output_gate=ckpt.attn_output_gate,
                rms_norm_eps=ckpt.rms_norm_eps,
                swa_window=swa_win,
            )
            mla_mod.eval()
            with torch.no_grad():
                y_mix = mla_mod(x_attn)
            for pk, pv in mla_mod.state_dict().items():
                t_c = pv.detach().cpu()
                if t_c.is_floating_point():
                    t_c = t_c.to(save_dtype)
                layer_out[f"model.layers.{new_l}.self_attn.{pk}"] = t_c
            del mla_mod, sub_proj

        with torch.no_grad():
            h_mid = h_proj + y_mix
            x_mlp = _zero_centered_rmsnorm(h_mid, zeros_ln, ckpt.rms_norm_eps)

        mlp_proj = {
            "gate_proj.weight": _proj_in_with_ln(lw["mlp.gate_proj.weight"], scale_post),
            "up_proj.weight": _proj_in_with_ln(lw["mlp.up_proj.weight"], scale_post),
            "down_proj.weight": _proj_out(lw["mlp.down_proj.weight"]),
        }
        moe_mod, _ = transmute_mlp_to_solitonic_moe(mlp_proj, x_mlp, recipe)
        moe_mod.eval()
        with torch.no_grad():
            h_proj = h_mid + moe_mod(x_mlp)
        for pk, pv in moe_mod.state_dict().items():
            t_c = pv.detach().cpu()
            if t_c.is_floating_point():
                t_c = t_c.to(save_dtype)
            layer_out[f"model.layers.{new_l}.mlp.{pk}"] = t_c
        del moe_mod, mlp_proj, lw

        shard_name = f"layer_{new_l:03d}.safetensors"
        save_file(layer_out, str(out_dir / shard_name))
        for tk in layer_out:
            weight_map_out[tk] = shard_name
        del layer_out
        if device.type == "cuda":
            torch.cuda.empty_cache()

        done_work += 1
        _tp(f'hecho={done_work} total={total_work} unidad=pasos detalle="Transmutada capa compacta {new_l + 1}/{target_l} (orig L{orig_l})"')

    reader.close()

    # Final norm & embeddings projection
    with torch.no_grad():
        if soliton_cfg.tie_word_embeddings:
            # Exact optimal diagonal of rotated final norm Q^T diag((1+w)*rms_corr) Q
            eff_n = (1.0 + norm_w_cpu.to(device=device, dtype=torch.float32)) * rms_corr
            rot_diag = (q_basis.pow(2) * eff_n.unsqueeze(1)).sum(dim=0)
            final_norm_proj = (rot_diag - 1.0).to(save_dtype).cpu()
            aux_t = {
                "model.embed_tokens.weight": embed_proj.to(save_dtype).cpu(),
                "model.norm.weight": final_norm_proj,
            }
        else:
            assert lm_head_w_cpu is not None
            eff_n = (1.0 + norm_w_cpu.to(device=device, dtype=torch.float32)) * rms_corr
            lm_proj = slicer.project_in(lm_head_w_cpu.to(device).float() * eff_n.unsqueeze(0)).to(save_dtype).cpu()
            aux_t = {
                "model.embed_tokens.weight": embed_proj.to(save_dtype).cpu(),
                "model.norm.weight": torch.zeros((target_d,), dtype=save_dtype),
                "lm_head.weight": lm_proj,
            }

    save_file(aux_t, str(out_dir / "embed_and_head.safetensors"))
    for tk in aux_t:
        weight_map_out[tk] = "embed_and_head.safetensors"

    compact_bytes = sum((out_dir / s).stat().st_size for s in set(weight_map_out.values()))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": compact_bytes, "format": "pt"}, "weight_map": weight_map_out}, indent=2),
        encoding="utf-8",
    )
    soliton_cfg.save_pretrained(out_dir)
    if not dry_run:
        _copy_tokenizer_and_aux_files(src_dir, out_dir)

    del embed_proj, h_proj, cov_h
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Pass 3: Zero-Shot Eval + Logit-KL Healing on Profile B Compact Model
    # ------------------------------------------------------------------
    teacher = Qwen35ReferenceTextLM.from_pretrained(src_dir, device=device, dtype=compute_dtype)
    student = SolitonCoreForCausalLM.from_pretrained(out_dir, device=device, dtype=compute_dtype)

    # Precompute teacher logits & Q-projected hidden states on train & eval splits
    t_train_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    t_eval_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for i in range(train_ids.shape[0]):
            tl, th = teacher(train_ids[i : i + 1].to(device), return_hidden=True)
            th_q = (th.float() @ q_basis).to(compute_dtype)
            t_train_cache.append((tl.cpu(), th_q.cpu()))
        for i in range(eval_ids.shape[0]):
            tl, th = teacher(eval_ids[i : i + 1].to(device), return_hidden=True)
            th_q = (th.float() @ q_basis).to(compute_dtype)
            t_eval_cache.append((tl.cpu(), th_q.cpu()))
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _eval_compact(mod: Any) -> dict[str, float]:
        mod.eval()
        kls, hcos, t1s = [], [], []
        use_amp = device.type == "cuda"
        with torch.no_grad():
            for i in range(eval_ids.shape[0]):
                ids = eval_ids[i : i + 1].to(device)
                tl = t_eval_cache[i][0].to(device).float()
                th_q = t_eval_cache[i][1].to(device).float()
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    sl, sh = mod(ids, return_hidden=True)
                sf = sl.float()
                lpt = F.log_softmax(tl, dim=-1)
                lps = F.log_softmax(sf, dim=-1)
                kls.append(float((lpt.exp() * (lpt - lps)).sum(dim=-1).mean().item()))
                hcos.append(float(F.cosine_similarity(th_q.reshape(-1, target_d), sh.float().reshape(-1, target_d), dim=-1).mean().item()))
                t1s.append(float((tl.argmax(dim=-1) == sf.argmax(dim=-1)).float().mean().item()))
        return {
            "kl_nats": round(sum(kls) / max(1, len(kls)), 6),
            "projected_hidden_cos": round(sum(hcos) / max(1, len(hcos)), 6),
            "top1_agreement": round(sum(t1s) / max(1, len(t1s)), 6),
        }

    zeroshot_metrics = _eval_compact(student)

    # Configure surgical + norm healing parameters for Profile B recovery
    heal_suffixes = HEALABLE_SUFFIXES + (
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        "model.norm.weight",
        ".self_attn.o_proj.weight",
        ".linear_attn.out_proj.weight",
    )
    trainable_p: list[torch.nn.Parameter] = []
    trainable_elems = 0
    total_elems = 0
    for name, p in student.named_parameters():
        total_elems += p.numel()
        if any(name.endswith(sfx) for sfx in heal_suffixes):
            if not dry_run:
                p.data = p.data.float()
            p.requires_grad_(True)
            trainable_p.append(p)
            trainable_elems += p.numel()
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(trainable_p, lr=3e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps_compact), eta_min=3e-5)
    student.train()
    use_amp = device.type == "cuda"
    heal_hist: list[dict[str, float]] = []

    for step in range(1, steps_compact + 1):
        bi = (step - 1) % train_ids.shape[0]
        ids = train_ids[bi : bi + 1].to(device)
        tl = t_train_cache[bi][0].to(device).float()
        th_q = t_train_cache[bi][1].to(device).float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            sl, sh = student(ids, return_hidden=True)
        sf = sl.float()
        temp = 1.5
        lpt = F.log_softmax(tl / temp, dim=-1)
        lps = F.log_softmax(sf / temp, dim=-1)
        loss_kl = (lpt.exp() * (lpt - lps)).sum(dim=-1).mean() * (temp * temp)
        loss_h = F.mse_loss(sh.float(), th_q)
        loss = loss_kl + 0.15 * loss_h
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable_p, 1.0).item())
        assert math.isfinite(gn), f"Non-finite grad_norm in Profile B healing step {step}"
        opt.step()
        sched.step()

        kl_v = float((F.log_softmax(tl, dim=-1).exp() * (F.log_softmax(tl, dim=-1) - F.log_softmax(sf, dim=-1))).sum(dim=-1).mean().item())
        if step == 1 or step % max(1, steps_compact // 10) == 0 or step == steps_compact:
            heal_hist.append({"step": float(step), "kl_nats": round(kl_v, 5), "h_mse": round(float(loss_h.item()), 5)})
        done_work += 1
        if step == 1 or step % 5 == 0 or step == steps_compact:
            _tp(f'hecho={done_work} total={total_work} unidad=pasos detalle="Heal Profile-B {step}/{steps_compact} kl={kl_v:.4f}"')

    post_metrics = _eval_compact(student)

    # Re-save healed weights into out_dir shards
    sd = student.state_dict()
    shards_map: dict[str, dict[str, torch.Tensor]] = {}
    for k, sh_name in weight_map_out.items():
        if k in sd:
            t_c = sd[k].detach().cpu()
            if t_c.is_floating_point():
                t_c = t_c.to(save_dtype)
            shards_map.setdefault(sh_name, {})[k] = t_c
    final_bytes = 0
    for sh_name, t_dict in shards_map.items():
        sp = out_dir / sh_name
        save_file(t_dict, str(sp))
        final_bytes += sp.stat().st_size

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": final_bytes, "format": "pt"}, "weight_map": weight_map_out}, indent=2),
        encoding="utf-8",
    )

    size_red_pct = 100.0 * (1.0 - float(final_bytes) / float(max(1, src_backbone_bytes)))
    kl_red_pct = (
        100.0 * (zeroshot_metrics["kl_nats"] - post_metrics["kl_nats"]) / max(1e-9, zeroshot_metrics["kl_nats"])
    )

    report = {
        "profile": "compact",
        "dry_run": bool(dry_run),
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "dimensions": {
            "orig_hidden_size": ckpt.hidden_size,
            "compact_hidden_size": target_d,
            "orig_num_layers": ckpt.num_hidden_layers,
            "compact_num_layers": target_l,
            "mla_c_kv_dim": c_kv,
            "moe_num_experts": moe_experts,
            "moe_top_k": 2,
        },
        "slicegpt_retained_variance": round(retained_var, 6),
        "bi_scores": [round(b, 6) for b in bi_scores],
        "kept_layer_indices": kept_indices,
        "pruned_layer_indices": pruned_indices,
        "size_metrics": {
            "src_backbone_bf16_bytes": src_backbone_bytes,
            "compact_bf16_bytes": final_bytes,
            "src_backbone_gb": round(src_backbone_bytes / 1e9, 4),
            "compact_gb": round(final_bytes / 1e9, 4),
            "size_reduction_pct": round(size_red_pct, 2),
            "compact_total_params": total_elems,
            "healing_trainable_params": trainable_elems,
        },
        "healing_steps": steps_compact,
        "zeroshot": zeroshot_metrics,
        "post_healing": post_metrics,
        "kl_reduction_pct": round(kl_red_pct, 2),
        "healing_history": heal_hist,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _tp(
        f'resultado="ok profile_b_compact: size -{size_red_pct:.1f}% ({final_bytes/1e9:.3f} GB), '
        f'KL {zeroshot_metrics["kl_nats"]:.4f}->{post_metrics["kl_nats"]:.4f} (-{kl_red_pct:.1f}%), '
        f'top1={post_metrics["top1_agreement"]:.4f}"'
    )
    del student, opt, sched, t_train_cache, t_eval_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # CRITICAL: Pin GPU strictly BEFORE importing torch!
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.dry_run else str(args.gpu)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    steps_h2 = min(args.steps_h2, 10) if args.dry_run else int(args.steps_h2)
    steps_compact = min(args.steps_compact, 8) if args.dry_run else int(args.steps_compact)
    t0 = time.monotonic()

    _tp("pasos=preparar,h2_staged_ab,profile_b_compact")

    temp_ctx = tempfile.TemporaryDirectory(prefix="soliton_h2_profB_dry_") if args.dry_run else None
    try:
        if args.dry_run:
            assert temp_ctx is not None
            tmp = pathlib.Path(temp_ctx.name)
            out_h2_report = args.out_h2_report or (tmp / "h2_staged_08b_report.json")
            out_compact_dir = args.out_compact_dir or (tmp / "qwen35_08b_compact_profile_b")
            out_compact_report = args.out_compact_report or (tmp / "profile_b_08b_report.json")
            synth_src_dir = tmp / "synth_qwen35_src"
        else:
            out_h2_report = args.out_h2_report or DEFAULT_H2_REPORT
            out_compact_dir = args.out_compact_dir or DEFAULT_COMPACT_DIR
            out_compact_report = args.out_compact_report or DEFAULT_COMPACT_REPORT
            synth_src_dir = args.teacher_dir

        lock_ctx = (
            nullcontext()
            if args.dry_run
            else sysguard.CandadoGPU(
                gpu_id=args.gpu,
                nombre="soliton_08b_h2_staged_profile_b",
                min_vram_gb=12.0,
                min_ram_gb=10.0,
                min_disk_gb=25.0,
                set_cuda_env=False,
            )
        )

        with lock_ctx:
            import torch  # noqa: PLC0415

            from soliton_transmute.healing import Qwen35ReferenceTextLM  # noqa: PLC0415
            from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM  # noqa: PLC0415

            torch.manual_seed(args.seed)
            device = torch.device("cpu" if args.dry_run else "cuda:0")
            base_dtype = torch.float32 if args.dry_run else torch.bfloat16

            # --------------------------------------------------------------
            # Stage 1: preparar
            # --------------------------------------------------------------
            _tp('fase=preparar tope=300 detalle="Preparando curriculum NC^1, NIAH y ancla de lenguaje"')
            _tp('hecho=0 total=3 unidad=pasos detalle="Cargando tokenizer y modelos base"')

            if args.dry_run:
                tok = _SimpleTokenizerAdapter(None, vocab_size=512)
                teacher_h2, base_student_h2 = _build_synthetic_h2_models(args.seed, device)
                _build_synthetic_qwen_for_profile_b(synth_src_dir, args.seed + 7)
            else:
                from transformers import AutoTokenizer

                hf_tok = AutoTokenizer.from_pretrained(str(args.teacher_dir), local_files_only=True, trust_remote_code=False)
                base_student_h2 = SolitonCoreForCausalLM.from_pretrained(args.bridge_dir, device=device, dtype=base_dtype)
                tok = _SimpleTokenizerAdapter(hf_tok, vocab_size=base_student_h2.config.vocab_size)
                teacher_h2 = Qwen35ReferenceTextLM.from_pretrained(args.teacher_dir, device=device, dtype=base_dtype)

            _tp('hecho=1 total=3 unidad=pasos detalle="Construyendo splits disjuntos NC^1/NIAH/Lenguaje"')
            curriculum = _build_curriculum(tok, args.calib_jsonl, dry_run=args.dry_run, seed=args.seed)

            _tp('hecho=2 total=3 unidad=pasos detalle="Precalculando logits Teacher para ancla KL (lambda=2.0)"')
            teacher_lang_train: list[tuple[torch.Tensor, torch.Tensor]] = []
            teacher_lang_test: list[tuple[torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                for seq_ids in curriculum["lang_train_ids"]:
                    ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
                    tl, th = teacher_h2(ids, return_hidden=True)
                    teacher_lang_train.append((tl.cpu(), th.cpu()))
                for seq_ids in curriculum["lang_test_ids"]:
                    ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
                    tl, th = teacher_h2(ids, return_hidden=True)
                    teacher_lang_test.append((tl.cpu(), th.cpu()))
            del teacher_h2
            if device.type == "cuda":
                torch.cuda.empty_cache()

            rng = random.Random(args.seed + 1337)
            step_schedule = [
                (
                    rng.randrange(len(curriculum["nc1_train"])),
                    rng.randrange(len(curriculum["niah_train"])),
                    rng.randrange(len(curriculum["lang_train_ids"])),
                )
                for _ in range(steps_h2)
            ]

            _tp('hecho=3 total=3 unidad=pasos detalle="Curriculum listo"')
            _tp(f'resultado="ok preparar: {curriculum["counts"]}"')

            # --------------------------------------------------------------
            # Stage 2: h2_staged_ab (Control vs H2-Only)
            # --------------------------------------------------------------
            total_ab_steps = 2 * steps_h2
            warmup_h2 = min(20, max(2, steps_h2 // 5)) if args.dry_run else 20
            _tp(
                f'fase=h2_staged_ab tope=3600 detalle="A/B H2-Only ({steps_h2} pasos/brazo, '
                f'lr=5e-5, warmup={warmup_h2}, clip=0.5, lambda_kl=2.0)"'
            )
            _tp(f'hecho=0 total={total_ab_steps} unidad=pasos detalle="Evaluando baseline step-0"')

            base_sd_cpu = {k: v.detach().cpu().clone() for k, v in base_student_h2.state_dict().items()}
            _reset_all_solitonic_to_step0(base_student_h2)
            baseline_eval = _evaluate_h2_arm(base_student_h2, curriculum, teacher_lang_test, device=device)

            # Arm 1: Control (Vanilla GDN)
            ctrl_params, ctrl_stats = _configure_h2_staged_arm(
                base_student_h2, arm="control", promote_fp32=(not args.dry_run)
            )
            ctrl_hist = _train_h2_arm(
                base_student_h2,
                ctrl_params,
                curriculum,
                teacher_lang_train,
                step_schedule,
                arm_name="control_vanilla",
                lr=5e-5,
                warmup_steps=warmup_h2,
                grad_clip=0.5,
                lambda_kl=2.0,
                device=device,
                progress_offset=0,
                progress_total=total_ab_steps,
            )
            ctrl_eval = _evaluate_h2_arm(base_student_h2, curriculum, teacher_lang_test, device=device)

            # Restore exact step-0 checkpoint for equal-budget Arm 2: H2-Only Treatment
            base_student_h2.load_state_dict({k: v.to(device=device) for k, v in base_sd_cpu.items()}, strict=True)
            base_student_h2 = base_student_h2.to(device=device, dtype=base_dtype)

            h2_params, h2_stats = _configure_h2_staged_arm(
                base_student_h2, arm="h2_only", promote_fp32=(not args.dry_run)
            )
            h2_hist = _train_h2_arm(
                base_student_h2,
                h2_params,
                curriculum,
                teacher_lang_train,
                step_schedule,
                arm_name="treatment_h2_only",
                lr=5e-5,
                warmup_steps=warmup_h2,
                grad_clip=0.5,
                lambda_kl=2.0,
                device=device,
                progress_offset=steps_h2,
                progress_total=total_ab_steps,
            )
            h2_eval = _evaluate_h2_arm(base_student_h2, curriculum, teacher_lang_test, device=device)

            # Strict isolation invariant checks for H2-Only!
            hp = h2_eval["learned_physics"]
            assert hp["gl_strength_max"] == 0.0, f"H2-Only leaked GL: {hp}"
            assert hp["max_abs_bbp_delta_g"] == 0.0, f"H2-Only leaked BBP: {hp}"
            assert hp["max_abs_darboux_lambda_sol"] == 0.0, f"H2-Only leaked Darboux: {hp}"

            h2_deltas = {
                "nc1_nll_delta": round(h2_eval["nc1_heldout"]["answer_nll"] - ctrl_eval["nc1_heldout"]["answer_nll"], 6),
                "nc1_exact_delta": round(h2_eval["nc1_heldout"]["exact_match_acc"] - ctrl_eval["nc1_heldout"]["exact_match_acc"], 6),
                "niah_nll_delta": round(h2_eval["niah_heldout"]["answer_nll"] - ctrl_eval["niah_heldout"]["answer_nll"], 6),
                "niah_exact_delta": round(h2_eval["niah_heldout"]["exact_match_acc"] - ctrl_eval["niah_heldout"]["exact_match_acc"], 6),
                "kl_delta": round(h2_eval["language_anchor_heldout"]["kl_nats"] - ctrl_eval["language_anchor_heldout"]["kl_nats"], 6),
            }
            h2_report = {
                "experiment": "h2_staged_ab_08b",
                "dry_run": bool(args.dry_run),
                "config": {
                    "steps_per_arm": steps_h2,
                    "lr": 5e-5,
                    "warmup_steps": warmup_h2,
                    "grad_clip": 0.5,
                    "lambda_kl": 2.0,
                    "seed": args.seed,
                },
                "curriculum_counts": curriculum["counts"],
                "baseline_step0": baseline_eval,
                "control_vanilla_gdn": {
                    "param_stats": ctrl_stats,
                    "train_history": ctrl_hist,
                    "heldout": ctrl_eval,
                },
                "treatment_h2_only": {
                    "param_stats": h2_stats,
                    "train_history": h2_hist,
                    "heldout": h2_eval,
                },
                "deltas_h2_minus_control": h2_deltas,
            }
            out_h2_report.parent.mkdir(parents=True, exist_ok=True)
            out_h2_report.write_text(json.dumps(h2_report, indent=2), encoding="utf-8")

            _tp(
                f'resultado="ok h2_staged_ab: KL ctrl={ctrl_eval["language_anchor_heldout"]["kl_nats"]:.4f} '
                f'h2={h2_eval["language_anchor_heldout"]["kl_nats"]:.4f}, '
                f'dNC1_nll={h2_deltas["nc1_nll_delta"]:+.4f}, dNIAH_nll={h2_deltas["niah_nll_delta"]:+.4f}, '
                f'SO2={hp["max_abs_theta_so2_rad"]:.4f}rad, GL=BBP=Darboux=0"'
            )

            del base_student_h2, base_sd_cpu, teacher_lang_train, teacher_lang_test
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # --------------------------------------------------------------
            # Stage 3: profile_b_compact
            # --------------------------------------------------------------
            compact_report = _run_profile_b_compact(
                synth_src_dir,
                out_compact_dir,
                out_compact_report,
                calib_jsonl=args.calib_jsonl,
                steps_compact=steps_compact,
                dry_run=args.dry_run,
                device=device,
                seed=args.seed,
            )

            print("\n=== H2_STAGED_AND_PROFILE_B_SUMMARY ===", flush=True)
            print(
                json.dumps(
                    {
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "h2_staged_deltas": h2_deltas,
                        "h2_physics": hp,
                        "h2_kl_control": ctrl_eval["language_anchor_heldout"]["kl_nats"],
                        "h2_kl_treatment": h2_eval["language_anchor_heldout"]["kl_nats"],
                        "profile_b_size_reduction_pct": compact_report["size_metrics"]["size_reduction_pct"],
                        "profile_b_zeroshot": compact_report["zeroshot"],
                        "profile_b_post_healing": compact_report["post_healing"],
                        "profile_b_kl_reduction_pct": compact_report["kl_reduction_pct"],
                    },
                    indent=2,
                ),
                flush=True,
            )
            return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
