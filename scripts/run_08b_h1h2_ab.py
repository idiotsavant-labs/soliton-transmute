#!/usr/bin/env python3
"""Controlled Equal-Budget H1+H2 A/B Falsification Experiment on Qwen3.5-0.8B Soliton-Bridge.

Tests whether unlocking Solitonic-GDN physics (``SO(2)^{64}`` gauge rotation, Householder-Cayley
``beta in (0, 2)``, anisotropic BBP decay, live Split-Subspace Ginzburg-Landau filter, and
24-slot Darboux-Split Modern Hopfield memory) outperforms an equal-budget Vanilla-GDN control
on strictly held-out ``NC^1`` state-tracking and dense multi-KV ``NIAH`` benchmarks while
preserving language modeling fidelity via exact ``KL(BF16_08B || student)`` anchoring.

Runs strictly on GPU ``--gpu`` (default 1, NEVER GPU 0) under ``sysguard.CandadoGPU``
(or 100%% on CPU with ``--dry-run`` on a tiny 2-layer synthetic model for 8 steps).

Emits linear ``@@TP hecho=<val> total=<max> unidad=<unit>`` progress in all 4 stages:
  ``preparar_curriculum,entrenar_control_vanilla,entrenar_solitonico_h1h2,evaluar_ab_heldout``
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
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_BRIDGE_DIR = ROOT / "outputs" / "qwen35_08b_soliton_bridge"
DEFAULT_TEACHER_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.5_0.8b_bf16")
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_OUT_DIR = ROOT / "outputs" / "qwen35_08b_soliton_evolved"
DEFAULT_OUT_REPORT = ROOT / "outputs" / "h1_h2_08b_ab_report.json"

# Exact parameter suffixes for Control vs Treatment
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

SOLITONIC_H1H2_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.so2_A.weight",
    ".linear_attn.so2_B.weight",
    ".linear_attn.in_proj_b_delta.weight",
    ".linear_attn.in_proj_b_delta.bias",
    ".linear_attn.bbp_delta_g",
    ".linear_attn.gl_strength_logit",
    ".linear_attn.darboux.salience_proj.weight",
    ".linear_attn.darboux.salience_proj.bias",
    ".linear_attn.darboux.lambda_sol",
    ".linear_attn.darboux.log_hopfield_beta",
    ".linear_attn.darboux.write_temp",
    ".linear_attn.darboux.usage_penalty",
)

_RE_DRY_TOK = re.compile(r"\s+|[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Controlled H1+H2 A/B experiment on 0.8B Soliton-Bridge (GPU 1 or --dry-run CPU)."
    )
    p.add_argument("--gpu", type=int, default=1, help="Physical GPU index (default: 1, NEVER 0).")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 100%% on CPU with a tiny 2-layer synthetic model for 8 steps.",
    )
    p.add_argument(
        "--bridge-dir",
        type=pathlib.Path,
        default=DEFAULT_BRIDGE_DIR,
        help="Input 0.8B Soliton-Bridge checkpoint directory.",
    )
    p.add_argument(
        "--teacher-dir",
        type=pathlib.Path,
        default=DEFAULT_TEACHER_DIR,
        help="Reference BF16 Qwen3.5-0.8B teacher directory.",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help="Stratified calib_v3_27b.jsonl for language anchor sequences.",
    )
    p.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for evolved Treatment Soliton-Core checkpoint (< 1.8 GB).",
    )
    p.add_argument(
        "--out-report",
        type=pathlib.Path,
        default=DEFAULT_OUT_REPORT,
        help="Output JSON path for full A/B comparison report.",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=220,
        help="Training steps per arm (default: 220; capped to 8 in --dry-run).",
    )
    p.add_argument("--lr", type=float, default=4e-4, help="Peak AdamW learning rate (default: 4e-4).")
    p.add_argument(
        "--lambda-kl",
        type=float,
        default=0.5,
        help="Weight on exact KL(BF16_08B || student) language anchor loss (default: 0.5).",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Tokenized Curriculum Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskedSample:
    """Single tokenized sequence with exact answer-token span ``[answer_start, len(input_ids))``."""

    sample_id: str
    family: str  # "nc1" | "niah"
    task: str  # "paridad_binaria" | "contador_modular" | "profundidad_parentesis" | "niah_K16" ...
    input_ids: list[int]
    answer_start: int
    answer_text: str


class _SimpleTokenizerAdapter:
    """Unified wrapper over HuggingFace AutoTokenizer (real mode) or lexical hash (dry-run)."""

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
    """Tokenize ``prompt`` + ``" " + answer_text`` preserving 100% of answer tokens."""
    p_ids = tok.encode(prompt)
    a_ids = tok.encode(" " + answer_text)
    if not a_ids:
        a_ids = [1]
    max_prompt = max(4, max_seq_len - len(a_ids))
    if len(p_ids) > max_prompt:
        p_ids = p_ids[-max_prompt:]
    full_ids = p_ids + a_ids
    return MaskedSample(
        sample_id=sample_id,
        family=family,
        task=task,
        input_ids=full_ids,
        answer_start=len(p_ids),
        answer_text=answer_text,
    )


def _format_compact_niah(
    inst: Any,
    tok: _SimpleTokenizerAdapter,
    *,
    max_seq_len: int,
) -> tuple[str, str]:
    """Pack all ``K`` bindings from ``generar_niah_multi_kv`` + query cleanly within ``max_seq_len``.

    Guarantees 100% of the ``K`` bindings and the queried key-value pair remain inside
    the ``T <= max_seq_len`` window (never truncated away!).
    """
    q_key = inst.claves_consultadas[0]
    items = list(inst.pares_kv.items())
    q_idx = next(i for i, (k, _) in enumerate(items) if k == q_key)

    # Try full values first, then progressively compact formatting so all K entries fit
    for val_len in (10, 6, 4, 3):
        pairs_str = " ".join(f"k{i}={v[:val_len]}" for i, (_, v) in enumerate(items))
        q_val = items[q_idx][1][:val_len]
        prompt = f"KV({inst.n_claves}): {pairs_str}\nRecall k{q_idx} =>"
        p_len = len(tok.encode(prompt))
        a_len = len(tok.encode(" " + q_val))
        if p_len + a_len <= max_seq_len:
            return prompt, q_val

    # Ultimate compact fallback (e.g. tiny dry-run T=96 with K=64)
    pairs_str = " ".join(f"{i}:{v[:2]}" for i, (_, v) in enumerate(items))
    q_val = items[q_idx][1][:2]
    prompt = f"KV {pairs_str} ?{q_idx}="
    return prompt, q_val


def build_curriculum(
    tok: _SimpleTokenizerAdapter,
    calib_jsonl: pathlib.Path,
    *,
    dry_run: bool,
    seed: int,
) -> dict[str, Any]:
    """Build strictly disjoint train & held-out NC^1, NIAH, and language-anchor splits."""
    from soliton_transmute.eval_suite.nc1_and_niah import (
        generar_contador_modular,
        generar_niah_multi_kv,
        generar_paridad_binaria,
        generar_profundidad_parentesis,
    )
    from soliton_transmute.transmuter import DEFAULT_CALIB_TEXTS

    n_nc1_per_task_train = 6 if dry_run else 32  # 3 * 32 = 96 train
    n_nc1_per_task_test = 3 if dry_run else 16  # 3 * 16 = 48 held-out test
    n_niah_train = 6 if dry_run else 32
    n_niah_test = 3 if dry_run else 16
    n_lang_train = 4 if dry_run else 16
    n_lang_test = 2 if dry_run else 8

    max_t_nc1 = 96 if dry_run else 256
    max_t_niah = 96 if dry_run else 256
    t_lang = 48 if dry_run else 128

    nc1_train: list[MaskedSample] = []
    nc1_test: list[MaskedSample] = []

    def _add_nc1_split(dest: list[MaskedSample], count_per_task: int, seed_offset: int) -> None:
        # 1) paridad_binaria (L in [16..48])
        for i in range(count_per_task):
            s = seed + seed_offset + 1000 + i
            length = 16 + ((i * 7) % 33)  # 16..48
            if dry_run:
                length = 16 + ((i * 4) % 13)
            inst = generar_paridad_binaria(
                longitud=length,
                semilla=s,
                con_distractores=(i % 2 == 1),
            )
            dest.append(
                _make_masked_sample(
                    tok,
                    sample_id=inst.id,
                    family="nc1",
                    task="paridad_binaria",
                    prompt=inst.prompt,
                    answer_text=str(inst.respuesta_esperada),
                    max_seq_len=max_t_nc1,
                )
            )

        # 2) contador_modular (M in [5, 7], L in [16..40])
        for i in range(count_per_task):
            s = seed + seed_offset + 2000 + i
            mod = 5 if (i % 2 == 0) else 7
            length = 16 + ((i * 5) % 25)  # 16..40
            if dry_run:
                length = 16 + ((i * 3) % 10)
            inst = generar_contador_modular(longitud=length, modulo=mod, semilla=s)
            dest.append(
                _make_masked_sample(
                    tok,
                    sample_id=inst.id,
                    family="nc1",
                    task="contador_modular",
                    prompt=inst.prompt,
                    answer_text=str(inst.respuesta_esperada),
                    max_seq_len=max_t_nc1,
                )
            )

        # 3) profundidad_parentesis (Dyck-3, L in [16..40])
        for i in range(count_per_task):
            s = seed + seed_offset + 3000 + i
            length = 16 + ((i * 6) % 25)  # 16..40
            if dry_run:
                length = 16 + ((i * 4) % 10)
            inst = generar_profundidad_parentesis(
                longitud=length,
                semilla=s,
                inyectar_desbalance=(i % 2 == 1),
            )
            ans_json = json.dumps(inst.respuesta_esperada, separators=(",", ":"), ensure_ascii=False)
            dest.append(
                _make_masked_sample(
                    tok,
                    sample_id=inst.id,
                    family="nc1",
                    task="profundidad_parentesis",
                    prompt=inst.prompt,
                    answer_text=ans_json,
                    max_seq_len=max_t_nc1,
                )
            )

    _add_nc1_split(nc1_train, n_nc1_per_task_train, seed_offset=0)
    _add_nc1_split(nc1_test, n_nc1_per_task_test, seed_offset=50000)

    # Verify strict train/test disjointness on NC^1
    train_ids_nc1 = {x.sample_id for x in nc1_train}
    test_ids_nc1 = {x.sample_id for x in nc1_test}
    assert train_ids_nc1.isdisjoint(test_ids_nc1), "NC^1 train/test overlap detected!"

    # NIAH (K in [16, 32, 64])
    k_choices = (16, 32, 64)
    niah_train: list[MaskedSample] = []
    niah_test: list[MaskedSample] = []

    def _add_niah_split(dest: list[MaskedSample], count: int, seed_offset: int) -> None:
        for i in range(count):
            k_val = k_choices[i % len(k_choices)]
            if dry_run:
                k_val = (16, 24, 32)[i % 3]
            s = seed + seed_offset + 4000 + i
            inst = generar_niah_multi_kv(
                n_claves=k_val,
                longitud_objetivo_tokens=256,
                n_consultas=1,
                estilo_relleno="prosa",
                dispersion="uniforme",
                semilla=s,
            )
            prompt, q_val = _format_compact_niah(inst, tok, max_seq_len=max_t_niah)
            dest.append(
                _make_masked_sample(
                    tok,
                    sample_id=inst.id,
                    family="niah",
                    task=f"niah_K{k_val}",
                    prompt=prompt,
                    answer_text=q_val,
                    max_seq_len=max_t_niah,
                )
            )

    _add_niah_split(niah_train, n_niah_train, seed_offset=0)
    _add_niah_split(niah_test, n_niah_test, seed_offset=60000)
    assert {x.sample_id for x in niah_train}.isdisjoint({x.sample_id for x in niah_test})

    # Language Anchor sequences from calib_v3_27b.jsonl (strictly disjoint train=16, test=8)
    raw_lang_texts: list[str] = []
    if calib_jsonl.is_file():
        with open(calib_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    txt = str(rec.get("text", "")).strip()
                    if len(txt) >= 120:
                        raw_lang_texts.append(txt[:2000])
                except json.JSONDecodeError:
                    continue
    if len(raw_lang_texts) < (n_lang_train + n_lang_test):
        raw_lang_texts.extend(DEFAULT_CALIB_TEXTS * 4)

    rng = random.Random(seed + 999)
    indices = list(range(len(raw_lang_texts)))
    rng.shuffle(indices)
    selected_lang = [raw_lang_texts[i] for i in indices[: n_lang_train + n_lang_test]]

    def _to_fixed_lang_seqs(texts: Sequence[str], seq_len: int) -> list[list[int]]:
        out: list[list[int]] = []
        for txt in texts:
            ids = tok.encode(txt)
            if not ids:
                ids = [tok.eos_id]
            while len(ids) < seq_len:
                ids.extend(ids[: seq_len - len(ids)])
            out.append(ids[:seq_len])
        return out

    lang_train_ids = _to_fixed_lang_seqs(selected_lang[:n_lang_train], t_lang)
    lang_test_ids = _to_fixed_lang_seqs(selected_lang[n_lang_train : n_lang_train + n_lang_test], t_lang)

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
# Arm Configuration (Vanilla-GDN Control vs Solitonic-GDN H1+H2 Treatment)
# ---------------------------------------------------------------------------


def _reset_solitonic_adapters_to_step0(model: Any) -> None:
    """Reset all Solitonic-GDN H1+H2 adapters to exact step-0 identity (Vanilla-GDN parity)."""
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


def configure_ab_arm(
    model: Any,
    *,
    arm: str,
    promote_fp32: bool,
    gl_init_logit_treatment: float = -1.1,
) -> tuple[list[Any], dict[str, Any]]:
    """Configure exact trainable vs frozen parameters for ``control`` or ``treatment``."""
    import torch

    if arm not in ("control", "treatment"):
        raise ValueError(f"Unknown arm: {arm}")

    _reset_solitonic_adapters_to_step0(model)

    if arm == "treatment":
        # Activate Split-Subspace Ginzburg-Landau live in Treatment!
        with torch.no_grad():
            for layer in model.model.layers:
                gdn = getattr(layer, "linear_attn", None)
                if gdn is None:
                    continue
                gdn._gl_enabled_step0.fill_(True)
                gdn.gl_strength_logit.fill_(gl_init_logit_treatment)
        allowed_suffixes = BASE_TRAINABLE_SUFFIXES + SOLITONIC_H1H2_SUFFIXES
    else:
        allowed_suffixes = BASE_TRAINABLE_SUFFIXES

    trainable: list[Any] = []
    trainable_names: list[str] = []
    trainable_elems = 0
    total_elems = 0

    for name, param in model.named_parameters():
        total_elems += param.numel()
        if any(name.endswith(sfx) for sfx in allowed_suffixes):
            if promote_fp32:
                param.data = param.data.float()
            param.requires_grad_(True)
            trainable.append(param)
            trainable_names.append(name)
            trainable_elems += param.numel()
        else:
            param.requires_grad_(False)

    stats = {
        "arm": arm,
        "trainable_tensors": len(trainable),
        "trainable_params": trainable_elems,
        "total_params": total_elems,
        "trainable_pct": round(100.0 * trainable_elems / max(1, total_elems), 4),
    }
    return trainable, stats


# ---------------------------------------------------------------------------
# Masked Answer Loss, Training Loop, Held-Out Eval & Physics Telemetry
# ---------------------------------------------------------------------------


def _answer_masked_ce_loss(
    logits: Any,
    input_ids: Any,
    answer_start: int,
) -> tuple[Any, int, int, bool]:
    """Compute exact causal CE loss & token accuracy strictly over ``[answer_start, T)``."""
    import torch
    import torch.nn.functional as F

    # logits[:, t] predicts input_ids[:, t + 1]
    t_len = input_ids.shape[1]
    pos_start = max(0, answer_start - 1)
    pos_end = t_len - 1
    assert pos_end > pos_start, f"Empty answer span: answer_start={answer_start}, T={t_len}"

    pred_logits = logits[:, pos_start:pos_end, :].float()  # [1, L_ans, V]
    targets = input_ids[:, pos_start + 1 : pos_end + 1]  # [1, L_ans]
    loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), targets.reshape(-1))

    with torch.no_grad():
        preds = pred_logits.argmax(dim=-1)
        matches = preds == targets
        n_tok = int(targets.numel())
        n_correct = int(matches.sum().item())
        exact_seq = bool(matches.all().item())

    return loss, n_correct, n_tok, exact_seq


def _train_arm(
    model: Any,
    trainable_params: list[Any],
    curriculum: dict[str, Any],
    teacher_lang_train: list[tuple[Any, Any]],
    step_schedule: list[tuple[int, int, int]],
    *,
    arm_name: str,
    phase_name: str,
    lr: float,
    lambda_kl: float,
    device: Any,
) -> list[dict[str, float]]:
    """Run equal-budget AdamW cosine training with identical batches across both arms."""
    import torch

    from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics

    steps = len(step_schedule)
    _tp(f'fase={phase_name} tope=3600 detalle="Entrenando brazo {arm_name} ({steps} pasos, AdamW coseno)"')
    _tp(f'hecho=0 total={steps} unidad=pasos detalle="Iniciando {arm_name}"')

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

    def _lr_lambda(step_idx: int) -> float:
        warmup = max(2, steps // 15)
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    model.train()
    use_amp = device.type == "cuda"
    nc1_train: list[MaskedSample] = curriculum["nc1_train"]
    niah_train: list[MaskedSample] = curriculum["niah_train"]
    lang_train_ids: list[list[int]] = curriculum["lang_train_ids"]

    history: list[dict[str, float]] = []

    for step_idx, (i_nc1, i_niah, i_lang) in enumerate(step_schedule, start=1):
        optimizer.zero_grad(set_to_none=True)

        # Sub-batch 1: NC^1 masked answer CE
        s_nc1 = nc1_train[i_nc1]
        ids_nc1 = torch.tensor([s_nc1.input_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits_nc1 = model(ids_nc1)
        loss_nc1, _, _, _ = _answer_masked_ce_loss(logits_nc1, ids_nc1, s_nc1.answer_start)
        loss_nc1.backward()
        l_nc1_val = float(loss_nc1.item())
        del logits_nc1, loss_nc1, ids_nc1

        # Sub-batch 2: NIAH masked retrieved-value CE
        s_niah = niah_train[i_niah]
        ids_niah = torch.tensor([s_niah.input_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits_niah = model(ids_niah)
        loss_niah, _, _, _ = _answer_masked_ce_loss(logits_niah, ids_niah, s_niah.answer_start)
        loss_niah.backward()
        l_niah_val = float(loss_niah.item())
        del logits_niah, loss_niah, ids_niah

        # Sub-batch 3: Language anchor exact KL(BF16_08B || student)
        ids_lang = torch.tensor([lang_train_ids[i_lang]], dtype=torch.long, device=device)
        t_logits = teacher_lang_train[i_lang][0].to(device)
        t_hidden = teacher_lang_train[i_lang][1].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            s_logits, s_hidden = model(ids_lang, return_hidden=True)
        kl_loss, kl_t1, _, _ = compute_exact_kl_and_hidden_metrics(
            t_logits, s_logits, t_hidden, s_hidden, temperature=1.0
        )
        (lambda_kl * kl_loss).backward()
        del s_logits, s_hidden, t_logits, t_hidden, kl_loss, ids_lang

        # Verify finite gradients
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        assert math.isfinite(grad_norm), f"Non-finite gradient norm in {arm_name} at step {step_idx}"
        optimizer.step()
        scheduler.step()

        total_loss = l_nc1_val + l_niah_val + lambda_kl * kl_t1
        if step_idx == 1 or step_idx % max(1, steps // 10) == 0 or step_idx == steps:
            history.append(
                {
                    "step": float(step_idx),
                    "total_loss": round(total_loss, 5),
                    "nc1_loss": round(l_nc1_val, 5),
                    "niah_loss": round(l_niah_val, 5),
                    "kl_nats": round(kl_t1, 5),
                    "grad_norm": round(grad_norm, 4),
                }
            )
        if step_idx == 1 or step_idx % 5 == 0 or step_idx == steps:
            _tp(
                f'hecho={step_idx} total={steps} unidad=pasos '
                f'detalle="{arm_name} nc1={l_nc1_val:.3f} niah={l_niah_val:.3f} kl={kl_t1:.4f}"'
            )

    del optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _tp(
        f'resultado="ok {phase_name}: {steps} pasos, final nc1={history[-1]["nc1_loss"]:.3f} '
        f'niah={history[-1]["niah_loss"]:.3f} kl={history[-1]["kl_nats"]:.4f}"'
    )
    return history


def _inspect_learned_physics(
    model: Any,
    probe_samples: Sequence[MaskedSample],
    *,
    device: Any,
) -> dict[str, Any]:
    """Measure exact learned H1+H2 physics magnitudes on real held-out forward activations."""
    import torch

    from soliton_transmute.operators.solitonic_gdn import (
        accumulate_so2_phase_fp64,
        householder_cayley_beta,
    )

    model.eval()
    max_abs_dtheta = 0.0
    max_abs_cum_theta = 0.0
    beta_gt_1_count = 0
    beta_total_count = 0
    max_beta_val = 0.0
    gl_strengths: list[float] = []
    max_abs_bbp_delta_g = 0.0
    max_abs_lambda_sol = 0.0
    max_abs_so2_b = 0.0
    max_abs_b_delta = 0.0

    # Static parameter norms across all GDN layers
    for layer in model.model.layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        max_abs_so2_b = max(max_abs_so2_b, float(gdn.so2_B.weight.detach().float().abs().max().item()))
        max_abs_b_delta = max(
            max_abs_b_delta,
            float(gdn.in_proj_b_delta.weight.detach().float().abs().max().item()),
            float(gdn.in_proj_b_delta.bias.detach().float().abs().max().item()),
        )
        max_abs_bbp_delta_g = max(max_abs_bbp_delta_g, float(gdn.bbp_delta_g.detach().float().abs().max().item()))
        max_abs_lambda_sol = max(max_abs_lambda_sol, float(gdn.darboux.lambda_sol.detach().float().abs().max().item()))
        gl_live = bool(gdn._gl_enabled_step0.item())
        gl_val = float(torch.sigmoid(gdn.gl_strength_logit.detach().float()).item()) if gl_live else 0.0
        gl_strengths.append(gl_val)

    # Dynamic forward probe on held-out sequences to measure actual theta_SO2 and beta > 1.0 fraction
    hooks: list[Any] = []

    def _make_hook(gdn_mod: Any) -> Any:
        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            nonlocal max_abs_dtheta, max_abs_cum_theta, beta_gt_1_count, beta_total_count, max_beta_val
            x = inputs[0]
            b, seq_len, _ = x.shape
            d_theta = gdn_mod.so2_B(gdn_mod.so2_A(x)).reshape(
                b, seq_len, gdn_mod.num_v_heads, gdn_mod.n_so2_planes
            ).transpose(1, 2)
            d_max = float(d_theta.float().abs().max().item())
            if d_max > max_abs_dtheta:
                max_abs_dtheta = d_max
            if d_max > 0.0:
                theta_fp64, _ = accumulate_so2_phase_fp64(d_theta, chunk_size=gdn_mod.chunk_size)
                # Map wrapped phase [0, 2*pi) to signed angular displacement in [-pi, pi]
                signed_theta = torch.where(theta_fp64 > math.pi, theta_fp64 - 2.0 * math.pi, theta_fp64)
                c_max = float(signed_theta.abs().max().item())
                if c_max > max_abs_cum_theta:
                    max_abs_cum_theta = c_max

            b_orig = gdn_mod.in_proj_b(x).transpose(1, 2)
            delta_b = gdn_mod.in_proj_b_delta(x).transpose(1, 2)
            beta = householder_cayley_beta(b_orig, delta_b)
            beta_gt_1_count += int((beta > 1.0).sum().item())
            beta_total_count += int(beta.numel())
            b_max = float(beta.max().item())
            if b_max > max_beta_val:
                max_beta_val = b_max

        return _hook

    for layer in model.model.layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is not None:
            hooks.append(gdn.register_forward_pre_hook(_make_hook(gdn)))

    use_amp = device.type == "cuda"
    try:
        with torch.no_grad():
            for sample in probe_samples[:6]:
                ids = torch.tensor([sample.input_ids], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _ = model(ids)
    finally:
        for h in hooks:
            h.remove()

    return {
        "max_abs_dtheta_so2_rad": round(max_abs_dtheta, 6),
        "max_abs_theta_so2_rad": round(max_abs_cum_theta, 6),
        "frac_beta_gt_1": round(beta_gt_1_count / max(1, beta_total_count), 6),
        "max_beta": round(max_beta_val, 6),
        "gl_strength_mean": round(sum(gl_strengths) / max(1, len(gl_strengths)), 6),
        "gl_strength_max": round(max(gl_strengths), 6) if gl_strengths else 0.0,
        "max_abs_bbp_delta_g": round(max_abs_bbp_delta_g, 6),
        "max_abs_lambda_sol": round(max_abs_lambda_sol, 6),
        "max_abs_so2_B_weight": round(max_abs_so2_b, 6),
        "max_abs_in_proj_b_delta": round(max_abs_b_delta, 6),
    }


def _evaluate_arm_heldout(
    model: Any,
    curriculum: dict[str, Any],
    teacher_lang_test: list[tuple[Any, Any]],
    *,
    device: Any,
) -> dict[str, Any]:
    """Evaluate an arm on strictly held-out NC^1, NIAH, language anchor, and learned physics."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics

    model.eval()
    use_amp = device.type == "cuda"

    def _eval_masked_group(samples: Sequence[MaskedSample]) -> dict[str, Any]:
        by_task: dict[str, dict[str, float]] = {}
        tot_correct = 0
        tot_tokens = 0
        tot_exact = 0
        nlls: list[float] = []

        with torch.no_grad():
            for s in samples:
                ids = torch.tensor([s.input_ids], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(ids)
                loss, n_corr, n_tok, exact = _answer_masked_ce_loss(logits, ids, s.answer_start)
                nll_v = float(loss.item())
                nlls.append(nll_v)
                tot_correct += n_corr
                tot_tokens += n_tok
                tot_exact += int(exact)

                st = by_task.setdefault(
                    s.task,
                    {"n": 0.0, "correct_tok": 0.0, "total_tok": 0.0, "exact_seq": 0.0, "nll_sum": 0.0},
                )
                st["n"] += 1.0
                st["correct_tok"] += float(n_corr)
                st["total_tok"] += float(n_tok)
                st["exact_seq"] += float(int(exact))
                st["nll_sum"] += nll_v

        per_task_out = {
            t: {
                "n": int(st["n"]),
                "token_acc": round(st["correct_tok"] / max(1.0, st["total_tok"]), 6),
                "exact_match_acc": round(st["exact_seq"] / max(1.0, st["n"]), 6),
                "answer_nll": round(st["nll_sum"] / max(1.0, st["n"]), 6),
            }
            for t, st in sorted(by_task.items())
        }
        return {
            "n_instances": len(samples),
            "token_acc": round(tot_correct / max(1, tot_tokens), 6),
            "exact_match_acc": round(tot_exact / max(1, len(samples)), 6),
            "answer_nll": round(sum(nlls) / max(1, len(nlls)), 6),
            "by_task": per_task_out,
        }

    nc1_metrics = _eval_masked_group(curriculum["nc1_test"])
    niah_metrics = _eval_masked_group(curriculum["niah_test"])

    # Held-out Language Anchor KL & top-1 agreement
    lang_test_ids: list[list[int]] = curriculum["lang_test_ids"]
    kls: list[float] = []
    hcos: list[float] = []
    top1s: list[float] = []
    nll_s: list[float] = []
    nll_t: list[float] = []
    with torch.no_grad():
        for i, seq_ids in enumerate(lang_test_ids):
            ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
            t_logits = teacher_lang_test[i][0].to(device)
            t_hidden = teacher_lang_test[i][1].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                s_logits, s_hidden = model(ids, return_hidden=True)
            _, kl_v, hc_v, t1_v = compute_exact_kl_and_hidden_metrics(t_logits, s_logits, t_hidden, s_hidden)
            kls.append(kl_v)
            hcos.append(hc_v)
            top1s.append(t1_v)
            tgt = ids[:, 1:].reshape(-1)
            nll_t.append(float(F.cross_entropy(t_logits[:, :-1, :].float().reshape(-1, t_logits.shape[-1]), tgt).item()))
            nll_s.append(float(F.cross_entropy(s_logits[:, :-1, :].float().reshape(-1, s_logits.shape[-1]), tgt).item()))

    lang_metrics = {
        "n_sequences": len(lang_test_ids),
        "kl_nats": round(sum(kls) / max(1, len(kls)), 6),
        "hidden_cos": round(sum(hcos) / max(1, len(hcos)), 6),
        "top1_agreement": round(sum(top1s) / max(1, len(top1s)), 6),
        "teacher_nll": round(sum(nll_t) / max(1, len(nll_t)), 6),
        "student_nll": round(sum(nll_s) / max(1, len(nll_s)), 6),
    }

    physics = _inspect_learned_physics(
        model,
        list(curriculum["nc1_test"][:4]) + list(curriculum["niah_test"][:2]),
        device=device,
    )

    return {
        "nc1_heldout": nc1_metrics,
        "niah_heldout": niah_metrics,
        "language_anchor_heldout": lang_metrics,
        "learned_physics": physics,
    }


def _save_evolved_checkpoint(
    model: Any,
    *,
    src_bridge_dir: pathlib.Path | None,
    out_dir: pathlib.Path,
    save_dtype: Any,
) -> dict[str, Any]:
    """Save evolved Treatment Soliton-Core checkpoint cleanly (< 1.8 GB on 0.8B)."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    total_bytes = 0

    if src_bridge_dir is not None and (src_bridge_dir / "model.safetensors.index.json").is_file():
        idx_data = json.loads((src_bridge_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(idx_data["weight_map"])

        # Ensure every tensor in state_dict has a shard assignment
        for k in sd:
            if k not in weight_map:
                m_layer = re.match(r"model\.layers\.(\d+)\.", k)
                if m_layer:
                    weight_map[k] = f"layer_{int(m_layer.group(1)):03d}.safetensors"
                else:
                    weight_map[k] = "embed_and_head.safetensors"

        shards_to_tensors: dict[str, dict[str, Any]] = {}
        for k, shard in weight_map.items():
            if k in sd:
                t = sd[k].detach().cpu()
                if t.is_floating_point():
                    t = t.to(save_dtype)
                shards_to_tensors.setdefault(shard, {})[k] = t

        for shard, tensors in shards_to_tensors.items():
            shard_path = out_dir / shard
            save_file(tensors, str(shard_path))
            total_bytes += shard_path.stat().st_size

        idx_data["weight_map"] = {k: v for k, v in weight_map.items() if k in sd}
        idx_data.setdefault("metadata", {})["total_size"] = total_bytes
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(idx_data, indent=2), encoding="utf-8"
        )

        # Copy config.json and tokenizer/aux files from bridge_dir
        if out_dir.resolve() != src_bridge_dir.resolve():
            for fn in src_bridge_dir.iterdir():
                if (
                    fn.is_file()
                    and not fn.name.endswith(".safetensors")
                    and fn.name != "model.safetensors.index.json"
                    and fn.name != "healing_report.json"
                ):
                    shutil.copy2(fn, out_dir / fn.name)
    else:
        # Single-shard export (used in --dry-run synthetic verification)
        model.config.save_pretrained(out_dir)
        tensors = {}
        for k, v in sd.items():
            t = v.detach().cpu()
            if t.is_floating_point():
                t = t.to(save_dtype)
            tensors[k] = t
        sf_path = out_dir / "model.safetensors"
        save_file(tensors, str(sf_path))
        total_bytes = sf_path.stat().st_size

    return {
        "out_dir": str(out_dir),
        "checkpoint_bytes": int(total_bytes),
        "checkpoint_gb": round(total_bytes / 1e9, 4),
    }


def _build_synthetic_dryrun_models(seed: int, device: Any) -> tuple[Any, Any]:
    """Construct a tiny 2-layer SolitonCoreForCausalLM (1 GDN + 1 TransMLA) + matching teacher."""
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
# Main Pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # CRITICAL: Pin device strictly BEFORE importing torch!
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.dry_run else str(args.gpu)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    steps = min(args.steps, 8) if args.dry_run else int(args.steps)
    t0 = time.monotonic()

    _tp("pasos=preparar_curriculum,entrenar_control_vanilla,entrenar_solitonico_h1h2,evaluar_ab_heldout")

    if not args.dry_run:
        if not (args.bridge_dir / "config.json").is_file():
            _tp(f'resultado="MAL preparar_curriculum: falta {args.bridge_dir}/config.json"')
            return 1
        if not (args.teacher_dir / "config.json").is_file():
            _tp(f'resultado="MAL preparar_curriculum: falta {args.teacher_dir}/config.json"')
            return 1

    lock_ctx = (
        nullcontext()
        if args.dry_run
        else sysguard.CandadoGPU(
            gpu_id=args.gpu,
            nombre="soliton_08b_h1h2_ab",
            min_vram_gb=14.0,
            min_ram_gb=12.0,
            min_disk_gb=50.0,
            set_cuda_env=False,
        )
    )

    with lock_ctx:
        import torch  # noqa: PLC0415

        from soliton_transmute.healing import Qwen35ReferenceTextLM  # noqa: PLC0415
        from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM  # noqa: PLC0415

        torch.manual_seed(args.seed)
        device = torch.device("cpu" if args.dry_run else "cuda:0")  # cuda:0 == physical GPU args.gpu
        base_dtype = torch.float32 if args.dry_run else torch.bfloat16

        # ------------------------------------------------------------------
        # Stage 1: preparar_curriculum
        # ------------------------------------------------------------------
        _tp('fase=preparar_curriculum tope=300 detalle="Construyendo curriculum NC1+NIAH+KL y cache teacher"')
        _tp('hecho=0 total=4 unidad=pasos detalle="Cargando tokenizador y modelos"')

        if args.dry_run:
            teacher, base_student = _build_synthetic_dryrun_models(args.seed, device)
            tok = _SimpleTokenizerAdapter(None, vocab_size=base_student.config.vocab_size)
        else:
            from transformers import AutoTokenizer  # noqa: PLC0415

            hf_tok = AutoTokenizer.from_pretrained(
                str(args.teacher_dir), local_files_only=True, trust_remote_code=False
            )
            teacher = Qwen35ReferenceTextLM.from_pretrained(
                args.teacher_dir, device=device, dtype=base_dtype
            )
            base_student = SolitonCoreForCausalLM.from_pretrained(
                args.bridge_dir, device="cpu", dtype=base_dtype
            )
            tok = _SimpleTokenizerAdapter(hf_tok, vocab_size=base_student.config.vocab_size)
        _tp('hecho=1 total=4 unidad=pasos detalle="Modelos y tokenizador cargados"')

        curriculum = build_curriculum(tok, args.calib_jsonl, dry_run=args.dry_run, seed=args.seed)
        c_info = curriculum["counts"]
        _tp(
            f'hecho=2 total=4 unidad=pasos detalle="NC1={c_info["nc1_train"]}/{c_info["nc1_test"]} '
            f'NIAH={c_info["niah_train"]}/{c_info["niah_test"]} Lang={c_info["lang_train"]}/{c_info["lang_test"]}"'
        )

        # Precompute exact teacher logits & hidden states for language anchor train + held-out
        teacher_lang_train: list[tuple[Any, Any]] = []
        teacher_lang_test: list[tuple[Any, Any]] = []
        with torch.no_grad():
            for seq_ids in curriculum["lang_train_ids"]:
                ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
                tl, th = teacher(ids, return_hidden=True)
                teacher_lang_train.append((tl.detach().cpu(), th.detach().cpu()))
            for seq_ids in curriculum["lang_test_ids"]:
                ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
                tl, th = teacher(ids, return_hidden=True)
                teacher_lang_test.append((tl.detach().cpu(), th.detach().cpu()))

        # Free teacher VRAM immediately before training
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        _tp('hecho=3 total=4 unidad=pasos detalle="Cache teacher BF16 precalculado en CPU"')

        # Deterministic identical batch schedule shared across BOTH Control and Treatment
        rng_sched = random.Random(args.seed + 2026)
        step_schedule: list[tuple[int, int, int]] = [
            (
                rng_sched.randrange(len(curriculum["nc1_train"])),
                rng_sched.randrange(len(curriculum["niah_train"])),
                rng_sched.randrange(len(curriculum["lang_train_ids"])),
            )
            for _ in range(steps)
        ]

        # Snapshot exact step-0 base weights (identical starting point for Control & Treatment)
        _reset_solitonic_adapters_to_step0(base_student)
        base_sd = {k: v.detach().cpu().clone() for k, v in base_student.state_dict().items()}
        base_cfg = base_student.config
        del base_student
        gc.collect()

        _tp('hecho=4 total=4 unidad=pasos detalle="Curriculum y snapshot base listos"')
        _tp(
            f'resultado="ok preparar_curriculum: NC1={c_info["nc1_train"]}+{c_info["nc1_test"]} '
            f'NIAH={c_info["niah_train"]}+{c_info["niah_test"]} Lang={c_info["lang_train"]}+{c_info["lang_test"]}"'
        )

        # ------------------------------------------------------------------
        # Stage 2: entrenar_control_vanilla (Vanilla-GDN Control)
        # ------------------------------------------------------------------
        torch.manual_seed(args.seed)
        control_model = SolitonCoreForCausalLM(base_cfg)
        control_model.load_state_dict(base_sd, strict=True)
        control_model = control_model.to(device=device, dtype=base_dtype)

        ctrl_params, ctrl_param_stats = configure_ab_arm(
            control_model, arm="control", promote_fp32=(device.type == "cuda")
        )
        ctrl_history = _train_arm(
            control_model,
            ctrl_params,
            curriculum,
            teacher_lang_train,
            step_schedule,
            arm_name="Control-VanillaGDN",
            phase_name="entrenar_control_vanilla",
            lr=args.lr,
            lambda_kl=args.lambda_kl,
            device=device,
        )
        # Move control weights to CPU before allocating treatment on GPU
        ctrl_trained_sd = {k: v.detach().cpu().clone() for k, v in control_model.state_dict().items()}
        del control_model, ctrl_params
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # ------------------------------------------------------------------
        # Stage 3: entrenar_solitonico_h1h2 (Solitonic-GDN H1+H2 Treatment)
        # ------------------------------------------------------------------
        torch.manual_seed(args.seed)
        treat_model = SolitonCoreForCausalLM(base_cfg)
        treat_model.load_state_dict(base_sd, strict=True)
        treat_model = treat_model.to(device=device, dtype=base_dtype)

        treat_params, treat_param_stats = configure_ab_arm(
            treat_model, arm="treatment", promote_fp32=(device.type == "cuda")
        )
        treat_history = _train_arm(
            treat_model,
            treat_params,
            curriculum,
            teacher_lang_train,
            step_schedule,
            arm_name="Treatment-SolitonicH1H2",
            phase_name="entrenar_solitonico_h1h2",
            lr=args.lr,
            lambda_kl=args.lambda_kl,
            device=device,
        )
        del treat_params

        # ------------------------------------------------------------------
        # Stage 4: evaluar_ab_heldout (Held-out Eval + Save Evolved Checkpoint)
        # ------------------------------------------------------------------
        _tp('fase=evaluar_ab_heldout tope=600 detalle="Evaluando ambos brazos en NC1/NIAH/KL held-out"')
        _tp('hecho=0 total=4 unidad=pasos detalle="Evaluando Treatment (Solitonic-GDN H1+H2)"')

        treat_eval = _evaluate_arm_heldout(treat_model, curriculum, teacher_lang_test, device=device)
        _tp(
            f'hecho=1 total=4 unidad=pasos detalle="Treatment: NC1_acc={treat_eval["nc1_heldout"]["token_acc"]:.3f} '
            f'NIAH_acc={treat_eval["niah_heldout"]["token_acc"]:.3f} KL={treat_eval["language_anchor_heldout"]["kl_nats"]:.4f}"'
        )

        # Save evolved Treatment checkpoint (< 1.8 GB on 0.8B) and free GPU before loading Control
        ckpt_info = _save_evolved_checkpoint(
            treat_model,
            src_bridge_dir=None if args.dry_run else args.bridge_dir,
            out_dir=args.out_dir,
            save_dtype=torch.float32 if args.dry_run else torch.bfloat16,
        )
        del treat_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        _tp(
            f'hecho=2 total=4 unidad=pasos detalle="Checkpoint Treatment guardado ({ckpt_info["checkpoint_gb"]:.3f} GB)"'
        )

        # Evaluate Control on identical held-out splits
        ctrl_eval_model = SolitonCoreForCausalLM(base_cfg)
        ctrl_eval_model.load_state_dict(ctrl_trained_sd, strict=True)
        ctrl_eval_model = ctrl_eval_model.to(device=device, dtype=base_dtype)
        ctrl_eval = _evaluate_arm_heldout(ctrl_eval_model, curriculum, teacher_lang_test, device=device)
        del ctrl_eval_model, ctrl_trained_sd, base_sd
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # Verify Control strictly kept all Solitonic H1+H2 physics at 0!
        cp = ctrl_eval["learned_physics"]
        assert cp["max_abs_so2_B_weight"] == 0.0, f"Control leaked so2_B: {cp}"
        assert cp["max_abs_in_proj_b_delta"] == 0.0, f"Control leaked in_proj_b_delta: {cp}"
        assert cp["max_abs_bbp_delta_g"] == 0.0, f"Control leaked bbp_delta_g: {cp}"
        assert cp["gl_strength_max"] == 0.0, f"Control leaked GL filter: {cp}"
        assert cp["max_abs_lambda_sol"] == 0.0, f"Control leaked Darboux lambda_sol: {cp}"
        assert cp["frac_beta_gt_1"] == 0.0, f"Control leaked beta > 1.0: {cp}"

        _tp(
            f'hecho=3 total=4 unidad=pasos detalle="Control: NC1_acc={ctrl_eval["nc1_heldout"]["token_acc"]:.3f} '
            f'NIAH_acc={ctrl_eval["niah_heldout"]["token_acc"]:.3f} KL={ctrl_eval["language_anchor_heldout"]["kl_nats"]:.4f}"'
        )

        # Compute exact A/B deltas (Treatment - Control)
        delta_ab = {
            "nc1_token_acc_delta": round(
                treat_eval["nc1_heldout"]["token_acc"] - ctrl_eval["nc1_heldout"]["token_acc"], 6
            ),
            "nc1_exact_match_delta": round(
                treat_eval["nc1_heldout"]["exact_match_acc"] - ctrl_eval["nc1_heldout"]["exact_match_acc"], 6
            ),
            "nc1_nll_delta": round(
                treat_eval["nc1_heldout"]["answer_nll"] - ctrl_eval["nc1_heldout"]["answer_nll"], 6
            ),
            "niah_token_acc_delta": round(
                treat_eval["niah_heldout"]["token_acc"] - ctrl_eval["niah_heldout"]["token_acc"], 6
            ),
            "niah_exact_match_delta": round(
                treat_eval["niah_heldout"]["exact_match_acc"] - ctrl_eval["niah_heldout"]["exact_match_acc"], 6
            ),
            "niah_nll_delta": round(
                treat_eval["niah_heldout"]["answer_nll"] - ctrl_eval["niah_heldout"]["answer_nll"], 6
            ),
            "lang_kl_delta": round(
                treat_eval["language_anchor_heldout"]["kl_nats"]
                - ctrl_eval["language_anchor_heldout"]["kl_nats"],
                6,
            ),
            "lang_top1_delta": round(
                treat_eval["language_anchor_heldout"]["top1_agreement"]
                - ctrl_eval["language_anchor_heldout"]["top1_agreement"],
                6,
            ),
        }

        report = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "dry_run_cpu" if args.dry_run else "gpu1_08b_real",
            "elapsed_s": round(time.monotonic() - t0, 2),
            "config": {
                "bridge_dir": str(args.bridge_dir),
                "teacher_dir": str(args.teacher_dir),
                "calib_jsonl": str(args.calib_jsonl),
                "steps_per_arm": steps,
                "lr": args.lr,
                "lambda_kl": args.lambda_kl,
                "seed": args.seed,
            },
            "curriculum_counts": c_info,
            "control_vanilla_gdn": {
                "param_stats": ctrl_param_stats,
                "train_history": ctrl_history,
                "heldout": ctrl_eval,
            },
            "treatment_solitonic_h1h2": {
                "param_stats": treat_param_stats,
                "train_history": treat_history,
                "heldout": treat_eval,
                "evolved_checkpoint": ckpt_info,
            },
            "ab_deltas_treatment_minus_control": delta_ab,
        }

        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        _tp(f'hecho=4 total=4 unidad=pasos detalle="Reporte A/B guardado en {args.out_report.name}"')
        tp_phys = treat_eval["learned_physics"]
        _tp(
            f'resultado="ok evaluar_ab_heldout: '
            f'dNC1_nll={delta_ab["nc1_nll_delta"]:+.4f} dNIAH_nll={delta_ab["niah_nll_delta"]:+.4f} '
            f'KL_T={treat_eval["language_anchor_heldout"]["kl_nats"]:.4f} '
            f'SO2_max={tp_phys["max_abs_theta_so2_rad"]:.4f}rad '
            f'GL={tp_phys["gl_strength_mean"]:.3f} lam_sol={tp_phys["max_abs_lambda_sol"]:.4f}"'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
