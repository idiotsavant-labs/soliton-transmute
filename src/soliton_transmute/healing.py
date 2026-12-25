"""Short Logit-KL + hidden-state distillation healing on GPU 1.

Freezes all intact source weights and trains ONLY compressed/new parameters:
  - TransMLA: ``W_dkv``, ``W_uk``, ``W_uv`` (``W_kr``, ``q_proj``, ``o_proj``, norms stay frozen)
  - SolitonicMoE: spherical ``prototypes``, ``log_temp``, ``expert_scale`` (``FFN_core`` frozen)
  - SolitonicGDN: ``so2_A``, ``so2_B``, ``in_proj_b_delta``, ``bbp_delta_g``, ``darboux.*``,
    ``z_A``, ``z_B``, ``z_intensity``
  - ReadoutResidualAdapter: ``A_out``, ``B_out``

Emits linear ``@@TP hecho=step total=steps unidad=pasos`` progress throughout healing.
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import time
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from soliton_transmute import sysguard
from soliton_transmute.config import CheckpointInfo, inspect_qwen_checkpoint
from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward
from soliton_transmute.operators.solitonic_gdn import qwen_gdn_reference_forward
from soliton_transmute.operators.trans_mla import (
    ZeroCenteredRMSNorm,
    qwen_full_attn_reference_forward,
)
from soliton_transmute.transmuter import (
    DEFAULT_CALIB_TEXTS,
    StreamingShardReader,
    tokenize_calibration_texts,
)
from soliton_transmute.vllm_bridge import SolitonCoreForCausalLM


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


# ---------------------------------------------------------------------------
# Lightweight Exact Reference Teacher (Language Backbone Only, No Vision/MTP)
# ---------------------------------------------------------------------------


class Qwen35ReferenceTextLM(nn.Module):
    """Exact BF16 reference teacher loading only the language_model tensors."""

    def __init__(self, ckpt: CheckpointInfo) -> None:
        super().__init__()
        self.ckpt = ckpt
        self.rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
        self.mrope_section = ckpt.rope_parameters.get("mrope_section")
        self.embed_weight: torch.Tensor = torch.empty(0)
        self.norm_weight: torch.Tensor = torch.empty(0)
        self.lm_head_weight: torch.Tensor | None = None
        self.layers_w: list[dict[str, torch.Tensor]] = []

    @classmethod
    def from_pretrained(
        cls,
        src_dir: str | pathlib.Path,
        *,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen35ReferenceTextLM":
        ckpt = inspect_qwen_checkpoint(src_dir)
        model = cls(ckpt)
        reader = StreamingShardReader(src_dir, ckpt.weight_map)
        try:
            model.embed_weight = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device=device).to(dtype)
            model.norm_weight = reader.get_tensor(f"{ckpt.key_prefix}norm.weight", device=device).to(dtype)
            if not ckpt.tie_word_embeddings:
                if reader.has_key("lm_head.weight"):
                    model.lm_head_weight = reader.get_tensor("lm_head.weight", device=device).to(dtype)
                elif reader.has_key(f"{ckpt.key_prefix}lm_head.weight"):
                    model.lm_head_weight = reader.get_tensor(f"{ckpt.key_prefix}lm_head.weight", device=device).to(dtype)

            for i in range(ckpt.num_hidden_layers):
                lw = reader.load_layer_tensors(ckpt.layers_prefix, i, device=device)
                model.layers_w.append({k: v.to(dtype) for k, v in lw.items()})
        finally:
            reader.close()
        return model

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        c = self.ckpt
        h = F.embedding(input_ids, self.embed_weight)
        eps = c.rms_norm_eps

        def _zc_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)

        for i, lw in enumerate(self.layers_w):
            lt = c.layer_types[i]
            x_in = _zc_norm(h, lw["input_layernorm.weight"])
            if lt == "linear_attention":
                sub = {k[len("linear_attn.") :]: v for k, v in lw.items() if k.startswith("linear_attn.")}
                y_mix = qwen_gdn_reference_forward(
                    sub,
                    x_in,
                    num_k_heads=c.linear_num_key_heads,
                    num_v_heads=c.linear_num_value_heads,
                    head_k_dim=c.linear_key_head_dim,
                    head_v_dim=c.linear_value_head_dim,
                    rms_norm_eps=eps,
                    chunk_size=64,
                )
            else:
                sub = {k[len("self_attn.") :]: v for k, v in lw.items() if k.startswith("self_attn.")}
                y_mix = qwen_full_attn_reference_forward(
                    sub,
                    x_in,
                    num_heads=c.num_attention_heads,
                    num_kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    partial_rotary_factor=c.partial_rotary_factor,
                    rope_theta=self.rope_theta,
                    mrope_section=self.mrope_section,
                    attn_output_gate=c.attn_output_gate,
                    rms_norm_eps=eps,
                )
            h = h + y_mix
            x_mlp = _zc_norm(h, lw["post_attention_layernorm.weight"])
            mlp_sub = {k[len("mlp.") :]: v for k, v in lw.items() if k.startswith("mlp.")}
            h = h + swiglu_mlp_reference_forward(mlp_sub, x_mlp)

        h = _zc_norm(h, self.norm_weight)
        head_w = self.lm_head_weight if self.lm_head_weight is not None else self.embed_weight
        logits = F.linear(h, head_w)
        if return_hidden:
            return logits, h
        return logits


# ---------------------------------------------------------------------------
# Surgical Parameter Selection & Exact KL Measurement
# ---------------------------------------------------------------------------

HEALABLE_SUFFIXES: tuple[str, ...] = (
    ".self_attn.W_dkv.weight",
    ".self_attn.W_uk.weight",
    ".self_attn.W_uv.weight",
    ".mlp.prototypes",
    ".mlp.log_temp",
    ".mlp.expert_scale",
    ".linear_attn.so2_A.weight",
    ".linear_attn.so2_B.weight",
    ".linear_attn.in_proj_b_delta.weight",
    ".linear_attn.in_proj_b_delta.bias",
    ".linear_attn.bbp_delta_g",
    ".linear_attn.darboux.salience_proj.weight",
    ".linear_attn.darboux.salience_proj.bias",
    ".linear_attn.darboux.lambda_sol",
    ".linear_attn.darboux.log_hopfield_beta",
    ".linear_attn.z_A.weight",
    ".linear_attn.z_B.weight",
    ".linear_attn.z_intensity.weight",
    ".linear_attn.z_intensity.bias",
    "readout_adapter.A_out",
    "readout_adapter.B_out",
)


def configure_surgical_healing_params(
    student: SolitonCoreForCausalLM,
    *,
    promote_trainable_fp32: bool = True,
) -> tuple[list[nn.Parameter], dict[str, int]]:
    """Freeze intact weights and unfreeze only compressed/new Soliton-Core adapters."""
    trainable: list[nn.Parameter] = []
    trainable_elems = 0
    total_elems = 0
    matched_names = 0

    for name, param in student.named_parameters():
        total_elems += param.numel()
        if any(name.endswith(sfx) for sfx in HEALABLE_SUFFIXES):
            if promote_trainable_fp32:
                param.data = param.data.float()
            param.requires_grad_(True)
            trainable.append(param)
            trainable_elems += param.numel()
            matched_names += 1
        else:
            param.requires_grad_(False)

    return trainable, {
        "trainable_tensors": matched_names,
        "trainable_params": trainable_elems,
        "total_params": total_elems,
        "trainable_pct": round(100.0 * trainable_elems / max(1, total_elems), 4),
    }


def compute_exact_kl_and_hidden_metrics(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute exact per-token forward KL ``KL(p_teacher || p_student)`` and hidden metrics.

    Returns:
        ``(loss_kl, kl_nats_t1, hidden_cos, top1_agreement)``
    """
    t_f = teacher_logits.float()
    s_f = student_logits.float()

    # Exact KL at T=1 for reporting
    log_pt_1 = F.log_softmax(t_f, dim=-1)
    log_ps_1 = F.log_softmax(s_f, dim=-1)
    pt_1 = log_pt_1.exp()
    kl_t1 = (pt_1 * (log_pt_1 - log_ps_1)).sum(dim=-1).mean()

    if abs(temperature - 1.0) > 1e-6:
        log_pt = F.log_softmax(t_f / temperature, dim=-1)
        log_ps = F.log_softmax(s_f / temperature, dim=-1)
        kl_loss = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).mean() * (temperature * temperature)
    else:
        kl_loss = kl_t1

    with torch.no_grad():
        h_cos = float(
            F.cosine_similarity(
                teacher_hidden.float().reshape(-1, teacher_hidden.shape[-1]),
                student_hidden.float().reshape(-1, student_hidden.shape[-1]),
                dim=-1,
            )
            .mean()
            .item()
        )
        top1_agree = float((t_f.argmax(dim=-1) == s_f.argmax(dim=-1)).float().mean().item())

    return kl_loss, float(kl_t1.item()), h_cos, top1_agree


@torch.no_grad()
def evaluate_kl_against_teacher(
    teacher: Qwen35ReferenceTextLM,
    student: SolitonCoreForCausalLM,
    eval_batches: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate exact per-token ``KL(BF16 || Soliton)``, hidden cosine, and top-1 agreement."""
    student.eval()
    kls: list[float] = []
    h_coss: list[float] = []
    agrees: list[float] = []
    nll_t: list[float] = []
    nll_s: list[float] = []

    use_amp = device.type == "cuda"
    for i in range(eval_batches.shape[0]):
        ids = eval_batches[i : i + 1].to(device)
        t_logits, t_h = teacher(ids, return_hidden=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            s_logits, s_h = student(ids, return_hidden=True)
        _, kl_val, h_cos, top1 = compute_exact_kl_and_hidden_metrics(t_logits, s_logits, t_h, s_h)
        kls.append(kl_val)
        h_coss.append(h_cos)
        agrees.append(top1)
        if ids.shape[1] >= 2:
            tgt = ids[:, 1:].reshape(-1)
            nll_t.append(float(F.cross_entropy(t_logits[:, :-1, :].float().reshape(-1, t_logits.shape[-1]), tgt).item()))
            nll_s.append(float(F.cross_entropy(s_logits[:, :-1, :].float().reshape(-1, s_logits.shape[-1]), tgt).item()))

    return {
        "kl_nats": round(sum(kls) / max(1, len(kls)), 6),
        "hidden_cos": round(sum(h_coss) / max(1, len(h_coss)), 6),
        "top1_agreement": round(sum(agrees) / max(1, len(agrees)), 6),
        "teacher_nll": round(sum(nll_t) / max(1, len(nll_t)), 6) if nll_t else float("nan"),
        "student_nll": round(sum(nll_s) / max(1, len(nll_s)), 6) if nll_s else float("nan"),
    }


def _save_healed_checkpoint(
    student: SolitonCoreForCausalLM,
    src_ckpt_dir: pathlib.Path,
    out_dir: pathlib.Path,
    save_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Save healed Soliton-Core model using the exact same shard map as ``src_ckpt_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = src_ckpt_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]

    sd = student.state_dict()
    shards_to_tensors: dict[str, dict[str, torch.Tensor]] = {}
    for k, shard in weight_map.items():
        if k in sd:
            t = sd[k].detach().cpu()
            if t.is_floating_point():
                t = t.to(save_dtype)
            shards_to_tensors.setdefault(shard, {})[k] = t

    for shard, tensors in shards_to_tensors.items():
        save_file(tensors, str(out_dir / shard))

    if out_dir.resolve() != src_ckpt_dir.resolve():
        for fn in src_ckpt_dir.iterdir():
            if fn.is_file() and not fn.name.endswith(".safetensors"):
                (out_dir / fn.name).write_bytes(fn.read_bytes())


def heal_soliton_checkpoint(
    teacher_dir: str | pathlib.Path,
    student_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path | None = None,
    calib_texts: list[str] | None = None,
    *,
    steps: int = 180,
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    hidden_mse_weight: float = 0.25,
    temperature: float = 1.5,
    seq_len: int = 128,
    num_seqs: int = 8,
    device: str = "cuda:0",
    gpu_id: int | None = 1,
    manage_gpu_lock: bool = True,
    emit_tp: bool = True,
) -> dict[str, Any]:
    """Run short Logit-KL + hidden-state healing on GPU 1 and save healed checkpoint.

    Returns a dictionary containing exact zero-shot KL, post-healing KL, hidden cosine,
    top-1 agreement, and trainable parameter statistics.
    """
    t0 = time.monotonic()
    t_dir = pathlib.Path(teacher_dir)
    s_dir = pathlib.Path(student_dir)
    dst_dir = pathlib.Path(out_dir) if out_dir is not None else s_dir

    texts = calib_texts if calib_texts is not None else DEFAULT_CALIB_TEXTS
    ckpt = inspect_qwen_checkpoint(t_dir)
    batches = tokenize_calibration_texts(
        t_dir,
        texts,
        seq_len=seq_len,
        max_seqs=num_seqs,
        vocab_size=ckpt.vocab_size,
    )

    lock_ctx = (
        sysguard.CandadoGPU(gpu_id, "soliton_transmute_healing", min_vram_gb=6.0, min_ram_gb=8.0, min_disk_gb=20.0)
        if (manage_gpu_lock and gpu_id is not None and device.startswith("cuda"))
        else nullcontext()
    )

    with lock_ctx:
        run_device = torch.device(device if (torch.cuda.is_available() or not device.startswith("cuda")) else "cpu")
        base_dtype = torch.bfloat16 if run_device.type == "cuda" else torch.float32

        teacher = Qwen35ReferenceTextLM.from_pretrained(t_dir, device=run_device, dtype=base_dtype)
        student = SolitonCoreForCausalLM.from_pretrained(s_dir, device=run_device, dtype=base_dtype)

        # Measure zero-shot baseline BEFORE healing
        zeroshot_metrics = evaluate_kl_against_teacher(teacher, student, batches, device=run_device)

        trainable_params, param_stats = configure_surgical_healing_params(
            student,
            promote_trainable_fp32=(run_device.type == "cuda"),
        )

        # Precompute teacher outputs on CPU/GPU once (saves ~45% step time during healing!)
        teacher_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for i in range(batches.shape[0]):
                ids = batches[i : i + 1].to(run_device)
                tl, th = teacher(ids, return_hidden=True)
                teacher_cache.append((tl.detach().cpu(), th.detach().cpu()))

        # Free teacher VRAM during optimization
        del teacher
        if run_device.type == "cuda":
            torch.cuda.empty_cache()

        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        def _lr_lambda(step_idx: int) -> float:
            warmup = max(5, steps // 15)
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = float(step_idx - warmup) / float(max(1, steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        student.train()
        use_amp = run_device.type == "cuda"
        history: list[dict[str, float]] = []

        for step in range(1, steps + 1):
            b_idx = (step - 1) % batches.shape[0]
            ids = batches[b_idx : b_idx + 1].to(run_device)
            t_logits = teacher_cache[b_idx][0].to(run_device)
            t_hidden = teacher_cache[b_idx][1].to(run_device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=run_device.type, dtype=torch.bfloat16, enabled=use_amp):
                s_logits, s_hidden = student(ids, return_hidden=True)

            kl_loss, kl_t1, h_cos, top1 = compute_exact_kl_and_hidden_metrics(
                t_logits,
                s_logits,
                t_hidden,
                s_hidden,
                temperature=temperature,
            )
            h_mse = F.mse_loss(s_hidden.float(), t_hidden.float())
            loss = kl_loss + hidden_mse_weight * h_mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 10 == 0 or step == steps:
                history.append(
                    {
                        "step": float(step),
                        "loss": round(float(loss.item()), 6),
                        "kl_t1": round(kl_t1, 6),
                        "h_cos": round(h_cos, 6),
                        "top1": round(top1, 6),
                    }
                )
            if emit_tp and (step == 1 or step % 5 == 0 or step == steps):
                _tp(
                    f'hecho={step} total={steps} unidad=pasos '
                    f'detalle="kl={kl_t1:.4f} h_cos={h_cos:.4f} top1={top1:.3f}"'
                )

        # Reload lightweight teacher for exact post-healing evaluation on all batches
        student.eval()
        # Evaluate using cached teacher tensors directly (exact same teacher outputs!)
        post_kls: list[float] = []
        post_hcos: list[float] = []
        post_top1: list[float] = []
        post_nll_s: list[float] = []
        post_nll_t: list[float] = []
        with torch.no_grad():
            for i in range(batches.shape[0]):
                ids = batches[i : i + 1].to(run_device)
                tl = teacher_cache[i][0].to(run_device)
                th = teacher_cache[i][1].to(run_device)
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.bfloat16, enabled=use_amp):
                    sl, sh = student(ids, return_hidden=True)
                _, kl_v, hc_v, t1_v = compute_exact_kl_and_hidden_metrics(tl, sl, th, sh)
                post_kls.append(kl_v)
                post_hcos.append(hc_v)
                post_top1.append(t1_v)
                if ids.shape[1] >= 2:
                    tgt = ids[:, 1:].reshape(-1)
                    post_nll_t.append(float(F.cross_entropy(tl[:, :-1, :].float().reshape(-1, tl.shape[-1]), tgt).item()))
                    post_nll_s.append(float(F.cross_entropy(sl[:, :-1, :].float().reshape(-1, sl.shape[-1]), tgt).item()))

        post_metrics = {
            "kl_nats": round(sum(post_kls) / max(1, len(post_kls)), 6),
            "hidden_cos": round(sum(post_hcos) / max(1, len(post_hcos)), 6),
            "top1_agreement": round(sum(post_top1) / max(1, len(post_top1)), 6),
            "teacher_nll": round(sum(post_nll_t) / max(1, len(post_nll_t)), 6) if post_nll_t else float("nan"),
            "student_nll": round(sum(post_nll_s) / max(1, len(post_nll_s)), 6) if post_nll_s else float("nan"),
        }

        _save_healed_checkpoint(student, s_dir, dst_dir, save_dtype=torch.bfloat16)

        del student, teacher_cache, optimizer
        if run_device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    kl_reduction_pct = (
        100.0 * (zeroshot_metrics["kl_nats"] - post_metrics["kl_nats"]) / max(zeroshot_metrics["kl_nats"], 1e-9)
    )
    report = {
        "teacher_dir": str(t_dir),
        "student_dir": str(s_dir),
        "output_dir": str(dst_dir),
        "steps": steps,
        "lr": lr,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "param_stats": param_stats,
        "zeroshot": zeroshot_metrics,
        "post_healing": post_metrics,
        "kl_reduction_pct": round(kl_reduction_pct, 2),
        "history": history,
    }
    (dst_dir / "healing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
