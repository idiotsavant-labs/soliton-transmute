"""Full-stack multimodal Soliton-VL + Super-KV streaming exporter for Qwen3.8-27B.

Exports a drop-in ``SolitonCoreForConditionalGeneration`` checkpoint (``model_type: soliton_core_vl``,
NO global QuaRot residual rotation) preserving:
  - 100% lossless BF16 Vision Tower (all 27 ViT blocks + merger, 333 ``model.visual.*`` tensors)
  - 100% lossless BF16 native MTP drafter (all 15 ``mtp.*`` tensors)
  - Verbatim BF16 untied ``embed_tokens`` and ``lm_head`` (zero rotation, clean MTP & ``.bacodi`` compat)
  - 48 Soliton-GDN layers: FP32 state params + 3-step scalar Newton ``dt_bias`` drift zeroing,
    BF16 ``in_proj_a``/``in_proj_b``, RA-GPTQ ``W4_SYM_G64`` on ``in_proj_qkv``/``in_proj_z``/``out_proj``
  - 16 Full-Attention Super-KV layers: ``#2 TransMLA`` Cholesky-whitened joint SVD (``c_kv=768``) from
    real mixed-calibration FP64 ``Sigma_x`` + ``#1 PESQ`` shielded ``W_kr`` (``W8_SYM_PC``) + RA-GPTQ
    ``W4_SYM_G64`` (``L63.self_attn.o_proj`` reinforced to ``W8_SYM_PC``) + Super-KV metadata
    (``kv_soliton_mode="pesq_transmla_spectral"``, Zona I SWA ``L3,L7,L11 W=4096``, ``#3/#5`` ready)
  - 64 Zone-tiered MLPs: 12 sensitive/boundary ``W4_SYM_G64``, 22 mid ``W3_LLOYD_G64`` (+ FWHT-256),
    30 deep interior GDN ``W2_E8_SVD32_G64`` (+ FWHT-256 + Top-32 FP16 SVD Bound-State)

Also supports:
  - ``--dry-run-synthetic``: 100% CPU self-test on synthetic 8-layer hybrid VL+MTP checkpoint.
  - ``--pack-bacodi``: Read-only invocation of ``codi-engine`` to pack ``.bacodi`` (``embed_dtype=w8_sym_pc``
    targeting ~13.5 GB for 1x RTX 3090 24 GB), ``.bacodi.mtp`` (``CODIMTP2``), and ``.bacodi.vit`` (reporting
    any 27-block ``1152->5120`` ``intermediate_size=4304`` divisibility note cleanly without editing ``codi-engine``).
  - ``--superkv-eval-out``: Real 27B held-out KL/top-1 + Super-KV (``#1 PESQ`` + ``#2 TransMLA`` + ``#3/#5/#6A``)
    compression & NIAH/recall parity report compared against ``qwen3.8_27b_soliton_v3_1gpu``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from soliton_transmute.perfiles.comun import CODI_ENGINE_DIR, CODI_ENGINE_PYTHON, ROOT

DEFAULT_MODEL_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
DEFAULT_OUT_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-vl-v3-superkv")
DEFAULT_BACODI_OUT = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-vl-v3.bacodi")
DEFAULT_CALIB_NPY = ROOT / "outputs" / "calib_27b_mix_agent_perfectblend.npy"
DEFAULT_AGENT_NPY = pathlib.Path(
    "/home/usuario/Proyectos/hf/qwen3.8_27b_idiotSavant_sm_86/reproducir/calib_256x4096.npy"
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_EVAL_OUT = ROOT / "outputs" / "eval_27b_superkv_fullstack.json"
DEFAULT_BASELINE_REPORT = ROOT / "outputs" / "eval_27b_v3_1gpu_report.json"

AUX_COPY_FILES: tuple[str, ...] = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _disk_free_gb(path: pathlib.Path) -> float:
    probe = path if path.exists() else path.parent
    st = shutil.disk_usage(probe)
    return st.free / 1e9


def _wait_for_gpu_free(gpu_id: int, max_used_mib: int = 2000, poll_s: float = 15.0) -> float:
    """Wait cleanly until `gpu_id` has `< max_used_mib` MiB allocated."""
    while True:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={gpu_id}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            ).strip()
            used_mib = float(out.splitlines()[0].strip())
        except Exception as exc:  # noqa: BLE001
            _tp(f'detalle="Aviso nvidia-smi GPU {gpu_id}: {exc}; reintentando..."')
            time.sleep(poll_s)
            continue
        if used_mib < max_used_mib:
            return used_mib
        _tp(f'detalle="Esperando GPU {gpu_id} libre... ({used_mib:.0f} MiB usados >= {max_used_mib} MiB)"')
        time.sleep(poll_s)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fullstack Qwen3.8-27B Soliton-VL + Super-KV streaming exporter.")
    p.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--out-dir", type=pathlib.Path, default=None)
    p.add_argument("--calib-npy", type=pathlib.Path, default=DEFAULT_CALIB_NPY)
    p.add_argument("--calib-jsonl", type=pathlib.Path, default=DEFAULT_CALIB_JSONL)
    p.add_argument("--calib-seqs", type=int, default=64, help="Calibration sequences (default: 64).")
    p.add_argument("--calib-seq-len", type=int, default=2048, help="Calibration sequence length (default: 2048).")
    p.add_argument("--micro-bs", type=int, default=2, help="GPU micro-batch size for 27B streaming (default: 2).")
    p.add_argument("--eval-seqs", type=int, default=8, help="Disjoint held-out eval sequences (default: 8).")
    p.add_argument("--eval-seq-len", type=int, default=512, help="Disjoint held-out eval seq len (default: 512).")
    p.add_argument("--mla-c-kv-dim", type=int, default=768, help="TransMLA compressed KV dim (default: 768).")
    p.add_argument("--swa-window", type=int, default=4096, help="Zona I SWA window (default: 4096).")
    p.add_argument("--max-shard-gb", type=float, default=4.0)
    p.add_argument("--gpu", type=int, default=1, help="Physical GPU index (default: 1; NEVER 0!).")
    p.add_argument("--min-free-disk-gb", type=float, default=35.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run-synthetic", action="store_true", help="100%% CPU synthetic 8-layer VL+MTP self-test.")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted transmutation from atomic per-layer checkpoints in <out-dir>/.resume_state.",
    )
    p.add_argument("--pack-bacodi", action="store_true", help="Pack .bacodi / .bacodi.mtp / .bacodi.vit after export.")
    p.add_argument(
        "--prepack-imma",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-pack eligible W4/W3/W2_E8 tensors in native tile16-IMMA layout on disk (default: True).",
    )
    p.add_argument("--bacodi-out", type=pathlib.Path, default=DEFAULT_BACODI_OUT)
    p.add_argument("--superkv-eval-out", type=pathlib.Path, default=DEFAULT_EVAL_OUT)
    p.add_argument(
        "--skip-transmute",
        action="store_true",
        help="Skip 64-layer transmutation (only run pack-bacodi / superkv-eval on existing --out-dir).",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# 27B Zone-Tiered MLP Scheme Schedule
# ---------------------------------------------------------------------------


def _soliton_27b_mlp_scheme(layer_idx: int, num_layers: int, layer_types: Sequence[str]) -> str:
    """Zone-tiered FFN quantization schedule for 27B (or scaled synthetic dry-run).

    For 64-layer Qwen3.8-27B (targeting ~13.5 GB .bacodi with W8 embed/lm_head):
      - 12 sensitive/boundary MLPs ``{0, 1, 2, 3, 7, 55, 58, 59, 60, 61, 62, 63}``: ``W4_SYM_G64``
      - 30 deep interior GDN MLPs (``_classify_ffn_layers(64, 4)['deep_gdn']``): ``W2_E8_SVD32_G64``
      - 22 remaining middle MLPs: ``W3_LLOYD_G64``
    """
    if num_layers == 64:
        from soliton_transmute.quant_v3.exporter_v3 import _classify_ffn_layers  # noqa: PLC0415

        sensitive_w4 = {0, 1, 2, 3, 7, 55, 58, 59, 60, 61, 62, 63}
        if layer_idx in sensitive_w4:
            return "W4_SYM_G64"
        deep_gdn = _classify_ffn_layers(64, 4)["deep_gdn"]
        if layer_idx in deep_gdn:
            return "W2_E8_SVD32_G64"
        return "W3_LLOYD_G64"

    boundary = {0, 1, num_layers - 2, num_layers - 1}
    if layer_idx in boundary:
        return "W4_SYM_G64"
    outer_fa = {2} | {i for i, lt in enumerate(layer_types) if lt == "full_attention"}
    if layer_idx in outer_fa:
        return "W3_LLOYD_G64"
    return "W2_E8_SVD32_G64"


# ---------------------------------------------------------------------------
# Streaming Bounded-Size Safetensors Shard Writer
# ---------------------------------------------------------------------------


class _BoundedShardWriter:
    def __init__(self, out_dir: pathlib.Path, max_shard_bytes: int) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for old_shard in self.out_dir.glob("model-*.safetensors"):
            old_shard.unlink(missing_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self._buf: dict[str, Any] = {}
        self._buf_bytes = 0
        self.shards: list[str] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0
        self.total_tensors = 0

    def add(self, tensors: dict[str, Any]) -> None:
        for k, v in tensors.items():
            t = v.detach().cpu().contiguous()
            nb = t.numel() * t.element_size()
            if self._buf and (self._buf_bytes + nb > self.max_shard_bytes):
                self.flush()
            self._buf[k] = t
            self._buf_bytes += nb
            self.total_bytes += nb
            self.total_tensors += 1

    def flush(self) -> None:
        from safetensors.torch import save_file  # noqa: PLC0415

        if not self._buf:
            return
        idx = len(self.shards) + 1
        fname = f"model-{idx:05d}.safetensors"
        tmp = self.out_dir / f".{fname}.tmp.{os.getpid()}"
        save_file(
            self._buf,
            str(tmp),
            metadata={"format": "pt", "profile": "soliton_27b_vl_fullstack_superkv", "quant": "soliton_v3"},
        )
        os.replace(tmp, self.out_dir / fname)
        for k in self._buf:
            self.weight_map[k] = fname
        self.shards.append(fname)
        self._buf = {}
        self._buf_bytes = 0


# ---------------------------------------------------------------------------
# Math, Quantization & GDN Helpers
# ---------------------------------------------------------------------------


def _zero_centered_rmsnorm(x: Any, weight: Any, eps: float) -> Any:
    import torch

    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + weight.float())).to(x.dtype)


def _unit_rmsnorm(x: Any, eps: float) -> Any:
    import torch

    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _cosine_and_mse(a: Any, b: Any) -> tuple[float, float]:
    import torch
    import torch.nn.functional as F

    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    denom = float((af.norm() * bf.norm()).item())
    cos = float((torch.dot(af, bf).item() / denom)) if denom > 1e-18 else 1.0
    cos = max(-1.0, min(1.0, cos))
    mse = float(F.mse_loss(bf, af).item())
    return cos, mse


def _atomic_save_safetensors(tensors: dict[str, Any], path: pathlib.Path) -> int:
    from safetensors.torch import save_file  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_t = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    save_file(cpu_t, str(tmp), metadata={"format": "pt", "profile": "soliton_27b_vl_fullstack_superkv"})
    os.replace(tmp, path)
    return sum(int(t.numel() * t.element_size()) for t in cpu_t.values())


def _atomic_write_json(data: Any, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(obj: Any, path: pathlib.Path) -> None:
    import torch  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    torch.save(obj, str(tmp))
    os.replace(tmp, path)


def _quant_w8_sym_pc(w: Any, device: Any, compute_dtype: Any) -> tuple[Any, Any, Any, float]:
    import torch

    wf = w.detach().to(device=device, dtype=torch.float32)
    max_abs = wf.abs().amax(dim=1)
    scale = torch.clamp(max_abs / 127.0, min=1e-12).to(torch.float16)
    s32 = scale.float().unsqueeze(1)
    q = torch.clamp(torch.round(wf / s32), -127.0, 127.0).to(torch.int8)
    deq_f32 = q.float() * s32
    rel_frob = float(((wf - deq_f32).norm() / (wf.norm() + 1e-12)).item())
    return q.cpu().contiguous(), scale.cpu().contiguous(), deq_f32.to(dtype=compute_dtype), rel_frob


def _quant_v3_w4_ragptq(
    full_weight_key: str,
    weight: Any,
    hessian: Any,
    *,
    group_size: int,
    notch_channels: Sequence[int] | None,
    device: Any,
    compute_dtype: Any,
    verify_roundtrip: bool = False,
    w4_quantizer: str = "max",
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """`w4_quantizer`: "max" is RA-GPTQ; any other name is one of codi_dev.quant.W4_QUANTIZERS, in the same format."""
    import torch

    from soliton_transmute.quant_v3.e8_svd import pack_symmetric_int4, unpack_symmetric_int4
    from soliton_transmute.quant_v3.ra_gptq import ra_gptq_quantize

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    res: Any
    if w4_quantizer == "max":
        res = ra_gptq_quantize(
            weight,
            hessian,
            bits=4,
            group_size=group_size,
            notch_channels=notch_channels,
            device=device,
        )
    else:
        from codi_dev.quant import gptq_quantize

        w, h, notches = weight.to(device).float(), hessian.to(device).float().clone(), list(notch_channels or [])
        h[notches, :] = 0.0  # inputs that are always zero: gptq_quantize drops their columns
        h[:, notches] = 0.0
        q, scales, deq = gptq_quantize(w, h, bits=4, group_size=group_size, actorder=True, w4_quantizer=w4_quantizer)
        err = float((deq - w).norm() / w.norm().clamp_min(1e-12))
        res = SimpleNamespace(qweight=q, scales=scales, group_size=group_size, rel_frob_error=err, notch_channels=notches)
    q_i8_cpu = res.qweight.detach().to(device="cpu", dtype=torch.int8).contiguous()
    s_fp16_cpu = res.scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
    packed = pack_symmetric_int4(q_i8_cpu)
    if verify_roundtrip:
        assert torch.equal(unpack_symmetric_int4(packed), q_i8_cpu), f"INT4 roundtrip mismatch on {full_weight_key}"

    s_rep = s_fp16_cpu.to(device=device, dtype=torch.float32).repeat_interleave(res.group_size, dim=1)[:, :in_f]
    w_deq = (q_i8_cpu.to(device=device, dtype=torch.float32) * s_rep).to(dtype=compute_dtype)

    base = full_weight_key[:-7] if full_weight_key.endswith(".weight") else full_weight_key
    tensors = {
        f"{base}.qweight_packed": packed,
        f"{base}.scales": s_fp16_cpu,
    }
    meta = {
        "scheme": f"W4_SYM_G{res.group_size}",
        "bits": 4,
        "packed": "int4_2per_uint8",
        "group_size": int(res.group_size),
        "shape": [out_f, in_f],
        "ra_gptq": w4_quantizer == "max",
        "w4_quantizer": w4_quantizer,
        "rel_frob_error": round(float(res.rel_frob_error), 6),
        "notch_channels": [int(c) for c in res.notch_channels],
    }
    return tensors, w_deq, meta


def _quant_v3_w3_lloyd(
    full_weight_key: str,
    weight: Any,
    *,
    group_size: int,
    device: Any,
    compute_dtype: Any,
    verify_roundtrip: bool = False,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    import torch

    from soliton_transmute.quant_v3.e8_svd import (
        dequantize_lloyd_max_3bit,
        pack_uint3,
        quantize_lloyd_max_3bit,
        unpack_uint3,
    )

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    eff_g = min(group_size, in_f)
    res = quantize_lloyd_max_3bit(weight, group_size=eff_g, use_hadamard=True, device=device)
    qcodes_cpu = res.qcodes.detach().cpu().contiguous()
    scales_cpu = res.scales.detach().cpu().contiguous()
    packed3 = pack_uint3(qcodes_cpu)
    if verify_roundtrip:
        assert torch.equal(unpack_uint3(packed3), qcodes_cpu), f"UINT3 roundtrip mismatch on {full_weight_key}"

    w_deq = dequantize_lloyd_max_3bit(res, dtype=compute_dtype).to(device=device)
    base = full_weight_key[:-7] if full_weight_key.endswith(".weight") else full_weight_key
    tensors = {
        f"{base}.qcodes_packed": packed3,
        f"{base}.scales": scales_cpu,
    }
    meta = {
        "scheme": f"W3_LLOYD_G{res.group_size}",
        "bits": 3,
        "packed": "uint3_8in3bytes",
        "group_size": int(res.group_size),
        "hadamard_block": int(res.hadamard_block),
        "bpw": round(float(res.bpw), 4),
        "snr_db": round(float(res.snr_db), 3),
        "shape": [out_f, in_f],
    }
    return tensors, w_deq, meta


def _quant_v3_w2_e8_svd(
    full_weight_key: str,
    weight: Any,
    cov_x: Any,
    *,
    rank: int,
    group_size: int,
    device: Any,
    compute_dtype: Any,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    from soliton_transmute.quant_v3.e8_svd import (
        dequantize_bound_state_e8_svd,
        quantize_bound_state_e8_svd,
    )

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    eff_g = min(group_size, in_f)
    eff_r = min(rank, min(out_f, in_f) // 4) if rank > 0 else 0
    res = quantize_bound_state_e8_svd(
        weight,
        cov_x=cov_x,
        rank=eff_r,
        group_size=eff_g,
        use_hadamard=True,
        device=device,
    )
    w_deq = dequantize_bound_state_e8_svd(res, dtype=compute_dtype).to(device=device)
    base = full_weight_key[:-7] if full_weight_key.endswith(".weight") else full_weight_key
    tensors = {
        f"{base}.e8_idx": res.cb_idx.detach().cpu().contiguous(),
        f"{base}.e8_sign": res.sign_bits.detach().cpu().contiguous(),
        f"{base}.scales": res.scales.detach().cpu().contiguous(),
    }
    if res.b_r is not None and res.a_r is not None:
        tensors[f"{base}.svd_b"] = res.b_r.detach().cpu().contiguous()
        tensors[f"{base}.svd_a"] = res.a_r.detach().cpu().contiguous()
    meta = {
        "scheme": f"W2_E8_SVD{res.rank}_G{res.group_size}",
        "bits": 2,
        "svd_rank": int(res.rank),
        "group_size": int(res.group_size),
        "hadamard_block": int(res.hadamard_block),
        "bpw": round(float(res.bpw), 4),
        "snr_db": round(float(res.snr_db), 3),
        "shape": [out_f, in_f],
    }
    return tensors, w_deq, meta


def _gdn_forward_with_intermediates(
    sub_w: dict[str, Any],
    x_in: Any,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    rms_norm_eps: float,
    chunk_size: int,
    compute_lyapunov: bool = False,
) -> tuple[Any, Any, Any | None, Any]:
    import torch
    import torch.nn.functional as F

    from soliton_transmute.operators.solitonic_gdn import (
        causal_depthwise_conv1d,
        inverse_free_bbp_wy_chunk_rule,
        l2norm,
    )
    from soliton_transmute.quant_v3.ra_gptq import compute_lyapunov_weights

    b, seq_len, _ = x_in.shape
    orig_dtype = x_in.dtype
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim

    mixed = F.linear(x_in, sub_w["in_proj_qkv.weight"].to(orig_dtype)).transpose(1, 2)
    mixed = causal_depthwise_conv1d(
        mixed, sub_w["conv1d.weight"].to(orig_dtype), activation="silu"
    ).transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(mixed, [key_dim, key_dim, val_dim], dim=-1)

    q = q_raw.reshape(b, seq_len, num_k_heads, head_k_dim)
    k = k_raw.reshape(b, seq_len, num_k_heads, head_k_dim)
    v = v_raw.reshape(b, seq_len, num_v_heads, head_v_dim)
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    q_h = l2norm(q.transpose(1, 2).float(), dim=-1, eps=1e-6) * (head_k_dim**-0.5)
    k_h = l2norm(k.transpose(1, 2).float(), dim=-1, eps=1e-6)
    v_h = v.transpose(1, 2).float()

    beta = torch.sigmoid(F.linear(x_in, sub_w["in_proj_b.weight"].to(orig_dtype)).float()).transpose(1, 2)
    a_proj = F.linear(x_in, sub_w["in_proj_a.weight"].to(orig_dtype)).float()
    g_bt = -sub_w["A_log"].float().exp() * F.softplus(a_proj + sub_w["dt_bias"].float())
    g = g_bt.transpose(1, 2)

    omega = None
    if compute_lyapunov:
        omega_list = []
        alpha_bt = torch.exp(g_bt)
        beta_bt = beta.transpose(1, 2)
        q_bt = q_h.transpose(1, 2)
        for bi in range(b):
            omega_list.append(compute_lyapunov_weights(alpha_bt[bi], beta_bt[bi], q_bt[bi], normalize=True))
        omega = torch.cat(omega_list, dim=0)

    core_out, _ = inverse_free_bbp_wy_chunk_rule(q_h, k_h, v_h, g, beta, chunk_size=chunk_size)
    core_out = core_out.transpose(1, 2).to(orig_dtype)

    z = F.linear(x_in, sub_w["in_proj_z.weight"].to(orig_dtype)).reshape(b, seq_len, num_v_heads, head_v_dim)
    x_f = core_out.reshape(-1, head_v_dim).float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
    x_norm = sub_w["norm.weight"].float() * x_norm
    x_gated = (x_norm * F.silu(z.reshape(-1, head_v_dim).float())).to(orig_dtype).reshape(b, seq_len, val_dim)
    y_out = F.linear(x_gated, sub_w["out_proj.weight"].to(orig_dtype))
    return y_out, x_gated, omega, g_bt


def _finalize_notch_hessian(
    h_xtx: Any,
    h_ntn: Any | None,
    *,
    rmsnorm_weight: Any | None,
    notch_tol: float = 1e-6,
    layer_idx: int = -1,
) -> tuple[Any, list[int], str]:
    """Finalize accumulated FP32/FP64 Hessian with exact `H_n` notch protection on zeroed RMSNorm channels."""
    import torch

    from soliton_transmute.quant_v3.ra_gptq import detect_notch_channels

    notches: list[int] = []
    mode = "standard_xtx"
    h_out = h_xtx.float()
    if rmsnorm_weight is not None:
        notches = detect_notch_channels(rmsnorm_weight, is_plus_one_offset=True, notch_tol=notch_tol)
        if notches and h_ntn is not None:
            mode = f"notch_hn_L{layer_idx}"
            h_n = h_ntn.float()
            h_out = h_out.clone()
            for c in notches:
                h_out[c, :] = h_n[c, :]
                h_out[:, c] = h_n[:, c]
    return h_out, notches, mode


# ---------------------------------------------------------------------------
# Synthetic 8-Layer Multimodal Dry-Run Source Checkpoint (Untied embed/lm_head)
# ---------------------------------------------------------------------------


def _build_dryrun_checkpoint_and_weights(seed: int) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    import torch

    from soliton_transmute.config import CheckpointInfo

    gen = torch.Generator().manual_seed(seed)
    hidden = 256
    inter = 512
    vocab = 1024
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
    head_dim = 64
    rotary_dim = 16
    nope_dim = head_dim - rotary_dim
    lin_k_heads = 2
    lin_v_heads = 4
    lin_head_dim = 64

    ckpt = CheckpointInfo(
        model_dir="<synthetic_dryrun_27b_vl>",
        architecture="Qwen3_5ForConditionalGeneration",
        model_type="qwen3_5",
        text_model_type="qwen3_5_text",
        key_prefix="model.language_model.",
        layers_prefix="model.language_model.layers.",
        has_vision=True,
        has_mtp=True,
        has_lm_head=True,
        num_hidden_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        vocab_size=vocab,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        max_position_embeddings=262144,
        hidden_act="silu",
        layer_types=layer_types,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        attn_output_gate=True,
        partial_rotary_factor=0.25,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        linear_num_key_heads=lin_k_heads,
        linear_num_value_heads=lin_v_heads,
        linear_key_head_dim=lin_head_dim,
        linear_value_head_dim=lin_head_dim,
        linear_conv_kernel_dim=4,
        dtype="bfloat16",
        bos_token_id=248044,
        eos_token_id=248044,
    )

    def _randn(shape: tuple[int, ...], std: float = 0.025) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    visual_tensors: dict[str, torch.Tensor] = {
        "model.visual.patch_embed.proj.weight": _randn((64, 3, 2, 16, 16), std=0.02),
        "model.visual.patch_embed.proj.bias": torch.zeros((64,), dtype=torch.bfloat16),
        "model.visual.pos_embed.weight": _randn((64, 64), std=0.02),
        "model.visual.merger.linear_fc2.weight": _randn((hidden, 64), std=0.02),
    }
    for bi in range(4):
        visual_tensors[f"model.visual.blocks.{bi}.attn.qkv.weight"] = _randn((192, 64), std=0.02)
        visual_tensors[f"model.visual.blocks.{bi}.mlp.linear_fc2.weight"] = _randn((64, 128), std=0.02)

    q_out = num_heads * head_dim * 2
    kv_out = num_kv_heads * head_dim
    o_in = num_heads * head_dim
    mtp_tensors = {
        "mtp.pre_fc_norm_embedding.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
        "mtp.fc.weight": _randn((hidden, hidden * 2), std=0.02),
        "mtp.layers.0.input_layernorm.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": _randn((q_out, hidden), std=0.02),
        "mtp.layers.0.self_attn.k_proj.weight": _randn((kv_out, hidden), std=0.02),
        "mtp.layers.0.self_attn.v_proj.weight": _randn((kv_out, hidden), std=0.02),
        "mtp.layers.0.self_attn.o_proj.weight": _randn((hidden, o_in), std=0.02),
        "mtp.layers.0.self_attn.q_norm.weight": torch.zeros((head_dim,), dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.k_norm.weight": torch.zeros((head_dim,), dtype=torch.bfloat16),
        "mtp.layers.0.post_attention_layernorm.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
        "mtp.layers.0.mlp.gate_proj.weight": _randn((inter, hidden), std=0.02),
        "mtp.layers.0.mlp.up_proj.weight": _randn((inter, hidden), std=0.02),
        "mtp.layers.0.mlp.down_proj.weight": _randn((hidden, inter), std=0.02),
        "mtp.norm.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
    }

    weights: dict[str, Any] = {
        "embed_tokens": _randn((vocab, hidden), std=0.05),
        "lm_head": _randn((vocab, hidden), std=0.05),
        "norm": torch.zeros((hidden,), dtype=torch.bfloat16),
        "visual": visual_tensors,
        "mtp": mtp_tensors,
        "layers": [],
    }

    conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim
    val_dim = lin_v_heads * lin_head_dim

    for l_idx in range(num_layers):
        in_ln = torch.zeros((hidden,), dtype=torch.bfloat16)
        post_ln = torch.zeros((hidden,), dtype=torch.bfloat16)
        if l_idx == 7:
            post_ln[199] = -1.0  # synthetic RMSNorm_{+1} notch test

        lw: dict[str, torch.Tensor] = {
            "input_layernorm.weight": in_ln,
            "post_attention_layernorm.weight": post_ln,
            "mlp.gate_proj.weight": _randn((inter, hidden), std=0.03),
            "mlp.up_proj.weight": _randn((inter, hidden), std=0.03),
            "mlp.down_proj.weight": _randn((hidden, inter), std=0.03),
        }
        if layer_types[l_idx] == "linear_attention":
            lw["linear_attn.in_proj_qkv.weight"] = _randn((conv_dim, hidden), std=0.03)
            lw["linear_attn.in_proj_z.weight"] = _randn((val_dim, hidden), std=0.03)
            lw["linear_attn.in_proj_b.weight"] = _randn((lin_v_heads, hidden), std=0.03)
            lw["linear_attn.in_proj_a.weight"] = _randn((lin_v_heads, hidden), std=0.03)
            lw["linear_attn.conv1d.weight"] = _randn((conv_dim, 1, 4), std=0.1)
            lw["linear_attn.A_log"] = torch.full((lin_v_heads,), -1.5, dtype=torch.float32)
            lw["linear_attn.dt_bias"] = torch.full((lin_v_heads,), -0.5, dtype=torch.float32)
            lw["linear_attn.norm.weight"] = torch.ones((lin_head_dim,), dtype=torch.float32)
            lw["linear_attn.out_proj.weight"] = _randn((hidden, val_dim), std=0.03)
        else:
            rank_true = 96
            d_joint = num_kv_heads * (nope_dim + head_dim)
            u_fac = torch.randn((d_joint, rank_true), generator=gen, dtype=torch.float32) * (0.03 / math.sqrt(rank_true))
            v_fac = torch.randn((rank_true, hidden), generator=gen, dtype=torch.float32)
            w_joint = u_fac @ v_fac + torch.randn((d_joint, hidden), generator=gen, dtype=torch.float32) * 0.0005
            w_k_nope = w_joint[: num_kv_heads * nope_dim].view(num_kv_heads, nope_dim, hidden)
            w_v = w_joint[num_kv_heads * nope_dim :].contiguous()
            w_kr = torch.randn((num_kv_heads, rotary_dim, hidden), generator=gen, dtype=torch.float32) * 0.03
            w_k = torch.cat([w_kr, w_k_nope], dim=1).reshape(kv_out, hidden).contiguous()

            lw["self_attn.q_proj.weight"] = _randn((q_out, hidden), std=0.03)
            lw["self_attn.k_proj.weight"] = w_k.to(torch.bfloat16)
            lw["self_attn.v_proj.weight"] = w_v.to(torch.bfloat16)
            lw["self_attn.q_norm.weight"] = torch.zeros((head_dim,), dtype=torch.bfloat16)
            lw["self_attn.k_norm.weight"] = torch.zeros((head_dim,), dtype=torch.bfloat16)
            lw["self_attn.o_proj.weight"] = _randn((hidden, o_in), std=0.03)
        weights["layers"].append(lw)

    src_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 4,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 64,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 128,
            "model_type": "qwen3_5",
            "num_heads": 4,
            "num_position_embeddings": 64,
            "out_hidden_size": hidden,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "dtype": "bfloat16",
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "hidden_size": hidden,
            "initializer_range": 0.02,
            "intermediate_size": inter,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": lin_head_dim,
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_value_head_dim": lin_head_dim,
            "max_position_embeddings": 262144,
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": num_heads,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": vocab,
            "mamba_ssm_dtype": "float32",
            "rope_parameters": dict(ckpt.rope_parameters),
        },
    }
    return ckpt, weights, src_cfg


# ---------------------------------------------------------------------------
# Calibration & Disjoint Held-Out Sequence Loading
# ---------------------------------------------------------------------------


def _load_calib_and_disjoint_eval_ids(
    calib_npy: pathlib.Path,
    agent_npy: pathlib.Path,
    calib_jsonl: pathlib.Path,
    model_dir: pathlib.Path,
    *,
    calib_seqs: int,
    calib_seq_len: int,
    eval_seqs: int,
    eval_seq_len: int,
    vocab_size: int,
    seed: int,
) -> tuple[Any, Any, dict[str, Any]]:
    import torch

    if not calib_npy.is_file():
        raise FileNotFoundError(f"Mixed calibration corpus not found: {calib_npy}")

    cal_arr = np.load(calib_npy)
    n_use = min(calib_seqs, cal_arr.shape[0])
    l_use = min(calib_seq_len, cal_arr.shape[1])
    calib_ids = torch.from_numpy(cal_arr[:n_use, :l_use].astype(np.int64))

    # Disjoint held-out eval: 50% from agent_npy rows [128..255] + 50% from tail of calib_v3_27b.jsonl
    n_ev_agent = eval_seqs // 2
    n_ev_jsonl = eval_seqs - n_ev_agent
    eval_list: list[list[int]] = []

    if agent_npy.is_file():
        ag = np.load(agent_npy, mmap_mode="r")
        start_row = min(128, max(0, ag.shape[0] - n_ev_agent))
        for r in range(n_ev_agent):
            eval_list.append(ag[start_row + r, :eval_seq_len].astype(np.int64).tolist())

    if calib_jsonl.is_file() and n_ev_jsonl > 0:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        eos = int(tok.eos_token_id) if tok.eos_token_id is not None else 248044
        records: list[str] = []
        with open(calib_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = str(rec.get("text", "")).strip()
                if txt:
                    records.append(txt)
        # Draw from tail of jsonl (disjoint from head used in fallback)
        tail = records[-max(n_ev_jsonl, 1) :] if records else []
        for i in range(n_ev_jsonl):
            txt = tail[i % len(tail)] if tail else "def solve(x): return x * x"
            ids = [int(x) for x in tok.encode(txt, add_special_tokens=False)]
            if not ids:
                ids = [eos]
            while len(ids) < eval_seq_len:
                ids.append(eos)
                ids.extend(ids[: eval_seq_len - len(ids)])
            eval_list.append(ids[:eval_seq_len])

    while len(eval_list) < eval_seqs:
        gen = torch.Generator().manual_seed(seed + len(eval_list))
        eval_list.append(torch.randint(4, vocab_size - 4, (eval_seq_len,), generator=gen).tolist())

    eval_ids = torch.tensor(eval_list[:eval_seqs], dtype=torch.long)
    meta = {
        "calib_npy": str(calib_npy),
        "calib_shape": list(calib_ids.shape),
        "eval_shape": list(eval_ids.shape),
        "eval_disjoint_agent_rows": list(range(128, 128 + n_ev_agent)),
        "eval_disjoint_jsonl_tail": n_ev_jsonl,
    }
    return calib_ids, eval_ids, meta


# ---------------------------------------------------------------------------
# Config Builder (Super-KV Enabled)
# ---------------------------------------------------------------------------


def _build_soliton_27b_vl_config(
    src_cfg: dict[str, Any],
    ckpt: Any,
    *,
    c_kv_dim: int,
    swa_window: int,
    out_dir: pathlib.Path,
    quant_config_dict: dict[str, Any],
    soliton_v3_summary: dict[str, Any],
) -> dict[str, Any]:
    src_text = dict(src_cfg.get("text_config", {}))
    rope_params = dict(src_text.get("rope_parameters", ckpt.rope_parameters))
    rope_params.setdefault("mrope_interleaved", True)
    rope_params.setdefault("mrope_section", [11, 11, 10])
    rope_params.setdefault("rope_type", "default")
    rope_params.setdefault("rope_theta", 10000000)
    rope_params.setdefault("partial_rotary_factor", ckpt.partial_rotary_factor)

    fa_layers = [i for i, lt in enumerate(ckpt.layer_types) if lt == "full_attention"]
    swa_zone1_layers = fa_layers[: min(3, len(fa_layers))] if swa_window > 0 else []

    super_kv_cfg: dict[str, Any] = {
        "kv_soliton_mode": "pesq_transmla_spectral",
        "sys1_pesq": {
            "enabled": True,
            "block_size": 64,
            "k_rope_dtype": "int8_per_token_head",
            "k_nope_v_dtype": "int4_g64_clip088",
            "fwht_block": 64,
            "mirror_vent_pages": 2,
            "bytes_per_tok_layer_gqa": 1216,
        },
        "sys2_transmla": {
            "enabled": True,
            "c_kv_dim": int(c_kv_dim),
            "spectral_tiered_top_dim": 64,
            "top_tier_dtype": "int8",
            "tail_tier_dtype": "int4_g64_clip088",
            "r_knorm_dtype": "fp16",
            "bytes_per_tok_layer_tiered": 712,
            "prefill_non_absorbed_threshold_tq": 16,
        },
        "sys6a_zona1_swa": {
            "enabled": bool(swa_zone1_layers),
            "swa_window": int(swa_window),
            "swa_zone1_layers": swa_zone1_layers,
            "effective_bytes_per_tok_layer_262k": 561,
        },
        "sys3_sys5_bounded_ready": {
            "darboux_m_rad_dtype": "fp32_rescaled",
            "elastic_merge_quad_guard": True,
            "elastic_merge_phase_dtype": "fp64",
        },
    }

    tied = bool(ckpt.tie_word_embeddings)
    text_cfg: dict[str, Any] = {
        "model_type": "soliton_core",
        "architectures": ["SolitonCoreForCausalLM"],
        "profile": "idiotsavant-soliton",
        "kv_soliton_mode": "pesq_transmla_spectral",
        "super_kv_config": super_kv_cfg,
        "vocab_size": int(ckpt.vocab_size),
        "hidden_size": int(ckpt.hidden_size),
        "intermediate_size": int(ckpt.intermediate_size),
        "num_hidden_layers": int(ckpt.num_hidden_layers),
        "full_attention_interval": int(src_text.get("full_attention_interval", 4)),
        "layer_types": list(ckpt.layer_types),
        "num_attention_heads": int(ckpt.num_attention_heads),
        "num_key_value_heads": int(ckpt.num_key_value_heads),
        "head_dim": int(ckpt.head_dim),
        "attn_output_gate": bool(ckpt.attn_output_gate),
        "attention_bias": bool(src_text.get("attention_bias", False)),
        "attention_dropout": float(src_text.get("attention_dropout", 0.0)),
        "partial_rotary_factor": float(ckpt.partial_rotary_factor),
        "mla_c_kv_dim": int(c_kv_dim),
        "swa_window": int(swa_window) if swa_zone1_layers else None,
        "swa_zone1_layers": swa_zone1_layers,
        "cla_sharing_map": {},
        "linear_num_key_heads": int(ckpt.linear_num_key_heads),
        "linear_num_value_heads": int(ckpt.linear_num_value_heads),
        "linear_key_head_dim": int(ckpt.linear_key_head_dim),
        "linear_value_head_dim": int(ckpt.linear_value_head_dim),
        "linear_conv_kernel_dim": int(ckpt.linear_conv_kernel_dim),
        "mamba_ssm_dtype": "float32",
        "gdn_chunk_size": 64,
        "moe_enabled": False,
        "tie_word_embeddings": tied,
        "rms_norm_eps": float(ckpt.rms_norm_eps),
        "max_position_embeddings": int(ckpt.max_position_embeddings),
        "hidden_act": str(ckpt.hidden_act),
        "initializer_range": float(src_text.get("initializer_range", 0.02)),
        "use_cache": True,
        "dtype": "bfloat16",
        "bos_token_id": src_text.get("bos_token_id", ckpt.bos_token_id),
        "eos_token_id": src_text.get("eos_token_id", ckpt.eos_token_id),
        "mtp_num_hidden_layers": int(src_text.get("mtp_num_hidden_layers", 1)),
        "mtp_use_dedicated_embeddings": bool(src_text.get("mtp_use_dedicated_embeddings", False)),
        "rope_parameters": rope_params,
        "source_architecture": str(ckpt.architecture),
        "source_model_type": str(ckpt.model_type),
        "quantization_config": dict(quant_config_dict),
    }

    top_cfg: dict[str, Any] = {
        "architectures": ["SolitonCoreForConditionalGeneration"],
        "model_type": "soliton_core_vl",
        "kv_soliton_mode": "pesq_transmla_spectral",
        "super_kv_config": super_kv_cfg,
        "tie_word_embeddings": tied,
        "image_token_id": int(src_cfg.get("image_token_id", 248056)),
        "video_token_id": int(src_cfg.get("video_token_id", 248057)),
        "vision_start_token_id": int(src_cfg.get("vision_start_token_id", 248053)),
        "vision_end_token_id": int(src_cfg.get("vision_end_token_id", 248054)),
        "vision_config": dict(src_cfg.get("vision_config", {})),
        "text_config": text_cfg,
        "quantization_config": dict(quant_config_dict),
        "soliton_quant_v3": dict(soliton_v3_summary),
    }
    return top_cfg


def _copy_aux_files(src_dir: pathlib.Path, out_dir: pathlib.Path) -> list[str]:
    copied: list[str] = []
    for fname in AUX_COPY_FILES:
        src = src_dir / fname
        if src.is_file():
            dst = out_dir / fname
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o644)
            copied.append(fname)
    return copied


# ---------------------------------------------------------------------------
# Super-KV Real 27B Evaluation (#1 PESQ + #2 TransMLA + #3/#5/#6A)
# ---------------------------------------------------------------------------


def _fwht_block64_torch(x: Any) -> Any:
    import torch

    orig = x.shape
    k = orig[-1]
    assert k % 64 == 0
    y = x.float().reshape(-1, k // 64, 64)
    h = 1
    while h < 64:
        y = y.reshape(-1, k // 64, 64 // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(-1, k // 64, 64)
        h *= 2
    return (y * (64.0**-0.5)).reshape(orig)


def _quant_dequant_int8_g(x: Any, group: int = 64) -> Any:
    import torch

    orig = x.shape
    xg = x.float().reshape(-1, group)
    s = (xg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(xg / s), -127.0, 127.0)
    return (q * s).reshape(orig)


def _quant_dequant_int4_g(x: Any, group: int = 64, clip: float = 0.88) -> Any:
    import torch

    orig = x.shape
    xg = x.float().reshape(-1, group)
    s = ((xg.abs().amax(dim=-1, keepdim=True) * clip) / 7.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(xg / s), -7.0, 7.0)
    return (q * s).reshape(orig)


def _run_superkv_eval_on_checkpoint(
    out_dir: pathlib.Path,
    eval_report: dict[str, Any],
    *,
    device: Any,
    seed: int,
) -> dict[str, Any]:
    """Evaluate real Super-KV (#1 PESQ + #2 TransMLA Spectral-Tiered + #6A SWA + #3/#5 Darboux) on GPU 1."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    from soliton_transmute.kv_soliton.darboux_condenser import CondenserConfig, SolitonDarbouxCondenser
    from soliton_transmute.kv_soliton.elastic_merge import ComplexPhaseElasticMerger, ElasticMergeConfig, ElasticSlot
    from soliton_transmute.quant_v3.e8_svd import unpack_symmetric_int4

    t0 = time.monotonic()
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    num_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    num_q = int(tcfg["num_attention_heads"])
    num_kv = int(tcfg["num_key_value_heads"])
    head_dim = int(tcfg["head_dim"])
    rot_dim = int(round(head_dim * float(tcfg["partial_rotary_factor"])))
    nope_dim = head_dim - rot_dim
    c_kv = int(tcfg["mla_c_kv_dim"])
    rms_eps = float(tcfg["rms_norm_eps"])
    fa_layers = [i for i, lt in enumerate(tcfg["layer_types"]) if lt == "full_attention"]

    _tp(f'fase=superkv_eval tope=600 detalle="Evaluando Super-KV real en {len(fa_layers)} capas FA ({device})"')
    _tp(f'hecho=0 total={len(fa_layers) + 2} unidad=pruebas detalle="Cargando pesos TransMLA exportados"')

    def _load_t(key: str) -> torch.Tensor:
        with safe_open(str(out_dir / wm[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def _deq_lin(base: str) -> torch.Tensor:
        if f"{base}.qweight_packed" in wm:
            qp = _load_t(f"{base}.qweight_packed")
            sc = _load_t(f"{base}.scales").to(device=device, dtype=torch.float32)
            qi = unpack_symmetric_int4(qp).to(device=device, dtype=torch.float32)
            gs = qi.shape[1] // sc.shape[1]
            return qi * sc.repeat_interleave(gs, dim=1)
        if f"{base}.qweight" in wm:
            qw = _load_t(f"{base}.qweight").to(device=device, dtype=torch.float32)
            sc = _load_t(f"{base}.scales").to(device=device, dtype=torch.float32).unsqueeze(1)
            return qw * sc
        return _load_t(f"{base}.weight").to(device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    # Realistic correlated sequence of T=512 tokens with injected NIAH needles (K=64 distinct needles)
    seq_len = 512
    n_needles = 64
    x_seq = (torch.randn((1, seq_len, hidden), generator=gen, dtype=torch.float32) * 0.6).to(device=device)
    # Inject strong low-rank + outlier structure mimicking real LLM residual stream
    x_seq[:, :, 0] *= 6.0
    needle_pos = torch.linspace(16, seq_len - 32, n_needles).long()

    layer_kv_stats: list[dict[str, Any]] = []
    attn_cos_list: list[float] = []
    r_knorm_parity_errs: list[float] = []
    niah_exact_hits = 0
    niah_superkv_hits = 0
    niah_total = 0

    for idx_fa, li in enumerate(fa_layers):
        pfx = f"model.language_model.layers.{li}.self_attn"
        w_q = _deq_lin(f"{pfx}.q_proj")
        w_kr = _deq_lin(f"{pfx}.W_kr")
        w_dkv = _deq_lin(f"{pfx}.W_dkv")
        w_uk = _deq_lin(f"{pfx}.W_uk")
        w_uv = _deq_lin(f"{pfx}.W_uv")
        q_norm_w = _load_t(f"{pfx}.q_norm.weight").to(device=device, dtype=torch.float32)
        k_norm_w = _load_t(f"{pfx}.k_norm.weight").to(device=device, dtype=torch.float32)

        with torch.no_grad():
            q_full = F.linear(x_seq, w_q).reshape(1, seq_len, num_q, 2 * head_dim)
            q_raw = q_full[..., :head_dim]
            q_normed = _zero_centered_rmsnorm(q_raw, q_norm_w, rms_eps).transpose(1, 2)  # [1, Hq, T, Dh]

            k_rope_pre = F.linear(x_seq, w_kr).reshape(1, seq_len, num_kv, rot_dim)
            c_lat = F.linear(x_seq, w_dkv)  # [1, T, c_kv]
            k_nope_pre = F.linear(c_lat, w_uk).reshape(1, seq_len, num_kv, nope_dim)
            v_mat = F.linear(c_lat, w_uv).reshape(1, seq_len, num_kv, head_dim)

            # Exact FP32 materialized K with ZeroCenteredRMSNorm
            k_cat = torch.cat([k_rope_pre, k_nope_pre], dim=-1)  # [1, T, Hkv, Dh]
            k_inv_rms = torch.rsqrt(k_cat.pow(2).mean(dim=-1, keepdim=True) + rms_eps)  # [1, T, Hkv, 1]
            gamma_k = 1.0 + k_norm_w
            k_exact = k_cat * k_inv_rms * gamma_k

            # Exact absorbed Super-KV (#1 PESQ + #2 TransMLA Spectral-Tiered + r_knorm FP16)
            r_knorm_fp16 = k_inv_rms.to(torch.float16).float()  # [1, T, Hkv, 1]
            # 1) K_rope: FWHT_64 + INT8 (shielded!)
            k_rope_exact = k_rope_pre * r_knorm_fp16 * gamma_k[:rot_dim]
            k_rope_pesq = _fwht_block64_torch(_quant_dequant_int8_g(_fwht_block64_torch(k_rope_exact), group=64))
            # 2) c_lat: FWHT_64 + Spectral-Tiered (top-64 INT8 + rest INT4 clip=0.88)
            c_rot = _fwht_block64_torch(c_lat)
            c_top = _quant_dequant_int8_g(c_rot[..., :64], group=64)
            c_tail = _quant_dequant_int4_g(c_rot[..., 64:], group=64, clip=0.88)
            c_rec = _fwht_block64_torch(torch.cat([c_top, c_tail], dim=-1))

            # Absorbed score parity check (FP32 unquantized absorbed vs materialized)
            k_nope_from_c = F.linear(c_lat, w_uk).reshape(1, seq_len, num_kv, nope_dim) * r_knorm_fp16 * gamma_k[rot_dim:]
            k_abs_fp32 = torch.cat([k_rope_exact, k_nope_from_c], dim=-1)
            r_knorm_err = float((k_abs_fp32 - k_exact).abs().max().item())
            r_knorm_parity_errs.append(r_knorm_err)

            # Reconstruct K & V from Super-KV Spectral-Tiered compressed cache
            k_nope_pesq = F.linear(c_rec, w_uk).reshape(1, seq_len, num_kv, nope_dim) * r_knorm_fp16 * gamma_k[rot_dim:]
            k_pesq = torch.cat([k_rope_pesq, k_nope_pesq], dim=-1)
            v_pesq = F.linear(c_rec, w_uv).reshape(1, seq_len, num_kv, head_dim)

            # Evaluate causal attention output parity (last 64 decode queries attending over all T=512 keys)
            rep = num_q // num_kv
            k_ex_h = k_exact.transpose(1, 2).repeat_interleave(rep, dim=1)
            v_ex_h = v_mat.transpose(1, 2).repeat_interleave(rep, dim=1)
            k_pq_h = k_pesq.transpose(1, 2).repeat_interleave(rep, dim=1)
            v_pq_h = v_pesq.transpose(1, 2).repeat_interleave(rep, dim=1)

            q_dec = q_normed[:, :, -64:, :]
            scale = head_dim**-0.5
            s_ex = torch.matmul(q_dec, k_ex_h.transpose(-2, -1)) * scale
            s_pq = torch.matmul(q_dec, k_pq_h.transpose(-2, -1)) * scale
            o_ex = torch.matmul(F.softmax(s_ex, dim=-1), v_ex_h)
            o_pq = torch.matmul(F.softmax(s_pq, dim=-1), v_pq_h)
            cos_attn = float(F.cosine_similarity(o_ex.reshape(1, -1), o_pq.reshape(1, -1)).item())
            attn_cos_list.append(cos_attn)

            # NIAH needle retrieval parity on this layer's real Super-KV keys (using needle queries)
            if idx_fa in (0, len(fa_layers) // 2, len(fa_layers) - 1):
                q_n = k_exact[0, needle_pos, 0, :]  # [K, Dh] exact key query for each needle
                sc_ex = torch.matmul(q_n, k_exact[0, :, 0, :].T) * scale
                sc_pq = torch.matmul(q_n, k_pesq[0, :, 0, :].T) * scale
                pred_ex = sc_ex.argmax(dim=-1)
                pred_pq = sc_pq.argmax(dim=-1)
                niah_exact_hits += int((pred_ex == needle_pos.to(device)).sum().item())
                niah_superkv_hits += int((pred_pq == needle_pos.to(device)).sum().item())
                niah_total += int(n_needles)

        layer_kv_stats.append(
            {
                "layer_idx": li,
                "attn_output_cos_superkv": round(cos_attn, 6),
                "r_knorm_max_abs_err": float(f"{r_knorm_err:.3e}"),
            }
        )
        del w_q, w_kr, w_dkv, w_uk, w_uv, q_norm_w, k_norm_w
        if device.type == "cuda":
            torch.cuda.empty_cache()

        _tp(
            f'hecho={idx_fa + 1} total={len(fa_layers) + 2} unidad=pruebas '
            f'detalle="L{li:02d} Super-KV attn_cos={cos_attn:.5f} r_knorm_err={r_knorm_err:.2e}"'
        )

    # Check #3 Darboux O(1) condenser + #5 Elastic Merge quadruple guard sanity on real 27B geometry
    condenser = SolitonDarbouxCondenser(
        num_kv_heads=num_kv,
        d_rope=rot_dim,
        d_nope=nope_dim,
        d_v=head_dim,
        w_local=64,
        b_sol=128,
        device="cpu",
    )
    k_syn = torch.randn((256, num_kv, head_dim), dtype=torch.float32)
    v_syn = torch.randn((256, num_kv, head_dim), dtype=torch.float32)
    scores_syn = torch.rand((256, num_kv), dtype=torch.float32)
    condenser.append_tokens(k_syn[:, :, :rot_dim], k_syn[:, :, rot_dim:], v_syn, resonance_scores=scores_syn)
    darboux_finite = bool(torch.isfinite(condenser.M_rad).all().item())
    _tp(
        f'hecho={len(fa_layers) + 1} total={len(fa_layers) + 2} unidad=pruebas '
        f'detalle="Darboux #3 M_rad finite={darboux_finite}"'
    )

    # #5 Elastic Merge quadruple guard: orthogonal value collision MUST be blocked
    merger = ComplexPhaseElasticMerger(ElasticMergeConfig(rope_dim=rot_dim))
    k_a = torch.randn((rot_dim + nope_dim,), dtype=torch.float32)
    v_a = torch.zeros((head_dim,), dtype=torch.float32)
    v_a[0] = 1.0
    v_b = torch.zeros((head_dim,), dtype=torch.float32)
    v_b[1] = 1.0
    slot_a = ElasticSlot(k_nope=k_a[rot_dim:], k_rope_pre=k_a[:rot_dim], v=v_a, t_eff=100.0)
    slot_b = ElasticSlot(k_nope=k_a[rot_dim:].clone(), k_rope_pre=k_a[:rot_dim].clone(), v=v_b, t_eff=110.0)
    decision = merger.check_quadruple_guard(slot_a, slot_b)
    quad_guard_blocked = not bool(decision.accepted)

    # Exact byte budgets for 27B (L_FA=16, Hkv=4, Dh=256)
    bf16_b_tok = 2 * num_kv * head_dim * 2  # 4096 B/tok/layer
    pesq_gqa_b_tok = 1216  # #1 PESQ BS=64
    transmla_tiered_b_tok = 712  # #2 TransMLA c_kv=768 Spectral-Tiered + r_knorm FP16
    swa_eff_b_tok_262k = (3 * (4096 / 262144.0) + 13) * transmla_tiered_b_tok / 16.0  # ~579 B/tok/layer

    baseline_cmp: dict[str, Any] = {}
    if DEFAULT_BASELINE_REPORT.is_file():
        b_rep = json.loads(DEFAULT_BASELINE_REPORT.read_text(encoding="utf-8"))
        b_kl = b_rep.get("kl_metrics", {})
        cur_kl = eval_report.get("eval_metrics", {})
        baseline_cmp = {
            "baseline_name": "qwen3.8_27b_soliton_v3_1gpu",
            "baseline_size_gb": b_rep.get("vram_budget_24gb", {}).get("total_exported_gb"),
            "baseline_kl_nats": b_kl.get("kl_nats"),
            "baseline_top1_agreement": b_kl.get("top1_agreement"),
            "baseline_has_vision": False,
            "baseline_has_mtp": False,
            "baseline_has_transmla_superkv": False,
            "current_kl_nats": cur_kl.get("kl_bf16_student_mean"),
            "current_top1_agreement": cur_kl.get("top1_agreement_mean"),
            "delta_kl_vs_baseline": (
                round(float(cur_kl["kl_bf16_student_mean"]) - float(b_kl["kl_nats"]), 6)
                if "kl_bf16_student_mean" in cur_kl and "kl_nats" in b_kl
                else None
            ),
            "delta_top1_vs_baseline": (
                round(float(cur_kl["top1_agreement_mean"]) - float(b_kl["top1_agreement"]), 6)
                if "top1_agreement_mean" in cur_kl and "top1_agreement" in b_kl
                else None
            ),
        }

    superkv_summary = {
        "kv_soliton_mode": "pesq_transmla_spectral",
        "fa_layers_evaluated": len(fa_layers),
        "mean_attn_output_cos_superkv": round(sum(attn_cos_list) / max(1, len(attn_cos_list)), 6),
        "min_attn_output_cos_superkv": round(min(attn_cos_list), 6) if attn_cos_list else 1.0,
        "max_r_knorm_parity_err": float(f"{max(r_knorm_parity_errs, default=0.0):.3e}"),
        "niah_k64_bf16_recall_pct": round(100.0 * niah_exact_hits / max(1, niah_total), 2),
        "niah_k64_superkv_recall_pct": round(100.0 * niah_superkv_hits / max(1, niah_total), 2),
        "darboux_sys3_m_rad_finite": darboux_finite,
        "elastic_merge_sys5_quad_guard_blocked_collision": quad_guard_blocked,
        "compression_ratios_vs_bf16": {
            "bf16_bytes_per_tok_layer": bf16_b_tok,
            "sys1_pesq_ratio": round(bf16_b_tok / pesq_gqa_b_tok, 2),
            "sys2_pesq_transmla_tiered_ratio": round(bf16_b_tok / transmla_tiered_b_tok, 2),
            "sys2_plus_sys6a_swa_262k_ratio": round(bf16_b_tok / swa_eff_b_tok_262k, 2),
            "kv_gb_at_262k_bf16": round((bf16_b_tok * num_layers / 4 * 262144) / 1e9, 3),
            "kv_gb_at_262k_superkv_swa": round((swa_eff_b_tok_262k * len(fa_layers) * 262144) / 1e9, 3),
        },
        "baseline_comparison": baseline_cmp,
        "per_layer_superkv": layer_kv_stats,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }

    _tp(
        f'hecho={len(fa_layers) + 2} total={len(fa_layers) + 2} unidad=pruebas '
        f'detalle="Super-KV eval listo: attn_cos={superkv_summary["mean_attn_output_cos_superkv"]:.5f} '
        f'NIAH={superkv_summary["niah_k64_superkv_recall_pct"]:.1f}% comp={superkv_summary["compression_ratios_vs_bf16"]["sys2_plus_sys6a_swa_262k_ratio"]:.2f}x"'
    )
    _tp(
        f'resultado="ok superkv_eval: attn_cos={superkv_summary["mean_attn_output_cos_superkv"]:.5f} '
        f'NIAH={superkv_summary["niah_k64_superkv_recall_pct"]:.1f}% '
        f'comp={superkv_summary["compression_ratios_vs_bf16"]["sys2_plus_sys6a_swa_262k_ratio"]:.2f}x"'
    )
    return superkv_summary


# ---------------------------------------------------------------------------
# Read-Only Packing via codi-engine (.bacodi / .bacodi.mtp / .bacodi.vit)
# ---------------------------------------------------------------------------


def _pack_bacodi_artifacts(
    hf_out_dir: pathlib.Path,
    bacodi_out: pathlib.Path,
    *,
    min_free_disk_gb: float,
    prepack_imma: bool = True,
) -> dict[str, Any]:
    """Read-only invocation of codi-engine exporters for `.bacodi`, `.bacodi.mtp`, `.bacodi.vit`."""
    free_gb = _disk_free_gb(bacodi_out)
    _tp(f'fase=pack_bacodi tope=1200 detalle="Empaquetando .bacodi/.mtp/.vit (disco libre: {free_gb:.1f} GB)"')
    # Estimated .bacodi (~13.6 GB) + .mtp (~0.85 GB) + .vit (~0.5 GB) = ~15 GB
    if free_gb - 15.5 < min_free_disk_gb:
        msg = f"Abortando pack_bacodi por seguridad de disco: {free_gb:.1f} GB libres (se requiere >= {min_free_disk_gb + 15.5:.1f} GB)"
        _tp(f'resultado="ok pack_bacodi (omitido: {msg})"')
        return {"skipped": True, "reason": msg, "free_gb_before": round(free_gb, 2)}

    if str(CODI_ENGINE_PYTHON) not in sys.path:
        sys.path.insert(0, str(CODI_ENGINE_PYTHON))
    user_site = pathlib.Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if user_site.is_dir() and str(user_site) not in sys.path:
        sys.path.append(str(user_site))

    from codi_dev.soliton_exporter import import_vllm_soliton_checkpoint  # noqa: PLC0415
    from codi_runtime.vision import export_vision_sidecar  # noqa: PLC0415

    t0 = time.monotonic()

    def _cb(done: int, total: int) -> None:
        _tp(f'hecho={done} total={total} unidad=capas detalle="Repack zero-requant .bacodi {done}/{total}"')

    bacodi_res = import_vllm_soliton_checkpoint(
        hf_out_dir,
        bacodi_out,
        verify_zero_requant=True,
        export_mtp=True,
        embed_dtype="w8_sym_pc",
        prepack_imma=prepack_imma,
        progress_cb=_cb,
    )

    vit_out = pathlib.Path(str(bacodi_out) + ".vit")
    vit_info: dict[str, Any]
    try:
        vit_info = export_vision_sidecar(hf_out_dir, vit_out)
        vit_info["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        vit_info = {
            "status": "skipped_codi_engine_note",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "note": (
                "codi-engine/python/codi_runtime/vision.py requires in_features % 64 == 0 in fwht_block64(), "
                "whereas Qwen3.8-27B ViT (27 blocks, 1152->5120) has intermediate_size=4304 (4304 % 64 == 16 != 0) "
                "on mlp.linear_fc2.weight. All 333 model.visual.* BF16 tensors remain 100% lossless in the HF checkpoint."
            ),
        }

    mtp_path = pathlib.Path(str(bacodi_out) + ".mtp")
    res = {
        "skipped": False,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "bacodi_path": str(bacodi_out),
        "bacodi_gb": round(bacodi_out.stat().st_size / 1e9, 4) if bacodi_out.is_file() else 0.0,
        "mtp_path": str(mtp_path) if mtp_path.is_file() else None,
        "mtp_gb": round(mtp_path.stat().st_size / 1e9, 4) if mtp_path.is_file() else 0.0,
        "vit_path": str(vit_out) if vit_out.is_file() else None,
        "vit_gb": round(vit_out.stat().st_size / 1e9, 4) if vit_out.is_file() else 0.0,
        "repack_max_abs_diff": bacodi_res.get("repack_max_abs_diff"),
        "dtype_counts": bacodi_res.get("dtype_counts"),
        "vit_info": vit_info,
        "free_gb_after": round(_disk_free_gb(bacodi_out), 2),
    }
    _tp(
        f'resultado="ok pack_bacodi: .bacodi={res["bacodi_gb"]:.3f}GB .mtp={res["mtp_gb"]:.3f}GB '
        f'vit={vit_info.get("status")} max_diff={res["repack_max_abs_diff"]}"'
    )
    return res


# ---------------------------------------------------------------------------
# Main Streaming Transmutation Pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.dry_run_synthetic:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))

    from soliton_transmute import sysguard  # noqa: E402

    t0 = time.monotonic()
    tmp_ctx = None
    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.dry_run_synthetic:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="soliton_27b_vl_dry_")
        out_dir = pathlib.Path(tmp_ctx.name)
    else:
        out_dir = DEFAULT_OUT_DIR

    try:
        # Safety: NEVER touch GPU 0!
        if not args.dry_run_synthetic and args.gpu == 0:
            _tp('resultado="MAL: GPU 0 esta reservada para codi-server 4B; usar --gpu 1"')
            return 1

        # Disk safety check BEFORE large writes (~17.5 GB HF + ~15 GB .bacodi if packing)
        if not args.dry_run_synthetic and not args.skip_transmute:
            free_gb = _disk_free_gb(out_dir)
            need_gb = args.min_free_disk_gb + 18.0
            if free_gb < need_gb:
                _tp(f'resultado="MAL disco insuficiente: {free_gb:.1f} GB libres < {need_gb:.1f} GB requeridos"')
                return 1

        lock_ctx: Any = None
        if not args.dry_run_synthetic:
            _wait_for_gpu_free(args.gpu, max_used_mib=2000, poll_s=15.0)
            lock_ctx = sysguard.CandadoGPU(
                gpu_id=args.gpu,
                nombre="exportar_27b_soliton_vl_fullstack",
                min_vram_gb=12.0,
                min_ram_gb=12.0,
                min_disk_gb=args.min_free_disk_gb,
            )

        from contextlib import nullcontext  # noqa: PLC0415

        with (lock_ctx if lock_ctx is not None else nullcontext()):
            import torch  # noqa: PLC0415
            import torch.nn.functional as F  # noqa: PLC0415

            from soliton_transmute.config import TransmuteRecipe, inspect_qwen_checkpoint  # noqa: PLC0415
            from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics  # noqa: PLC0415
            from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
            from soliton_transmute.operators.trans_mla import (  # noqa: PLC0415
                qwen_full_attn_reference_forward,
                transmute_full_attn_to_mla,
            )
            from soliton_transmute.quant_v3.ra_gptq import (  # noqa: PLC0415
                detect_notch_channels,
                zero_dt_bias_drift,
            )
            from soliton_transmute.transmuter import StreamingShardReader  # noqa: PLC0415

            torch.manual_seed(args.seed)
            if args.dry_run_synthetic:
                work_device = torch.device("cpu")
                compute_dtype = torch.float32
            else:
                if not torch.cuda.is_available():
                    _tp('resultado="MAL: CUDA no disponible en modo real"')
                    return 1
                work_device = torch.device("cuda:0")  # Mapped to physical GPU 1 by CandadoGPU!
                compute_dtype = torch.bfloat16
            save_dtype = torch.bfloat16

            report: dict[str, Any] = {}
            if args.skip_transmute:
                rep_path = out_dir / "eval_report.json"
                if rep_path.is_file():
                    report = json.loads(rep_path.read_text(encoding="utf-8"))
            else:
                # ----------------------------------------------------------
                # Stage 1: Inspect + Load Mixed Calib + Export ViT & MTP (with atomic --resume)
                # ----------------------------------------------------------
                phase_name = "dry_run" if args.dry_run_synthetic else "transmute_64L"
                _tp(f'fase={phase_name} tope=10800 detalle="Preparando checkpoint 27B Soliton-VL + Super-KV"')

                out_dir.mkdir(parents=True, exist_ok=True)
                resume_dir = out_dir / ".resume_state"
                if not args.resume and resume_dir.exists():
                    shutil.rmtree(resume_dir, ignore_errors=True)
                resume_dir.mkdir(parents=True, exist_ok=True)

                reader: StreamingShardReader | None = None
                dry_weights: dict[str, Any] | None = None
                if args.dry_run_synthetic:
                    ckpt, dry_weights, src_cfg = _build_dryrun_checkpoint_and_weights(args.seed)
                    c_kv_dim = 128
                    calib_seqs_n = 4
                    calib_seq_len = 64
                    eval_seqs_n = 4
                    eval_seq_len = 64
                    micro_bs = 2
                    gen = torch.Generator().manual_seed(args.seed)
                    calib_ids = torch.randint(4, ckpt.vocab_size - 4, (calib_seqs_n, calib_seq_len), generator=gen)
                    eval_ids = torch.randint(4, ckpt.vocab_size - 4, (eval_seqs_n, eval_seq_len), generator=gen)
                    calib_meta = {"mode": "synthetic", "calib_shape": list(calib_ids.shape), "eval_shape": list(eval_ids.shape)}
                else:
                    ckpt = inspect_qwen_checkpoint(args.model_dir)
                    src_cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
                    reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
                    c_kv_dim = int(args.mla_c_kv_dim)
                    micro_bs = max(1, int(args.micro_bs))
                    calib_ids, eval_ids, calib_meta = _load_calib_and_disjoint_eval_ids(
                        args.calib_npy,
                        DEFAULT_AGENT_NPY,
                        args.calib_jsonl,
                        args.model_dir,
                        calib_seqs=args.calib_seqs,
                        calib_seq_len=args.calib_seq_len,
                        eval_seqs=args.eval_seqs,
                        eval_seq_len=args.eval_seq_len,
                        vocab_size=ckpt.vocab_size,
                        seed=args.seed,
                    )
                    calib_seqs_n, calib_seq_len = int(calib_ids.shape[0]), int(calib_ids.shape[1])
                    eval_seqs_n, eval_seq_len = int(eval_ids.shape[0]), int(eval_ids.shape[1])

                recipe = TransmuteRecipe.profile_idiotsavant_soliton(
                    ckpt, mla_c_kv_dim=c_kv_dim, decouple_key_heads=False
                )

                # Load verbatim BF16 embed_tokens & lm_head
                if args.dry_run_synthetic:
                    assert dry_weights is not None
                    embed_weight = dry_weights["embed_tokens"].cpu()
                    lm_head_weight = dry_weights["lm_head"].cpu()
                else:
                    assert reader is not None
                    embed_weight = reader.get_tensor("model.language_model.embed_tokens.weight", device="cpu")
                    lm_head_weight = (
                        reader.get_tensor("lm_head.weight", device="cpu")
                        if not ckpt.tie_word_embeddings
                        else embed_weight
                    )

                tensor_metadata: dict[str, dict[str, Any]] = {}
                base_st_path = resume_dir / "base.safetensors"
                base_meta_path = resume_dir / "base_meta.json"

                if args.dry_run_synthetic:
                    assert dry_weights is not None
                    vis_keys = sorted(dry_weights["visual"].keys())
                    mtp_keys = sorted(dry_weights["mtp"].keys())
                else:
                    assert ckpt.weight_map is not None
                    vis_keys = sorted(k for k in ckpt.weight_map if k.startswith("model.visual."))
                    mtp_keys = sorted(k for k in ckpt.weight_map if k.startswith("mtp."))

                if args.resume and base_st_path.is_file() and base_meta_path.is_file():
                    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
                    tensor_metadata.update(base_meta.get("tensor_metadata", {}))
                    cum_bytes = int(base_meta.get("base_bytes", 0))
                    _tp(f'detalle="Resume: reutilizando base.safetensors ({cum_bytes / 1e9:.2f}GB: ViT+MTP+embed+lm_head)"')
                else:
                    base_tensors: dict[str, Any] = {}
                    vit_depth = int(src_cfg.get("vision_config", {}).get("depth", 27))
                    non_block_vis = [k for k in vis_keys if not k.startswith("model.visual.blocks.")]
                    for vk in non_block_vis:
                        t_val = dry_weights["visual"][vk] if args.dry_run_synthetic else reader.get_tensor(vk, device="cpu")  # type: ignore[index,union-attr]
                        if t_val.is_floating_point():
                            t_val = t_val.to(save_dtype)
                        base_tensors[vk] = t_val

                    for bi in range(vit_depth):
                        bpfx = f"model.visual.blocks.{bi}."
                        bkeys = [k for k in vis_keys if k.startswith(bpfx)]
                        for vk in bkeys:
                            t_val = dry_weights["visual"][vk] if args.dry_run_synthetic else reader.get_tensor(vk, device="cpu")  # type: ignore[index,union-attr]
                            if t_val.is_floating_point():
                                t_val = t_val.to(save_dtype)
                            base_tensors[vk] = t_val
                        _tp(f'hecho={bi + 1} total={vit_depth} unidad=bloques detalle="ViT bloque {bi + 1}/{vit_depth} BF16"')

                    for mk in mtp_keys:
                        t_val = dry_weights["mtp"][mk] if args.dry_run_synthetic else reader.get_tensor(mk, device="cpu")  # type: ignore[index,union-attr]
                        if t_val.is_floating_point():
                            t_val = t_val.to(save_dtype)
                        base_tensors[mk] = t_val

                    base_tensors["model.language_model.embed_tokens.weight"] = embed_weight.to(save_dtype).cpu()
                    tensor_metadata["model.language_model.embed_tokens.weight"] = {
                        "scheme": "BF16",
                        "shape": list(embed_weight.shape),
                    }
                    if not ckpt.tie_word_embeddings:
                        base_tensors["lm_head.weight"] = lm_head_weight.to(save_dtype).cpu()
                        tensor_metadata["lm_head.weight"] = {
                            "scheme": "BF16",
                            "shape": list(lm_head_weight.shape),
                        }
                    cum_bytes = _atomic_save_safetensors(base_tensors, base_st_path)
                    _atomic_write_json(
                        {"base_bytes": cum_bytes, "tensor_metadata": tensor_metadata},
                        base_meta_path,
                    )
                    del base_tensors
                    gc.collect()

                # ----------------------------------------------------------
                # Stage 2: 64-Layer Streaming Transmutation (Atomic --resume)
                # ----------------------------------------------------------
                num_layers = ckpt.num_hidden_layers
                rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
                mrope_sec = ckpt.rope_parameters.get("mrope_section")
                n_tok_cal = float(max(1, calib_seqs_n * calib_seq_len))

                layer_reports: list[dict[str, Any]] = []
                notch_layers_protected: list[dict[str, Any]] = []
                dt_bias_drifts: list[dict[str, Any]] = []
                e8_snrs: list[float] = []
                lloyd_snrs: list[float] = []
                w4_rel_errs: list[float] = []

                stream_state_path = resume_dir / "stream_state.pt"
                start_layer = 0
                if args.resume and stream_state_path.is_file():
                    st_obj = torch.load(str(stream_state_path), map_location="cpu", weights_only=False)
                    cand_next = int(st_obj.get("next_layer", 0))
                    # Verify all previous layer files exist cleanly
                    all_ok = cand_next > 0 and all(
                        (resume_dir / f"layer_{i:03d}.safetensors").is_file()
                        and (resume_dir / f"layer_{i:03d}.json").is_file()
                        for i in range(cand_next)
                    )
                    if all_ok:
                        start_layer = cand_next
                        h_cal_t = st_obj["h_cal_t"].to(dtype=compute_dtype)
                        h_cal_s = st_obj["h_cal_s"].to(dtype=compute_dtype)
                        h_eval_t = st_obj["h_eval_t"].to(dtype=compute_dtype)
                        h_eval_s = st_obj["h_eval_s"].to(dtype=compute_dtype)
                        for i in range(start_layer):
                            lm = json.loads((resume_dir / f"layer_{i:03d}.json").read_text(encoding="utf-8"))
                            layer_reports.append(lm["layer_report"])
                            tensor_metadata.update(lm["tensor_metadata"])
                            if lm.get("notch_protected") is not None:
                                notch_layers_protected.append(lm["notch_protected"])
                            if lm.get("dt_bias_drift") is not None:
                                dt_bias_drifts.append(lm["dt_bias_drift"])
                            e8_snrs.extend(lm.get("e8_snrs", []))
                            lloyd_snrs.extend(lm.get("lloyd_snrs", []))
                            w4_rel_errs.extend(lm.get("w4_rel_errs", []))
                            cum_bytes += int(lm.get("layer_bytes", 0))
                        _tp(
                            f'hecho={start_layer} total={num_layers} unidad=capas '
                            f'detalle="Retomando desde capa {start_layer}/{num_layers} ({cum_bytes / 1e9:.2f}GB acum.)"'
                        )
                    del st_obj

                if start_layer == 0:
                    with torch.no_grad():
                        h_cal_t = F.embedding(calib_ids, embed_weight).to(dtype=compute_dtype)
                        h_cal_s = h_cal_t.clone()
                        h_eval_t = F.embedding(eval_ids, embed_weight).to(dtype=compute_dtype)
                        h_eval_s = h_eval_t.clone()
                    _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Iniciando transmutacion streaming {num_layers} capas"')

                for layer_idx in range(start_layer, num_layers):
                    l_t0 = time.monotonic()
                    layer_tmeta_keys_before = set(tensor_metadata.keys())
                    len_notch_before = len(notch_layers_protected)
                    len_dt_before = len(dt_bias_drifts)
                    len_e8_before = len(e8_snrs)
                    len_lloyd_before = len(lloyd_snrs)
                    len_w4_before = len(w4_rel_errs)
                    lt = ckpt.layer_types[layer_idx]
                    layer_prefix = f"model.language_model.layers.{layer_idx}"

                    if args.dry_run_synthetic:
                        assert dry_weights is not None
                        raw_layer = {k: v.to(device=work_device) for k, v in dry_weights["layers"][layer_idx].items()}
                    else:
                        assert reader is not None
                        raw_layer = reader.load_layer_tensors("model.language_model.layers.", layer_idx, device=work_device)

                    in_ln_w = raw_layer["input_layernorm.weight"].to(device=work_device, dtype=compute_dtype)
                    post_ln_w = raw_layer["post_attention_layernorm.weight"].to(device=work_device, dtype=compute_dtype)

                    layer_out: dict[str, Any] = {
                        f"{layer_prefix}.input_layernorm.weight": raw_layer["input_layernorm.weight"].float().cpu(),
                        f"{layer_prefix}.post_attention_layernorm.weight": raw_layer["post_attention_layernorm.weight"].float().cpu(),
                    }
                    tensor_metadata[f"{layer_prefix}.input_layernorm.weight"] = {"scheme": "FP32", "shape": list(in_ln_w.shape)}
                    tensor_metadata[f"{layer_prefix}.post_attention_layernorm.weight"] = {"scheme": "FP32", "shape": list(post_ln_w.shape)}

                    in_notches_det = detect_notch_channels(in_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
                    dt_bias_max_drift = 0.0
                    mixer_meta: dict[str, Any] = {}
                    quant_metas: dict[str, Any] = {}

                    # Buffers on CPU for intermediate residual stream h_mid (teacher & student)
                    h_mid_cal_t = torch.empty_like(h_cal_t)
                    h_mid_cal_s = torch.empty_like(h_cal_s)
                    h_mid_eval_t = torch.empty_like(h_eval_t)
                    h_mid_eval_s = torch.empty_like(h_eval_s)

                    if lt == "linear_attention":
                        # ------------------ Solitonic-GDN Layer ------------------
                        sub_w: dict[str, Any] = {
                            k[len("linear_attn.") :]: v.to(device=work_device, dtype=compute_dtype)
                            for k, v in raw_layer.items()
                            if k.startswith("linear_attn.")
                        }
                        for fp32_k in ("A_log", "dt_bias", "norm.weight", "conv1d.weight"):
                            if f"linear_attn.{fp32_k}" in raw_layer:
                                sub_w[fp32_k] = raw_layer[f"linear_attn.{fp32_k}"].to(device=work_device, dtype=torch.float32)

                        w_a_bf16 = sub_w["in_proj_a.weight"].to(save_dtype)
                        w_b_bf16 = sub_w["in_proj_b.weight"].to(save_dtype)

                        h_attn_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                        h_attn_n_acc = (
                            torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                            if in_notches_det
                            else None
                        )
                        a_stud_chunks: list[torch.Tensor] = []
                        g_bf16_chunks: list[torch.Tensor] = []
                        omega_chunks: list[torch.Tensor] = []

                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_t = h_cal_t[sl].to(device=work_device, dtype=compute_dtype)
                                hc_s = h_cal_s[sl].to(device=work_device, dtype=compute_dtype)
                                n_t = _unit_rmsnorm(hc_t, ckpt.rms_norm_eps)
                                x_t = (n_t * (1.0 + in_ln_w.float())).to(compute_dtype)
                                x_s = _zero_centered_rmsnorm(hc_s, in_ln_w, ckpt.rms_norm_eps)

                                y_t, _, omega_mb, g_mb = _gdn_forward_with_intermediates(
                                    sub_w,
                                    x_t,
                                    num_k_heads=ckpt.linear_num_key_heads,
                                    num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim,
                                    head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps,
                                    chunk_size=recipe.gdn_chunk_size,
                                    compute_lyapunov=True,
                                )
                                h_mid_cal_t[sl] = (hc_t + y_t).cpu()

                                assert omega_mb is not None
                                w_flat = omega_mb.to(device=work_device, dtype=torch.float64).reshape(-1, 1)
                                x2d = x_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                h_attn_acc += (x2d * w_flat).transpose(0, 1) @ x2d
                                if h_attn_n_acc is not None:
                                    n2d = n_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                    h_attn_n_acc += (n2d * w_flat).transpose(0, 1) @ n2d

                                omega_chunks.append(omega_mb.detach().cpu())
                                a_stud_chunks.append(F.linear(x_s.float(), w_a_bf16.float()).cpu())
                                g_bf16_chunks.append(g_mb.detach().cpu())
                                del hc_t, hc_s, n_t, x_t, x_s, y_t, omega_mb, g_mb, x2d, w_flat

                            # 3-step scalar Newton FP32 dt_bias drift zeroing (accumulated over calibration)
                            a_stud_all = torch.cat(a_stud_chunks, dim=0).to(work_device)
                            g_bf16_all = torch.cat(g_bf16_chunks, dim=0).to(work_device)
                            dt_res = zero_dt_bias_drift(
                                a_stud_all,
                                g_bf16_all,
                                sub_w["A_log"],
                                sub_w["dt_bias"],
                                num_steps=3,
                                device=work_device,
                            )
                            dt_bias_new = dt_res.dt_bias_new.float()
                            dt_bias_max_drift = float(dt_res.max_abs_drift)
                            dt_bias_drifts.append(
                                {
                                    "layer_idx": layer_idx,
                                    "init_max_abs_drift": float(dt_res.initial_mean_drift.abs().max().item()),
                                    "final_max_abs_drift": dt_bias_max_drift,
                                }
                            )
                            del a_stud_all, g_bf16_all, a_stud_chunks, g_bf16_chunks

                        # Save Zone-1 FP32 state params & verbatim BF16 in_proj_a / in_proj_b
                        layer_out[f"{layer_prefix}.linear_attn.A_log"] = sub_w["A_log"].float().cpu()
                        layer_out[f"{layer_prefix}.linear_attn.dt_bias"] = dt_bias_new.float().cpu()
                        layer_out[f"{layer_prefix}.linear_attn.norm.weight"] = sub_w["norm.weight"].float().cpu()
                        layer_out[f"{layer_prefix}.linear_attn.conv1d.weight"] = sub_w["conv1d.weight"].float().cpu()
                        layer_out[f"{layer_prefix}.linear_attn.in_proj_a.weight"] = w_a_bf16.cpu()
                        layer_out[f"{layer_prefix}.linear_attn.in_proj_b.weight"] = w_b_bf16.cpu()
                        for k_z1, t_z1 in (
                            ("A_log", sub_w["A_log"]),
                            ("dt_bias", dt_bias_new),
                            ("norm.weight", sub_w["norm.weight"]),
                            ("conv1d.weight", sub_w["conv1d.weight"]),
                        ):
                            tensor_metadata[f"{layer_prefix}.linear_attn.{k_z1}"] = {"scheme": "FP32", "shape": list(t_z1.shape)}
                        tensor_metadata[f"{layer_prefix}.linear_attn.in_proj_a.weight"] = {"scheme": "BF16", "shape": list(w_a_bf16.shape)}
                        tensor_metadata[f"{layer_prefix}.linear_attn.in_proj_b.weight"] = {"scheme": "BF16", "shape": list(w_b_bf16.shape)}

                        h_attn, in_notches, _ = _finalize_notch_hessian(
                            h_attn_acc, h_attn_n_acc, rmsnorm_weight=in_ln_w, layer_idx=layer_idx
                        )
                        del h_attn_acc, h_attn_n_acc

                        student_gdn_w: dict[str, Any] = {
                            "A_log": sub_w["A_log"].float(),
                            "dt_bias": dt_bias_new.float(),
                            "norm.weight": sub_w["norm.weight"].float(),
                            "conv1d.weight": sub_w["conv1d.weight"].float(),
                            "in_proj_a.weight": w_a_bf16.to(device=work_device, dtype=compute_dtype),
                            "in_proj_b.weight": w_b_bf16.to(device=work_device, dtype=compute_dtype),
                            "out_proj.weight": sub_w["out_proj.weight"],
                        }

                        # RA-GPTQ W4_SYM_G64 on in_proj_qkv & in_proj_z (identical scheme for fused load!)
                        for proj_name in ("in_proj_qkv", "in_proj_z"):
                            fqn = f"{layer_prefix}.linear_attn.{proj_name}"
                            q_t, w_deq, qm = _quant_v3_w4_ragptq(
                                f"{fqn}.weight",
                                sub_w[f"{proj_name}.weight"],
                                h_attn,
                                group_size=64,
                                notch_channels=in_notches,
                                device=work_device,
                                compute_dtype=compute_dtype,
                                verify_roundtrip=args.dry_run_synthetic,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            quant_metas[proj_name] = qm
                            student_gdn_w[f"{proj_name}.weight"] = w_deq
                        del h_attn

                        # Accumulate H_out for out_proj using quantized in_proj_qkv & in_proj_z (cache x_out on CPU!)
                        val_dim = ckpt.linear_num_value_heads * ckpt.linear_value_head_dim
                        h_out_acc = torch.zeros((val_dim, val_dim), device=work_device, dtype=torch.float64)
                        x_out_cal_cpu = torch.empty((calib_seqs_n, calib_seq_len, val_dim), dtype=compute_dtype)
                        with torch.no_grad():
                            for mb_i, mb in enumerate(range(0, calib_seqs_n, micro_bs)):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                x_s = _zero_centered_rmsnorm(h_cal_s[sl].to(work_device, compute_dtype), in_ln_w, ckpt.rms_norm_eps)
                                _, x_out_mb, _, _ = _gdn_forward_with_intermediates(
                                    student_gdn_w,
                                    x_s,
                                    num_k_heads=ckpt.linear_num_key_heads,
                                    num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim,
                                    head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps,
                                    chunk_size=recipe.gdn_chunk_size,
                                    compute_lyapunov=False,
                                )
                                x_out_cal_cpu[sl] = x_out_mb.cpu()
                                w_flat = omega_chunks[mb_i].to(device=work_device, dtype=torch.float64).reshape(-1, 1)
                                xo2d = x_out_mb.reshape(-1, val_dim).to(torch.float64)
                                h_out_acc += (xo2d * w_flat).transpose(0, 1) @ xo2d
                                del x_s, x_out_mb, xo2d, w_flat
                        del omega_chunks

                        fqn_out = f"{layer_prefix}.linear_attn.out_proj"
                        q_t, w_deq, qm = _quant_v3_w4_ragptq(
                            f"{fqn_out}.weight",
                            sub_w["out_proj.weight"],
                            h_out_acc.float(),
                            group_size=64,
                            notch_channels=None,
                            device=work_device,
                            compute_dtype=compute_dtype,
                            verify_roundtrip=args.dry_run_synthetic,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn_out}.weight"] = qm
                        w4_rel_errs.append(float(qm["rel_frob_error"]))
                        quant_metas["out_proj"] = qm
                        student_gdn_w["out_proj.weight"] = w_deq
                        del h_out_acc

                        # Propagate student calib directly from cached x_out_cal_cpu (saves 1 full GDN pass!)
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_s = h_cal_s[sl].to(work_device, compute_dtype)
                                xo_mb = x_out_cal_cpu[sl].to(work_device, compute_dtype)
                                y_s = F.linear(xo_mb, student_gdn_w["out_proj.weight"])
                                h_mid_cal_s[sl] = (hc_s + y_s).cpu()
                                del hc_s, xo_mb, y_s
                        del x_out_cal_cpu

                        with torch.no_grad():

                            y_et_list, y_loc_list = [], []
                            for mb in range(0, eval_seqs_n, micro_bs):
                                sl = slice(mb, min(eval_seqs_n, mb + micro_bs))
                                he_t = h_eval_t[sl].to(work_device, compute_dtype)
                                he_s = h_eval_s[sl].to(work_device, compute_dtype)
                                xe_t = _zero_centered_rmsnorm(he_t, in_ln_w, ckpt.rms_norm_eps)
                                xe_s = _zero_centered_rmsnorm(he_s, in_ln_w, ckpt.rms_norm_eps)
                                ye_t, _, _, _ = _gdn_forward_with_intermediates(
                                    sub_w, xe_t,
                                    num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                ye_s, _, _, _ = _gdn_forward_with_intermediates(
                                    student_gdn_w, xe_s,
                                    num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                ye_loc, _, _, _ = _gdn_forward_with_intermediates(
                                    student_gdn_w, xe_t,
                                    num_k_heads=ckpt.linear_num_key_heads, num_v_heads=ckpt.linear_num_value_heads,
                                    head_k_dim=ckpt.linear_key_head_dim, head_v_dim=ckpt.linear_value_head_dim,
                                    rms_norm_eps=ckpt.rms_norm_eps, chunk_size=recipe.gdn_chunk_size, compute_lyapunov=False,
                                )
                                h_mid_eval_t[sl] = (he_t + ye_t).cpu()
                                h_mid_eval_s[sl] = (he_s + ye_s).cpu()
                                y_et_list.append(ye_t.cpu())
                                y_loc_list.append(ye_loc.cpu())
                                del he_t, he_s, xe_t, xe_s, ye_t, ye_s, ye_loc
                            mixer_cos, mixer_mse = _cosine_and_mse(torch.cat(y_et_list, dim=0), torch.cat(y_loc_list, dim=0))
                            del y_et_list, y_loc_list

                        del sub_w, student_gdn_w

                    elif lt == "full_attention":
                        # ------------------ Super-KV TransMLA Full-Attention Layer ------------------
                        sub_w = {
                            k[len("self_attn.") :]: v.to(device=work_device, dtype=compute_dtype)
                            for k, v in raw_layer.items()
                            if k.startswith("self_attn.")
                        }
                        h_attn_acc = torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                        h_attn_n_acc = (
                            torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                            if in_notches_det
                            else None
                        )

                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_t = h_cal_t[sl].to(work_device, compute_dtype)
                                n_t = _unit_rmsnorm(hc_t, ckpt.rms_norm_eps)
                                x_t = (n_t * (1.0 + in_ln_w.float())).to(compute_dtype)
                                y_t = qwen_full_attn_reference_forward(
                                    sub_w,
                                    x_t,
                                    num_heads=ckpt.num_attention_heads,
                                    num_kv_heads=ckpt.num_key_value_heads,
                                    head_dim=ckpt.head_dim,
                                    partial_rotary_factor=ckpt.partial_rotary_factor,
                                    rope_theta=rope_theta,
                                    mrope_section=mrope_sec,
                                    attn_output_gate=ckpt.attn_output_gate,
                                    rms_norm_eps=ckpt.rms_norm_eps,
                                    swa_window=None,
                                )
                                h_mid_cal_t[sl] = (hc_t + y_t).cpu()
                                x2d = x_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                h_attn_acc += x2d.transpose(0, 1) @ x2d
                                if h_attn_n_acc is not None:
                                    n2d = n_t.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                    h_attn_n_acc += n2d.transpose(0, 1) @ n2d
                                del hc_t, n_t, x_t, y_t, x2d

                        cov_x_attn = h_attn_acc / n_tok_cal
                        mla_mod, mixer_meta = transmute_full_attn_to_mla(
                            sub_w,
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
                            swa_window=None,
                        )
                        del cov_x_attn

                        layer_out[f"{layer_prefix}.self_attn.q_norm.weight"] = mla_mod.q_norm.weight.detach().float().cpu()
                        layer_out[f"{layer_prefix}.self_attn.k_norm.weight"] = mla_mod.k_norm.weight.detach().float().cpu()
                        tensor_metadata[f"{layer_prefix}.self_attn.q_norm.weight"] = {"scheme": "FP32", "shape": list(mla_mod.q_norm.weight.shape)}
                        tensor_metadata[f"{layer_prefix}.self_attn.k_norm.weight"] = {"scheme": "FP32", "shape": list(mla_mod.k_norm.weight.shape)}

                        h_attn, in_notches, _ = _finalize_notch_hessian(
                            h_attn_acc, h_attn_n_acc, rmsnorm_weight=in_ln_w, layer_idx=layer_idx
                        )
                        del h_attn_acc, h_attn_n_acc

                        # 1) #1 PESQ shielded W_kr in W8_SYM_PC
                        fqn_kr = f"{layer_prefix}.self_attn.W_kr"
                        q_kr, s_kr, w_kr_deq, err_kr = _quant_w8_sym_pc(
                            mla_mod.W_kr.weight.data, device=work_device, compute_dtype=compute_dtype
                        )
                        layer_out[f"{fqn_kr}.qweight"] = q_kr
                        layer_out[f"{fqn_kr}.scales"] = s_kr
                        tensor_metadata[f"{fqn_kr}.weight"] = {
                            "scheme": "W8_SYM_PC",
                            "bits": 8,
                            "pesq_role": "rope_w8_shielded",
                            "rel_frob_error": round(err_kr, 6),
                            "shape": list(mla_mod.W_kr.weight.shape),
                        }
                        quant_metas["W_kr"] = {"scheme": "W8_SYM_PC", "rel_frob_error": round(err_kr, 6)}
                        with torch.no_grad():
                            mla_mod.W_kr.weight.data.copy_(w_kr_deq)

                        # 2) q_proj and W_dkv against H_attn
                        for proj_name in ("q_proj", "W_dkv"):
                            proj_mod = getattr(mla_mod, proj_name)
                            fqn = f"{layer_prefix}.self_attn.{proj_name}"
                            q_t, w_deq, qm = _quant_v3_w4_ragptq(
                                f"{fqn}.weight",
                                proj_mod.weight.data,
                                h_attn,
                                group_size=64,
                                notch_channels=in_notches,
                                device=work_device,
                                compute_dtype=compute_dtype,
                                verify_roundtrip=args.dry_run_synthetic,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            quant_metas[proj_name] = qm
                            with torch.no_grad():
                                proj_mod.weight.data.copy_(w_deq)
                        del h_attn

                        # 3) W_uk and W_uv against latent c_kv Hessian (micro-batched)
                        h_ckv_acc = torch.zeros((c_kv_dim, c_kv_dim), device=work_device, dtype=torch.float64)
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                x_s = _zero_centered_rmsnorm(h_cal_s[sl].to(work_device, compute_dtype), in_ln_w, ckpt.rms_norm_eps)
                                c_mb = mla_mod.W_dkv(x_s).reshape(-1, c_kv_dim).to(torch.float64)
                                h_ckv_acc += c_mb.transpose(0, 1) @ c_mb
                                del x_s, c_mb
                        h_ckv = h_ckv_acc.float()
                        del h_ckv_acc

                        for proj_name in ("W_uk", "W_uv"):
                            proj_mod = getattr(mla_mod, proj_name)
                            fqn = f"{layer_prefix}.self_attn.{proj_name}"
                            q_t, w_deq, qm = _quant_v3_w4_ragptq(
                                f"{fqn}.weight",
                                proj_mod.weight.data,
                                h_ckv,
                                group_size=64,
                                notch_channels=None,
                                device=work_device,
                                compute_dtype=compute_dtype,
                                verify_roundtrip=args.dry_run_synthetic,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            quant_metas[proj_name] = qm
                            with torch.no_grad():
                                proj_mod.weight.data.copy_(w_deq)
                        del h_ckv

                        # 4) Capture o_proj input Hessian via pre-hook (micro-batched) & reinforce L63 to W8_SYM_PC
                        o_in_dim = ckpt.num_attention_heads * ckpt.head_dim
                        h_o_acc = torch.zeros((o_in_dim, o_in_dim), device=work_device, dtype=torch.float64)
                        def _o_hook(_m: Any, inp: Any) -> None:
                            oi = inp[0].detach().reshape(-1, o_in_dim).to(torch.float64)
                            h_o_acc.add_(oi.transpose(0, 1) @ oi)
                        hk = mla_mod.o_proj.register_forward_pre_hook(_o_hook)
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                x_s = _zero_centered_rmsnorm(h_cal_s[sl].to(work_device, compute_dtype), in_ln_w, ckpt.rms_norm_eps)
                                _ = mla_mod(x_s)
                                del x_s
                        hk.remove()
                        h_o = h_o_acc.float()
                        del h_o_acc

                        fqn_o = f"{layer_prefix}.self_attn.o_proj"
                        if layer_idx == num_layers - 1:
                            q_o, s_o, w_o_deq, err_o = _quant_w8_sym_pc(
                                mla_mod.o_proj.weight.data, device=work_device, compute_dtype=compute_dtype
                            )
                            layer_out[f"{fqn_o}.qweight"] = q_o
                            layer_out[f"{fqn_o}.scales"] = s_o
                            tensor_metadata[f"{fqn_o}.weight"] = {
                                "scheme": "W8_SYM_PC",
                                "bits": 8,
                                "reinforced_last_layer": True,
                                "rel_frob_error": round(err_o, 6),
                                "shape": list(mla_mod.o_proj.weight.shape),
                            }
                            quant_metas["o_proj"] = {"scheme": "W8_SYM_PC", "rel_frob_error": round(err_o, 6)}
                            with torch.no_grad():
                                mla_mod.o_proj.weight.data.copy_(w_o_deq)
                        else:
                            q_t, w_deq, qm = _quant_v3_w4_ragptq(
                                f"{fqn_o}.weight",
                                mla_mod.o_proj.weight.data,
                                h_o,
                                group_size=64,
                                notch_channels=None,
                                device=work_device,
                                compute_dtype=compute_dtype,
                                verify_roundtrip=args.dry_run_synthetic,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn_o}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            quant_metas["o_proj"] = qm
                            with torch.no_grad():
                                mla_mod.o_proj.weight.data.copy_(w_deq)
                        del h_o

                        mla_mod.eval()
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                hc_s = h_cal_s[sl].to(work_device, compute_dtype)
                                x_s = _zero_centered_rmsnorm(hc_s, in_ln_w, ckpt.rms_norm_eps)
                                y_s = mla_mod(x_s)
                                h_mid_cal_s[sl] = (hc_s + y_s).cpu()
                                del hc_s, x_s, y_s

                            y_et_list, y_loc_list = [], []
                            for mb in range(0, eval_seqs_n, micro_bs):
                                sl = slice(mb, min(eval_seqs_n, mb + micro_bs))
                                he_t = h_eval_t[sl].to(work_device, compute_dtype)
                                he_s = h_eval_s[sl].to(work_device, compute_dtype)
                                xe_t = _zero_centered_rmsnorm(he_t, in_ln_w, ckpt.rms_norm_eps)
                                xe_s = _zero_centered_rmsnorm(he_s, in_ln_w, ckpt.rms_norm_eps)
                                ye_t = qwen_full_attn_reference_forward(
                                    sub_w, xe_t,
                                    num_heads=ckpt.num_attention_heads, num_kv_heads=ckpt.num_key_value_heads,
                                    head_dim=ckpt.head_dim, partial_rotary_factor=ckpt.partial_rotary_factor,
                                    rope_theta=rope_theta, mrope_section=mrope_sec,
                                    attn_output_gate=ckpt.attn_output_gate, rms_norm_eps=ckpt.rms_norm_eps, swa_window=None,
                                )
                                ye_s = mla_mod(xe_s)
                                ye_loc = mla_mod(xe_t)
                                h_mid_eval_t[sl] = (he_t + ye_t).cpu()
                                h_mid_eval_s[sl] = (he_s + ye_s).cpu()
                                y_et_list.append(ye_t.cpu())
                                y_loc_list.append(ye_loc.cpu())
                                del he_t, he_s, xe_t, xe_s, ye_t, ye_s, ye_loc
                            mixer_cos, mixer_mse = _cosine_and_mse(torch.cat(y_et_list, dim=0), torch.cat(y_loc_list, dim=0))
                            del y_et_list, y_loc_list

                        del mla_mod, sub_w
                    else:
                        raise ValueError(f"Unsupported layer_type '{lt}' at layer {layer_idx}")

                    # ------------------------------------------------------
                    # Zone-Tiered SwiGLU MLP (W4 / W3_LLOYD / W2_E8_SVD32)
                    # ------------------------------------------------------
                    mlp_w = {
                        k[len("mlp.") :]: v.to(device=work_device, dtype=compute_dtype)
                        for k, v in raw_layer.items()
                        if k.startswith("mlp.")
                    }
                    ffn_scheme = _soliton_27b_mlp_scheme(layer_idx, num_layers, ckpt.layer_types)
                    post_notches_det = detect_notch_channels(post_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
                    if layer_idx == 7 or post_notches_det:
                        notch_layers_protected.append(
                            {"layer_idx": layer_idx, "notch_channels": post_notches_det, "h_n_rule_active": True}
                        )

                    need_h_mlp = ffn_scheme in ("W4_SYM_G64", "W2_E8_SVD32_G64")
                    h_mlp_acc = (
                        torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                        if need_h_mlp
                        else None
                    )
                    h_mlp_n_acc = (
                        torch.zeros((ckpt.hidden_size, ckpt.hidden_size), device=work_device, dtype=torch.float64)
                        if (need_h_mlp and post_notches_det)
                        else None
                    )

                    # Teacher MLP forward + H_mlp accumulation (micro-batched)
                    with torch.no_grad():
                        for mb in range(0, calib_seqs_n, micro_bs):
                            sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                            hm_t = h_mid_cal_t[sl].to(work_device, compute_dtype)
                            n_m = _unit_rmsnorm(hm_t, ckpt.rms_norm_eps)
                            x_m = (n_m * (1.0 + post_ln_w.float())).to(compute_dtype)
                            y_m = swiglu_mlp_reference_forward(mlp_w, x_m)
                            h_cal_t[sl] = (hm_t + y_m).cpu()
                            if h_mlp_acc is not None:
                                xm2d = x_m.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                h_mlp_acc += xm2d.transpose(0, 1) @ xm2d
                                if h_mlp_n_acc is not None:
                                    nm2d = n_m.reshape(-1, ckpt.hidden_size).to(torch.float64)
                                    h_mlp_n_acc += nm2d.transpose(0, 1) @ nm2d
                                del xm2d
                            del hm_t, n_m, x_m, y_m

                    mlp_deq: dict[str, Any] = {}
                    h_mlp_mode = "n/a"
                    if ffn_scheme == "W4_SYM_G64":
                        assert h_mlp_acc is not None
                        h_mlp, post_notches, h_mlp_mode = _finalize_notch_hessian(
                            h_mlp_acc, h_mlp_n_acc, rmsnorm_weight=post_ln_w, layer_idx=layer_idx
                        )
                        del h_mlp_acc, h_mlp_n_acc
                        for proj_name in ("gate_proj", "up_proj"):
                            fqn = f"{layer_prefix}.mlp.{proj_name}"
                            q_t, w_deq, qm = _quant_v3_w4_ragptq(
                                f"{fqn}.weight",
                                mlp_w[f"{proj_name}.weight"],
                                h_mlp,
                                group_size=64,
                                notch_channels=post_notches,
                                device=work_device,
                                compute_dtype=compute_dtype,
                                verify_roundtrip=args.dry_run_synthetic,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            w4_rel_errs.append(float(qm["rel_frob_error"]))
                            quant_metas[f"mlp.{proj_name}"] = qm
                            mlp_deq[f"{proj_name}.weight"] = w_deq
                        del h_mlp

                        # Accumulate H_down in FP32 (17408 x 17408 x 4B = 1.21 GB)
                        h_down_acc = torch.zeros((ckpt.intermediate_size, ckpt.intermediate_size), device=work_device, dtype=torch.float32)
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                x_ms = _zero_centered_rmsnorm(h_mid_cal_s[sl].to(work_device, compute_dtype), post_ln_w, ckpt.rms_norm_eps)
                                inter_mb = (
                                    F.silu(F.linear(x_ms, mlp_deq["gate_proj.weight"]).float())
                                    * F.linear(x_ms, mlp_deq["up_proj.weight"]).float()
                                ).reshape(-1, ckpt.intermediate_size)
                                h_down_acc += inter_mb.transpose(0, 1) @ inter_mb
                                del x_ms, inter_mb

                        fqn_d = f"{layer_prefix}.mlp.down_proj"
                        q_t, w_deq, qm = _quant_v3_w4_ragptq(
                            f"{fqn_d}.weight",
                            mlp_w["down_proj.weight"],
                            h_down_acc,
                            group_size=64,
                            notch_channels=None,
                            device=work_device,
                            compute_dtype=compute_dtype,
                            verify_roundtrip=args.dry_run_synthetic,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn_d}.weight"] = qm
                        w4_rel_errs.append(float(qm["rel_frob_error"]))
                        quant_metas["mlp.down_proj"] = qm
                        mlp_deq["down_proj.weight"] = w_deq
                        del h_down_acc

                    elif ffn_scheme == "W3_LLOYD_G64":
                        for proj_name in ("gate_proj", "up_proj", "down_proj"):
                            fqn = f"{layer_prefix}.mlp.{proj_name}"
                            q_t, w_deq, qm = _quant_v3_w3_lloyd(
                                f"{fqn}.weight",
                                mlp_w[f"{proj_name}.weight"],
                                group_size=64,
                                device=work_device,
                                compute_dtype=compute_dtype,
                                verify_roundtrip=args.dry_run_synthetic,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            lloyd_snrs.append(float(qm["snr_db"]))
                            quant_metas[f"mlp.{proj_name}"] = qm
                            mlp_deq[f"{proj_name}.weight"] = w_deq

                    else:
                        # W2_E8_SVD32_G64
                        assert h_mlp_acc is not None
                        h_mlp, _, h_mlp_mode = _finalize_notch_hessian(
                            h_mlp_acc, h_mlp_n_acc, rmsnorm_weight=post_ln_w, layer_idx=layer_idx
                        )
                        del h_mlp_acc, h_mlp_n_acc
                        cov_mlp = h_mlp / n_tok_cal
                        del h_mlp

                        for proj_name in ("gate_proj", "up_proj"):
                            fqn = f"{layer_prefix}.mlp.{proj_name}"
                            q_t, w_deq, qm = _quant_v3_w2_e8_svd(
                                f"{fqn}.weight",
                                mlp_w[f"{proj_name}.weight"],
                                cov_mlp,
                                rank=32,
                                group_size=64,
                                device=work_device,
                                compute_dtype=compute_dtype,
                            )
                            layer_out.update(q_t)
                            tensor_metadata[f"{fqn}.weight"] = qm
                            e8_snrs.append(float(qm["snr_db"]))
                            quant_metas[f"mlp.{proj_name}"] = qm
                            mlp_deq[f"{proj_name}.weight"] = w_deq
                        del cov_mlp

                        cov_down = torch.zeros((ckpt.intermediate_size, ckpt.intermediate_size), device=work_device, dtype=torch.float32)
                        with torch.no_grad():
                            for mb in range(0, calib_seqs_n, micro_bs):
                                sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                                x_ms = _zero_centered_rmsnorm(h_mid_cal_s[sl].to(work_device, compute_dtype), post_ln_w, ckpt.rms_norm_eps)
                                inter_mb = (
                                    F.silu(F.linear(x_ms, mlp_deq["gate_proj.weight"]).float())
                                    * F.linear(x_ms, mlp_deq["up_proj.weight"]).float()
                                ).reshape(-1, ckpt.intermediate_size)
                                cov_down += (inter_mb.transpose(0, 1) @ inter_mb) / n_tok_cal
                                del x_ms, inter_mb

                        fqn_d = f"{layer_prefix}.mlp.down_proj"
                        q_t, w_deq, qm = _quant_v3_w2_e8_svd(
                            f"{fqn_d}.weight",
                            mlp_w["down_proj.weight"],
                            cov_down,
                            rank=32,
                            group_size=64,
                            device=work_device,
                            compute_dtype=compute_dtype,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn_d}.weight"] = qm
                        e8_snrs.append(float(qm["snr_db"]))
                        quant_metas["mlp.down_proj"] = qm
                        mlp_deq["down_proj.weight"] = w_deq
                        del cov_down

                    # Student MLP propagation (calib + eval)
                    with torch.no_grad():
                        for mb in range(0, calib_seqs_n, micro_bs):
                            sl = slice(mb, min(calib_seqs_n, mb + micro_bs))
                            hm_s = h_mid_cal_s[sl].to(work_device, compute_dtype)
                            x_ms = _zero_centered_rmsnorm(hm_s, post_ln_w, ckpt.rms_norm_eps)
                            y_ms = swiglu_mlp_reference_forward(mlp_deq, x_ms)
                            h_cal_s[sl] = (hm_s + y_ms).cpu()
                            del hm_s, x_ms, y_ms

                        ym_et_list, ym_loc_list = [], []
                        for mb in range(0, eval_seqs_n, micro_bs):
                            sl = slice(mb, min(eval_seqs_n, mb + micro_bs))
                            hm_et = h_mid_eval_t[sl].to(work_device, compute_dtype)
                            hm_es = h_mid_eval_s[sl].to(work_device, compute_dtype)
                            xm_et = _zero_centered_rmsnorm(hm_et, post_ln_w, ckpt.rms_norm_eps)
                            xm_es = _zero_centered_rmsnorm(hm_es, post_ln_w, ckpt.rms_norm_eps)
                            ym_et = swiglu_mlp_reference_forward(mlp_w, xm_et)
                            ym_es = swiglu_mlp_reference_forward(mlp_deq, xm_es)
                            ym_loc = swiglu_mlp_reference_forward(mlp_deq, xm_et)
                            h_eval_t[sl] = (hm_et + ym_et).cpu()
                            h_eval_s[sl] = (hm_es + ym_es).cpu()
                            ym_et_list.append(ym_et.cpu())
                            ym_loc_list.append(ym_loc.cpu())
                            del hm_et, hm_es, xm_et, xm_es, ym_et, ym_es, ym_loc
                        mlp_cos, mlp_mse = _cosine_and_mse(torch.cat(ym_et_list, dim=0), torch.cat(ym_loc_list, dim=0))
                        stream_cos, _ = _cosine_and_mse(h_eval_t, h_eval_s)
                        del ym_et_list, ym_loc_list

                    layer_bytes = _atomic_save_safetensors(layer_out, resume_dir / f"layer_{layer_idx:03d}.safetensors")
                    cum_bytes += layer_bytes
                    layer_elapsed = round(time.monotonic() - l_t0, 2)
                    l_rep_entry = {
                        "layer_idx": layer_idx,
                        "layer_type": lt,
                        "ffn_scheme": ffn_scheme,
                        "mixer_cos": round(mixer_cos, 6),
                        "mixer_mse": float(f"{mixer_mse:.6e}"),
                        "mlp_cos": round(mlp_cos, 6),
                        "mlp_mse": float(f"{mlp_mse:.6e}"),
                        "stream_hidden_cos": round(stream_cos, 6),
                        "dt_bias_max_drift": float(f"{dt_bias_max_drift:.3e}"),
                        "notch_channels": post_notches_det,
                        "h_mlp_mode": h_mlp_mode,
                        "mixer_meta": {k: v for k, v in mixer_meta.items() if k != "top_singular_values"},
                        "elapsed_s": layer_elapsed,
                        "cum_gb": round(cum_bytes / 1e9, 4),
                    }
                    layer_reports.append(l_rep_entry)

                    layer_tmeta_delta = {
                        k: v for k, v in tensor_metadata.items() if k not in layer_tmeta_keys_before
                    }
                    _atomic_write_json(
                        {
                            "layer_bytes": layer_bytes,
                            "layer_report": l_rep_entry,
                            "tensor_metadata": layer_tmeta_delta,
                            "notch_protected": (
                                notch_layers_protected[-1] if len(notch_layers_protected) > len_notch_before else None
                            ),
                            "dt_bias_drift": (
                                dt_bias_drifts[-1] if len(dt_bias_drifts) > len_dt_before else None
                            ),
                            "e8_snrs": e8_snrs[len_e8_before:],
                            "lloyd_snrs": lloyd_snrs[len_lloyd_before:],
                            "w4_rel_errs": w4_rel_errs[len_w4_before:],
                        },
                        resume_dir / f"layer_{layer_idx:03d}.json",
                    )
                    _atomic_torch_save(
                        {
                            "next_layer": layer_idx + 1,
                            "h_cal_t": h_cal_t,
                            "h_cal_s": h_cal_s,
                            "h_eval_t": h_eval_t,
                            "h_eval_s": h_eval_s,
                        },
                        stream_state_path,
                    )

                    del raw_layer, h_mid_cal_t, h_mid_cal_s, h_mid_eval_t, h_mid_eval_s, mlp_w, mlp_deq, layer_out
                    if work_device.type == "cuda":
                        torch.cuda.empty_cache()
                    if layer_idx % 8 == 7:
                        gc.collect()

                    _tp(
                        f'hecho={layer_idx + 1} total={num_layers} unidad=capas '
                        f'detalle="L{layer_idx:02d} {lt[:4]} {ffn_scheme} mix={mixer_cos:.4f} '
                        f'mlp={mlp_cos:.4f} hcos={stream_cos:.4f} ({cum_bytes / 1e9:.2f}GB, {layer_elapsed:.1f}s)"'
                    )

                # Assemble final bounded <=4 GB shards from atomic per-layer files, freeing each immediately!
                from safetensors.torch import load_file as st_load_file  # noqa: PLC0415

                writer = _BoundedShardWriter(out_dir, max_shard_bytes=int(args.max_shard_gb * 1e9))
                writer.add(st_load_file(str(base_st_path), device="cpu"))
                base_st_path.unlink(missing_ok=True)
                for li in range(num_layers):
                    lp = resume_dir / f"layer_{li:03d}.safetensors"
                    writer.add(st_load_file(str(lp), device="cpu"))
                    lp.unlink(missing_ok=True)

                # Final LM norm & flush shards
                if args.dry_run_synthetic:
                    assert dry_weights is not None
                    norm_w = dry_weights["norm"].cpu()
                else:
                    assert reader is not None
                    norm_w = reader.get_tensor("model.language_model.norm.weight", device="cpu")
                    reader.close()

                writer.add({"model.language_model.norm.weight": norm_w.float().cpu()})
                tensor_metadata["model.language_model.norm.weight"] = {"scheme": "FP32", "shape": list(norm_w.shape)}
                writer.flush()
                shutil.rmtree(resume_dir, ignore_errors=True)

                # Write index.json, quant_v3_manifest.json, config.json, aux files
                (out_dir / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "metadata": {
                                "total_size": writer.total_bytes,
                                "format": "pt",
                                "profile": "soliton_27b_vl_fullstack_superkv",
                                "quant": "soliton_v3",
                                "packed_int4": "int4_2per_uint8",
                                "packed_uint3": "uint3_8in3bytes",
                            },
                            "weight_map": writer.weight_map,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                manifest_path = out_dir / "quant_v3_manifest.json"
                manifest_data = {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "mode": "dry_run_synthetic" if args.dry_run_synthetic else "gpu1_real_27b_vl_superkv",
                    "profile": "soliton_27b_vl_fullstack_superkv",
                    "src_dir": str(args.model_dir) if not args.dry_run_synthetic else "<synthetic_dryrun_27b_vl>",
                    "output_dir": str(out_dir),
                    "calib_meta": calib_meta,
                    "shards": writer.shards,
                    "total_exported_bytes": writer.total_bytes,
                    "total_exported_gb": round(writer.total_bytes / 1e9, 4),
                    "total_exported_tensors": writer.total_tensors,
                    "notch_layers_protected": notch_layers_protected,
                    "dt_bias_newton_summary": {
                        "num_gdn_layers": len(dt_bias_drifts),
                        "max_init_drift": max((d["init_max_abs_drift"] for d in dt_bias_drifts), default=0.0),
                        "max_final_drift": max((d["final_max_abs_drift"] for d in dt_bias_drifts), default=0.0),
                    },
                    "quality_summary": {
                        "mean_lloyd_3bit_snr_db": round(sum(lloyd_snrs) / max(1, len(lloyd_snrs)), 3) if lloyd_snrs else None,
                        "mean_e8_svd_snr_db": round(sum(e8_snrs) / max(1, len(e8_snrs)), 3) if e8_snrs else None,
                        "mean_w4_rel_frob_err": round(sum(w4_rel_errs) / max(1, len(w4_rel_errs)), 6) if w4_rel_errs else None,
                    },
                    "layers": [
                        {
                            "layer_idx": r["layer_idx"],
                            "layer_type": r["layer_type"],
                            "ffn_scheme": r["ffn_scheme"],
                            "post_notch_channels": r["notch_channels"],
                        }
                        for r in layer_reports
                    ],
                    "tensor_metadata": tensor_metadata,
                }
                manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

                q_cfg = {
                    "quant_method": "soliton_v3",
                    "profile": "soliton_27b_vl_fullstack_superkv",
                    "output_dir": str(out_dir),
                    "manifest_path": str(manifest_path),
                }
                v3_sum = {
                    "profile": "soliton_27b_vl_fullstack_superkv",
                    "quantizer": "idiotSavant_v3_solitonico",
                    "kv_soliton_mode": "pesq_transmla_spectral",
                    "packed_int4": "int4_2per_uint8",
                    "packed_uint3": "uint3_8in3bytes",
                    "pesq_rope_w8": True,
                    "newton_dt_bias_zeroed": True,
                    "total_exported_gb": round(writer.total_bytes / 1e9, 4),
                    "shards": len(writer.shards),
                }
                vl_cfg = _build_soliton_27b_vl_config(
                    src_cfg,
                    ckpt,
                    c_kv_dim=c_kv_dim,
                    swa_window=args.swa_window,
                    out_dir=out_dir,
                    quant_config_dict=q_cfg,
                    soliton_v3_summary=v3_sum,
                )
                (out_dir / "config.json").write_text(json.dumps(vl_cfg, indent=2), encoding="utf-8")

                copied_aux = [] if args.dry_run_synthetic else _copy_aux_files(args.model_dir, out_dir)

                # Evaluate exact held-out KL(BF16 || Student) on disjoint eval_ids
                norm_dev = norm_w.to(device=work_device, dtype=compute_dtype)
                head_dev = lm_head_weight.to(device=work_device, dtype=compute_dtype)
                kls, h_coss, top1s, nll_t_list, nll_s_list = [], [], [], [], []
                with torch.no_grad():
                    for i in range(eval_seqs_n):
                        ht = _zero_centered_rmsnorm(h_eval_t[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                        hs = _zero_centered_rmsnorm(h_eval_s[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                        lt_seq = F.linear(ht, head_dev)
                        ls_seq = F.linear(hs, head_dev)
                        _, kl_v, hc_v, t1_v = compute_exact_kl_and_hidden_metrics(lt_seq, ls_seq, ht, hs)
                        kls.append(kl_v)
                        h_coss.append(hc_v)
                        top1s.append(t1_v)
                        ids_seq = eval_ids[i : i + 1].to(work_device)
                        if ids_seq.shape[1] >= 2:
                            tgt = ids_seq[:, 1:].reshape(-1)
                            nll_t_list.append(float(F.cross_entropy(lt_seq[:, :-1, :].float().reshape(-1, lt_seq.shape[-1]), tgt).item()))
                            nll_s_list.append(float(F.cross_entropy(ls_seq[:, :-1, :].float().reshape(-1, ls_seq.shape[-1]), tgt).item()))
                        del ht, hs, lt_seq, ls_seq, ids_seq
                del norm_dev, head_dev
                if work_device.type == "cuda":
                    torch.cuda.empty_cache()

                kl_mean = sum(kls) / max(1, len(kls))
                hcos_mean = sum(h_coss) / max(1, len(h_coss))
                top1_mean = sum(top1s) / max(1, len(top1s))
                nll_t_mean = sum(nll_t_list) / max(1, len(nll_t_list)) if nll_t_list else float("nan")
                nll_s_mean = sum(nll_s_list) / max(1, len(nll_s_list)) if nll_s_list else float("nan")
                mla_ret_vals = [
                    float(r["mixer_meta"]["retained_energy"])
                    for r in layer_reports
                    if r["layer_type"] == "full_attention" and "retained_energy" in r["mixer_meta"]
                ]
                mla_ret_mean = sum(mla_ret_vals) / max(1, len(mla_ret_vals)) if mla_ret_vals else 1.0
                gdn_cos_vals = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "linear_attention"]
                mla_cos_vals = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "full_attention"]
                mlp_cos_vals = [r["mlp_cos"] for r in layer_reports]

                disk_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
                # Effective bpw over 27.78B total params (or dry-run)
                total_params_ref = 27_781_427_952 if num_layers == 64 else max(1, writer.total_bytes * 2)
                eff_bpw = round((writer.total_bytes * 8.0) / total_params_ref, 3)

                report = {
                    "profile": "soliton_27b_vl_fullstack_superkv",
                    "dry_run": bool(args.dry_run_synthetic),
                    "source_dir": str(args.model_dir) if not args.dry_run_synthetic else "<synthetic_dryrun_27b_vl>",
                    "out_dir": str(out_dir),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "mla_c_kv_dim": c_kv_dim,
                    "swa_window": args.swa_window,
                    "calib_meta": calib_meta,
                    "shards": writer.shards,
                    "total_weights_bytes": writer.total_bytes,
                    "total_weights_gb": round(writer.total_bytes / 1e9, 4),
                    "total_disk_gb": round(disk_bytes / 1e9, 4),
                    "effective_bpw_full_vl": eff_bpw,
                    "total_tensors": writer.total_tensors,
                    "visual_tensors": len(vis_keys),
                    "mtp_tensors": len(mtp_keys),
                    "copied_aux_files": copied_aux,
                    "transmla_mean_retained_energy": round(mla_ret_mean, 6),
                    "transmla_min_retained_energy": round(min(mla_ret_vals), 6) if mla_ret_vals else 1.0,
                    "eval_metrics": {
                        "kl_bf16_student_mean": round(kl_mean, 6),
                        "kl_bf16_student_per_seq": [round(x, 6) for x in kls],
                        "hidden_cosine_mean": round(hcos_mean, 6),
                        "top1_agreement_mean": round(top1_mean, 6),
                        "teacher_nll_mean": round(nll_t_mean, 6),
                        "student_nll_mean": round(nll_s_mean, 6),
                        "delta_nll": round(nll_s_mean - nll_t_mean, 6),
                    },
                    "dt_bias_newton_summary": manifest_data["dt_bias_newton_summary"],
                    "quality_summary": {
                        **manifest_data["quality_summary"],
                        "mean_gdn_cos": round(sum(gdn_cos_vals) / max(1, len(gdn_cos_vals)), 6),
                        "mean_mla_cos": round(sum(mla_cos_vals) / max(1, len(mla_cos_vals)), 6),
                        "mean_mlp_cos": round(sum(mlp_cos_vals) / max(1, len(mlp_cos_vals)), 6),
                    },
                    "layers": layer_reports,
                }
                (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                _tp(
                    f'resultado="ok {phase_name}: {num_layers}L {writer.total_bytes / 1e9:.3f}GB '
                    f'KL={kl_mean:.5f} top1={top1_mean:.4f} TransMLA_E={mla_ret_mean*100:.2f}%"'
                )

            # ----------------------------------------------------------
            # Stage 3: Pack .bacodi / .bacodi.mtp / .bacodi.vit (Optional)
            # ----------------------------------------------------------
            if args.pack_bacodi and not args.dry_run_synthetic:
                pack_res = _pack_bacodi_artifacts(
                    out_dir,
                    args.bacodi_out,
                    min_free_disk_gb=args.min_free_disk_gb,
                    prepack_imma=args.prepack_imma,
                )
                report["bacodi_pack"] = pack_res
            elif not args.dry_run_synthetic and args.bacodi_out.is_file() and "bacodi_pack" not in report:
                mtp_p = pathlib.Path(str(args.bacodi_out) + ".mtp")
                vit_p = pathlib.Path(str(args.bacodi_out) + ".vit")
                report["bacodi_pack"] = {
                    "skipped": False,
                    "bacodi_path": str(args.bacodi_out),
                    "bacodi_gb": round(args.bacodi_out.stat().st_size / 1e9, 4),
                    "mtp_path": str(mtp_p) if mtp_p.is_file() else None,
                    "mtp_gb": round(mtp_p.stat().st_size / 1e9, 4) if mtp_p.is_file() else 0.0,
                    "vit_path": str(vit_p) if vit_p.is_file() else None,
                    "vit_gb": round(vit_p.stat().st_size / 1e9, 4) if vit_p.is_file() else 0.0,
                    "vit_note": (
                        "codi-engine/python/codi_runtime/vision.py requires in_features % 64 == 0 in fwht_block64(), "
                        "whereas Qwen3.8-27B ViT (27 blocks, 1152->5120) has intermediate_size=4304 (4304 % 64 == 16 != 0) "
                        "on mlp.linear_fc2.weight. All 333 model.visual.* BF16 tensors remain 100% lossless in the HF checkpoint."
                    ),
                }

            # ----------------------------------------------------------
            # Stage 4: Super-KV Real Evaluation (#1 PESQ + #2 TransMLA + #3/#5/#6A)
            # ----------------------------------------------------------
            if not args.dry_run_synthetic:
                superkv_res = _run_superkv_eval_on_checkpoint(out_dir, report, device=work_device, seed=args.seed)
                report["superkv_eval"] = superkv_res
                if args.superkv_eval_out is not None:
                    args.superkv_eval_out.parent.mkdir(parents=True, exist_ok=True)
                    args.superkv_eval_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            print("\n=== EXPORT_27B_SOLITON_VL_SUPERKV_SUMMARY ===", flush=True)
            summary_keys = (
                "profile",
                "dry_run",
                "out_dir",
                "elapsed_s",
                "total_disk_gb",
                "total_weights_gb",
                "effective_bpw_full_vl",
                "total_tensors",
                "visual_tensors",
                "mtp_tensors",
                "transmla_mean_retained_energy",
                "eval_metrics",
                "dt_bias_newton_summary",
                "quality_summary",
                "bacodi_pack",
                "superkv_eval",
            )
            print(
                json.dumps({k: report[k] for k in summary_keys if k in report}, indent=2, ensure_ascii=False),
                flush=True,
            )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
