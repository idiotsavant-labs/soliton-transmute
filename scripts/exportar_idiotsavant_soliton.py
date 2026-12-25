#!/usr/bin/env python3
"""Direct streaming exporter for the ``idiotsavant-soliton`` profile (BF16 or W4A8 Marlin CT).

Streams ONE layer at a time from a Qwen3.5 / Qwen3.8 checkpoint (e.g. ``orcarouter/Qwen3.8-27B-Uncensored``
or ``Qwen3.5-0.8B``) with ``< 8 GiB`` VRAM and ZERO 55 GB intermediate files:

- **Profile ``idiotsavant-soliton``**:
  - ``TransMLA`` at ``c_kv=512`` (27B, 99.77% energy, 3.5x KV compression) / ``384`` (0.8B)
    with PESQ-shielded ``W_kr`` 100% untouched.
  - ``Solitonic-GDN`` with native ``H_k`` (``decouple_key_heads=False`` so vLLM Mamba cache
    matches native ``H_k`` cleanly), FP32 ``A_log`` / ``dt_bias`` / ``norm`` / ``conv1d``,
    and 3-step scalar Newton ``dt_bias`` drift zeroing.
  - Intact dense SwiGLU MLP (``moe_enabled=False`` -> ZERO MoEfication shock).

- **Modes**:
  - ``--quant none``: BF16 ``SolitonCoreForCausalLM`` shards + exact held-out ``KL(BF16 || Student)``.
  - ``--quant w4a8_ct``: Direct Lyapunov ``RA-GPTQ`` W4 ``g128`` (with Layer-7 ``g[3994]==0``
    pre-weight ``H_n`` notch protection) packed into exact vLLM ``compressed-tensors``
    ``pack-quantized`` int4 Marlin schema (``weight_packed`` int32 ``[out, in//8]``,
    ``weight_scale`` float16 ``[out, in//128]``, ``weight_shape`` int64 ``[2]``), yielding
    a ``~17.5 GB`` 27B checkpoint directly servable by ``vllm serve`` TP=2.

Emits linear ``@@TP`` progress across ``preparar,exportar_capas,evaluar_kl``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Any, Sequence

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_MODEL_DIR = pathlib.Path(
    os.environ.get("SOLITON_27B_DIR", "/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Direct streaming exporter for idiotsavant-soliton (BF16 or W4A8 compressed-tensors)."
    )
    p.add_argument("--gpu", type=int, default=0, help="Physical GPU index (default: 0; ignored in --dry-run).")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="100%% CPU self-test on synthetic 8-layer hybrid model (incl. Layer-7 notch).",
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_MODEL_DIR,
        help="Source Qwen3.5 / Qwen3.8 BF16 checkpoint directory.",
    )
    p.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Destination directory for exported SolitonCoreForCausalLM checkpoint.",
    )
    p.add_argument(
        "--quant",
        type=str,
        default="none",
        choices=("none", "w4a8_ct"),
        help="Export quantization mode: 'none' (BF16) or 'w4a8_ct' (compressed-tensors pack-quantized int4).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help="Stratified calibration JSONL corpus (default: outputs/calib_v3_27b.jsonl).",
    )
    p.add_argument("--group-size", type=int, default=128, help="W4 quantization group size (default: 128).")
    p.add_argument(
        "--quant-algo",
        type=str,
        default="mse_lyap",
        choices=("mse_lyap", "ragptq"),
        help="W4 quantization solver: 'mse_lyap' (Lyapunov-weighted MSE clipping, default) or 'ragptq'.",
    )
    p.add_argument("--calib-seqs", type=int, default=8, help="Calibration sequence count (default: 8).")
    p.add_argument("--calib-seq-len", type=int, default=256, help="Calibration sequence length (default: 256).")
    p.add_argument("--eval-seqs", type=int, default=6, help="Disjoint held-out eval sequences (default: 6).")
    p.add_argument("--eval-seq-len", type=int, default=256, help="Disjoint held-out eval seq len (default: 256).")
    p.add_argument("--max-shard-gb", type=float, default=4.0, help="Max safetensors shard size in GB (default: 4.0).")
    p.add_argument("--mla-c-kv-dim", type=int, default=None, help="Optional override for TransMLA c_kv_dim.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Compressed-Tensors `pack-quantized` INT4 Packing & Marlin-Exact Unpacking
# ---------------------------------------------------------------------------


def pack_int4_to_int32(q_int8: Any) -> Any:
    """Pack signed ``int8`` values in ``[-8, 7]`` into ``compressed-tensors`` ``int32`` nibbles.

    Matches ``compressed_tensors.compressors.pack_quantized.helpers.pack_to_int32(x, num_bits=4)``
    bit-for-bit:
      - Shifts signed ``q in [-8, 7]`` to unsigned nibble ``u = (q + 8) in [0, 15]``.
      - Packs 8 nibbles along ``dim=1`` into one ``int32`` with little-endian nibble shifts ``0, 4, ..., 28``.
      - Output shape: ``[out_features, ceil(in_features / 8)]``, dtype ``torch.int32``.
    """
    import torch

    if q_int8.dtype != torch.int8:
        raise ValueError(f"Expected int8 tensor, got {q_int8.dtype}")
    if q_int8.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(q_int8.shape)}")

    rows, cols = q_int8.shape
    if cols % 8 != 0:
        raise ValueError(f"in_features={cols} must be divisible by 8 for pack-quantized int4")

    u = (q_int8.to(torch.int32) + 8) & 0xF
    reshaped = u.view(rows, cols // 8, 8)
    bit_shifts = torch.arange(8, device=q_int8.device, dtype=torch.int32) * 4
    packed = (reshaped << bit_shifts).sum(dim=2, dtype=torch.int32)
    return packed.contiguous()


def unpack_int4_from_int32(packed: Any, weight_shape: Sequence[int]) -> Any:
    """Unpack ``compressed-tensors`` ``int32`` packed nibbles back to signed ``int8`` in ``[-8, 7]``."""
    import torch

    if packed.dtype != torch.int32:
        raise ValueError(f"Expected int32 tensor, got {packed.dtype}")
    rows, cols = int(weight_shape[0]), int(weight_shape[1])
    out = torch.empty((rows, packed.shape[1] * 8), dtype=torch.int32, device=packed.device)
    for i in range(8):
        out[:, i::8] = (packed >> (4 * i)) & 0xF
    out = out[:, :cols]
    return (out - 8).to(torch.int8).contiguous()


def dequantize_ct_int4(
    weight_packed: Any,
    weight_scale: Any,
    weight_shape: Any,
    group_size: int,
) -> Any:
    """Reconstruct exact float32 weight matrix from ``(weight_packed, weight_scale, weight_shape)``."""
    import torch

    shape_tuple = (int(weight_shape[0].item()), int(weight_shape[1].item()))
    q_i8 = unpack_int4_from_int32(weight_packed, shape_tuple)
    s_rep = weight_scale.to(torch.float32).repeat_interleave(group_size, dim=1)[:, : shape_tuple[1]]
    return q_i8.to(torch.float32) * s_rep


def build_ct_quantization_config(group_size: int, ignore_list: list[str]) -> dict[str, Any]:
    """Build exact vLLM Marlin ``compressed-tensors`` ``pack-quantized`` W4 g128 config dict."""
    return {
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "group_size": int(group_size),
                    "strategy": "group",
                    "block_structure": None,
                    "dynamic": False,
                    "actorder": None,
                    "scale_dtype": None,
                    "zp_dtype": None,
                    "observer": "memoryless_minmax",
                    "observer_kwargs": {},
                },
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            }
        },
        "quant_method": "compressed-tensors",
        "kv_cache_scheme": None,
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "ignore": list(ignore_list),
    }


# ---------------------------------------------------------------------------
# Calibration & Held-Out Sequence Loading
# ---------------------------------------------------------------------------


def _load_disjoint_calib_and_eval_texts(
    jsonl_path: pathlib.Path,
    n_calib: int,
    n_eval: int,
) -> tuple[list[str], list[str]]:
    """Load strictly disjoint stratified texts for calibration and held-out KL evaluation."""
    from soliton_transmute.transmuter import DEFAULT_CALIB_TEXTS

    if not jsonl_path.is_file():
        all_t = list(DEFAULT_CALIB_TEXTS)
        cal = [all_t[i % len(all_t)] for i in range(n_calib)]
        ev = [all_t[(n_calib + i) % len(all_t)] for i in range(n_eval)]
        return cal, ev

    by_regime: dict[str, list[str]] = {"agentic_code": [], "long_think": [], "multimodal_spatial": []}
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

    def _draw_stratified(count: int, offset_by_reg: dict[str, int]) -> list[str]:
        n_code = max(1, round(count * 0.50))
        n_think = max(1, round(count * 0.30))
        n_spatial = max(0, count - n_code - n_think)
        if count >= 3 and n_spatial == 0:
            n_code = max(1, n_code - 1)
            n_spatial = 1
        out: list[str] = []
        for reg, want in (("agentic_code", n_code), ("long_think", n_think), ("multimodal_spatial", n_spatial)):
            pool = by_regime.get(reg, [])
            if not pool:
                continue
            off = offset_by_reg.get(reg, 0)
            for i in range(want):
                out.append(pool[(off + i) % len(pool)])
            offset_by_reg[reg] = off + want
        return out[:count]

    offsets: dict[str, int] = {}
    cal_texts = _draw_stratified(n_calib, offsets)
    # Advance offsets well past calibration slice so held-out eval texts are strictly disjoint
    for reg, pool in by_regime.items():
        if len(pool) > offsets.get(reg, 0) + n_eval:
            offsets[reg] = max(offsets.get(reg, 0) + 4, len(pool) // 2)
    eval_texts = _draw_stratified(n_eval, offsets)
    return cal_texts, eval_texts


def _tokenize_sequences(
    model_dir: pathlib.Path | None,
    texts: Sequence[str],
    *,
    seq_len: int,
    vocab_size: int,
    seed: int,
) -> Any:
    import torch

    if model_dir is not None and model_dir.is_dir():
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
            eos = tok.eos_token_id if tok.eos_token_id is not None else 0
            seqs: list[list[int]] = []
            for txt in texts:
                ids = tok.encode(txt, add_special_tokens=False)
                if not ids:
                    ids = [eos]
                while len(ids) < seq_len:
                    ids.extend(ids[: seq_len - len(ids)])
                seqs.append(ids[:seq_len])
            return torch.tensor(seqs, dtype=torch.long)
        except Exception:  # noqa: BLE001
            pass

    gen = torch.Generator().manual_seed(seed)
    return torch.randint(4, max(8, vocab_size - 4), (len(texts), seq_len), generator=gen, dtype=torch.long)


# ---------------------------------------------------------------------------
# Streaming Bounded-Size Safetensors Shard Writer
# ---------------------------------------------------------------------------


class _BoundedShardWriter:
    """Streams tensors into ``<= max_shard_bytes`` safetensors shards + ``weight_map``."""

    def __init__(self, out_dir: pathlib.Path, max_shard_bytes: int, quant_mode: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self.quant_mode = quant_mode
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
        from safetensors.torch import save_file

        if not self._buf:
            return
        idx = len(self.shards) + 1
        fname = f"model-{idx:05d}.safetensors"
        save_file(
            self._buf,
            str(self.out_dir / fname),
            metadata={"format": "pt", "profile": "idiotsavant-soliton", "quant": self.quant_mode},
        )
        for k in self._buf:
            self.weight_map[k] = fname
        self.shards.append(fname)
        self._buf = {}
        self._buf_bytes = 0


# ---------------------------------------------------------------------------
# Synthetic 8-Layer Dry-Run Source Checkpoint (includes Layer-7 Notch!)
# ---------------------------------------------------------------------------


def _build_dryrun_checkpoint_and_weights(seed: int) -> tuple[Any, dict[str, Any]]:
    """Construct an in-memory 8-layer hybrid Qwen3.8 checkpoint with realistic spectral decay & L7 notch."""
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
        model_dir="<synthetic_dryrun>",
        architecture="Qwen3_5ForConditionalGeneration",
        model_type="qwen3_5",
        text_model_type="qwen3_5_text",
        key_prefix="model.language_model.",
        layers_prefix="model.language_model.layers.",
        has_vision=False,
        has_mtp=False,
        has_lm_head=True,
        num_hidden_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        vocab_size=vocab,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        max_position_embeddings=8192,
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
        bos_token_id=1,
        eos_token_id=2,
    )

    def _randn(shape: tuple[int, ...], std: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    weights: dict[str, Any] = {
        "embed_tokens": _randn((vocab, hidden), std=0.05),
        "norm": torch.zeros((hidden,), dtype=torch.bfloat16),
        "lm_head": _randn((vocab, hidden), std=0.05),
        "layers": [],
    }

    q_out = num_heads * head_dim * 2
    kv_out = num_kv_heads * head_dim
    conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim
    val_dim = lin_v_heads * lin_head_dim

    for l in range(num_layers):
        in_ln = torch.zeros((hidden,), dtype=torch.bfloat16)
        post_ln = torch.zeros((hidden,), dtype=torch.bfloat16)
        if l == 7:
            # Explicit exact RMSNorm_{+1} notch channel (1 + weight[c] == 0.0), mirroring L7 #3994!
            post_ln[199] = -1.0

        lw: dict[str, torch.Tensor] = {
            "input_layernorm.weight": in_ln,
            "post_attention_layernorm.weight": post_ln,
            "mlp.gate_proj.weight": _randn((inter, hidden), std=0.03),
            "mlp.up_proj.weight": _randn((inter, hidden), std=0.03),
            "mlp.down_proj.weight": _randn((hidden, inter), std=0.03),
        }
        if layer_types[l] == "linear_attention":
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
            # Realistic low-rank + tiny tail on [W_{k,nope}; W_v] mirroring Qwen3.8 99.77% TransMLA spectrum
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
            lw["self_attn.o_proj.weight"] = _randn((hidden, num_heads * head_dim), std=0.03)
        weights["layers"].append(lw)

    return ckpt, weights


# ---------------------------------------------------------------------------
# Math & Per-Layer Helpers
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
    import torch.nn.functional as F

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    mse = float(F.mse_loss(bf, af).item())
    return cos, mse


def _gdn_teacher_forward_and_lyapunov(
    sub_w: dict[str, Any],
    x_cal: Any,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    rms_norm_eps: float,
    chunk_size: int,
) -> tuple[Any, Any, Any]:
    """Run exact GDN teacher forward on calibration activations and compute Lyapunov ``omega_t`` + ``g_bf16``."""
    import torch
    import torch.nn.functional as F

    from soliton_transmute.operators.solitonic_gdn import (
        causal_depthwise_conv1d,
        inverse_free_bbp_wy_chunk_rule,
        l2norm,
    )
    from soliton_transmute.quant_v3.ra_gptq import compute_lyapunov_weights

    b, seq_len, _ = x_cal.shape
    orig_dtype = x_cal.dtype
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim

    mixed = F.linear(x_cal, sub_w["in_proj_qkv.weight"]).transpose(1, 2)
    mixed = causal_depthwise_conv1d(mixed, sub_w["conv1d.weight"], activation="silu").transpose(1, 2)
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

    beta = torch.sigmoid(F.linear(x_cal, sub_w["in_proj_b.weight"]).float()).transpose(1, 2)
    a_proj = F.linear(x_cal, sub_w["in_proj_a.weight"]).float()
    g_bt = -sub_w["A_log"].float().exp() * F.softplus(a_proj + sub_w["dt_bias"].float())  # [B, T, H_v]
    g = g_bt.transpose(1, 2)

    # Lyapunov residence-time weights omega_t per sequence in O(T * H_v)
    omega_list = []
    alpha_bt = torch.exp(g_bt)
    beta_bt = beta.transpose(1, 2)
    q_bt = q_h.transpose(1, 2)
    for bi in range(b):
        omega_list.append(compute_lyapunov_weights(alpha_bt[bi], beta_bt[bi], q_bt[bi], normalize=True))
    omega = torch.cat(omega_list, dim=0)  # [B * T]

    core_out, _ = inverse_free_bbp_wy_chunk_rule(q_h, k_h, v_h, g, beta, chunk_size=chunk_size)
    core_out = core_out.transpose(1, 2).to(orig_dtype)

    z = F.linear(x_cal, sub_w["in_proj_z.weight"]).reshape(b, seq_len, num_v_heads, head_v_dim)
    x_f = core_out.reshape(-1, head_v_dim).float()
    x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
    x_norm = sub_w["norm.weight"].float() * x_norm
    x_gated = (x_norm * F.silu(z.reshape(-1, head_v_dim).float())).to(orig_dtype).reshape(b, seq_len, val_dim)
    y_out = F.linear(x_gated, sub_w["out_proj.weight"])
    return y_out, omega, g_bt


def _quantize_linear_ct_w4_mse_lyap(
    weight: Any,
    hessian: Any,
    *,
    prefix_key: str,
    group_size: int,
    notch_channels: Sequence[int] | None,
    work_device: Any,
    compute_dtype: Any,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Lyapunov activation-weighted MSE-optimal clipped W4 quantization packed into CT Marlin format."""
    import torch

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")
    num_groups = in_f // group_size

    w_f = weight.detach().to(device=work_device, dtype=torch.float32)
    diag_h = torch.diag(hessian).detach().to(device=work_device, dtype=torch.float32).clamp_min(1e-12)
    notch_tuple = tuple(sorted({int(c) for c in (notch_channels or []) if 0 <= int(c) < in_f}))
    if notch_tuple:
        mask = torch.ones((in_f,), dtype=torch.bool, device=work_device)
        mask[list(notch_tuple)] = False
        ref_d = diag_h[mask].mean() if mask.any() else torch.tensor(1.0, device=work_device)
        diag_h = diag_h.clone()
        diag_h[list(notch_tuple)] = ref_d.clamp_min(1e-12)

    wg = w_f.view(out_f, num_groups, group_size)
    dg = diag_h.view(1, num_groups, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)

    best_err = torch.full((out_f, num_groups, 1), float("inf"), device=work_device, dtype=torch.float32)
    best_s = (amax / 7.0).clamp_min(1e-12)
    for clip in (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00):
        s = (amax * clip / 7.0).clamp_min(1e-12)
        q = torch.clamp(torch.round(wg / s), -7.0, 7.0)
        err = ((wg - q * s).pow(2) * dg).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)

    # Round scales to FP16 first so q matches exact runtime FP16 dequantization
    s_fp16 = best_s.squeeze(-1).to(torch.float16)
    s_eff = s_fp16.to(torch.float32).unsqueeze(-1).clamp_min(1e-12)
    q_final = torch.clamp(torch.round(wg / s_eff), -7.0, 7.0).to(torch.int8).view(out_f, in_f)

    q_i8_cpu = q_final.detach().to(device="cpu", dtype=torch.int8).contiguous()
    w_packed = pack_int4_to_int32(q_i8_cpu)
    w_scale = s_fp16.detach().to(device="cpu", dtype=torch.float16).contiguous()
    w_shape = torch.tensor([out_f, in_f], dtype=torch.int64)

    w_deq_f32 = dequantize_ct_int4(w_packed, w_scale, w_shape, group_size).to(device=work_device, dtype=torch.float32)
    rel_frob = float(((w_f - w_deq_f32).norm() / (w_f.norm() + 1e-12)).item())
    w_deq = w_deq_f32.to(dtype=compute_dtype)

    tensors = {
        f"{prefix_key}.weight_packed": w_packed,
        f"{prefix_key}.weight_scale": w_scale,
        f"{prefix_key}.weight_shape": w_shape,
    }
    meta = {
        "shape": [out_f, in_f],
        "packed_shape": list(w_packed.shape),
        "scale_shape": list(w_scale.shape),
        "rel_frob_error": round(rel_frob, 6),
        "notch_channels": list(notch_tuple),
        "quant_algo": "mse_lyap",
    }
    return tensors, w_deq, meta


def _quantize_linear_ct_w4(
    weight: Any,
    hessian: Any,
    *,
    prefix_key: str,
    group_size: int,
    notch_channels: Sequence[int] | None,
    work_device: Any,
    compute_dtype: Any,
    quant_algo: str = "mse_lyap",
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Quantize a 2D Linear weight (MSE-Lyapunov or RA-GPTQ) and pack into exact CT Marlin tensors."""
    if quant_algo == "mse_lyap":
        return _quantize_linear_ct_w4_mse_lyap(
            weight,
            hessian,
            prefix_key=prefix_key,
            group_size=group_size,
            notch_channels=notch_channels,
            work_device=work_device,
            compute_dtype=compute_dtype,
        )

    import torch

    from soliton_transmute.quant_v3.ra_gptq import ra_gptq_quantize

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    res = ra_gptq_quantize(
        weight,
        hessian,
        bits=4,
        group_size=group_size,
        block_size=128,
        damp_percent=0.01,
        actorder=True,
        notch_channels=notch_channels,
        device=work_device,
    )
    q_i8_cpu = res.qweight.detach().to(device="cpu", dtype=torch.int8).contiguous()
    w_packed = pack_int4_to_int32(q_i8_cpu)
    w_scale = res.scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
    w_shape = torch.tensor([out_f, in_f], dtype=torch.int64)

    # Exact Marlin dequantized weight for faithful Student propagation
    w_deq = dequantize_ct_int4(w_packed, w_scale, w_shape, group_size).to(device=work_device, dtype=compute_dtype)

    tensors = {
        f"{prefix_key}.weight_packed": w_packed,
        f"{prefix_key}.weight_scale": w_scale,
        f"{prefix_key}.weight_shape": w_shape,
    }
    meta = {
        "shape": [out_f, in_f],
        "packed_shape": list(w_packed.shape),
        "scale_shape": list(w_scale.shape),
        "rel_frob_error": round(res.rel_frob_error, 6),
        "notch_channels": list(res.notch_channels),
    }
    return tensors, w_deq, meta


def _verify_ct_packing_roundtrip(out_dir: pathlib.Path, weight_map: dict[str, str], group_size: int) -> dict[str, Any]:
    """Verify bit-for-bit ``compressed-tensors`` pack/unpack roundtrip and config schema validity."""
    import torch
    from safetensors import safe_open

    try:
        from compressed_tensors.compressors.pack_quantized.helpers import (
            pack_to_int32 as ct_pack,
            unpack_from_int32 as ct_unpack,
        )

        has_ct_lib = True
    except Exception:  # noqa: BLE001
        has_ct_lib = False
        ct_pack = None
        ct_unpack = None

    packed_keys = [k for k in weight_map if k.endswith(".weight_packed")]
    sample_keys = packed_keys[: min(6, len(packed_keys))]
    max_unpack_diff = 0
    max_repack_diff = 0
    checked = 0

    for pk in sample_keys:
        base = pk[: -len(".weight_packed")]
        sk = f"{base}.weight_scale"
        shk = f"{base}.weight_shape"
        assert sk in weight_map and shk in weight_map, f"Missing scale/shape for {pk}"

        with safe_open(str(out_dir / weight_map[pk]), framework="pt", device="cpu") as f:
            wp = f.get_tensor(pk)
        with safe_open(str(out_dir / weight_map[sk]), framework="pt", device="cpu") as f:
            ws = f.get_tensor(sk)
        with safe_open(str(out_dir / weight_map[shk]), framework="pt", device="cpu") as f:
            wsh = f.get_tensor(shk)

        assert wp.dtype == torch.int32, f"{pk} dtype {wp.dtype} != int32"
        assert ws.dtype == torch.float16, f"{sk} dtype {ws.dtype} != float16"
        assert wsh.dtype == torch.int64 and list(wsh.shape) == [2], f"{shk} bad dtype/shape"
        out_f, in_f = int(wsh[0].item()), int(wsh[1].item())
        assert list(wp.shape) == [out_f, in_f // 8], f"{pk} shape mismatch"
        assert list(ws.shape) == [out_f, in_f // group_size], f"{sk} shape mismatch"

        q_local = unpack_int4_from_int32(wp, (out_f, in_f))
        wp_re = pack_int4_to_int32(q_local)
        max_repack_diff = max(max_repack_diff, int((wp - wp_re).abs().max().item()))

        if has_ct_lib and ct_unpack is not None and ct_pack is not None:
            q_ct = ct_unpack(wp, 4, torch.Size([out_f, in_f]))
            max_unpack_diff = max(max_unpack_diff, int((q_local - q_ct).abs().max().item()))
            wp_ct = ct_pack(q_ct, 4)
            max_repack_diff = max(max_repack_diff, int((wp - wp_ct).abs().max().item()))
        checked += 1

    cfg_raw = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    qc = cfg_raw.get("quantization_config")
    assert isinstance(qc, dict), "Missing quantization_config in config.json"
    assert qc.get("quant_method") == "compressed-tensors"
    assert qc.get("format") == "pack-quantized"
    assert qc.get("quantization_status") == "compressed"
    w_cfg = qc["config_groups"]["group_0"]["weights"]
    assert w_cfg["num_bits"] == 4 and w_cfg["group_size"] == group_size and w_cfg["symmetric"] is True
    assert "lm_head" in qc["ignore"] and "model.embed_tokens" in qc["ignore"]

    return {
        "checked_packed_tensors": checked,
        "total_packed_tensors": len(packed_keys),
        "verified_against_compressed_tensors_lib": has_ct_lib,
        "max_unpack_diff": max_unpack_diff,
        "max_repack_diff": max_repack_diff,
        "config_schema_valid": True,
    }


# ---------------------------------------------------------------------------
# Main Streaming Exporter Pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # CRITICAL: Set CUDA_VISIBLE_DEVICES strictly BEFORE importing torch!
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.dry_run else str(args.gpu)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    t0 = time.monotonic()
    _tp("pasos=preparar,exportar_capas,evaluar_kl")

    temp_ctx = None
    if args.out_dir is None:
        if args.dry_run:
            temp_ctx = tempfile.TemporaryDirectory(prefix=f"idiotsavant_soliton_dry_{args.quant}_")
            out_dir = pathlib.Path(temp_ctx.name)
        elif args.quant == "w4a8_ct":
            out_dir = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_idiotsavant_soliton_w4a8")
        else:
            out_dir = ROOT / "outputs" / "idiotsavant_soliton_bf16"
    else:
        out_dir = args.out_dir

    lock_ctx = (
        nullcontext()
        if args.dry_run
        else sysguard.CandadoGPU(
            gpu_id=args.gpu,
            nombre=f"exportar_idiotsavant_soliton_{args.quant}",
            min_vram_gb=8.0,
            min_ram_gb=10.0,
            min_disk_gb=25.0,
            set_cuda_env=False,
        )
    )

    try:
        with lock_ctx:
            import torch  # noqa: PLC0415
            import torch.nn.functional as F  # noqa: PLC0415

            from soliton_transmute.config import (  # noqa: PLC0415
                SolitonCoreConfig,
                TransmuteRecipe,
                inspect_qwen_checkpoint,
            )
            from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics  # noqa: PLC0415
            from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
            from soliton_transmute.operators.solitonic_gdn import (  # noqa: PLC0415
                qwen_gdn_reference_forward,
                transmute_gdn_layer,
            )
            from soliton_transmute.operators.trans_mla import (  # noqa: PLC0415
                qwen_full_attn_reference_forward,
                transmute_full_attn_to_mla,
            )
            from soliton_transmute.quant_v3.ra_gptq import (  # noqa: PLC0415
                build_lyapunov_hessian,
                detect_notch_channels,
                zero_dt_bias_drift,
            )
            from soliton_transmute.transmuter import (  # noqa: PLC0415
                StreamingShardReader,
                _copy_tokenizer_and_aux_files,
            )

            torch.manual_seed(args.seed)
            work_device = torch.device("cpu" if args.dry_run else "cuda:0")
            compute_dtype = torch.float32 if args.dry_run else torch.bfloat16
            save_dtype = torch.bfloat16

            # ------------------------------------------------------------------
            # Stage 1: preparar
            # ------------------------------------------------------------------
            _tp(f'fase=preparar tope=300 detalle="Inspeccionando checkpoint y preparando secuencias ({args.quant})"')
            _tp('hecho=0 total=3 unidad=pasos detalle="Inspeccionando arquitectura fuente"')

            reader: StreamingShardReader | None = None
            dry_weights: dict[str, Any] | None = None
            if args.dry_run:
                ckpt, dry_weights = _build_dryrun_checkpoint_and_weights(args.seed)
                c_kv_override = args.mla_c_kv_dim if args.mla_c_kv_dim is not None else 128
                calib_seqs_n = 4
                calib_seq_len = 64
                eval_seqs_n = 4
                eval_seq_len = 64
            else:
                ckpt = inspect_qwen_checkpoint(args.model_dir)
                reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
                c_kv_override = args.mla_c_kv_dim
                calib_seqs_n = int(args.calib_seqs)
                calib_seq_len = int(args.calib_seq_len)
                eval_seqs_n = int(args.eval_seqs)
                eval_seq_len = int(args.eval_seq_len)

            recipe = TransmuteRecipe.profile_idiotsavant_soliton(
                ckpt,
                mla_c_kv_dim=c_kv_override,
                decouple_key_heads=False,
            )
            soliton_cfg = SolitonCoreConfig.from_checkpoint_and_recipe(ckpt, recipe)
            _tp(
                f'hecho=1 total=3 unidad=pasos detalle="Perfil {recipe.profile} L={ckpt.num_hidden_layers} '
                f'D={ckpt.hidden_size} c_kv={recipe.mla_c_kv_dim} moe={recipe.moe_enabled}"'
            )

            cal_texts, eval_texts = _load_disjoint_calib_and_eval_texts(
                args.calib_jsonl, calib_seqs_n, eval_seqs_n
            )
            src_tok_dir = None if args.dry_run else args.model_dir
            calib_ids = _tokenize_sequences(
                src_tok_dir, cal_texts, seq_len=calib_seq_len, vocab_size=ckpt.vocab_size, seed=args.seed
            )
            eval_ids = _tokenize_sequences(
                src_tok_dir, eval_texts, seq_len=eval_seq_len, vocab_size=ckpt.vocab_size, seed=args.seed + 999
            )
            _tp('hecho=2 total=3 unidad=pasos detalle="Cargando embed_tokens e inicializando streams"')

            if args.dry_run:
                assert dry_weights is not None
                embed_weight = dry_weights["embed_tokens"].cpu()
            else:
                assert reader is not None
                embed_weight = reader.get_tensor(f"{ckpt.key_prefix}embed_tokens.weight", device="cpu")

            with torch.no_grad():
                h_cal_t = F.embedding(calib_ids, embed_weight).to(dtype=compute_dtype)
                h_cal_s = h_cal_t.clone()
                h_eval_t = F.embedding(eval_ids, embed_weight).to(dtype=compute_dtype)
                h_eval_s = h_eval_t.clone()

            _tp('hecho=3 total=3 unidad=pasos detalle="Preparacion lista"')
            _tp(
                f'resultado="ok preparar: L={ckpt.num_hidden_layers} D={ckpt.hidden_size} '
                f'c_kv={recipe.mla_c_kv_dim} quant={args.quant} calib={tuple(calib_ids.shape)} eval={tuple(eval_ids.shape)}"'
            )

            # ------------------------------------------------------------------
            # Stage 2: exportar_capas
            # ------------------------------------------------------------------
            num_layers = ckpt.num_hidden_layers
            _tp(
                f'fase=exportar_capas tope=7200 detalle="Exportando {num_layers} capas '
                f'idiotsavant-soliton ({args.quant})"'
            )
            _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Iniciando streaming"')

            max_shard_bytes = int(args.max_shard_gb * 1e9)
            writer = _BoundedShardWriter(out_dir, max_shard_bytes=max_shard_bytes, quant_mode=args.quant)
            ignore_list: list[str] = ["lm_head", "model.embed_tokens", "model.norm"]
            layer_reports: list[dict[str, Any]] = []
            swa_zone1_set = set(soliton_cfg.swa_zone1_layers)
            rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
            mrope_sec = ckpt.rope_parameters.get("mrope_section")
            group_size = int(args.group_size)

            def _can_pack_w4(weight_2d: Any) -> bool:
                in_f = int(weight_2d.shape[1])
                return (args.quant == "w4a8_ct") and (in_f >= group_size) and (in_f % group_size == 0) and (in_f % 8 == 0)

            for layer_idx in range(num_layers):
                lt = ckpt.layer_types[layer_idx]
                layer_prefix = f"model.layers.{layer_idx}"

                if args.dry_run:
                    assert dry_weights is not None
                    raw_layer = {k: v.to(device=work_device) for k, v in dry_weights["layers"][layer_idx].items()}
                else:
                    assert reader is not None
                    raw_layer = reader.load_layer_tensors(ckpt.layers_prefix, layer_idx, device=work_device)

                in_ln_w = raw_layer["input_layernorm.weight"].to(device=work_device, dtype=compute_dtype)
                post_ln_w = raw_layer["post_attention_layernorm.weight"].to(device=work_device, dtype=compute_dtype)

                h_ct_dev = h_cal_t.to(device=work_device, dtype=compute_dtype)
                h_cs_dev = h_cal_s.to(device=work_device, dtype=compute_dtype)
                h_et_dev = h_eval_t.to(device=work_device, dtype=compute_dtype)
                h_es_dev = h_eval_s.to(device=work_device, dtype=compute_dtype)

                with torch.no_grad():
                    x_attn_ct = _zero_centered_rmsnorm(h_ct_dev, in_ln_w, ckpt.rms_norm_eps)
                    x_attn_cs = _zero_centered_rmsnorm(h_cs_dev, in_ln_w, ckpt.rms_norm_eps)
                    x_attn_et = _zero_centered_rmsnorm(h_et_dev, in_ln_w, ckpt.rms_norm_eps)
                    x_attn_es = _zero_centered_rmsnorm(h_es_dev, in_ln_w, ckpt.rms_norm_eps)
                    x2d = x_attn_ct.reshape(-1, ckpt.hidden_size).to(torch.float64)
                    cov_x_attn = (x2d.transpose(0, 1) @ x2d) / float(max(1, x2d.shape[0]))

                layer_out: dict[str, Any] = {
                    f"{layer_prefix}.input_layernorm.weight": raw_layer["input_layernorm.weight"].to(save_dtype).cpu(),
                    f"{layer_prefix}.post_attention_layernorm.weight": raw_layer["post_attention_layernorm.weight"].to(save_dtype).cpu(),
                }
                ignore_list.extend([f"{layer_prefix}.input_layernorm", f"{layer_prefix}.post_attention_layernorm"])

                dt_bias_max_drift = 0.0
                quant_metas: dict[str, Any] = {}

                if lt == "linear_attention":
                    sub_w = {
                        k[len("linear_attn.") :]: v.to(device=work_device, dtype=compute_dtype)
                        for k, v in raw_layer.items()
                        if k.startswith("linear_attn.")
                    }
                    # Preserve FP32 accuracy on A_log, dt_bias, norm, conv1d
                    for fp32_k in ("A_log", "dt_bias", "norm.weight", "conv1d.weight"):
                        if f"linear_attn.{fp32_k}" in raw_layer:
                            sub_w[fp32_k] = raw_layer[f"linear_attn.{fp32_k}"].to(device=work_device, dtype=torch.float32)

                    with torch.no_grad():
                        y_mix_ct, omega_t, g_bf16_cal = _gdn_teacher_forward_and_lyapunov(
                            sub_w,
                            x_attn_ct,
                            num_k_heads=ckpt.linear_num_key_heads,
                            num_v_heads=ckpt.linear_num_value_heads,
                            head_k_dim=ckpt.linear_key_head_dim,
                            head_v_dim=ckpt.linear_value_head_dim,
                            rms_norm_eps=ckpt.rms_norm_eps,
                            chunk_size=recipe.gdn_chunk_size,
                        )
                        y_mix_et = qwen_gdn_reference_forward(
                            sub_w,
                            x_attn_et,
                            num_k_heads=ckpt.linear_num_key_heads,
                            num_v_heads=ckpt.linear_num_value_heads,
                            head_k_dim=ckpt.linear_key_head_dim,
                            head_v_dim=ckpt.linear_value_head_dim,
                            rms_norm_eps=ckpt.rms_norm_eps,
                            chunk_size=recipe.gdn_chunk_size,
                        )

                    gdn_mod, mixer_meta = transmute_gdn_layer(
                        sub_w,
                        cov_x_attn,
                        recipe,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        conv_kernel_size=ckpt.linear_conv_kernel_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                    )
                    # Force FP32 storage for Zone-1 GDN state parameters
                    with torch.no_grad():
                        gdn_mod.A_log.data = sub_w["A_log"].float()
                        gdn_mod.dt_bias.data = sub_w["dt_bias"].float()
                        gdn_mod.norm.weight.data = sub_w["norm.weight"].float()
                        gdn_mod.conv1d.weight.data = sub_w["conv1d.weight"].float()

                    # Protect Zone-1 + step-0 Solitonic adapters from W4 quantization
                    ignore_list.extend(
                        [
                            f"{layer_prefix}.linear_attn.in_proj_a",
                            f"{layer_prefix}.linear_attn.in_proj_b",
                            f"{layer_prefix}.linear_attn.in_proj_ba",
                            f"{layer_prefix}.linear_attn.conv1d",
                            f"{layer_prefix}.linear_attn.norm",
                            f"{layer_prefix}.linear_attn.so2_A",
                            f"{layer_prefix}.linear_attn.so2_B",
                            f"{layer_prefix}.linear_attn.in_proj_b_delta",
                            f"{layer_prefix}.linear_attn.darboux",
                            f"{layer_prefix}.linear_attn.darboux.salience_proj",
                        ]
                    )

                    if args.quant == "w4a8_ct":
                        # 3-step scalar Newton FP32 dt_bias drift zeroing against BF16 teacher log-decay
                        with torch.no_grad():
                            a_student_cal = F.linear(x_attn_cs, gdn_mod.in_proj_a.weight.to(compute_dtype)).float()
                            dt_res = zero_dt_bias_drift(
                                a_student_cal,
                                g_bf16_cal,
                                gdn_mod.A_log.data,
                                gdn_mod.dt_bias.data,
                                num_steps=3,
                                device=work_device,
                            )
                            gdn_mod.dt_bias.data.copy_(dt_res.dt_bias_new)
                            dt_bias_max_drift = dt_res.max_abs_drift

                        h_lyap, _ = build_lyapunov_hessian(x_attn_ct, omega_t, device=work_device)

                        # Quantize in_proj_qkv and in_proj_z using Lyapunov W4
                        for proj_name in ("in_proj_qkv", "in_proj_z"):
                            proj_mod = getattr(gdn_mod, proj_name)
                            fqn = f"{layer_prefix}.linear_attn.{proj_name}"
                            if _can_pack_w4(proj_mod.weight):
                                q_t, w_deq, qm = _quantize_linear_ct_w4(
                                    proj_mod.weight.data,
                                    h_lyap,
                                    prefix_key=fqn,
                                    group_size=group_size,
                                    notch_channels=None,
                                    work_device=work_device,
                                    compute_dtype=compute_dtype,
                                    quant_algo=args.quant_algo,
                                )
                                layer_out.update(q_t)
                                quant_metas[proj_name] = qm
                                with torch.no_grad():
                                    proj_mod.weight.data.copy_(w_deq)
                            else:
                                ignore_list.append(fqn)
                                layer_out[f"{fqn}.weight"] = proj_mod.weight.detach().to(save_dtype).cpu()

                        # Compute gated input to out_proj using quantized in_proj_qkv & in_proj_z
                        with torch.no_grad():
                            from soliton_transmute.operators.solitonic_gdn import (
                                causal_depthwise_conv1d,
                                inverse_free_bbp_wy_chunk_rule,
                                l2norm,
                            )

                            b_c, t_c, _ = x_attn_cs.shape
                            kd = gdn_mod.key_dim
                            vd = gdn_mod.value_dim
                            mx = gdn_mod.in_proj_qkv(x_attn_cs).transpose(1, 2)
                            mx = causal_depthwise_conv1d(mx, gdn_mod.conv1d.weight.to(mx.dtype), activation="silu").transpose(1, 2)
                            qr, kr, vr = torch.split(mx, [kd, kd, vd], dim=-1)
                            qh = qr.reshape(b_c, t_c, gdn_mod.num_k_heads, gdn_mod.head_k_dim)
                            kh = kr.reshape(b_c, t_c, gdn_mod.num_k_heads, gdn_mod.head_k_dim)
                            vh = vr.reshape(b_c, t_c, gdn_mod.num_v_heads, gdn_mod.head_v_dim)
                            if gdn_mod.num_k_heads != gdn_mod.num_v_heads:
                                rep = gdn_mod.num_v_heads // gdn_mod.num_k_heads
                                qh = qh.repeat_interleave(rep, dim=2)
                                kh = kh.repeat_interleave(rep, dim=2)
                            qh = l2norm(qh.transpose(1, 2).float(), dim=-1, eps=1e-6) * (gdn_mod.head_k_dim**-0.5)
                            kh = l2norm(kh.transpose(1, 2).float(), dim=-1, eps=1e-6)
                            vh = vh.transpose(1, 2).float()
                            bt_s = torch.sigmoid(gdn_mod.in_proj_b(x_attn_cs).float()).transpose(1, 2)
                            ap_s = gdn_mod.in_proj_a(x_attn_cs).float()
                            g_s = (-gdn_mod.A_log.float().exp() * F.softplus(ap_s + gdn_mod.dt_bias.float())).transpose(1, 2)
                            co_s, _ = inverse_free_bbp_wy_chunk_rule(qh, kh, vh, g_s, bt_s, chunk_size=gdn_mod.chunk_size)
                            co_s = co_s.transpose(1, 2).to(compute_dtype)
                            z_s = gdn_mod.in_proj_z(x_attn_cs).reshape(b_c, t_c, gdn_mod.num_v_heads, gdn_mod.head_v_dim)
                            xf_s = co_s.reshape(-1, gdn_mod.head_v_dim).float()
                            xn_s = xf_s * torch.rsqrt(xf_s.pow(2).mean(dim=-1, keepdim=True) + ckpt.rms_norm_eps)
                            xn_s = gdn_mod.norm.weight.float() * xn_s
                            x_out_cal = (xn_s * F.silu(z_s.reshape(-1, gdn_mod.head_v_dim).float())).to(compute_dtype).reshape(b_c, t_c, vd)

                        h_out_lyap, _ = build_lyapunov_hessian(x_out_cal, omega_t, device=work_device)
                        fqn_out = f"{layer_prefix}.linear_attn.out_proj"
                        if _can_pack_w4(gdn_mod.out_proj.weight):
                            q_t, w_deq, qm = _quantize_linear_ct_w4(
                                gdn_mod.out_proj.weight.data,
                                h_out_lyap,
                                prefix_key=fqn_out,
                                group_size=group_size,
                                notch_channels=None,
                                work_device=work_device,
                                compute_dtype=compute_dtype,
                                quant_algo=args.quant_algo,
                            )
                            layer_out.update(q_t)
                            quant_metas["out_proj"] = qm
                            with torch.no_grad():
                                gdn_mod.out_proj.weight.data.copy_(w_deq)
                        else:
                            ignore_list.append(fqn_out)
                            layer_out[f"{fqn_out}.weight"] = gdn_mod.out_proj.weight.detach().to(save_dtype).cpu()

                        # Save remaining unquantized GDN tensors (Zone-1 + step-0 adapters)
                        packed_projs = {
                            k for k in ("in_proj_qkv", "in_proj_z", "out_proj")
                            if f"{layer_prefix}.linear_attn.{k}.weight_packed" in layer_out
                        }
                        for pk, pv in gdn_mod.state_dict().items():
                            if any(pk == f"{p}.weight" for p in packed_projs):
                                continue
                            t_cpu = pv.detach().cpu()
                            if pk in ("A_log", "dt_bias", "norm.weight", "conv1d.weight"):
                                t_cpu = t_cpu.to(torch.float32)
                            elif t_cpu.is_floating_point():
                                t_cpu = t_cpu.to(save_dtype)
                            layer_out[f"{layer_prefix}.linear_attn.{pk}"] = t_cpu
                        del h_lyap, h_out_lyap, x_out_cal
                    else:
                        # --quant none: save full precision/BF16 Solitonic-GDN weights
                        for pk, pv in gdn_mod.state_dict().items():
                            t_cpu = pv.detach().cpu()
                            if pk in ("A_log", "dt_bias", "norm.weight", "conv1d.weight"):
                                t_cpu = t_cpu.to(torch.float32)
                            elif t_cpu.is_floating_point():
                                t_cpu = t_cpu.to(save_dtype)
                            layer_out[f"{layer_prefix}.linear_attn.{pk}"] = t_cpu

                    gdn_mod.eval()
                    with torch.no_grad():
                        # Run forward in compute_dtype for Student cal & eval
                        y_mix_cs = gdn_mod(x_attn_cs)
                        y_mix_es = gdn_mod(x_attn_es)
                        # Also single-layer parity on identical teacher input
                        y_mix_local = gdn_mod(x_attn_et)
                        mixer_cos, mixer_mse = _cosine_and_mse(y_mix_et, y_mix_local)
                    del gdn_mod, sub_w

                elif lt == "full_attention":
                    sub_w = {
                        k[len("self_attn.") :]: v.to(device=work_device, dtype=compute_dtype)
                        for k, v in raw_layer.items()
                        if k.startswith("self_attn.")
                    }
                    swa_win = recipe.swa_window if layer_idx in swa_zone1_set else None
                    with torch.no_grad():
                        y_mix_ct = qwen_full_attn_reference_forward(
                            sub_w,
                            x_attn_ct,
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
                        y_mix_et = qwen_full_attn_reference_forward(
                            sub_w,
                            x_attn_et,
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
                        swa_window=swa_win,
                    )

                    # PESQ-shielded W_kr + TransMLA latent factors (W_dkv, W_uk, W_uv) + q_norm + k_norm stay BF16!
                    ignore_list.extend(
                        [
                            f"{layer_prefix}.self_attn.W_kr",
                            f"{layer_prefix}.self_attn.W_dkv",
                            f"{layer_prefix}.self_attn.W_uk",
                            f"{layer_prefix}.self_attn.W_uv",
                            f"{layer_prefix}.self_attn.q_norm",
                            f"{layer_prefix}.self_attn.k_norm",
                        ]
                    )

                    if args.quant == "w4a8_ct":
                        h_attn, _ = build_lyapunov_hessian(x_attn_ct, None, device=work_device)

                        # Quantize q_proj against input Hessian H_attn (keep W_dkv/W_uk/W_uv/W_kr exact BF16)
                        fqn_q = f"{layer_prefix}.self_attn.q_proj"
                        if _can_pack_w4(mla_mod.q_proj.weight):
                            q_t, w_deq, qm = _quantize_linear_ct_w4(
                                mla_mod.q_proj.weight.data,
                                h_attn,
                                prefix_key=fqn_q,
                                group_size=group_size,
                                notch_channels=None,
                                work_device=work_device,
                                compute_dtype=compute_dtype,
                                quant_algo=args.quant_algo,
                            )
                            layer_out.update(q_t)
                            quant_metas["q_proj"] = qm
                            with torch.no_grad():
                                mla_mod.q_proj.weight.data.copy_(w_deq)
                        else:
                            ignore_list.append(fqn_q)
                            layer_out[f"{fqn_q}.weight"] = mla_mod.q_proj.weight.detach().to(save_dtype).cpu()

                        # Capture input to o_proj via forward pre-hook on mla_mod.o_proj
                        o_in_buf: list[Any] = []
                        hk = mla_mod.o_proj.register_forward_pre_hook(lambda _m, inp: o_in_buf.append(inp[0].detach()))
                        with torch.no_grad():
                            _ = mla_mod(x_attn_cs)
                        hk.remove()
                        h_o, _ = build_lyapunov_hessian(o_in_buf[0], None, device=work_device)
                        fqn_o = f"{layer_prefix}.self_attn.o_proj"
                        if _can_pack_w4(mla_mod.o_proj.weight):
                            q_t, w_deq, qm = _quantize_linear_ct_w4(
                                mla_mod.o_proj.weight.data,
                                h_o,
                                prefix_key=fqn_o,
                                group_size=group_size,
                                notch_channels=None,
                                work_device=work_device,
                                compute_dtype=compute_dtype,
                                quant_algo=args.quant_algo,
                            )
                            layer_out.update(q_t)
                            quant_metas["o_proj"] = qm
                            with torch.no_grad():
                                mla_mod.o_proj.weight.data.copy_(w_deq)
                        else:
                            ignore_list.append(fqn_o)
                            layer_out[f"{fqn_o}.weight"] = mla_mod.o_proj.weight.detach().to(save_dtype).cpu()

                        # Save untouched PESQ W_kr + TransMLA W_dkv/W_uk/W_uv + q_norm + k_norm in BF16
                        layer_out[f"{layer_prefix}.self_attn.W_kr.weight"] = mla_mod.W_kr.weight.detach().to(save_dtype).cpu()
                        layer_out[f"{layer_prefix}.self_attn.W_dkv.weight"] = mla_mod.W_dkv.weight.detach().to(save_dtype).cpu()
                        layer_out[f"{layer_prefix}.self_attn.W_uk.weight"] = mla_mod.W_uk.weight.detach().to(save_dtype).cpu()
                        layer_out[f"{layer_prefix}.self_attn.W_uv.weight"] = mla_mod.W_uv.weight.detach().to(save_dtype).cpu()
                        layer_out[f"{layer_prefix}.self_attn.q_norm.weight"] = mla_mod.q_norm.weight.detach().to(save_dtype).cpu()
                        layer_out[f"{layer_prefix}.self_attn.k_norm.weight"] = mla_mod.k_norm.weight.detach().to(save_dtype).cpu()
                        del h_attn, h_o, o_in_buf
                    else:
                        for pk, pv in mla_mod.state_dict().items():
                            t_cpu = pv.detach().cpu()
                            if t_cpu.is_floating_point():
                                t_cpu = t_cpu.to(save_dtype)
                            layer_out[f"{layer_prefix}.self_attn.{pk}"] = t_cpu

                    mla_mod.eval()
                    with torch.no_grad():
                        y_mix_cs = mla_mod(x_attn_cs)
                        y_mix_es = mla_mod(x_attn_es)
                        y_mix_local = mla_mod(x_attn_et)
                        mixer_cos, mixer_mse = _cosine_and_mse(y_mix_et, y_mix_local)
                    del mla_mod, sub_w
                else:
                    raise ValueError(f"Unsupported layer_type '{lt}' at layer {layer_idx}")

                # --------------------------------------------------------------
                # Intact Dense SwiGLU MLP (moe_enabled=False -> ZERO MoE shock!)
                # --------------------------------------------------------------
                with torch.no_grad():
                    h_mid_ct = h_ct_dev + y_mix_ct
                    h_mid_cs = h_cs_dev + y_mix_cs
                    h_mid_et = h_et_dev + y_mix_et
                    h_mid_es = h_es_dev + y_mix_es

                    x_mlp_ct = _zero_centered_rmsnorm(h_mid_ct, post_ln_w, ckpt.rms_norm_eps)
                    x_mlp_cs = _zero_centered_rmsnorm(h_mid_cs, post_ln_w, ckpt.rms_norm_eps)
                    x_mlp_et = _zero_centered_rmsnorm(h_mid_et, post_ln_w, ckpt.rms_norm_eps)
                    x_mlp_es = _zero_centered_rmsnorm(h_mid_es, post_ln_w, ckpt.rms_norm_eps)

                    mlp_w = {
                        k[len("mlp.") :]: v.to(device=work_device, dtype=compute_dtype)
                        for k, v in raw_layer.items()
                        if k.startswith("mlp.")
                    }
                    y_mlp_ct = swiglu_mlp_reference_forward(mlp_w, x_mlp_ct)
                    y_mlp_et = swiglu_mlp_reference_forward(mlp_w, x_mlp_et)

                notch_channels = detect_notch_channels(post_ln_w, is_plus_one_offset=True)
                if args.quant == "w4a8_ct":
                    use_h_n = (layer_idx == 7) or (len(notch_channels) > 0)
                    pre_n_cal = _unit_rmsnorm(h_mid_ct, ckpt.rms_norm_eps) if use_h_n else None
                    h_mlp, h_mlp_meta = build_lyapunov_hessian(
                        x_mlp_ct,
                        None,
                        layer_idx=layer_idx,
                        rmsnorm_weight=post_ln_w,
                        pre_weight_n=pre_n_cal,
                        is_plus_one_offset=True,
                        device=work_device,
                    )

                    mlp_deq: dict[str, Any] = {}
                    for proj_name in ("gate_proj", "up_proj"):
                        w_mat = mlp_w[f"{proj_name}.weight"]
                        fqn = f"{layer_prefix}.mlp.{proj_name}"
                        if _can_pack_w4(w_mat):
                            q_t, w_deq, qm = _quantize_linear_ct_w4(
                                w_mat,
                                h_mlp,
                                prefix_key=fqn,
                                group_size=group_size,
                                notch_channels=notch_channels,
                                work_device=work_device,
                                compute_dtype=compute_dtype,
                                quant_algo=args.quant_algo,
                            )
                            layer_out.update(q_t)
                            quant_metas[f"mlp.{proj_name}"] = qm
                            mlp_deq[f"{proj_name}.weight"] = w_deq
                        else:
                            ignore_list.append(fqn)
                            layer_out[f"{fqn}.weight"] = w_mat.detach().to(save_dtype).cpu()
                            mlp_deq[f"{proj_name}.weight"] = w_mat

                    with torch.no_grad():
                        mlp_inter = F.silu(F.linear(x_mlp_cs, mlp_deq["gate_proj.weight"])) * F.linear(
                            x_mlp_cs, mlp_deq["up_proj.weight"]
                        )
                    h_down, _ = build_lyapunov_hessian(mlp_inter, None, device=work_device)
                    w_down = mlp_w["down_proj.weight"]
                    fqn_down = f"{layer_prefix}.mlp.down_proj"
                    if _can_pack_w4(w_down):
                        q_t, w_deq, qm = _quantize_linear_ct_w4(
                            w_down,
                            h_down,
                            prefix_key=fqn_down,
                            group_size=group_size,
                            notch_channels=None,
                            work_device=work_device,
                            compute_dtype=compute_dtype,
                            quant_algo=args.quant_algo,
                        )
                        layer_out.update(q_t)
                        quant_metas["mlp.down_proj"] = qm
                        mlp_deq["down_proj.weight"] = w_deq
                    else:
                        ignore_list.append(fqn_down)
                        layer_out[f"{fqn_down}.weight"] = w_down.detach().to(save_dtype).cpu()
                        mlp_deq["down_proj.weight"] = w_down

                    with torch.no_grad():
                        y_mlp_cs = swiglu_mlp_reference_forward(mlp_deq, x_mlp_cs)
                        y_mlp_es = swiglu_mlp_reference_forward(mlp_deq, x_mlp_es)
                        y_mlp_local = swiglu_mlp_reference_forward(mlp_deq, x_mlp_et)
                        mlp_cos, mlp_mse = _cosine_and_mse(y_mlp_et, y_mlp_local)
                    del h_mlp, h_down, mlp_inter, mlp_deq
                    if pre_n_cal is not None:
                        del pre_n_cal
                else:
                    for mk, mv in mlp_w.items():
                        layer_out[f"{layer_prefix}.mlp.{mk}"] = mv.detach().to(save_dtype).cpu()
                    with torch.no_grad():
                        y_mlp_cs = swiglu_mlp_reference_forward(mlp_w, x_mlp_cs)
                        y_mlp_es = swiglu_mlp_reference_forward(mlp_w, x_mlp_es)
                    mlp_cos, mlp_mse = 1.0, 0.0
                    h_mlp_meta = {"mode": "bf16_intact", "notch_channels": notch_channels}

                with torch.no_grad():
                    h_cal_t = (h_mid_ct + y_mlp_ct).cpu()
                    h_cal_s = (h_mid_cs + y_mlp_cs).cpu()
                    h_eval_t = (h_mid_et + y_mlp_et).cpu()
                    h_eval_s = (h_mid_es + y_mlp_es).cpu()
                    stream_cos, _ = _cosine_and_mse(h_eval_t, h_eval_s)

                writer.add(layer_out)

                layer_reports.append(
                    {
                        "layer_idx": layer_idx,
                        "layer_type": lt,
                        "mixer_cos": round(mixer_cos, 6),
                        "mixer_mse": float(f"{mixer_mse:.6e}"),
                        "mlp_cos": round(mlp_cos, 6),
                        "mlp_mse": float(f"{mlp_mse:.6e}"),
                        "stream_hidden_cos": round(stream_cos, 6),
                        "dt_bias_max_drift": float(f"{dt_bias_max_drift:.3e}"),
                        "notch_channels": notch_channels,
                        "h_mlp_mode": h_mlp_meta.get("mode", "n/a"),
                        "mixer_meta": {
                            k: v for k, v in mixer_meta.items() if k != "top_singular_values"
                        },
                        "quant_metas": quant_metas,
                    }
                )

                del raw_layer, h_ct_dev, h_cs_dev, h_et_dev, h_es_dev
                del x_attn_ct, x_attn_cs, x_attn_et, x_attn_es, cov_x_attn
                del y_mix_ct, y_mix_cs, y_mix_et, y_mix_es, y_mix_local
                del h_mid_ct, h_mid_cs, h_mid_et, h_mid_es
                del x_mlp_ct, x_mlp_cs, x_mlp_et, x_mlp_es, mlp_w, y_mlp_ct, y_mlp_cs, y_mlp_et, y_mlp_es, layer_out
                if work_device.type == "cuda":
                    torch.cuda.empty_cache()

                _tp(
                    f'hecho={layer_idx + 1} total={num_layers} unidad=capas '
                    f'detalle="L{layer_idx:02d} {lt[:4]} mix={mixer_cos:.4f} mlp={mlp_cos:.4f} hcos={stream_cos:.4f}"'
                )

            # Export embed_tokens, final norm, lm_head & finalize shards + config.json
            if args.dry_run:
                assert dry_weights is not None
                norm_w = dry_weights["norm"].cpu()
                lm_head_w = dry_weights["lm_head"].cpu()
            else:
                assert reader is not None
                norm_w = reader.get_tensor(f"{ckpt.key_prefix}norm.weight", device="cpu")
                lm_head_w = None
                if reader.has_key("lm_head.weight"):
                    lm_head_w = reader.get_tensor("lm_head.weight", device="cpu")
                elif reader.has_key(f"{ckpt.key_prefix}lm_head.weight"):
                    lm_head_w = reader.get_tensor(f"{ckpt.key_prefix}lm_head.weight", device="cpu")
                reader.close()

            aux_out: dict[str, Any] = {
                "model.embed_tokens.weight": embed_weight.to(save_dtype).cpu(),
                "model.norm.weight": norm_w.to(save_dtype).cpu(),
            }
            if (not soliton_cfg.tie_word_embeddings) and lm_head_w is not None:
                aux_out["lm_head.weight"] = lm_head_w.to(save_dtype).cpu()

            writer.add(aux_out)
            writer.flush()

            # Write model.safetensors.index.json & config.json
            index_data = {
                "metadata": {"total_size": writer.total_bytes, "format": "pt"},
                "weight_map": writer.weight_map,
            }
            (out_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_data, indent=2), encoding="utf-8"
            )

            if args.quant == "w4a8_ct":
                soliton_cfg.quantization_config = build_ct_quantization_config(
                    group_size=group_size, ignore_list=ignore_list
                )
            soliton_cfg.save_pretrained(out_dir)

            if not args.dry_run:
                _copy_tokenizer_and_aux_files(args.model_dir, out_dir)

            total_gb = writer.total_bytes / 1e9
            gdn_cos_vals = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "linear_attention"]
            mla_cos_vals = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "full_attention"]
            mlp_cos_vals = [r["mlp_cos"] for r in layer_reports]

            _tp(
                f'resultado="ok exportar_capas: {num_layers} capas, {len(writer.shards)} shards ({total_gb:.3f} GB), '
                f'GDN_cos={sum(gdn_cos_vals)/max(1,len(gdn_cos_vals)):.5f} '
                f'MLA_cos={sum(mla_cos_vals)/max(1,len(mla_cos_vals)):.5f} '
                f'MLP_cos={sum(mlp_cos_vals)/max(1,len(mlp_cos_vals)):.5f}"'
            )

            # ------------------------------------------------------------------
            # Stage 3: evaluar_kl
            # ------------------------------------------------------------------
            n_eval = h_eval_t.shape[0]
            _tp(f'fase=evaluar_kl tope=600 detalle="Midiendo KL(BF16 || idiotsavant-soliton-{args.quant}) en {n_eval} secuencias"')
            _tp(f'hecho=0 total={n_eval} unidad=secuencias detalle="Calculando logits sobre vocab={ckpt.vocab_size}"')

            norm_dev = norm_w.to(device=work_device, dtype=compute_dtype)
            head_w = (lm_head_w if ((not soliton_cfg.tie_word_embeddings) and lm_head_w is not None) else embed_weight).to(
                device=work_device, dtype=compute_dtype
            )

            kls: list[float] = []
            h_coss: list[float] = []
            top1s: list[float] = []
            nll_t_list: list[float] = []
            nll_s_list: list[float] = []

            with torch.no_grad():
                for i in range(n_eval):
                    ht = _zero_centered_rmsnorm(h_eval_t[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                    hs = _zero_centered_rmsnorm(h_eval_s[i : i + 1].to(work_device), norm_dev, ckpt.rms_norm_eps)
                    lt_seq = F.linear(ht, head_w)
                    ls_seq = F.linear(hs, head_w)
                    _, kl_v, hc_v, t1_v = compute_exact_kl_and_hidden_metrics(lt_seq, ls_seq, ht, hs)
                    kls.append(kl_v)
                    h_coss.append(hc_v)
                    top1s.append(t1_v)

                    ids_seq = eval_ids[i : i + 1].to(work_device)
                    if ids_seq.shape[1] >= 2:
                        tgt = ids_seq[:, 1:].reshape(-1)
                        nll_t_list.append(
                            float(F.cross_entropy(lt_seq[:, :-1, :].float().reshape(-1, lt_seq.shape[-1]), tgt).item())
                        )
                        nll_s_list.append(
                            float(F.cross_entropy(ls_seq[:, :-1, :].float().reshape(-1, ls_seq.shape[-1]), tgt).item())
                        )
                    del ht, hs, lt_seq, ls_seq, ids_seq
                    if work_device.type == "cuda":
                        torch.cuda.empty_cache()

                    _tp(
                        f'hecho={i + 1} total={n_eval} unidad=secuencias '
                        f'detalle="seq {i + 1}/{n_eval}: KL={kl_v:.5f} hcos={hc_v:.5f} top1={t1_v:.4f}"'
                    )

            del norm_dev, head_w
            gc.collect()
            if work_device.type == "cuda":
                torch.cuda.empty_cache()

            ct_verification = (
                _verify_ct_packing_roundtrip(out_dir, writer.weight_map, group_size)
                if args.quant == "w4a8_ct"
                else {"quant_mode": "none", "bf16_exact": True}
            )

            kl_mean = sum(kls) / max(1, len(kls))
            hcos_mean = sum(h_coss) / max(1, len(h_coss))
            top1_mean = sum(top1s) / max(1, len(top1s))
            nll_t_mean = sum(nll_t_list) / max(1, len(nll_t_list)) if nll_t_list else float("nan")
            nll_s_mean = sum(nll_s_list) / max(1, len(nll_s_list)) if nll_s_list else float("nan")
            mla_ret_vals = [
                r["mixer_meta"]["retained_energy"]
                for r in layer_reports
                if r["layer_type"] == "full_attention" and "retained_energy" in r["mixer_meta"]
            ]

            report: dict[str, Any] = {
                "profile": recipe.profile,
                "quant": args.quant,
                "dry_run": bool(args.dry_run),
                "source_dir": str(args.model_dir) if not args.dry_run else "<synthetic_dryrun>",
                "out_dir": str(out_dir),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "recipe": recipe.to_dict(),
                "checkpoint_size_bytes": writer.total_bytes,
                "checkpoint_size_gb": round(total_gb, 4),
                "num_shards": len(writer.shards),
                "num_tensors": writer.total_tensors,
                "layer_aggregate": {
                    "mean_gdn_cos": round(sum(gdn_cos_vals) / max(1, len(gdn_cos_vals)), 6),
                    "min_gdn_cos": round(min(gdn_cos_vals), 6) if gdn_cos_vals else 1.0,
                    "mean_mla_cos": round(sum(mla_cos_vals) / max(1, len(mla_cos_vals)), 6),
                    "min_mla_cos": round(min(mla_cos_vals), 6) if mla_cos_vals else 1.0,
                    "mean_mla_retained_energy": round(sum(mla_ret_vals) / max(1, len(mla_ret_vals)), 6)
                    if mla_ret_vals
                    else 1.0,
                    "mean_mlp_cos": round(sum(mlp_cos_vals) / max(1, len(mlp_cos_vals)), 6),
                    "min_mlp_cos": round(min(mlp_cos_vals), 6) if mlp_cos_vals else 1.0,
                    "max_dt_bias_drift": max(
                        (float(r["dt_bias_max_drift"]) for r in layer_reports), default=0.0
                    ),
                },
                "heldout_eval": {
                    "n_sequences": n_eval,
                    "seq_len": eval_seq_len,
                    "vocab_size": ckpt.vocab_size,
                    "kl_nats": round(kl_mean, 6),
                    "hidden_cos": round(hcos_mean, 6),
                    "top1_agreement": round(top1_mean, 6),
                    "teacher_nll": round(nll_t_mean, 6),
                    "student_nll": round(nll_s_mean, 6),
                },
                "ct_verification": ct_verification,
                "layers": layer_reports,
            }
            (out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

            _tp(
                f'resultado="ok evaluar_kl: KL={kl_mean:.5f} nats, h_cos={hcos_mean:.5f}, '
                f'top1={top1_mean:.4f}, size={total_gb:.3f} GB"'
            )
            print("\n=== EXPORTAR_IDIOTSAVANT_SOLITON_SUMMARY ===", flush=True)
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in (
                            "profile",
                            "quant",
                            "dry_run",
                            "out_dir",
                            "elapsed_s",
                            "checkpoint_size_gb",
                            "num_shards",
                            "layer_aggregate",
                            "heldout_eval",
                            "ct_verification",
                        )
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
