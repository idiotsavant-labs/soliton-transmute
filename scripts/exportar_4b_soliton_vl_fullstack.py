#!/usr/bin/env python3
"""Full-stack multimodal Soliton-VL streaming exporter for Qwen3.5-4B (Soliton-v3 & W4A8-CT).

Exports a drop-in ``SolitonCoreForConditionalGeneration`` checkpoint (``model_type: soliton_core_vl``)
with 100% lossless BF16 Vision Tower (297 ``model.visual.*`` tensors), 100% lossless BF16 native MTP
drafter (15 ``mtp.*`` tensors), verbatim BF16 tied ``embed_tokens`` (NO global QuaRot residual
rotation!), TransMLA Cholesky-whitened SVD on all 8 Full-Attention layers (``c_kv=512`` with
PESQ-shielded ``W_kr``), and FP32 Solitonic-GDN state parameters with 3-step scalar Newton
``dt_bias`` drift zeroing on all 24 linear-attention layers.

Supported quantization modes:
  - ``--quant soliton_v3``:
      * Boundary/early-late MLPs ``{0, 1, 2, 3, 7, 23, 26, 27, 28, 29, 30, 31}`` (12L): ``W4_SYM_G64`` (RA-GPTQ).
      * Middle MLPs ``{4, 5, 6, 8, 9, 10, 11, 15, 19, 20, 21, 22, 24, 25}`` (14L): ``W3_LLOYD_G64`` (+ FWHT-256).
      * Deep interior GDN MLPs ``{12, 13, 14, 16, 17, 18}`` (6L):
        ``W2_E8_SVD32_G64`` (8D E8P 2-bit + FWHT-256 + Top-32 FP16 SVD Bound-State).
      * GDN ``in_proj_qkv``, ``in_proj_z``, ``out_proj``: ``W4_SYM_G64`` (RA-GPTQ; identical scheme
        on ``in_proj_qkv`` and ``in_proj_z`` so vLLM fused ``in_proj_qkvz`` loads cleanly).
      * Full-Attn ``W_kr``: ``W8_SYM_PC`` (PESQ-shielded); ``q_proj``, ``W_dkv``, ``W_uk``, ``W_uv``,
        ``o_proj``: ``W4_SYM_G64`` (with ``L31.self_attn.o_proj`` reinforced to ``W8_SYM_PC``).
      * ``in_proj_a``, ``in_proj_b``, ``embed_tokens``, ``model.visual.*``, ``mtp.*``: BF16.
      * Writes ``quant_v3_manifest.json`` and sets ``quantization_config`` at BOTH top-level
        ``config.json`` AND inside ``text_config``.
  - ``--quant w4a8_ct``:
      * ``compressed-tensors`` Marlin ``pack-quantized`` W4 ``g128`` (``mse_lyap``).
      * Shields ``lm_head``, ``embed_tokens``, ``in_proj_a``, ``in_proj_b``, ``in_proj_ba``,
        ``W_kr``, ``model.visual.*``, ``visual.*``, and ``mtp.*`` via ``ignore``.
      * Writes ``quantization_config`` at BOTH top-level ``config.json`` AND inside ``text_config``.

  - ``--quant codi_superkv``:
      * Complete codi-engine base, written by codi-engine's own ``prepare-base``: ``.bacodi`` in profile
        ``w4_lm8_g64p_superkv`` (W4 g64 formato p, TransMLA absorbed at ``c_kv=768``), ``.bacodi.atnw8``,
        ``.bacodi.meta.json`` and the paired HF model ``base_superkv/`` used to train packs.

Emits linear ``@@TP`` progress across ``preparar,copiar_visual_y_mtp,transmutar_capas,evaluar_kl``.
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
from typing import Any, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODI_ENGINE_DIR = pathlib.Path(os.environ.get("CODI_ENGINE_DIR") or ROOT.parent / "codi-engine")
DEFAULT_MODEL_DIR = pathlib.Path(
    "/home/usuario/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/"
    "snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
)
DEFAULT_CALIB_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_OUT_V3 = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.5-4b-soliton-vl-v3")
DEFAULT_OUT_W4A8 = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.5-4b-soliton-vl-w4a8")
DEFAULT_OUT_CODI = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.5-4b-soliton-codi")
CODI_SUPERKV_PROFILE = "w4_lm8_g64p_superkv"

AUX_COPY_FILES: tuple[str, ...] = (
    "preprocessor_config.json",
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full-stack Qwen3.5-4B Soliton-VL exporter (soliton_v3, w4a8_ct or codi_superkv)."
    )
    p.add_argument(
        "--quant",
        type=str,
        default="soliton_v3",
        choices=("soliton_v3", "w4a8_ct", "codi_superkv"),
        help="Quantization mode: 'soliton_v3' (mixed W2/W3/W4/W8), 'w4a8_ct' (compressed-tensors Marlin W4 g128) "
        "or 'codi_superkv' (complete codi-engine base: .bacodi + .atnw8 + .meta.json + base_superkv/).",
    )
    p.add_argument(
        "--model-dir",
        type=pathlib.Path,
        default=DEFAULT_MODEL_DIR,
        help="Source Qwen3.5-4B BF16 snapshot directory.",
    )
    p.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for exported SolitonCoreForConditionalGeneration checkpoint.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="100%% CPU self-test on synthetic 8-layer hybrid VL+MTP checkpoint (zero GPU access).",
    )
    p.add_argument(
        "--calib-jsonl",
        type=pathlib.Path,
        default=DEFAULT_CALIB_JSONL,
        help="Stratified calibration JSONL corpus (default: outputs/calib_v3_27b.jsonl).",
    )
    p.add_argument("--calib-seqs", type=int, default=16, help="Calibration sequence count (default: 16).")
    p.add_argument("--calib-seq-len", type=int, default=256, help="Calibration sequence length (default: 256).")
    p.add_argument("--eval-seqs", type=int, default=8, help="Disjoint held-out eval sequence count (default: 8).")
    p.add_argument("--eval-seq-len", type=int, default=256, help="Disjoint held-out eval sequence length (default: 256).")
    p.add_argument("--mla-c-kv-dim", type=int, default=768, help="TransMLA compressed KV latent dim (default: 768).")
    p.add_argument("--max-shard-gb", type=float, default=4.0, help="Max safetensors shard size in GB (default: 4.0).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p.add_argument(
        "--eval-report-out",
        type=pathlib.Path,
        default=None,
        help="Optional extra path to copy eval_report.json (e.g., outputs/eval_4b_soliton_vl_*.json).",
    )
    p.add_argument(
        "--prepare-base-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Only with --quant codi_superkv, always last: extra options for codi-engine's `codi_train.py prepare-base` "
        "(e.g. --superkv-steps 650 --atomic-tool-tokens --model-prefix base-k4-atomic).",
    )
    args = p.parse_args(argv)
    if args.quant == "codi_superkv":
        if args.dry_run:
            p.error("--dry-run has no synthetic model for codi_superkv")
        if args.mla_c_kv_dim != 768:
            p.error("codi_superkv only supports --mla-c-kv-dim 768")
    elif args.prepare_base_args:
        p.error("--prepare-base-args needs --quant codi_superkv")
    return args


def _export_codi_superkv(args: argparse.Namespace) -> int:
    from soliton_transmute.perfiles import p4b

    p4b.exportar(
        args.model_dir, args.out_dir if args.out_dir is not None else DEFAULT_OUT_CODI,
        datos_superkv=args.calib_jsonl, args_prepare_base=args.prepare_base_args,
    )
    return 0


# ---------------------------------------------------------------------------
# Compressed-Tensors `pack-quantized` INT4 Packing & Marlin-Exact Unpacking
# ---------------------------------------------------------------------------


def pack_int4_to_int32(q_int8: Any) -> Any:
    """Pack signed ``int8`` values in ``[-8, 7]`` into ``compressed-tensors`` ``int32`` nibbles."""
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


def _w4a8_ct_ignore_list() -> list[str]:
    """Regex ignore list for ``w4a8_ct`` shielding embeddings, GDN gates, PESQ W_kr, vision, and MTP."""
    return [
        "lm_head",
        "model.language_model.embed_tokens",
        "re:.*lm_head$",
        "re:.*embed_tokens$",
        "re:.*in_proj_a$",
        "re:.*in_proj_b$",
        "re:.*in_proj_ba$",
        "re:.*W_kr$",
        r"re:^model\.visual\..*",
        r"re:^visual\..*",
        r"re:^mtp\..*",
    ]


# ---------------------------------------------------------------------------
# Per-Layer MLP Scheme Schedule for 4B Soliton-v3
# ---------------------------------------------------------------------------


def _soliton_v3_mlp_scheme(layer_idx: int, num_layers: int, layer_types: Sequence[str]) -> str:
    """Return exact mixed-precision FFN scheme for ``soliton_v3``.

    For 32-layer Qwen3.5-4B (recalibrated schedule exercising all 4 kernels):
      - Deep interior GDN MLPs ``{12, 13, 14, 16, 17, 18}`` (6L): ``W2_E8_SVD32_G64``
      - Middle MLPs ``{4, 5, 6, 8, 9, 10, 11, 15, 19, 20, 21, 22, 24, 25}`` (14L): ``W3_LLOYD_G64``
      - Boundary/early-late MLPs ``{0, 1, 2, 3, 7, 23, 26, 27, 28, 29, 30, 31}`` (12L): ``W4_SYM_G64``
    For scaled dry-run (e.g., L=8):
      - Boundary: ``{0, 1, 6, 7}`` -> ``W4_SYM_G64``
      - Outer/FA: ``{2, 3}`` -> ``W3_LLOYD_G64``
      - Deep GDN: ``{4, 5}`` -> ``W2_E8_SVD32_G64``
    """
    if num_layers == 32:
        if layer_idx in (12, 13, 14, 16, 17, 18):
            return "W2_E8_SVD32_G64"
        if layer_idx in (4, 5, 6, 8, 9, 10, 11, 15, 19, 20, 21, 22, 24, 25):
            return "W3_LLOYD_G64"
        return "W4_SYM_G64"

    boundary = {0, 1, num_layers - 2, num_layers - 1}
    if layer_idx in boundary:
        return "W4_SYM_G64"
    outer_fa = {2} | ({num_layers - 4, num_layers - 3} if num_layers >= 12 else set())
    for i, lt in enumerate(layer_types):
        if lt == "full_attention":
            outer_fa.add(i)
    if layer_idx in outer_fa:
        return "W3_LLOYD_G64"
    return "W2_E8_SVD32_G64"


# ---------------------------------------------------------------------------
# Streaming Bounded-Size Safetensors Shard Writer
# ---------------------------------------------------------------------------


class _BoundedShardWriter:
    """Streams tensors into ``<= max_shard_bytes`` safetensors shards + ``weight_map``."""

    def __init__(self, out_dir: pathlib.Path, max_shard_bytes: int, quant_mode: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for old_shard in self.out_dir.glob("model-*.safetensors"):
            old_shard.unlink(missing_ok=True)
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
            metadata={"format": "pt", "profile": "soliton_4b_vl_fullstack", "quant": self.quant_mode},
        )
        for k in self._buf:
            self.weight_map[k] = fname
        self.shards.append(fname)
        self._buf = {}
        self._buf_bytes = 0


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
    import torch.nn.functional as F

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    mse = float(F.mse_loss(bf, af).item())
    return cos, mse


def _quant_w8_sym_pc(w: Any, device: Any, compute_dtype: Any) -> tuple[Any, Any, Any, float]:
    """Symmetric per-channel W8 quantization returning ``(q_i8_cpu, s_fp16_cpu, deq_dev, rel_frob)``."""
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
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """RA-GPTQ W4 quantization packed into ``soliton_v3`` ``int4_2per_uint8`` format."""
    import torch

    from soliton_transmute.quant_v3.e8_svd import pack_symmetric_int4, unpack_symmetric_int4
    from soliton_transmute.quant_v3.ra_gptq import ra_gptq_quantize

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    res = ra_gptq_quantize(
        weight,
        hessian,
        bits=4,
        group_size=group_size,
        notch_channels=notch_channels,
        device=device,
    )
    q_i8_cpu = res.qweight.detach().to(device="cpu", dtype=torch.int8).contiguous()
    s_fp16_cpu = res.scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
    packed = pack_symmetric_int4(q_i8_cpu)
    if verify_roundtrip:
        assert torch.equal(unpack_symmetric_int4(packed), q_i8_cpu), f"INT4 roundtrip mismatch on {full_weight_key}"

    # Exact dequantized runtime weight using FP16 scales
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
        "ra_gptq": True,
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
    """Lloyd-Max 3-bit + FWHT-256 quantization packed into ``uint3_8in3bytes`` format."""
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
    """8D E8P 2-bit + FWHT-256 + Top-r FP16 SVD Bound-State quantization."""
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


def _quant_ct_w4_mse_lyap(
    weight: Any,
    hessian: Any,
    *,
    prefix_key: str,
    group_size: int,
    notch_channels: Sequence[int] | None,
    device: Any,
    compute_dtype: Any,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Lyapunov activation-weighted MSE-optimal clipped W4 quantization packed into CT Marlin format."""
    import torch

    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")
    num_groups = in_f // group_size

    w_f = weight.detach().to(device=device, dtype=torch.float32)
    diag_h = torch.diag(hessian).detach().to(device=device, dtype=torch.float32).clamp_min(1e-12)
    notch_tuple = tuple(sorted({int(c) for c in (notch_channels or []) if 0 <= int(c) < in_f}))
    if notch_tuple:
        mask = torch.ones((in_f,), dtype=torch.bool, device=device)
        mask[list(notch_tuple)] = False
        ref_d = diag_h[mask].mean() if mask.any() else torch.tensor(1.0, device=device)
        diag_h = diag_h.clone()
        diag_h[list(notch_tuple)] = ref_d.clamp_min(1e-12)

    wg = w_f.view(out_f, num_groups, group_size)
    dg = diag_h.view(1, num_groups, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)

    best_err = torch.full((out_f, num_groups, 1), float("inf"), device=device, dtype=torch.float32)
    best_s = (amax / 7.0).clamp_min(1e-12)
    for clip in (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00):
        s = (amax * clip / 7.0).clamp_min(1e-12)
        q = torch.clamp(torch.round(wg / s), -7.0, 7.0)
        err = ((wg - q * s).pow(2) * dg).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)

    s_fp16 = best_s.squeeze(-1).to(torch.float16)
    s_eff = s_fp16.to(torch.float32).unsqueeze(-1).clamp_min(1e-12)
    q_final = torch.clamp(torch.round(wg / s_eff), -7.0, 7.0).to(torch.int8).view(out_f, in_f)

    q_i8_cpu = q_final.detach().to(device="cpu", dtype=torch.int8).contiguous()
    w_packed = pack_int4_to_int32(q_i8_cpu)
    w_scale = s_fp16.detach().to(device="cpu", dtype=torch.float16).contiguous()
    w_shape = torch.tensor([out_f, in_f], dtype=torch.int64)

    w_deq_f32 = dequantize_ct_int4(w_packed, w_scale, w_shape, group_size).to(device=device, dtype=torch.float32)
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
        "group_size": group_size,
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
    """Run exact GDN forward returning ``(y_out, x_gated_out_in, omega_flat_or_None, g_bth)``."""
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


# ---------------------------------------------------------------------------
# Synthetic 8-Layer Multimodal Dry-Run Source Checkpoint
# ---------------------------------------------------------------------------


def _build_dryrun_checkpoint_and_weights(seed: int) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Construct synthetic 8-layer hybrid VL+MTP checkpoint (D=256, inter=512, c_kv=128)."""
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
        model_dir="<synthetic_dryrun_4b_vl>",
        architecture="Qwen3_5ForConditionalGeneration",
        model_type="qwen3_5",
        text_model_type="qwen3_5_text",
        key_prefix="model.language_model.",
        layers_prefix="model.language_model.layers.",
        has_vision=True,
        has_mtp=True,
        has_lm_head=False,
        num_hidden_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        vocab_size=vocab,
        tie_word_embeddings=True,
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
        bos_token_id=None,
        eos_token_id=248044,
    )

    def _randn(shape: tuple[int, ...], std: float = 0.025) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    visual_tensors = {
        "model.visual.patch_embed.proj.weight": _randn((64, 3, 2, 16, 16), std=0.02),
        "model.visual.blocks.0.attn.qkv.weight": _randn((192, 64), std=0.02),
        "model.visual.merger.linear_fc2.weight": _randn((hidden, 64), std=0.02),
    }
    mtp_tensors = {
        "mtp.fc.weight": _randn((hidden, hidden * 2), std=0.02),
        "mtp.norm.weight": torch.zeros((hidden,), dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": _randn((num_heads * head_dim * 2, hidden), std=0.02),
    }

    weights: dict[str, Any] = {
        "embed_tokens": _randn((vocab, hidden), std=0.05),
        "norm": torch.zeros((hidden,), dtype=torch.bfloat16),
        "visual": visual_tensors,
        "mtp": mtp_tensors,
        "layers": [],
    }

    q_out = num_heads * head_dim * 2
    kv_out = num_kv_heads * head_dim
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
            lw["self_attn.o_proj.weight"] = _randn((hidden, num_heads * head_dim), std=0.03)
        weights["layers"].append(lw)

    src_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 2,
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
            "max_position_embeddings": 8192,
            "mlp_only_layers": [],
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": num_heads,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "use_cache": True,
            "vocab_size": vocab,
            "mamba_ssm_dtype": "float32",
            "rope_parameters": dict(ckpt.rope_parameters),
        },
    }
    return ckpt, weights, src_cfg


# ---------------------------------------------------------------------------
# Config Builder & Verification
# ---------------------------------------------------------------------------


def _build_soliton_vl_config(
    src_cfg: dict[str, Any],
    ckpt: Any,
    *,
    c_kv_dim: int,
    quant_mode: str,
    out_dir: pathlib.Path,
    quant_config_dict: dict[str, Any],
    soliton_v3_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact top-level ``soliton_core_vl`` + ``text_config`` ``soliton_core`` config.json."""
    src_text = dict(src_cfg.get("text_config", {}))
    rope_params = dict(src_text.get("rope_parameters", ckpt.rope_parameters))
    rope_params.setdefault("mrope_interleaved", True)
    rope_params.setdefault("mrope_section", [11, 11, 10])
    rope_params.setdefault("rope_type", "default")
    rope_params.setdefault("rope_theta", 10000000)
    rope_params.setdefault("partial_rotary_factor", ckpt.partial_rotary_factor)

    text_cfg: dict[str, Any] = {
        "model_type": "soliton_core",
        "architectures": ["SolitonCoreForCausalLM"],
        "profile": "idiotsavant-soliton",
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
        "swa_window": None,
        "swa_zone1_layers": [],
        "cla_sharing_map": {},
        "linear_num_key_heads": int(ckpt.linear_num_key_heads),
        "linear_num_value_heads": int(ckpt.linear_num_value_heads),
        "linear_key_head_dim": int(ckpt.linear_key_head_dim),
        "linear_value_head_dim": int(ckpt.linear_value_head_dim),
        "linear_conv_kernel_dim": int(ckpt.linear_conv_kernel_dim),
        "mamba_ssm_dtype": "float32",
        "gdn_chunk_size": 64,
        "moe_enabled": False,
        "tie_word_embeddings": True,
        "rms_norm_eps": float(ckpt.rms_norm_eps),
        "max_position_embeddings": int(ckpt.max_position_embeddings),
        "hidden_act": str(ckpt.hidden_act),
        "initializer_range": float(src_text.get("initializer_range", 0.02)),
        "use_cache": True,
        "dtype": "bfloat16",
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
        "tie_word_embeddings": True,
        "image_token_id": int(src_cfg.get("image_token_id", 248056)),
        "video_token_id": int(src_cfg.get("video_token_id", 248057)),
        "vision_start_token_id": int(src_cfg.get("vision_start_token_id", 248053)),
        "vision_end_token_id": int(src_cfg.get("vision_end_token_id", 248054)),
        "vision_config": dict(src_cfg.get("vision_config", {})),
        "text_config": text_cfg,
        "quantization_config": dict(quant_config_dict),
    }
    if quant_mode == "soliton_v3" and soliton_v3_summary is not None:
        top_cfg["soliton_quant_v3"] = dict(soliton_v3_summary)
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


def _verify_exported_checkpoint(
    out_dir: pathlib.Path,
    weight_map: dict[str, str],
    quant_mode: str,
    group_size: int,
) -> dict[str, Any]:
    """Verify config schema, quantization packing roundtrip, and visual/mtp preservation."""
    import torch
    from safetensors import safe_open

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "soliton_core_vl"
    assert cfg["architectures"] == ["SolitonCoreForConditionalGeneration"]
    assert cfg["tie_word_embeddings"] is True
    assert cfg["text_config"]["model_type"] == "soliton_core"
    assert cfg["text_config"]["profile"] == "idiotsavant-soliton"
    assert cfg["text_config"]["moe_enabled"] is False
    assert cfg["text_config"]["tie_word_embeddings"] is True
    assert "quantization_config" in cfg and "quantization_config" in cfg["text_config"]

    vis_keys = [k for k in weight_map if k.startswith("model.visual.")]
    mtp_keys = [k for k in weight_map if k.startswith("mtp.")]
    assert "model.language_model.embed_tokens.weight" in weight_map
    assert "model.language_model.norm.weight" in weight_map

    info: dict[str, Any] = {
        "visual_tensors": len(vis_keys),
        "mtp_tensors": len(mtp_keys),
        "total_tensors": len(weight_map),
        "config_schema_valid": True,
    }

    if quant_mode == "w4a8_ct":
        qc = cfg["quantization_config"]
        assert qc["quant_method"] == "compressed-tensors"
        assert qc["format"] == "pack-quantized"
        assert qc["config_groups"]["group_0"]["weights"]["group_size"] == group_size
        try:
            from compressed_tensors.compressors.pack_quantized.helpers import (
                pack_to_int32 as ct_pack,
                unpack_from_int32 as ct_unpack,
            )

            has_ct = True
        except Exception:  # noqa: BLE001
            has_ct = False
            ct_pack = None
            ct_unpack = None

        packed_keys = [k for k in weight_map if k.endswith(".weight_packed")]
        max_repack_diff = 0
        max_unpack_diff = 0
        for pk in packed_keys[: min(6, len(packed_keys))]:
            base = pk[: -len(".weight_packed")]
            sk = f"{base}.weight_scale"
            shk = f"{base}.weight_shape"
            with safe_open(str(out_dir / weight_map[pk]), framework="pt", device="cpu") as f:
                wp = f.get_tensor(pk)
            with safe_open(str(out_dir / weight_map[sk]), framework="pt", device="cpu") as f:
                ws = f.get_tensor(sk)
            with safe_open(str(out_dir / weight_map[shk]), framework="pt", device="cpu") as f:
                wsh = f.get_tensor(shk)
            assert wp.dtype == torch.int32 and ws.dtype == torch.float16 and wsh.dtype == torch.int64
            out_f, in_f = int(wsh[0].item()), int(wsh[1].item())
            assert list(wp.shape) == [out_f, in_f // 8]
            assert list(ws.shape) == [out_f, in_f // group_size]
            q_loc = unpack_int4_from_int32(wp, (out_f, in_f))
            max_repack_diff = max(max_repack_diff, int((wp - pack_int4_to_int32(q_loc)).abs().max().item()))
            if has_ct and ct_unpack is not None and ct_pack is not None:
                q_ct = ct_unpack(wp, 4, torch.Size([out_f, in_f]))
                max_unpack_diff = max(max_unpack_diff, int((q_loc - q_ct).abs().max().item()))
                max_repack_diff = max(max_repack_diff, int((wp - ct_pack(q_ct, 4)).abs().max().item()))
        info.update(
            {
                "packed_linear_count": len(packed_keys),
                "verified_against_compressed_tensors_lib": has_ct,
                "max_unpack_diff": max_unpack_diff,
                "max_repack_diff": max_repack_diff,
            }
        )
    else:
        qc = cfg["quantization_config"]
        assert qc["quant_method"] == "soliton_v3"
        assert qc["profile"] == "soliton_4b_vl_fullstack"
        manifest = json.loads((out_dir / "quant_v3_manifest.json").read_text(encoding="utf-8"))
        tm = manifest["tensor_metadata"]
        # Verify critical GDN fused-projection invariant: in_proj_qkv == in_proj_z == W4_SYM_G64
        for layer_rec in manifest["layers"]:
            li = layer_rec["layer_idx"]
            if layer_rec["layer_type"] == "linear_attention":
                s_qkv = tm[f"model.language_model.layers.{li}.linear_attn.in_proj_qkv.weight"]["scheme"]
                s_z = tm[f"model.language_model.layers.{li}.linear_attn.in_proj_z.weight"]["scheme"]
                assert s_qkv == "W4_SYM_G64" and s_z == "W4_SYM_G64", f"L{li} qkv/z mismatch: {s_qkv} vs {s_z}"
                s_a = tm[f"model.language_model.layers.{li}.linear_attn.in_proj_a.weight"]["scheme"]
                s_b = tm[f"model.language_model.layers.{li}.linear_attn.in_proj_b.weight"]["scheme"]
                assert s_a == "BF16" and s_b == "BF16", f"L{li} a/b must be BF16"
        info.update(
            {
                "manifest_tensors": len(tm),
                "gdn_qkvz_scheme_invariant_ok": True,
            }
        )
    return info


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    # Pin CPU-only strictly BEFORE importing torch in --dry-run!
    # In real GPU mode, respect CUDA_VISIBLE_DEVICES granted by GPU Arbiter.
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if args.quant == "codi_superkv":
        return _export_codi_superkv(args)

    sys.path.insert(0, str(ROOT / "src"))
    from soliton_transmute import sysguard  # noqa: E402

    t0 = time.monotonic()
    _tp("pasos=preparar,copiar_visual_y_mtp,transmutar_capas,evaluar_kl")

    tmp_ctx = None
    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.dry_run:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"soliton_4b_vl_dry_{args.quant}_")
        out_dir = pathlib.Path(tmp_ctx.name)
    else:
        out_dir = DEFAULT_OUT_V3 if args.quant == "soliton_v3" else DEFAULT_OUT_W4A8

    try:
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        from soliton_transmute.config import (  # noqa: PLC0415
            TransmuteRecipe,
            inspect_qwen_checkpoint,
        )
        from soliton_transmute.healing import compute_exact_kl_and_hidden_metrics  # noqa: PLC0415
        from soliton_transmute.operators.moefication import swiglu_mlp_reference_forward  # noqa: PLC0415
        from soliton_transmute.operators.trans_mla import (  # noqa: PLC0415
            qwen_full_attn_reference_forward,
            transmute_full_attn_to_mla,
        )
        from soliton_transmute.quant_v3.ra_gptq import (  # noqa: PLC0415
            build_lyapunov_hessian,
            detect_notch_channels,
            zero_dt_bias_drift,
        )
        from soliton_transmute.transmuter import StreamingShardReader  # noqa: PLC0415

        torch.manual_seed(args.seed)
        if args.dry_run:
            work_device = torch.device("cpu")
            compute_dtype = torch.float32
        else:
            if not torch.cuda.is_available():
                _tp('resultado="MAL preparar: CUDA no disponible en modo real"')
                return 1
            work_device = torch.device("cuda:0")
            compute_dtype = torch.bfloat16
        save_dtype = torch.bfloat16

        # ------------------------------------------------------------------
        # Stage 1: preparar
        # ------------------------------------------------------------------
        _tp(f'fase=preparar tope=300 detalle="Inspeccionando checkpoint y preparando corpus ({args.quant})"')
        _tp('hecho=0 total=4 unidad=pasos detalle="Verificando salud de sistema"')

        ok, msg = sysguard.verificar_salud(
            min_disk_gb=2.0 if args.dry_run else 15.0,
            min_ram_gb=2.0 if args.dry_run else 8.0,
            gpu_id=None,
        )
        if not ok:
            _tp(f'resultado="MAL preparar: {msg}"')
            return 1
        _tp(f'hecho=1 total=4 unidad=pasos detalle="{msg}"')

        reader: StreamingShardReader | None = None
        dry_weights: dict[str, Any] | None = None
        if args.dry_run:
            ckpt, dry_weights, src_cfg = _build_dryrun_checkpoint_and_weights(args.seed)
            c_kv_dim = 128
            calib_seqs_n = 4
            calib_seq_len = 64
            eval_seqs_n = 4
            eval_seq_len = 64
        else:
            if not (args.model_dir / "config.json").is_file():
                _tp(f'resultado="MAL preparar: falta {args.model_dir}/config.json"')
                return 1
            ckpt = inspect_qwen_checkpoint(args.model_dir)
            src_cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
            reader = StreamingShardReader(args.model_dir, ckpt.weight_map)
            c_kv_dim = int(args.mla_c_kv_dim)
            calib_seqs_n = int(args.calib_seqs)
            calib_seq_len = int(args.calib_seq_len)
            eval_seqs_n = int(args.eval_seqs)
            eval_seq_len = int(args.eval_seq_len)

        recipe = TransmuteRecipe.profile_idiotsavant_soliton(
            ckpt,
            mla_c_kv_dim=c_kv_dim,
            decouple_key_heads=False,
        )
        _tp(
            f'hecho=2 total=4 unidad=pasos detalle="L={ckpt.num_hidden_layers} D={ckpt.hidden_size} '
            f'inter={ckpt.intermediate_size} c_kv={c_kv_dim} quant={args.quant}"'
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
        _tp('hecho=3 total=4 unidad=pasos detalle="Tokenizacion disjoint lista; cargando embed_tokens"')

        if args.dry_run:
            assert dry_weights is not None
            embed_weight = dry_weights["embed_tokens"].cpu()
        else:
            assert reader is not None
            embed_weight = reader.get_tensor("model.language_model.embed_tokens.weight", device="cpu")

        with torch.no_grad():
            h_cal_t = F.embedding(calib_ids, embed_weight).to(dtype=compute_dtype)
            h_cal_s = h_cal_t.clone()
            h_eval_t = F.embedding(eval_ids, embed_weight).to(dtype=compute_dtype)
            h_eval_s = h_eval_t.clone()

        _tp('hecho=4 total=4 unidad=pasos detalle="Preparacion completada"')
        _tp(
            f'resultado="ok preparar: quant={args.quant} L={ckpt.num_hidden_layers} D={ckpt.hidden_size} '
            f'c_kv={c_kv_dim} calib={tuple(calib_ids.shape)} eval={tuple(eval_ids.shape)}"'
        )

        # ------------------------------------------------------------------
        # Stage 2: copiar_visual_y_mtp (100% verbatim BF16, zero rotation!)
        # ------------------------------------------------------------------
        max_shard_bytes = int(args.max_shard_gb * 1e9)
        writer = _BoundedShardWriter(out_dir, max_shard_bytes=max_shard_bytes, quant_mode=args.quant)
        tensor_metadata: dict[str, dict[str, Any]] = {}

        if args.dry_run:
            assert dry_weights is not None
            vis_keys = sorted(dry_weights["visual"].keys())
            mtp_keys = sorted(dry_weights["mtp"].keys())
        else:
            assert ckpt.weight_map is not None
            vis_keys = sorted(k for k in ckpt.weight_map if k.startswith("model.visual."))
            mtp_keys = sorted(k for k in ckpt.weight_map if k.startswith("mtp."))

        total_copy_items = len(vis_keys) + len(mtp_keys) + 1  # +1 for embed_tokens
        _tp(
            f'fase=copiar_visual_y_mtp tope=300 detalle="Copiando {len(vis_keys)} visual + '
            f'{len(mtp_keys)} MTP + embed_tokens en BF16 verbatim"'
        )
        _tp(f'hecho=0 total={total_copy_items} unidad=tensores detalle="Iniciando copia verbatim BF16"')

        copied_n = 0
        for vk in vis_keys:
            if args.dry_run:
                assert dry_weights is not None
                t_val = dry_weights["visual"][vk].to(save_dtype)
            else:
                assert reader is not None
                t_val = reader.get_tensor(vk, device="cpu")
                if t_val.is_floating_point():
                    t_val = t_val.to(save_dtype)
            writer.add({vk: t_val})
            copied_n += 1
            if copied_n % 30 == 0 or copied_n == len(vis_keys):
                _tp(f'hecho={copied_n} total={total_copy_items} unidad=tensores detalle="Visual {copied_n}/{len(vis_keys)}"')

        for mk in mtp_keys:
            if args.dry_run:
                assert dry_weights is not None
                t_val = dry_weights["mtp"][mk].to(save_dtype)
            else:
                assert reader is not None
                t_val = reader.get_tensor(mk, device="cpu")
                if t_val.is_floating_point():
                    t_val = t_val.to(save_dtype)
            writer.add({mk: t_val})
            copied_n += 1
            _tp(f'hecho={copied_n} total={total_copy_items} unidad=tensores detalle="MTP {mk}"')

        # Tied verbatim BF16 embed_tokens (clean MTP sharing, zero global rotation)
        writer.add({"model.language_model.embed_tokens.weight": embed_weight.to(save_dtype).cpu()})
        tensor_metadata["model.language_model.embed_tokens.weight"] = {
            "scheme": "BF16",
            "shape": list(embed_weight.shape),
        }
        copied_n += 1
        _tp(f'hecho={copied_n} total={total_copy_items} unidad=tensores detalle="embed_tokens BF16 listo"')
        _tp(
            f'resultado="ok copiar_visual_y_mtp: {len(vis_keys)} visual + {len(mtp_keys)} MTP + '
            f'embed_tokens BF16 ({writer.total_bytes / 1e9:.3f} GB)"'
        )

        # ------------------------------------------------------------------
        # Stage 3: transmutar_capas
        # ------------------------------------------------------------------
        num_layers = ckpt.num_hidden_layers
        _tp(f'fase=transmutar_capas tope=900 detalle="Transmutando y cuantizando {num_layers} capas ({args.quant})"')
        _tp(f'hecho=0 total={num_layers} unidad=capas detalle="Inicio streaming por capa"')

        rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
        mrope_sec = ckpt.rope_parameters.get("mrope_section")
        ct_group_size = 128

        layer_reports: list[dict[str, Any]] = []
        notch_layers_protected: list[dict[str, Any]] = []
        dt_bias_drifts: list[dict[str, Any]] = []
        e8_snrs: list[float] = []
        lloyd_snrs: list[float] = []
        w4_rel_errs: list[float] = []

        for layer_idx in range(num_layers):
            l_t0 = time.monotonic()
            lt = ckpt.layer_types[layer_idx]
            layer_prefix = f"model.language_model.layers.{layer_idx}"

            if args.dry_run:
                assert dry_weights is not None
                raw_layer = {k: v.to(device=work_device) for k, v in dry_weights["layers"][layer_idx].items()}
            else:
                assert reader is not None
                raw_layer = reader.load_layer_tensors("model.language_model.layers.", layer_idx, device=work_device)

            in_ln_w = raw_layer["input_layernorm.weight"].to(device=work_device, dtype=compute_dtype)
            post_ln_w = raw_layer["post_attention_layernorm.weight"].to(device=work_device, dtype=compute_dtype)

            h_ct_dev = h_cal_t.to(device=work_device, dtype=compute_dtype)
            h_cs_dev = h_cal_s.to(device=work_device, dtype=compute_dtype)
            h_et_dev = h_eval_t.to(device=work_device, dtype=compute_dtype)
            h_es_dev = h_eval_s.to(device=work_device, dtype=compute_dtype)

            with torch.no_grad():
                n_attn_ct = _unit_rmsnorm(h_ct_dev, ckpt.rms_norm_eps)
                x_attn_ct = (n_attn_ct * (1.0 + in_ln_w.float())).to(compute_dtype)
                x_attn_cs = _zero_centered_rmsnorm(h_cs_dev, in_ln_w, ckpt.rms_norm_eps)
                x_attn_et = _zero_centered_rmsnorm(h_et_dev, in_ln_w, ckpt.rms_norm_eps)
                x_attn_es = _zero_centered_rmsnorm(h_es_dev, in_ln_w, ckpt.rms_norm_eps)
                x2d = x_attn_ct.reshape(-1, ckpt.hidden_size).to(torch.float64)
                cov_x_attn = (x2d.transpose(0, 1) @ x2d) / float(max(1, x2d.shape[0]))

            ln_save_dtype = torch.float32 if args.quant == "soliton_v3" else save_dtype
            layer_out: dict[str, Any] = {
                f"{layer_prefix}.input_layernorm.weight": raw_layer["input_layernorm.weight"].to(ln_save_dtype).cpu(),
                f"{layer_prefix}.post_attention_layernorm.weight": raw_layer["post_attention_layernorm.weight"].to(ln_save_dtype).cpu(),
            }
            if args.quant == "soliton_v3":
                tensor_metadata[f"{layer_prefix}.input_layernorm.weight"] = {"scheme": "FP32", "shape": list(in_ln_w.shape)}
                tensor_metadata[f"{layer_prefix}.post_attention_layernorm.weight"] = {"scheme": "FP32", "shape": list(post_ln_w.shape)}

            dt_bias_max_drift = 0.0
            mixer_meta: dict[str, Any] = {}
            quant_metas: dict[str, Any] = {}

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

                with torch.no_grad():
                    y_mix_ct, _, omega_t, g_bf16_cal = _gdn_forward_with_intermediates(
                        sub_w,
                        x_attn_ct,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=recipe.gdn_chunk_size,
                        compute_lyapunov=True,
                    )
                    y_mix_et, _, _, _ = _gdn_forward_with_intermediates(
                        sub_w,
                        x_attn_et,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=recipe.gdn_chunk_size,
                        compute_lyapunov=False,
                    )

                    # 3-step scalar Newton FP32 dt_bias drift zeroing against BF16 teacher log-decay
                    w_a_bf16 = sub_w["in_proj_a.weight"].to(save_dtype)
                    w_b_bf16 = sub_w["in_proj_b.weight"].to(save_dtype)
                    a_student_cal = F.linear(x_attn_cs.float(), w_a_bf16.float())
                    dt_res = zero_dt_bias_drift(
                        a_student_cal,
                        g_bf16_cal,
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

                # Save Zone-1 FP32 state params & verbatim BF16 in_proj_a / in_proj_b
                layer_out[f"{layer_prefix}.linear_attn.A_log"] = sub_w["A_log"].float().cpu()
                layer_out[f"{layer_prefix}.linear_attn.dt_bias"] = dt_bias_new.float().cpu()
                layer_out[f"{layer_prefix}.linear_attn.norm.weight"] = sub_w["norm.weight"].float().cpu()
                layer_out[f"{layer_prefix}.linear_attn.conv1d.weight"] = sub_w["conv1d.weight"].float().cpu()
                layer_out[f"{layer_prefix}.linear_attn.in_proj_a.weight"] = w_a_bf16.cpu()
                layer_out[f"{layer_prefix}.linear_attn.in_proj_b.weight"] = w_b_bf16.cpu()

                if args.quant == "soliton_v3":
                    for k_z1, t_z1 in (
                        ("A_log", sub_w["A_log"]),
                        ("dt_bias", dt_bias_new),
                        ("norm.weight", sub_w["norm.weight"]),
                        ("conv1d.weight", sub_w["conv1d.weight"]),
                    ):
                        tensor_metadata[f"{layer_prefix}.linear_attn.{k_z1}"] = {
                            "scheme": "FP32",
                            "shape": list(t_z1.shape),
                        }
                    tensor_metadata[f"{layer_prefix}.linear_attn.in_proj_a.weight"] = {
                        "scheme": "BF16",
                        "shape": list(w_a_bf16.shape),
                    }
                    tensor_metadata[f"{layer_prefix}.linear_attn.in_proj_b.weight"] = {
                        "scheme": "BF16",
                        "shape": list(w_b_bf16.shape),
                    }

                # Lyapunov Hessian for in_proj_qkv & in_proj_z
                in_notches_det = detect_notch_channels(in_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
                h_attn, meta_h_attn = build_lyapunov_hessian(
                    x_attn_ct,
                    omega_t,
                    layer_idx=layer_idx,
                    rmsnorm_weight=in_ln_w if in_notches_det else None,
                    pre_weight_n=n_attn_ct if in_notches_det else None,
                    is_plus_one_offset=True,
                    notch_tol=1e-6,
                    device=work_device,
                )
                in_notches = list(meta_h_attn["notch_channels"])  # type: ignore[arg-type]

                student_gdn_w: dict[str, Any] = {
                    "A_log": sub_w["A_log"].float(),
                    "dt_bias": dt_bias_new.float(),
                    "norm.weight": sub_w["norm.weight"].float(),
                    "conv1d.weight": sub_w["conv1d.weight"].float(),
                    "in_proj_a.weight": w_a_bf16.to(device=work_device, dtype=compute_dtype),
                    "in_proj_b.weight": w_b_bf16.to(device=work_device, dtype=compute_dtype),
                    "out_proj.weight": sub_w["out_proj.weight"],
                }

                # Quantize in_proj_qkv & in_proj_z with IDENTICAL scheme so fused in_proj_qkvz loads cleanly!
                for proj_name in ("in_proj_qkv", "in_proj_z"):
                    w_mat = sub_w[f"{proj_name}.weight"]
                    fqn = f"{layer_prefix}.linear_attn.{proj_name}"
                    if args.quant == "soliton_v3":
                        q_t, w_deq, qm = _quant_v3_w4_ragptq(
                            f"{fqn}.weight",
                            w_mat,
                            h_attn,
                            group_size=64,
                            notch_channels=in_notches,
                            device=work_device,
                            compute_dtype=compute_dtype,
                            verify_roundtrip=args.dry_run,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn}.weight"] = qm
                    else:
                        q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                            w_mat,
                            h_attn,
                            prefix_key=fqn,
                            group_size=ct_group_size,
                            notch_channels=in_notches,
                            device=work_device,
                            compute_dtype=compute_dtype,
                        )
                        layer_out.update(q_t)
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas[proj_name] = qm
                    student_gdn_w[f"{proj_name}.weight"] = w_deq

                # Compute exact gated input to out_proj using quantized in_proj_qkv & in_proj_z
                with torch.no_grad():
                    _, x_out_cal, _, _ = _gdn_forward_with_intermediates(
                        student_gdn_w,
                        x_attn_cs,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=recipe.gdn_chunk_size,
                        compute_lyapunov=False,
                    )

                h_out_lyap, _ = build_lyapunov_hessian(x_out_cal, omega_t, device=work_device)
                fqn_out = f"{layer_prefix}.linear_attn.out_proj"
                if args.quant == "soliton_v3":
                    q_t, w_deq, qm = _quant_v3_w4_ragptq(
                        f"{fqn_out}.weight",
                        sub_w["out_proj.weight"],
                        h_out_lyap,
                        group_size=64,
                        notch_channels=None,
                        device=work_device,
                        compute_dtype=compute_dtype,
                        verify_roundtrip=args.dry_run,
                    )
                    layer_out.update(q_t)
                    tensor_metadata[f"{fqn_out}.weight"] = qm
                else:
                    q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                        sub_w["out_proj.weight"],
                        h_out_lyap,
                        prefix_key=fqn_out,
                        group_size=ct_group_size,
                        notch_channels=None,
                        device=work_device,
                        compute_dtype=compute_dtype,
                    )
                    layer_out.update(q_t)
                w4_rel_errs.append(float(qm["rel_frob_error"]))
                quant_metas["out_proj"] = qm
                student_gdn_w["out_proj.weight"] = w_deq

                with torch.no_grad():
                    y_mix_cs, _, _, _ = _gdn_forward_with_intermediates(
                        student_gdn_w,
                        x_attn_cs,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=recipe.gdn_chunk_size,
                        compute_lyapunov=False,
                    )
                    y_mix_es, _, _, _ = _gdn_forward_with_intermediates(
                        student_gdn_w,
                        x_attn_es,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=recipe.gdn_chunk_size,
                        compute_lyapunov=False,
                    )
                    y_mix_local, _, _, _ = _gdn_forward_with_intermediates(
                        student_gdn_w,
                        x_attn_et,
                        num_k_heads=ckpt.linear_num_key_heads,
                        num_v_heads=ckpt.linear_num_value_heads,
                        head_k_dim=ckpt.linear_key_head_dim,
                        head_v_dim=ckpt.linear_value_head_dim,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        chunk_size=recipe.gdn_chunk_size,
                        compute_lyapunov=False,
                    )
                    mixer_cos, mixer_mse = _cosine_and_mse(y_mix_et, y_mix_local)

                del sub_w, student_gdn_w, h_attn, h_out_lyap, x_out_cal, omega_t, g_bf16_cal

            elif lt == "full_attention":
                # ------------------ TransMLA Full-Attention Layer ------------------
                sub_w = {
                    k[len("self_attn.") :]: v.to(device=work_device, dtype=compute_dtype)
                    for k, v in raw_layer.items()
                    if k.startswith("self_attn.")
                }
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
                    swa_window=None,
                )

                # FP32 q_norm and k_norm
                layer_out[f"{layer_prefix}.self_attn.q_norm.weight"] = mla_mod.q_norm.weight.detach().float().cpu()
                layer_out[f"{layer_prefix}.self_attn.k_norm.weight"] = mla_mod.k_norm.weight.detach().float().cpu()
                if args.quant == "soliton_v3":
                    tensor_metadata[f"{layer_prefix}.self_attn.q_norm.weight"] = {
                        "scheme": "FP32",
                        "shape": list(mla_mod.q_norm.weight.shape),
                    }
                    tensor_metadata[f"{layer_prefix}.self_attn.k_norm.weight"] = {
                        "scheme": "FP32",
                        "shape": list(mla_mod.k_norm.weight.shape),
                    }

                # Input Hessian for q_proj & W_dkv
                in_notches_det = detect_notch_channels(in_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
                h_attn, meta_h_attn = build_lyapunov_hessian(
                    x_attn_ct,
                    None,
                    layer_idx=layer_idx,
                    rmsnorm_weight=in_ln_w if in_notches_det else None,
                    pre_weight_n=n_attn_ct if in_notches_det else None,
                    is_plus_one_offset=True,
                    notch_tol=1e-6,
                    device=work_device,
                )
                in_notches = list(meta_h_attn["notch_channels"])  # type: ignore[arg-type]

                # 1) PESQ-shielded W_kr: W8_SYM_PC in soliton_v3, verbatim BF16 in w4a8_ct
                fqn_kr = f"{layer_prefix}.self_attn.W_kr"
                if args.quant == "soliton_v3":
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
                else:
                    w_kr_bf16 = mla_mod.W_kr.weight.detach().to(save_dtype)
                    layer_out[f"{fqn_kr}.weight"] = w_kr_bf16.cpu()
                    with torch.no_grad():
                        mla_mod.W_kr.weight.data.copy_(w_kr_bf16.to(device=work_device, dtype=compute_dtype))

                # 2) q_proj and W_dkv against H_attn
                for proj_name in ("q_proj", "W_dkv"):
                    proj_mod = getattr(mla_mod, proj_name)
                    fqn = f"{layer_prefix}.self_attn.{proj_name}"
                    if args.quant == "soliton_v3":
                        q_t, w_deq, qm = _quant_v3_w4_ragptq(
                            f"{fqn}.weight",
                            proj_mod.weight.data,
                            h_attn,
                            group_size=64,
                            notch_channels=in_notches,
                            device=work_device,
                            compute_dtype=compute_dtype,
                            verify_roundtrip=args.dry_run,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn}.weight"] = qm
                    else:
                        q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                            proj_mod.weight.data,
                            h_attn,
                            prefix_key=fqn,
                            group_size=ct_group_size,
                            notch_channels=in_notches,
                            device=work_device,
                            compute_dtype=compute_dtype,
                        )
                        layer_out.update(q_t)
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas[proj_name] = qm
                    with torch.no_grad():
                        proj_mod.weight.data.copy_(w_deq)

                # 3) W_uk and W_uv against latent c_kv Hessian
                with torch.no_grad():
                    c_kv_cal = mla_mod.W_dkv(x_attn_cs)
                h_ckv, _ = build_lyapunov_hessian(c_kv_cal, None, device=work_device)

                for proj_name in ("W_uk", "W_uv"):
                    proj_mod = getattr(mla_mod, proj_name)
                    fqn = f"{layer_prefix}.self_attn.{proj_name}"
                    if args.quant == "soliton_v3":
                        q_t, w_deq, qm = _quant_v3_w4_ragptq(
                            f"{fqn}.weight",
                            proj_mod.weight.data,
                            h_ckv,
                            group_size=64,
                            notch_channels=None,
                            device=work_device,
                            compute_dtype=compute_dtype,
                            verify_roundtrip=args.dry_run,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn}.weight"] = qm
                    else:
                        q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                            proj_mod.weight.data,
                            h_ckv,
                            prefix_key=fqn,
                            group_size=ct_group_size,
                            notch_channels=None,
                            device=work_device,
                            compute_dtype=compute_dtype,
                        )
                        layer_out.update(q_t)
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas[proj_name] = qm
                    with torch.no_grad():
                        proj_mod.weight.data.copy_(w_deq)

                # 4) Capture o_proj input via pre-hook and quantize o_proj (L31 reinforced to W8_SYM_PC in v3!)
                o_in_buf: list[Any] = []
                hk = mla_mod.o_proj.register_forward_pre_hook(lambda _m, inp: o_in_buf.append(inp[0].detach()))
                with torch.no_grad():
                    _ = mla_mod(x_attn_cs)
                hk.remove()
                h_o, _ = build_lyapunov_hessian(o_in_buf[0], None, device=work_device)

                fqn_o = f"{layer_prefix}.self_attn.o_proj"
                if args.quant == "soliton_v3" and layer_idx == num_layers - 1:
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
                elif args.quant == "soliton_v3":
                    q_t, w_deq, qm = _quant_v3_w4_ragptq(
                        f"{fqn_o}.weight",
                        mla_mod.o_proj.weight.data,
                        h_o,
                        group_size=64,
                        notch_channels=None,
                        device=work_device,
                        compute_dtype=compute_dtype,
                        verify_roundtrip=args.dry_run,
                    )
                    layer_out.update(q_t)
                    tensor_metadata[f"{fqn_o}.weight"] = qm
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas["o_proj"] = qm
                    with torch.no_grad():
                        mla_mod.o_proj.weight.data.copy_(w_deq)
                else:
                    q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                        mla_mod.o_proj.weight.data,
                        h_o,
                        prefix_key=fqn_o,
                        group_size=ct_group_size,
                        notch_channels=None,
                        device=work_device,
                        compute_dtype=compute_dtype,
                    )
                    layer_out.update(q_t)
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas["o_proj"] = qm
                    with torch.no_grad():
                        mla_mod.o_proj.weight.data.copy_(w_deq)

                mla_mod.eval()
                with torch.no_grad():
                    y_mix_cs = mla_mod(x_attn_cs)
                    y_mix_es = mla_mod(x_attn_es)
                    y_mix_local = mla_mod(x_attn_et)
                    mixer_cos, mixer_mse = _cosine_and_mse(y_mix_et, y_mix_local)

                del mla_mod, sub_w, h_attn, h_ckv, h_o, c_kv_cal, o_in_buf
            else:
                raise ValueError(f"Unsupported layer_type '{lt}' at layer {layer_idx}")

            # --------------------------------------------------------------
            # Dense SwiGLU MLP (moe_enabled=False -> ZERO MoEfication shock!)
            # --------------------------------------------------------------
            with torch.no_grad():
                h_mid_ct = h_ct_dev + y_mix_ct
                h_mid_cs = h_cs_dev + y_mix_cs
                h_mid_et = h_et_dev + y_mix_et
                h_mid_es = h_es_dev + y_mix_es

                n_mlp_ct = _unit_rmsnorm(h_mid_ct, ckpt.rms_norm_eps)
                x_mlp_ct = (n_mlp_ct * (1.0 + post_ln_w.float())).to(compute_dtype)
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

            post_notches = detect_notch_channels(post_ln_w, is_plus_one_offset=True, notch_tol=1e-6)
            if layer_idx == 7 or post_notches:
                notch_layers_protected.append(
                    {
                        "layer_idx": layer_idx,
                        "notch_channels": post_notches,
                        "h_n_rule_active": True,
                    }
                )

            h_mlp, h_mlp_meta = build_lyapunov_hessian(
                x_mlp_ct,
                None,
                layer_idx=layer_idx,
                rmsnorm_weight=post_ln_w if post_notches else None,
                pre_weight_n=n_mlp_ct if post_notches else None,
                is_plus_one_offset=True,
                notch_tol=1e-6,
                device=work_device,
            )
            n_tok_cal = float(max(1, calib_seqs_n * calib_seq_len))
            cov_mlp = h_mlp / n_tok_cal

            mlp_deq: dict[str, Any] = {}
            if args.quant == "soliton_v3":
                ffn_scheme = _soliton_v3_mlp_scheme(layer_idx, num_layers, ckpt.layer_types)
                if ffn_scheme == "W4_SYM_G64":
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
                            verify_roundtrip=args.dry_run,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn}.weight"] = qm
                        w4_rel_errs.append(float(qm["rel_frob_error"]))
                        quant_metas[f"mlp.{proj_name}"] = qm
                        mlp_deq[f"{proj_name}.weight"] = w_deq

                    with torch.no_grad():
                        mlp_inter = (
                            F.silu(F.linear(x_mlp_cs, mlp_deq["gate_proj.weight"]).float())
                            * F.linear(x_mlp_cs, mlp_deq["up_proj.weight"]).float()
                        ).to(compute_dtype)
                    h_down, _ = build_lyapunov_hessian(mlp_inter, None, device=work_device)
                    fqn_d = f"{layer_prefix}.mlp.down_proj"
                    q_t, w_deq, qm = _quant_v3_w4_ragptq(
                        f"{fqn_d}.weight",
                        mlp_w["down_proj.weight"],
                        h_down,
                        group_size=64,
                        notch_channels=None,
                        device=work_device,
                        compute_dtype=compute_dtype,
                        verify_roundtrip=args.dry_run,
                    )
                    layer_out.update(q_t)
                    tensor_metadata[f"{fqn_d}.weight"] = qm
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas["mlp.down_proj"] = qm
                    mlp_deq["down_proj.weight"] = w_deq
                    del h_down, mlp_inter

                elif ffn_scheme == "W3_LLOYD_G64":
                    for proj_name in ("gate_proj", "up_proj", "down_proj"):
                        fqn = f"{layer_prefix}.mlp.{proj_name}"
                        q_t, w_deq, qm = _quant_v3_w3_lloyd(
                            f"{fqn}.weight",
                            mlp_w[f"{proj_name}.weight"],
                            group_size=64,
                            device=work_device,
                            compute_dtype=compute_dtype,
                            verify_roundtrip=args.dry_run,
                        )
                        layer_out.update(q_t)
                        tensor_metadata[f"{fqn}.weight"] = qm
                        lloyd_snrs.append(float(qm["snr_db"]))
                        quant_metas[f"mlp.{proj_name}"] = qm
                        mlp_deq[f"{proj_name}.weight"] = w_deq

                else:
                    # W2_E8_SVD32_G64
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

                    with torch.no_grad():
                        mlp_inter = (
                            F.silu(F.linear(x_mlp_cs, mlp_deq["gate_proj.weight"]).float())
                            * F.linear(x_mlp_cs, mlp_deq["up_proj.weight"]).float()
                        )
                        xd_flat = mlp_inter.reshape(-1, mlp_inter.shape[-1]).float()
                        cov_down = (xd_flat.T @ xd_flat) / n_tok_cal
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
                    del mlp_inter, xd_flat, cov_down
            else:
                ffn_scheme = "W4_CT_G128_MSE_LYAP"
                for proj_name in ("gate_proj", "up_proj"):
                    fqn = f"{layer_prefix}.mlp.{proj_name}"
                    q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                        mlp_w[f"{proj_name}.weight"],
                        h_mlp,
                        prefix_key=fqn,
                        group_size=ct_group_size,
                        notch_channels=post_notches,
                        device=work_device,
                        compute_dtype=compute_dtype,
                    )
                    layer_out.update(q_t)
                    w4_rel_errs.append(float(qm["rel_frob_error"]))
                    quant_metas[f"mlp.{proj_name}"] = qm
                    mlp_deq[f"{proj_name}.weight"] = w_deq

                with torch.no_grad():
                    mlp_inter = (
                        F.silu(F.linear(x_mlp_cs, mlp_deq["gate_proj.weight"]).float())
                        * F.linear(x_mlp_cs, mlp_deq["up_proj.weight"]).float()
                    ).to(compute_dtype)
                h_down, _ = build_lyapunov_hessian(mlp_inter, None, device=work_device)
                fqn_d = f"{layer_prefix}.mlp.down_proj"
                q_t, w_deq, qm = _quant_ct_w4_mse_lyap(
                    mlp_w["down_proj.weight"],
                    h_down,
                    prefix_key=fqn_d,
                    group_size=ct_group_size,
                    notch_channels=None,
                    device=work_device,
                    compute_dtype=compute_dtype,
                )
                layer_out.update(q_t)
                w4_rel_errs.append(float(qm["rel_frob_error"]))
                quant_metas["mlp.down_proj"] = qm
                mlp_deq["down_proj.weight"] = w_deq
                del h_down, mlp_inter

            with torch.no_grad():
                y_mlp_cs = swiglu_mlp_reference_forward(mlp_deq, x_mlp_cs)
                y_mlp_es = swiglu_mlp_reference_forward(mlp_deq, x_mlp_es)
                y_mlp_local = swiglu_mlp_reference_forward(mlp_deq, x_mlp_et)
                mlp_cos, mlp_mse = _cosine_and_mse(y_mlp_et, y_mlp_local)

                h_cal_t = (h_mid_ct + y_mlp_ct).cpu()
                h_cal_s = (h_mid_cs + y_mlp_cs).cpu()
                h_eval_t = (h_mid_et + y_mlp_et).cpu()
                h_eval_s = (h_mid_es + y_mlp_es).cpu()
                stream_cos, _ = _cosine_and_mse(h_eval_t, h_eval_s)

            writer.add(layer_out)
            layer_elapsed = round(time.monotonic() - l_t0, 2)

            layer_reports.append(
                {
                    "layer_idx": layer_idx,
                    "layer_type": lt,
                    "ffn_scheme": ffn_scheme,
                    "mixer_cos": round(mixer_cos, 6),
                    "mixer_mse": float(f"{mixer_mse:.6e}"),
                    "mlp_cos": round(mlp_cos, 6),
                    "mlp_mse": float(f"{mlp_mse:.6e}"),
                    "stream_hidden_cos": round(stream_cos, 6),
                    "dt_bias_max_drift": float(f"{dt_bias_max_drift:.3e}"),
                    "notch_channels": post_notches,
                    "h_mlp_mode": h_mlp_meta.get("mode", "n/a"),
                    "mixer_meta": {k: v for k, v in mixer_meta.items() if k != "top_singular_values"},
                    "quant_metas": quant_metas,
                    "elapsed_s": layer_elapsed,
                    "cum_gb": round(writer.total_bytes / 1e9, 4),
                }
            )

            del raw_layer, h_ct_dev, h_cs_dev, h_et_dev, h_es_dev
            del n_attn_ct, x_attn_ct, x_attn_cs, x_attn_et, x_attn_es, cov_x_attn
            del y_mix_ct, y_mix_cs, y_mix_et, y_mix_es, y_mix_local
            del h_mid_ct, h_mid_cs, h_mid_et, h_mid_es
            del n_mlp_ct, x_mlp_ct, x_mlp_cs, x_mlp_et, x_mlp_es, mlp_w, mlp_deq
            del y_mlp_ct, y_mlp_cs, y_mlp_et, y_mlp_es, h_mlp, cov_mlp, layer_out
            if work_device.type == "cuda":
                torch.cuda.empty_cache()

            _tp(
                f'hecho={layer_idx + 1} total={num_layers} unidad=capas '
                f'detalle="L{layer_idx:02d} {lt[:4]} {ffn_scheme} mix={mixer_cos:.4f} '
                f'mlp={mlp_cos:.4f} hcos={stream_cos:.4f} ({writer.total_bytes / 1e9:.2f}GB, {layer_elapsed:.1f}s)"'
            )

        # Final LM norm & flush shards
        if args.dry_run:
            assert dry_weights is not None
            norm_w = dry_weights["norm"].cpu()
        else:
            assert reader is not None
            norm_w = reader.get_tensor("model.language_model.norm.weight", device="cpu")
            reader.close()

        writer.add({"model.language_model.norm.weight": norm_w.to(ln_save_dtype).cpu()})
        if args.quant == "soliton_v3":
            tensor_metadata["model.language_model.norm.weight"] = {"scheme": "FP32", "shape": list(norm_w.shape)}
        writer.flush()

        # Write model.safetensors.index.json
        index_meta: dict[str, Any] = {
            "total_size": writer.total_bytes,
            "format": "pt",
            "profile": "soliton_4b_vl_fullstack",
            "quant": args.quant,
        }
        if args.quant == "soliton_v3":
            index_meta["packed_int4"] = "int4_2per_uint8"
            index_meta["packed_uint3"] = "uint3_8in3bytes"
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": index_meta, "weight_map": writer.weight_map}, indent=2),
            encoding="utf-8",
        )

        # Write quant_v3_manifest.json (if soliton_v3) + config.json + tokenizer/preprocessor
        if args.quant == "soliton_v3":
            manifest_path = out_dir / "quant_v3_manifest.json"
            manifest_data = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": "dry_run_cpu" if args.dry_run else "gpu_real_4b_vl",
                "profile": "soliton_4b_vl_fullstack",
                "src_dir": str(args.model_dir) if not args.dry_run else "<synthetic_dryrun_4b_vl>",
                "output_dir": str(out_dir),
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
                "profile": "soliton_4b_vl_fullstack",
                "output_dir": str(out_dir),
                "manifest_path": str(manifest_path),
            }
            v3_sum = {
                "profile": "soliton_4b_vl_fullstack",
                "quantizer": "idiotSavant_v3_solitonico",
                "packed_int4": "int4_2per_uint8",
                "packed_uint3": "uint3_8in3bytes",
                "pesq_rope_w8": True,
                "newton_dt_bias_zeroed": True,
                "total_exported_gb": round(writer.total_bytes / 1e9, 4),
                "shards": len(writer.shards),
            }
        else:
            q_cfg = build_ct_quantization_config(group_size=ct_group_size, ignore_list=_w4a8_ct_ignore_list())
            v3_sum = None

        vl_cfg = _build_soliton_vl_config(
            src_cfg,
            ckpt,
            c_kv_dim=c_kv_dim,
            quant_mode=args.quant,
            out_dir=out_dir,
            quant_config_dict=q_cfg,
            soliton_v3_summary=v3_sum,
        )
        (out_dir / "config.json").write_text(json.dumps(vl_cfg, indent=2), encoding="utf-8")

        copied_aux: list[str] = []
        if not args.dry_run:
            copied_aux = _copy_aux_files(args.model_dir, out_dir)

        total_gb = writer.total_bytes / 1e9
        gdn_cos_vals = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "linear_attention"]
        mla_cos_vals = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "full_attention"]
        mlp_cos_vals = [r["mlp_cos"] for r in layer_reports]

        _tp(
            f'resultado="ok transmutar_capas: {num_layers} capas, {len(writer.shards)} shards ({total_gb:.3f} GB, '
            f'{writer.total_tensors} tensores), GDN_cos={sum(gdn_cos_vals)/max(1,len(gdn_cos_vals)):.5f} '
            f'MLA_cos={sum(mla_cos_vals)/max(1,len(mla_cos_vals)):.5f} '
            f'MLP_cos={sum(mlp_cos_vals)/max(1,len(mlp_cos_vals)):.5f}"'
        )

        # ------------------------------------------------------------------
        # Stage 4: evaluar_kl (exact disjoint held-out KL(BF16 || Student))
        # ------------------------------------------------------------------
        n_eval = h_eval_t.shape[0]
        _tp(f'fase=evaluar_kl tope=300 detalle="Evaluando KL(BF16 || Student-{args.quant}) en {n_eval} secuencias"')
        _tp(f'hecho=0 total={n_eval} unidad=secuencias detalle="Calculando logits sobre vocab={ckpt.vocab_size}"')

        norm_dev = norm_w.to(device=work_device, dtype=compute_dtype)
        # Tied embeddings: lm_head == embed_tokens (verbatim BF16!)
        head_w = embed_weight.to(device=work_device, dtype=compute_dtype)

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

        verification = _verify_exported_checkpoint(out_dir, writer.weight_map, args.quant, ct_group_size)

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

        disk_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
        report: dict[str, Any] = {
            "profile": "soliton_4b_vl_fullstack",
            "quant": args.quant,
            "dry_run": bool(args.dry_run),
            "source_dir": str(args.model_dir) if not args.dry_run else "<synthetic_dryrun_4b_vl>",
            "out_dir": str(out_dir),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "mla_c_kv_dim": c_kv_dim,
            "calib_shape": list(calib_ids.shape),
            "eval_shape": list(eval_ids.shape),
            "shards": writer.shards,
            "total_weights_bytes": writer.total_bytes,
            "total_weights_gb": round(writer.total_bytes / 1e9, 4),
            "total_disk_bytes": disk_bytes,
            "total_disk_gb": round(disk_bytes / 1e9, 4),
            "total_tensors": writer.total_tensors,
            "visual_tensors": len(vis_keys),
            "mtp_tensors": len(mtp_keys),
            "copied_aux_files": copied_aux,
            "transmla_mean_retained_energy": round(mla_ret_mean, 6),
            "transmla_min_retained_energy": round(min(mla_ret_vals), 6) if mla_ret_vals else 1.0,
            "transmla_per_layer_energy": {
                f"L{r['layer_idx']:02d}": round(float(r["mixer_meta"]["retained_energy"]), 6)
                for r in layer_reports
                if r["layer_type"] == "full_attention" and "retained_energy" in r["mixer_meta"]
            },
            "eval_metrics": {
                "kl_bf16_student_mean": round(kl_mean, 6),
                "kl_bf16_student_per_seq": [round(x, 6) for x in kls],
                "hidden_cosine_mean": round(hcos_mean, 6),
                "top1_agreement_mean": round(top1_mean, 6),
                "teacher_nll_mean": round(nll_t_mean, 6),
                "student_nll_mean": round(nll_s_mean, 6),
                "delta_nll": round(nll_s_mean - nll_t_mean, 6),
            },
            "dt_bias_newton_summary": {
                "num_gdn_layers": len(dt_bias_drifts),
                "max_init_drift": max((d["init_max_abs_drift"] for d in dt_bias_drifts), default=0.0),
                "max_final_drift": max((d["final_max_abs_drift"] for d in dt_bias_drifts), default=0.0),
            },
            "quality_summary": {
                "mean_lloyd_3bit_snr_db": round(sum(lloyd_snrs) / max(1, len(lloyd_snrs)), 3) if lloyd_snrs else None,
                "mean_e8_svd_snr_db": round(sum(e8_snrs) / max(1, len(e8_snrs)), 3) if e8_snrs else None,
                "mean_w4_rel_frob_err": round(sum(w4_rel_errs) / max(1, len(w4_rel_errs)), 6) if w4_rel_errs else None,
                "mean_gdn_cos": round(sum(gdn_cos_vals) / max(1, len(gdn_cos_vals)), 6),
                "mean_mla_cos": round(sum(mla_cos_vals) / max(1, len(mla_cos_vals)), 6),
                "mean_mlp_cos": round(sum(mlp_cos_vals) / max(1, len(mlp_cos_vals)), 6),
            },
            "verification": verification,
            "layers": layer_reports,
        }

        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.eval_report_out is not None:
            args.eval_report_out.parent.mkdir(parents=True, exist_ok=True)
            args.eval_report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        _tp(
            f'resultado="ok evaluar_kl: KL={kl_mean:.5f} hcos={hcos_mean:.5f} top1={top1_mean:.4f} '
            f'TransMLA_E={mla_ret_mean*100:.2f}% disk={disk_bytes/1e9:.3f}GB tensors={writer.total_tensors}"'
        )
        print("\n=== EXPORT_4B_SOLITON_VL_SUMMARY ===", flush=True)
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
                        "total_disk_gb",
                        "total_weights_gb",
                        "total_tensors",
                        "visual_tensors",
                        "mtp_tensors",
                        "transmla_mean_retained_energy",
                        "eval_metrics",
                        "dt_bias_newton_summary",
                        "quality_summary",
                        "verification",
                    )
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
